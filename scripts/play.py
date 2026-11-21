import csv
import argparse
import json
import math
import sys
from pathlib import Path
from typing import Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "resources" / "local" / "references" / "rsl_rl"))

# Isaac Gym 必须先于 PyTorch 导入。
from go2_gym.envs.go2.go2_env import Go2Env
from go2_gym import ENVIRONMENT_IMPLEMENTATION
from isaacgym import gymapi

import torch

from rsl_rl.modules import ActorCritic
from go2_gym.envs.go2.go2_config import (
    Go2EnvConfig, GAIT_PHASES, SDK_JOINT_NAMES,
)
from go2_gym.envs.wrappers.history_wrapper import HistoryWrapper
from go2_gym_learn.env_adapter import RslRlEnv
from go2_gym_learn.ppo_cse.actor_critic import ActorCriticCSE
from go2_gym.utils.viewer_hud import FootContactFrequency, ViewerHUD, replay_hud_rows
from go2_gym.utils.gamepad import LinuxGamepad, GamepadDisconnected, resolve_yaw_axis

GAMEPAD_GAITS = {"up": "trot", "right": "pace", "down": "bound", "left": "pronk"}


def wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def heading_state(quaternion, angular_velocity_world):
    """Heading and its derivative from xyzw orientation and WORLD angular rate.

    Project the body's forward axis onto the ground. This avoids mistaking body
    z angular velocity for heading rate when the robot rolls or pitches.
    """
    if not all(math.isfinite(v) for v in (*quaternion, *angular_velocity_world)):
        return 0.0, 0.0, False
    norm = math.sqrt(sum(v*v for v in quaternion))
    if norm < 1e-8:
        return 0.0, 0.0, False
    x, y, z, w = (v / norm for v in quaternion)
    fx = 1.0 - 2.0*(y*y + z*z)
    fy = 2.0*(x*y + w*z)
    fz = 2.0*(x*z - w*y)
    horizontal_sq = fx*fx + fy*fy
    yaw = math.atan2(fy, fx)
    if horizontal_sq < 0.04:  # heading is ill-defined with the body near vertical
        return yaw, 0.0, False
    wx, wy, wz = angular_velocity_world
    yaw_rate = wz - fz*(wx*fx + wy*fy)/horizontal_sq
    return yaw, yaw_rate, True


class HeadingHold:
    """Turn on request; hold the release heading using a filtered PD command."""
    def __init__(self, kp=1.5, kd=0.2, max_rate=0.5, rate_filter_tau=0.1,
                 command_bounds=(-2.0, 2.0)):
        settings = (kp, kd, max_rate, rate_filter_tau, *command_bounds)
        if not all(math.isfinite(v) for v in settings):
            raise ValueError('heading controller settings must be finite')
        if kp < 0 or kd < 0 or max_rate <= 0 or rate_filter_tau < 0:
            raise ValueError('heading gains/tau must be nonnegative; max rate must be positive')
        low, high = command_bounds
        if not low < 0 < high:
            raise ValueError('heading controller needs negative and positive yaw commands')
        self.kp, self.kd = kp, kd
        self.low, self.high = max(low, -max_rate), min(high, max_rate)
        self.rate_filter_tau = rate_filter_tau
        self.reset()

    def reset(self):
        self.reference = None
        self.yaw = self.error = self.output = 0.0
        self.filtered_rate = None
        self.mode = 'INIT'

    def update(self, requested_rate, yaw, yaw_rate, dt, *, active=True):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError('heading controller dt must be positive and finite')
        self.yaw = yaw
        if not active:
            # Fall/reset recovery must not retain an old target or derivative.
            self.reset()
            self.yaw = yaw
            self.mode = 'SUSPENDED'
            self.output = requested_rate
            return self.output
        alpha = dt / (self.rate_filter_tau + dt)
        self.filtered_rate = (yaw_rate if self.filtered_rate is None else
                              self.filtered_rate + alpha*(yaw_rate-self.filtered_rate))
        if abs(requested_rate) > 1e-6:
            # A deliberate turn is passed through, without heading correction.
            self.reference = yaw
            self.error = 0.0
            self.mode = 'TURN'
            self.output = requested_rate
            return self.output
        if self.reference is None or self.mode != 'HOLD':
            self.reference = yaw  # capture current heading at startup/release
        self.mode = 'HOLD'
        self.error = wrap_angle(self.reference - yaw)
        correction = self.kp*self.error - self.kd*self.filtered_rate
        self.output = max(self.low, min(self.high, correction))
        return self.output

    def hud_rows(self):
        rows = [('HEADING ' + self.mode, (.35, .85, 1))]
        if self.reference is not None:
            rows.append(('HDG REF {:+.1f} / ACT {:+.1f} DEG'.format(
                math.degrees(self.reference), math.degrees(self.yaw)), (.92, .95, 1)))
            rows.append(('HDG ERR {:+.1f} DEG'.format(math.degrees(self.error)), (.92, .95, 1)))
        rows.append(('POLICY WZ {:+.3f} RAD/S'.format(self.output), (1, .80, .35)))
        return rows


def _gamepad_behavior_options(config):
    """Editable commands supported by this checkpoint's saved training ranges."""
    if config.get("gait_free", False):
        return []
    options = []
    for key, label, column, flag, range_key, step in (
        ("width", "WIDTH", 12, "stance_width_sampling", "stance_width_range", 0.01),
        ("frequency", "FREQUENCY", 4, "command_sampling", "gait_frequency_range", 0.1),
        ("foot_lift", "FOOT LIFT", 9, "footswing_height_sampling", "footswing_height_range", 0.01),
        ("height", "BODY HEIGHT", 3, "behavior_command_sampling", "body_height_range", 0.01),
        ("pitch", "BODY PITCH", 10, "behavior_command_sampling", "body_pitch_range", 0.05),
        ("length", "STANCE LENGTH", 13, "behavior_command_sampling", "stance_length_range", 0.01),
    ):
        if not config.get(flag, False) or range_key not in config:
            continue
        low, high = map(float, config[range_key])
        if not (math.isfinite(low) and math.isfinite(high) and low <= high):
            raise ValueError("invalid trained {} range".format(key))
        if column in (4, 9, 12, 13) and low <= 0.0:
            raise ValueError("trained {} range must be positive".format(key))
        if low < high:
            options.append(dict(key=key, label=label, column=column,
                                bounds=(low, high), step=step))
    return options


@torch.no_grad()
def _adjust_behavior_command(env, option, direction):
    column = option["column"]
    previous = env.cfg.default_commands[column]
    low, high = option["bounds"]
    value = max(low, min(high, round(previous + direction * option["step"], 6)))
    if math.isclose(value, previous, abs_tol=1e-6):
        return None
    env.commands[:, column] = value
    commands = list(env.cfg.default_commands)
    commands[column] = value
    env.cfg.default_commands = tuple(commands)
    return value


def _gamepad_button_name(code):
    return {304: "A", 305: "B", 307: "X", 308: "Y", 310: "LB", 311: "RB"}.get(code, str(code))


@torch.no_grad()
def _set_gait_command(env, gait_name):
    phases = GAIT_PHASES[gait_name]
    env.commands[:, 5:8] = torch.tensor(
        phases, dtype=env.commands.dtype, device=env.commands.device,
    )
    # 手动重置后仍保持当前选择的步态。
    commands = list(env.cfg.default_commands)
    commands[5:8] = phases
    env.cfg.default_commands = tuple(commands)


@torch.no_grad()
def _adjust_stance_width(env, direction, bounds):
    return _adjust_behavior_command(
        env, dict(column=12, bounds=bounds, step=0.01), direction,
    )


@torch.no_grad()
def _adjust_gait_frequency(env, direction, bounds):
    # Keep the current phase and history; the next step advances at this rate.
    return _adjust_behavior_command(
        env, dict(column=4, bounds=bounds, step=0.1), direction,
    )


@torch.no_grad()
def _apply_gamepad_command(env, policy_env, vx, vy=0.0, yaw_rate=0.0):
    env.commands[:, 0] = vx
    env.commands[:, 1] = vy
    env.commands[:, 2] = yaw_rate
    # 交互时只覆盖命令字段；保留 step 返回的动作历史和时钟。
    env.obs_buf[:, 3:18] = (
        env._get_command_observations()
    ).clamp(-env.cfg.clip_observations, env.cfg.clip_observations)
    current_obs = env.get_observations()
    if policy_env.use_history:
        # 当前时刻换了命令，只替换最新一帧，不额外推进历史。
        history = policy_env.env.obs_history
        history[:, -env.num_obs:] = current_obs
        return history.clone()
    return current_obs


def _gamepad_command_ranges(snapshot, max_vx=None, max_vy=None, max_yaw_rate=None):
    """Use this run's recorded command ranges, preserving forward-only old policies."""
    config = snapshot["environment"]
    multidirectional = config.get("command_curriculum", False)
    if multidirectional:
        ranges = [config[key] for key in (
            "lin_vel_x_range", "lin_vel_y_range", "ang_vel_yaw_range",
        )]
    else:
        upper = (
            config["lin_vel_x_range"][1] if config.get("command_sampling", False)
            else config["default_commands"][0]
        )
        ranges = [(0.0, max(0.0, upper)), (0.0, 0.0), (0.0, 0.0)]

    result = []
    for name, bounds, cap in zip(
        ("vx", "vy", "yaw-rate"), ranges, (max_vx, max_vy, max_yaw_rate),
    ):
        low, high = map(float, bounds)
        if not (math.isfinite(low) and math.isfinite(high) and low <= 0.0 <= high):
            raise ValueError("gamepad {} range must contain zero".format(name))
        if cap is not None:
            if not math.isfinite(cap) or not 0.0 < cap <= max(-low, high):
                raise ValueError("gamepad-max-{} exceeds this run's configured range".format(name))
            low, high = max(low, -cap), min(high, cap)
        result.append((low, high))
    if result[0][1] <= 0.0:
        raise ValueError("this run has no positive forward gamepad range")
    return result


def _scale_gamepad_axis(value, bounds):
    # 支持前后速度上限不同的命令范围。
    return value * (bounds[1] if value >= 0.0 else -bounds[0])


def _load_replay_policy(env, snapshot, checkpoint):
    if (snapshot.get("environment_implementation") != ENVIRONMENT_IMPLEMENTATION
            or checkpoint.get("environment_implementation") != ENVIRONMENT_IMPLEMENTATION):
        raise ValueError("Checkpoint environment implementation mismatch; use a new native-order run")
    if bool(snapshot["environment"].get("gait_free", False)) != bool(checkpoint.get("gait_free", False)):
        raise ValueError("Checkpoint and saved configuration disagree on gait-free mode")
    if snapshot.get("observation_mode", "single") == "history":
        policy_env = RslRlEnv(HistoryWrapper(env))
    else:
        policy_env = RslRlEnv(env)
    if checkpoint.get("policy_type", "ppo") == "cse":
        policy = ActorCriticCSE(
            num_obs_history=policy_env.num_obs,
            num_privileged_obs=policy_env.num_privileged_obs,
            num_actions=env.num_actions,
            **checkpoint["train_cfg"]["policy"],
        ).to(env.device)
    else:
        policy = ActorCritic(
            policy_env.num_obs, policy_env.num_obs, env.num_actions,
            **checkpoint["train_cfg"]["policy"],
        ).to(env.device)
    policy.load_state_dict(checkpoint["model_state_dict"])
    policy.eval()
    return policy_env, policy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--evaluate", action="store_true", help="parallel command sweep with independent initial states and per-environment results")
    parser.add_argument("--headless", action="store_true", help="run parallel evaluation without a viewer")
    parser.add_argument("--eval-repeats", type=int, default=3)
    parser.add_argument("--eval-random", type=int, default=8, help="mixed-command cases per gait, in addition to single-parameter probes")
    parser.add_argument("--eval-seed", type=int, default=123)
    parser.add_argument("--eval-output", type=Path, default=None)
    parser.add_argument("--eval-profile", choices=("core", "full"), default="full",
                        help="core: paired velocity tests within vx/wz +/-1 and vy +/-0.3; full: saved ranges and behavior probes")
    parser.add_argument("--eval-materials", choices=("nominal", "randomized"), default="nominal",
                        help="paired contact materials for CSE diagnostics")
    parser.add_argument("--cse-input", choices=("estimated", "oracle"), default="estimated",
                        help="oracle supplies true friction/restitution to the fixed actor for diagnosis")
    parser.add_argument("--seconds", type=float, default=None, help="duration; 0 runs until viewer closes; default: gamepad unlimited, fixed commands 30s")
    control = parser.add_mutually_exclusive_group()
    control.add_argument("--vx", type=float, default=None)
    control.add_argument("--gamepad", action="store_true", help="control velocity commands with a gamepad")
    parser.add_argument("--heading-hold", action="store_true",
                        help="gamepad heading PD: turn with the stick, hold heading on release")
    parser.add_argument("--vy", type=float, default=None, help="fixed sideways velocity in m/s; positive is left")
    parser.add_argument("--yaw-rate", type=float, default=None, help="fixed turn rate in rad/s; positive turns left")
    parser.add_argument("--frequency", type=float, default=None)
    parser.add_argument("--stance-width", type=float, default=None)
    parser.add_argument("--footswing-height", type=float, default=None)
    parser.add_argument("--body-height-offset", type=float, default=None, help="height offset from the saved body-height reference, in m")
    parser.add_argument("--body-pitch", type=float, default=None, help="pitch command in rad; positive is nose-up")
    parser.add_argument("--stance-length", type=float, default=None)
    parser.add_argument("--gait", choices=tuple(GAIT_PHASES),default=None, help="select the commanded gait")
    parser.add_argument(
        "--terrain", choices=("flat", "platforms"), default="flat",
        help="terrain used for replay",
    )
    parser.add_argument(
        "--platform-height", type=float, default=None,
        help="maximum platform height magnitude in meters",
    )
    parser.add_argument("--csv", type=Path, default=None, help="save per-step tracking data")
    parser.add_argument("--no-hud", action="store_true", help="hide the top-left replay information")
    parser.add_argument("--gamepad-device", type=Path, default=Path("/dev/input/gamepad"))
    parser.add_argument("--gamepad-max-vx", type=float, default=None, help="cap forward/backward speed magnitude in m/s")
    parser.add_argument("--gamepad-max-vy", type=float, default=None, help="cap sideways speed magnitude in m/s")
    parser.add_argument("--gamepad-max-yaw-rate", type=float, default=None, help="cap turn rate magnitude in rad/s")
    parser.add_argument("--gamepad-axis", type=int, default=1, help="Linux ABS axis code; 1 is left-stick Y")
    parser.add_argument("--gamepad-vy-axis", type=int, default=0, help="Linux ABS axis code; 0 is left-stick X")
    parser.add_argument("--gamepad-yaw-axis", type=int, default=None, help="Linux ABS axis code; default detects RX/RY or Z/RZ stick layout")
    parser.add_argument("--gamepad-deadzone", type=float, default=0.08)
    parser.add_argument("--gamepad-reset-button", type=int, default=0x134, help="Linux KEY code for manual reset; default 308 (BTN_Y); 307 is BTN_X")
    parser.add_argument("--gamepad-width-decrease-button", type=int, default=0x136, help="decrease selected behavior; default 310 (LB), initially stance width")
    parser.add_argument("--gamepad-width-increase-button", type=int, default=0x137, help="increase selected behavior; default 311 (RB), initially stance width")
    parser.add_argument("--gamepad-parameter-button", type=int, default=0x133, help="cycle editable behavior; default 307 (X)")
    parser.add_argument("--gamepad-frequency-decrease-button", type=int, default=0x130, help="decrease gait frequency by 0.1 Hz; default 304 (A)")
    parser.add_argument("--gamepad-frequency-increase-button", type=int, default=0x131, help="increase gait frequency by 0.1 Hz; default 305 (B)")
    parser.add_argument("--gamepad-invert-axis", action="store_true", help="reverse the default stick direction")
    parser.add_argument("--gamepad-invert-vy-axis", action="store_true", help="reverse sideways stick direction")
    parser.add_argument("--gamepad-invert-yaw-axis", action="store_true", help="reverse turning stick direction")
    args = parser.parse_args()

    if args.heading_hold and not args.gamepad:
        parser.error("--heading-hold requires --gamepad")
    if args.platform_height is not None:
        if args.terrain != "platforms":
            parser.error("--platform-height requires --terrain platforms")
        if not (
            math.isfinite(args.platform_height)
            and 0.0 < args.platform_height <= 0.5
        ):
            parser.error("--platform-height must be in (0, 0.5] m")
    if args.evaluate and args.terrain != "flat":
        parser.error("Platform terrain currently supports replay only; --evaluate uses flat ground")

    if args.evaluate:
        if args.gamepad or any(getattr(args, key) is not None for key in (
            "vx", "vy", "yaw_rate", "frequency", "stance_width", "footswing_height",
            "body_height_offset", "body_pitch", "stance_length", "gait", "csv",
        )):
            parser.error("--evaluate assigns its own command matrix; use --eval-output for results")
        from go2_gym.utils.parallel_eval import run_parallel_evaluation
        try:
            run_parallel_evaluation(args, _load_replay_policy)
        except ValueError as error:
            parser.error(str(error))
        return
    if args.headless or args.eval_output is not None:
        parser.error("--headless and --eval-output require --evaluate")
    if args.eval_materials != "nominal" or args.eval_profile != "full":
        parser.error("--eval-materials and --eval-profile require --evaluate")
    seconds = args.seconds if args.seconds is not None else (0.0 if args.gamepad else 30.0)
    if not math.isfinite(seconds) or seconds < 0:
        parser.error("seconds must be nonnegative; 0 means unlimited")
    if args.gamepad and not 0 <= args.gamepad_reset_button <= 0x2FF:
        parser.error("gamepad-reset-button must be a Linux KEY code in [0, 767]")
    if args.gamepad and (args.vy is not None or args.yaw_rate is not None):
        parser.error("--gamepad cannot be combined with --vy or --yaw-rate")
    fixed_velocity = (args.vx, args.vy, args.yaw_rate)
    if any(value is not None and not math.isfinite(value) for value in fixed_velocity):
        parser.error("velocity commands must be finite")

    checkpoint_path = args.checkpoint.resolve()

    # 恢复这次训练使用的环境配置。
    snapshot = json.loads(
        (checkpoint_path.parent / "config.json").read_text(
            encoding="utf-8"
        )
    )
    if snapshot.get("environment_implementation") != ENVIRONMENT_IMPLEMENTATION:
        parser.error("Checkpoint uses the old SDK-order environment; replay requires a new native-order run")
    env_cfg = Go2EnvConfig(**snapshot["environment"])
    if env_cfg.gait_free and any(value is not None for value in (
        args.gait, args.frequency, args.stance_width, args.footswing_height,
        args.body_height_offset, args.body_pitch, args.stance_length,
    )):
        parser.error("Gait-free policies accept velocity commands only; behavior controls are unavailable")
    env_cfg.terrain_type = args.terrain

    if args.terrain == "platforms":
        env_cfg.terrain_length = 5.0
        env_cfg.terrain_width = 5.0
        env_cfg.terrain_num_rows = 6
        env_cfg.terrain_num_cols = 6
        env_cfg.terrain_center_span = 1

        if args.platform_height is not None:
            env_cfg.terrain_max_platform_height = args.platform_height
    env_cfg.num_envs = 1
    env_cfg.command_sampling = False
    env_cfg.command_curriculum = False
    env_cfg.gaitwise_curricula = False
    env_cfg.randomize_contact_materials = False
    env_cfg.randomize_base_mass = False
    env_cfg.randomize_motor_strength = False
    env_cfg.randomize_motor_offset = False
    env_cfg.randomize_gravity = False
    env_cfg.add_noise = False
    env_cfg.randomize_initial_state = False
    env_cfg.stance_width_sampling = False
    env_cfg.footswing_height_sampling = False
    env_cfg.behavior_command_sampling = False

    commands = list(env_cfg.default_commands)
    trained_env = snapshot["environment"]
    behavior_options = []
    behavior_selection = 0
    gamepad_buttons = (args.gamepad_reset_button,)
    gamepad_hud_buttons: Optional[dict] = None
    gamepad_frequency_bounds = None
    multidirectional = trained_env.get("command_curriculum", False)
    gamepad_axes: Tuple[int, ...] = ()
    gamepad_yaw_axis = 0
    gamepad_ranges = []
    heading_controller = None
    adjust_buttons = (args.gamepad_width_decrease_button, args.gamepad_width_increase_button)
    frequency_buttons = (args.gamepad_frequency_decrease_button, args.gamepad_frequency_increase_button)
    if args.gamepad:
        try:
            behavior_options = _gamepad_behavior_options(trained_env)
        except ValueError as error:
            parser.error(str(error))
        gamepad_frequency_bounds = next(
            (option["bounds"] for option in behavior_options if option["key"] == "frequency"), None,
        )
        if behavior_options:
            gamepad_buttons += adjust_buttons
        if len(behavior_options) > 1:
            gamepad_buttons += (args.gamepad_parameter_button,)
        if gamepad_frequency_bounds is not None:
            gamepad_buttons += frequency_buttons
        if any(not 0 <= code <= 0x2FF for code in gamepad_buttons):
            parser.error("gamepad buttons must be Linux KEY codes in [0, 767]")
        if len(set(gamepad_buttons)) != len(gamepad_buttons) or set(gamepad_buttons).intersection((544, 545, 546, 547)):
            parser.error("gamepad buttons must be distinct from each other and D-pad")
        gamepad_hud_buttons = {
            key: _gamepad_button_name(code) for key, code in (
                ("select", args.gamepad_parameter_button),
                ("decrease", adjust_buttons[0]), ("increase", adjust_buttons[1]),
                ("slower", frequency_buttons[0]), ("faster", frequency_buttons[1]),
                ("reset", args.gamepad_reset_button),
            )
        }
    trained_multigait = snapshot["environment"].get("gaitwise_curricula", False)
    if gamepad_hud_buttons is not None:
        gamepad_hud_buttons.update(gaits=trained_multigait,
                                  frequency=gamepad_frequency_bounds is not None,
                                  cycle=len(behavior_options) > 1)
    if args.gait is not None:
        if args.gait != "trot" and not trained_multigait:
            parser.error("This checkpoint was not trained with multiple gaits")

        commands[5:8] = GAIT_PHASES[args.gait]

    gait_name = next(
        (
            name
            for name, phases in GAIT_PHASES.items()
            if tuple(commands[5:8]) == phases
        ),
        "custom",
    )
    if env_cfg.gait_free:
        gait_name = "gait_free"

    if args.gamepad:
        try:
            gamepad_ranges = _gamepad_command_ranges(
                snapshot, args.gamepad_max_vx, args.gamepad_max_vy, args.gamepad_max_yaw_rate,
            )
        except ValueError as error:
            parser.error(str(error))
        if not 0.0 <= args.gamepad_deadzone < 1.0:
            parser.error("gamepad-deadzone must be in [0, 1)")
        if args.heading_hold:
            try:
                heading_controller = HeadingHold(command_bounds=gamepad_ranges[2])
            except ValueError as error:
                parser.error(str(error))
        gamepad_axes = (
            (args.gamepad_axis, args.gamepad_vy_axis)
            + (() if args.gamepad_yaw_axis is None else (args.gamepad_yaw_axis,))
            if multidirectional else (args.gamepad_axis,)
        )
        if any(not 0 <= axis <= 0x3F for axis in gamepad_axes):
            parser.error("gamepad axes must be Linux ABS codes in [0, 63]")
        if len(set(gamepad_axes)) != len(gamepad_axes):
            parser.error("forward, sideways and turning controls require distinct axes")
        commands[:3] = [0.0, 0.0, 0.0]

    # 指定任一固定速度时，其他未指定的速度归零，方便单轴评估。
    if any(value is not None for value in fixed_velocity):
        commands[:3] = [0.0 if value is None else value for value in fixed_velocity]

    if args.frequency is not None:
        if not math.isfinite(args.frequency) or args.frequency <= 0:
            parser.error("frequency must be positive")
        commands[4] = args.frequency
    if gamepad_frequency_bounds is not None:
        low, high = gamepad_frequency_bounds
        if not low <= commands[4] <= high:
            parser.error(f"gamepad frequency must be within the trained range [{low}, {high}]")

    if args.stance_width is not None:
        width = args.stance_width
        trained_env = snapshot["environment"]

        if not math.isfinite(width) or width <= 0:
            parser.error("stance-width must be positive and finite")

        if trained_env.get("stance_width_sampling", False):
            low, high = trained_env["stance_width_range"]
            if not low <= width <= high:
                parser.error(
                    f"stance-width must be within [{low}, {high}]"
                )
        elif not math.isclose(width, commands[12]):
            parser.error(
                "This checkpoint was trained with a fixed stance width"
            )

        commands[12] = width

    if args.footswing_height is not None:
        height = args.footswing_height
        trained_env = snapshot["environment"]

        if not math.isfinite(height) or height <= 0:
            parser.error("footswing-height must be positive and finite")

        if trained_env.get("footswing_height_sampling", False):
            low, high = trained_env["footswing_height_range"]
            if not low <= height <= high:
                parser.error(
                    f"footswing-height must be within [{low}, {high}]"
                )
        elif not math.isclose(height, commands[9]):
            parser.error(
                "This checkpoint was trained with a fixed footswing height"
            )

        commands[9] = height
    trained_env = snapshot["environment"]

    for name, column, range_key in (
        ("body_height_offset", 3, "body_height_range"),
        ("body_pitch", 10, "body_pitch_range"),
        ("stance_length", 13, "stance_length_range"),
    ):
        value = getattr(args, name)
        if value is None:
            continue

        option = name.replace("_", "-")

        if not math.isfinite(value):
            parser.error(f"{option} must be finite")

        if trained_env.get("behavior_command_sampling", False):
            low, high = trained_env[range_key]
            if not low <= value <= high:
                parser.error(f"{option} must be within [{low}, {high}]")
        elif not math.isclose(value, commands[column]):
            parser.error(
                f"This checkpoint was trained with a fixed {option}"
            )

        commands[column] = value
    for option in behavior_options:
        low, high = option["bounds"]
        if not low <= commands[option["column"]] <= high:
            parser.error("initial {} command must be within [{}, {}]".format(option["key"], low, high))
    env_cfg.default_commands = tuple(commands)
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    torch.manual_seed(snapshot["arguments"]["seed"])

    env = None
    csv_file = None
    csv_writer = None
    reward_names = ()
    gamepad = None
    hud = None
    try:
        if args.gamepad:
            try:
                if multidirectional:
                    if args.gamepad_yaw_axis is None:
                        args.gamepad_yaw_axis = resolve_yaw_axis(
                            args.gamepad_device, excluded=gamepad_axes,
                        )
                    gamepad_yaw_axis = int(args.gamepad_yaw_axis)
                    gamepad_axes = (args.gamepad_axis, args.gamepad_vy_axis, args.gamepad_yaw_axis)
                gamepad = LinuxGamepad(
                    args.gamepad_device,
                    axis=args.gamepad_axis,
                    deadzone=args.gamepad_deadzone,
                    invert=not args.gamepad_invert_axis,
                    axes=gamepad_axes,
                    buttons=gamepad_buttons,
                    dpad=trained_multigait,
                )
            except (OSError, ValueError) as error:
                parser.error("cannot open gamepad: {}".format(error))
            print(
                "Gamepad: {} | vx={}m/s vy={}m/s yaw_rate={}rad/s | {} | ABS axes={} | reset button={}; auto reset/timeout disabled".format(
                    gamepad.name, *gamepad_ranges,
                    "left stick: forward/sideways; right stick: turn"
                    if multidirectional else "forward only; stick center/backward=0",
                    gamepad_axes,
                    args.gamepad_reset_button,
                ),
                flush=True,
            )
            if trained_multigait:
                print("D-pad: up=trot right=pace down=bound left=pronk; reset preserves selected gait", flush=True)
            if gamepad_frequency_bounds is not None:
                print(
                    "Frequency: {:.2f}Hz | range=[{:.2f}, {:.2f}]Hz | "
                    "buttons: {} decrease / {} increase, 0.1Hz per press; reset preserves frequency".format(
                        commands[4], *gamepad_frequency_bounds, *frequency_buttons,
                    ),
                    flush=True,
                )
            if behavior_options:
                assert gamepad_hud_buttons is not None
                print(
                    "Behavior controls: {}; {} decrease / {} increase | {} | reset preserves commands".format(
                        gamepad_hud_buttons["select"] + " select next" if len(behavior_options) > 1 else "one editable parameter",
                        gamepad_hud_buttons["decrease"],
                        gamepad_hud_buttons["increase"],
                        ", ".join(option["label"] for option in behavior_options),
                    ),
                    flush=True,
                )

        from go2_gym.utils.parallel_eval import configure_evaluation_ground, policy_actions
        if seconds > 0.0 and not args.gamepad:
            configure_evaluation_ground(env_cfg, [commands], seconds)
        env = Go2Env(
            env_cfg, headless=False,
            auto_reset=not args.gamepad, episode_timeout=not args.gamepad,
        )
        policy_env, policy = _load_replay_policy(env, snapshot, checkpoint)
        if args.cse_input == "oracle" and not isinstance(policy, ActorCriticCSE):
            parser.error("--cse-input oracle requires a CSE checkpoint")

        gym = env.gym
        camera_props = gymapi.CameraProperties()
        camera_props.horizontal_fov = 75.0
        camera_props.near_plane = 0.01
        if not args.no_hud:
            hud = ViewerHUD()
        env.viewer = gym.create_viewer(env.sim, camera_props)
        if env.viewer is None:
            raise RuntimeError("Viewer creation failed")
        viewer = env.viewer
        if hud is not None:
            # Some viewer backends map their native window on the first draw.
            gym.step_graphics(env.sim)
            gym.draw_viewer(viewer, env.sim, True)
            gym.poll_viewer_events(viewer)
            viewer_size = gym.get_viewer_size(viewer)
            hud.attach(
                viewer_size=(int(viewer_size.x), int(viewer_size.y)),
                poll_events=lambda: gym.poll_viewer_events(viewer),
            )

        policy_env.reset()
        obs = policy_env.get_observations()

        if args.csv is not None:
            args.csv.parent.mkdir(parents=True, exist_ok=True)
            csv_file = args.csv.open("w", newline="")
            csv_writer = csv.writer(csv_file)
            reward_names = tuple(env.reward_model.scales)

            csv_writer.writerow((
                "time_s", "episode_step", "gait", "stance_width", "gait_frequency",
                "front_width_m", "rear_width_m",
                "target_vx", "target_vy", "target_wz",
                "body_vx", "body_vy", "body_wz",
                "world_vx", "world_vy", "world_vz",
                "roll_deg", "heading_deg",
                "FR_contact", "FL_contact",
                "RR_contact", "RL_contact",
                "raibert_x_error_m2", "raibert_y_error_m2",
                *(f"reward_{name}" for name in reward_names),
                *(
                    f"{prefix}_{name}"
                    for prefix in ("q_raw", "q_target", "q_actual")
                    for name in SDK_JOINT_NAMES
                ),
                "joint_target_clipping",
                "cse_input",
                "policy_wz", "heading_hold_mode",
            ))

        # 自己保存观察角度和距离，避免跟随逻辑覆盖鼠标操作。
        camera_yaw = math.pi / 4.0
        camera_pitch = math.radians(16.0)
        camera_distance = 2.2
        camera_dragging = False
        camera_last_mouse = None
        gym.subscribe_viewer_mouse_event(
            env.viewer, gymapi.MOUSE_RIGHT_BUTTON, "camera_orbit"
        )
        gym.subscribe_viewer_mouse_event(
            env.viewer, gymapi.MOUSE_SCROLL_UP, "camera_zoom_in"
        )
        gym.subscribe_viewer_mouse_event(
            env.viewer, gymapi.MOUSE_SCROLL_DOWN, "camera_zoom_out"
        )

        max_steps = None if seconds == 0.0 else round(seconds / env_cfg.policy_dt)
        completed_steps = 0
        velocity_sum = 0.0
        target_velocity_sum = 0.0
        lateral_speed_abs_sum = 0.0
        yaw_rate_abs_sum = 0.0
        lateral_velocity_sum = 0.0
        yaw_rate_sum = 0.0
        target_lateral_sum = 0.0
        target_yaw_sum = 0.0
        tracking_error_sums = [0.0, 0.0, 0.0]
        max_lateral_drift = 0.0
        max_heading_error = 0.0
        falls = 0
        timeouts = 0
        manual_resets = 0
        gait_switches = 0
        previous_terminated = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        frequency_tracker = FootContactFrequency()
        requested_velocity = list(commands[:3])

        with torch.inference_mode():
            while max_steps is None or completed_steps < max_steps:
                gym.poll_viewer_events(env.viewer)
                if gym.query_viewer_has_closed(env.viewer):
                    break

                mouse = gym.get_viewer_mouse_position(env.viewer)
                for event in gym.query_viewer_action_events(env.viewer):
                    if event.action == "camera_orbit":
                        camera_dragging = event.value > 0
                        camera_last_mouse = (mouse.x, mouse.y)
                    elif event.action == "camera_zoom_in" and event.value > 0:
                        camera_distance = max(0.2, camera_distance * 0.9)
                    elif event.action == "camera_zoom_out" and event.value > 0:
                        camera_distance /= 0.9

                if camera_dragging and camera_last_mouse is not None:
                    camera_yaw -= (mouse.x - camera_last_mouse[0]) * 2.0 * math.pi
                    camera_pitch += (mouse.y - camera_last_mouse[1]) * math.pi
                    camera_pitch = max(
                        math.radians(5.0),
                        min(math.radians(85.0), camera_pitch),
                    )
                camera_last_mouse = (mouse.x, mouse.y)

                if gamepad is not None:
                    try:
                        stick = gamepad.read_axes()
                        if gamepad.consume_press(args.gamepad_reset_button):
                            policy_env.reset()
                            obs = policy_env.get_observations()
                            previous_terminated.zero_()
                            frequency_tracker.reset()
                            if heading_controller is not None:
                                heading_controller.reset()
                            manual_resets += 1
                        if trained_multigait:
                            direction = gamepad.consume_dpad()
                            if direction is not None:
                                selected_gait = GAMEPAD_GAITS[direction]
                                if selected_gait != gait_name:
                                    gait_name = selected_gait
                                    _set_gait_command(env, gait_name)
                                    frequency_tracker.reset()
                                    gait_switches += 1
                                    print("Gait: {}".format(gait_name), flush=True)
                        if len(behavior_options) > 1 and gamepad.consume_press(args.gamepad_parameter_button):
                            behavior_selection = (behavior_selection + 1) % len(behavior_options)
                        if behavior_options:
                            decrease = gamepad.consume_press(adjust_buttons[0])
                            increase = gamepad.consume_press(adjust_buttons[1])
                            direction = int(increase) - int(decrease)
                            if direction:
                                _adjust_behavior_command(env, behavior_options[behavior_selection], direction)
                        if gamepad_frequency_bounds is not None:
                            slower = gamepad.consume_press(frequency_buttons[0])
                            faster = gamepad.consume_press(frequency_buttons[1])
                            direction = int(faster) - int(slower)
                            if direction:
                                frequency = _adjust_gait_frequency(env, direction, gamepad_frequency_bounds)
                                if frequency is not None:
                                    print("Frequency: {:.2f}Hz".format(frequency), flush=True)
                        values = [stick[args.gamepad_axis] * (1.0 if args.gamepad_invert_axis else -1.0)]
                        if multidirectional:
                            values.extend((
                                stick[args.gamepad_vy_axis] * (1.0 if args.gamepad_invert_vy_axis else -1.0),
                                stick[gamepad_yaw_axis] * (1.0 if args.gamepad_invert_yaw_axis else -1.0),
                            ))
                        else:
                            values.extend((0.0, 0.0))
                        command = [
                            _scale_gamepad_axis(value, bounds)
                            for value, bounds in zip(values, gamepad_ranges)
                        ]
                    except GamepadDisconnected:
                        env.commands[:, :3] = 0.0
                        print("Gamepad disconnected; ending replay.", flush=True)
                        break
                    requested_velocity = command.copy()
                    if heading_controller is not None:
                        root = env.root_states[0].tolist()
                        yaw, rate, valid = heading_state(root[3:7], root[10:13])
                        command[2] = heading_controller.update(
                            requested_velocity[2], yaw, rate, env_cfg.policy_dt,
                            active=valid and not previous_terminated[0].item(),
                        )
                    obs = _apply_gamepad_command(env, policy_env, *command)

                targets = requested_velocity if args.gamepad else env.commands[0, :3].tolist()
                target_velocity_sum += targets[0]

                # 机身坐标系的前向速度，用来和 vx 命令比较。
                linear_velocity, angular_velocity = env._get_base_velocities()
                velocity_sum += linear_velocity[0, 0].item()
                lateral_speed_abs_sum += linear_velocity[0, 1].abs().item()
                yaw_rate_abs_sum += angular_velocity[0, 2].abs().item()
                actual = [linear_velocity[0, 0].item(), linear_velocity[0, 1].item(), angular_velocity[0, 2].item()]
                lateral_velocity_sum += actual[1]
                yaw_rate_sum += actual[2]
                target_lateral_sum += targets[1]
                target_yaw_sum += targets[2]
                for axis in range(3):
                    tracking_error_sums[axis] += abs(actual[axis] - targets[axis])

                #每次重置后朝向世界 +X，因此初始直线是 y = env_origin_y
                lateral_drift = (
                    env.root_states[0, 1] - env.env_origins[0, 1]
                ).abs().item()
                max_lateral_drift = max(max_lateral_drift, lateral_drift)

                # 四元数 xyzw 转为水平航向角，单位 rad
                qx, qy, qz, qw = env.root_states[0, 3:7].tolist()
                heading = math.atan2(
                    2.0 * (qw * qz + qx * qy),
                    1.0 - 2.0 * (qy * qy + qz * qz),
                )
                max_heading_error = max(max_heading_error, abs(heading))
                if csv_writer is not None:
                    roll = math.atan2(
                        2.0 * (qw * qx + qy * qz),
                        1.0 - 2.0 * (qx * qx + qy * qy),
                    )

                    contacts = (
                        env.contact_forces[0, env.feet_indices_sdk, 2]
                        > env.cfg.feet_contact_force_threshold
                    ).to(torch.int32).tolist()

                    # SDK 足序：FR、FL、RR、RL。去除航向，沿水平左右方向测量。
                    relative_feet = (
                        env.rigid_body_state[0, env.feet_indices_sdk, :3]
                        - env.root_states[0, :3]
                    )
                    foot_y = (
                        -math.sin(heading) * relative_feet[:, 0]
                        + math.cos(heading) * relative_feet[:, 1]
                    )
                    front_width = (foot_y[1] - foot_y[0]).item()  # FL - FR
                    rear_width = (foot_y[3] - foot_y[2]).item()   # RL - RR
                    if not args.gamepad and env.episode_steps[0].item() > 0:
                        raibert_errors = (
                            [torch.full_like(env.rew_buf[0], math.nan)] * 2
                            if env_cfg.gait_free else [
                                env.reward_model.raibert_error_x[0],
                                env.reward_model.raibert_error_y[0],
                            ]
                        )
                        reward_details = torch.stack(
                            raibert_errors
                            + [
                                env.reward_terms[name][0]
                                for name in reward_names
                            ]
                        ).tolist()
                    else:
                        reward_details = [math.nan] * (2 + len(reward_names))
                    csv_writer.writerow((
                        completed_steps * env_cfg.policy_dt,
                        int(env.episode_steps[0].item()),
                        gait_name,
                        math.nan if env_cfg.gait_free else env.commands[0, 12].item(),
                        math.nan if env_cfg.gait_free else env.commands[0, 4].item(),
                        front_width,
                        rear_width,
                        *targets,
                        *actual,
                        *env.root_states[0, 7:10].tolist(),
                        math.degrees(roll),
                        math.degrees(heading),
                        *contacts,
                        *reward_details,
                        *(
                            env.default_dof_pos[0]
                            + env.action_scales * env.actions[0]
                        )[env.sdk_indices].tolist(),
                        *env.target[0, env.sdk_indices].tolist(),
                        *env.dof_pos[0, env.sdk_indices].tolist(),
                        False,
                        args.cse_input,
                        env.commands[0, 2].item(),
                        heading_controller.mode if heading_controller is not None else "OFF",
                    ))

                # 使用动作均值，不加入训练时的随机采样噪声。
                actions = policy_actions(policy, obs, env, args.cse_input)
                obs, _, _, _, infos = policy_env.step(actions)

                falls += int((infos["terminated"] & ~previous_terminated).sum().item())
                previous_terminated.copy_(infos["terminated"])
                if heading_controller is not None and (
                    infos["terminated"][0].item() or infos["truncated"][0].item()
                ):
                    heading_controller.reset()
                if env.auto_reset:
                    previous_terminated.zero_()
                timeouts += int(infos["truncated"].sum().item())
                completed_steps += 1

                # 目标高度固定；机器人的上下起伏不驱动相机。
                x, y = env.root_states[0, :2].tolist()
                target_z = env.cfg.body_height_reference
                horizontal_distance = camera_distance * math.cos(camera_pitch)
                camera_position = gymapi.Vec3(
                    x + horizontal_distance * math.cos(camera_yaw),
                    y + horizontal_distance * math.sin(camera_yaw),
                    target_z + camera_distance * math.sin(camera_pitch),
                )
                gym.viewer_camera_look_at(
                    env.viewer,
                    env.env_handles[0],
                    camera_position,
                    gymapi.Vec3(x, y, target_z),
                )

                gym.step_graphics(env.sim)
                if hud is not None:
                    # Use actual foot contacts after each policy step, not the
                    # command clock. Reset/fall transitions must not form cycles.
                    if infos["terminated"][0].item() or infos["truncated"][0].item():
                        frequency_tracker.reset()
                    contacts = (
                        env.contact_forces[0, env.feet_indices_sdk, 2]
                        > env.cfg.feet_contact_force_threshold
                    ).tolist()
                    actual_frequency = frequency_tracker.update(
                        completed_steps * env_cfg.policy_dt, contacts,
                    )
                    hud_linear, hud_angular = env._get_base_velocities()
                    hud_actual = [hud_linear[0, 0].item(), hud_linear[0, 1].item(), hud_angular[0, 2].item()]
                    hud_commands = env.commands[0].tolist()
                    if args.gamepad:
                        hud_commands[:3] = requested_velocity
                    qx, qy, qz, qw = env.root_states[0, 3:7].tolist()
                    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx))))
                    rows = replay_hud_rows(
                        gait_name, hud_commands, hud_actual,
                        (env.root_states[0, 2] - env.env_origins[0, 2]).item(),
                        args.gamepad,
                        pitch=pitch,
                        body_height_reference=env.cfg.body_height_reference,
                        edit=behavior_options[behavior_selection] if behavior_options else None,
                        buttons=gamepad_hud_buttons,
                        actual_frequency=actual_frequency,
                        gait_free=env_cfg.gait_free,
                    )
                    rows[7:7] = (
                        heading_controller.hud_rows() if heading_controller is not None
                        else [("HEADING OFF", (0.92, 0.95, 1.0))]
                    )
                    hud.update(rows)
                gym.draw_viewer(env.viewer, env.sim, True)
                gym.sync_frame_time(env.sim)

        if completed_steps:
            target_summary = (
                f"mean_target_vx={target_velocity_sum / completed_steps:.3f}m/s "
                f"mean_target_vy={target_lateral_sum / completed_steps:.3f}m/s "
                f"mean_target_wz={target_yaw_sum / completed_steps:.3f}rad/s "
                if args.gamepad else
                f"target_vx={env_cfg.default_commands[0]:.3f}m/s "
                f"target_vy={env_cfg.default_commands[1]:.3f}m/s "
                f"target_wz={env_cfg.default_commands[2]:.3f}rad/s "
            )
            motion_summary = (
                f"mean_vy={lateral_velocity_sum / completed_steps:.3f}m/s "
                f"mean_wz={yaw_rate_sum / completed_steps:.3f}rad/s "
                f"mae_vx={tracking_error_sums[0] / completed_steps:.3f}m/s "
                f"mae_vy={tracking_error_sums[1] / completed_steps:.3f}m/s "
                f"mae_wz={tracking_error_sums[2] / completed_steps:.3f}rad/s "
            )
            if not args.gamepad and env_cfg.default_commands[1:3] == (0.0, 0.0):
                motion_summary += (
                    f"mean_abs_vy={lateral_speed_abs_sum / completed_steps:.3f}m/s "
                    f"mean_abs_wz={yaw_rate_abs_sum / completed_steps:.3f}rad/s "
                    f"max_drift={max_lateral_drift:.3f}m "
                    f"max_heading={math.degrees(max_heading_error):.1f}deg "
                )
            behavior_summary = (
                "" if env_cfg.gait_free
                else f"stance_width={env_cfg.default_commands[12]:.3f}m "
            )
            print(
                f"Replay: "
                f"gait={gait_name} gait_switches={gait_switches} "
                f"cse_input={args.cse_input} "
                f"heading_hold={'on' if heading_controller is not None else 'off'} "
                f"joint_target_clip=off "
                f"{behavior_summary}"
                f"duration={completed_steps * env_cfg.policy_dt:.1f}s "
                f"{target_summary}"
                f"mean_vx={velocity_sum / completed_steps:.3f}m/s "
                f"{motion_summary}"
                f"falls={falls} timeouts={timeouts} manual_resets={manual_resets}",
                flush=True,
            )
    except KeyboardInterrupt:
        pass
    finally:
        if hud is not None:
            hud.close()
        if csv_file is not None:
            csv_file.close()
        if gamepad is not None:
            gamepad.close()
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()
