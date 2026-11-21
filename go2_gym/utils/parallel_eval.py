"""Parallel, fixed-command evaluation; no training or environment changes."""

import csv
import json
import math
import random
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch
from go2_gym import ENVIRONMENT_IMPLEMENTATION

from go2_gym.envs.go2.go2_config import GAIT_PHASES, Go2EnvConfig


# Command columns with independently trained ranges. Duty, roll and auxiliary
# reward commands remain fixed when the checkpoint did not train them.
COMMAND_RANGES = (
    (0, "vx", "command_curriculum", "lin_vel_x_range"),
    (1, "vy", "command_curriculum", "lin_vel_y_range"),
    (2, "wz", "command_curriculum", "ang_vel_yaw_range"),
    (4, "frequency", "command_sampling", "gait_frequency_range"),
    (12, "width", "stance_width_sampling", "stance_width_range"),
    (9, "foot_lift", "footswing_height_sampling", "footswing_height_range"),
    (3, "body_height_offset", "behavior_command_sampling", "body_height_range"),
    (10, "pitch", "behavior_command_sampling", "body_pitch_range"),
    (13, "length", "behavior_command_sampling", "stance_length_range"),
)


def build_cases(config, repeats=3, mixed=8, seed=123, profile="full"):
    """One-at-a-time probes plus stratified mixed commands, paired across gaits."""
    if repeats < 1 or mixed < 0:
        raise ValueError("eval-repeats must be positive and eval-random nonnegative")
    if profile not in ("core", "full"):
        raise ValueError("eval-profile must be core or full")
    base = list(map(float, config["default_commands"]))
    ranges = {}
    for column, name, flag, key in COMMAND_RANGES:
        if profile == "core" and column >= 3:
            continue
        if config.get("gait_free", False) and column >= 3:
            continue
        if config.get(flag, False):
            low, high = map(float, config[key])
            if not (math.isfinite(low) and math.isfinite(high) and low <= high):
                raise ValueError("invalid saved {} range".format(name))
            ranges[column] = (low, high)
    if config.get("command_sampling", False) and 0 not in ranges:
        ranges[0] = tuple(map(float, config["lin_vel_x_range"]))
    if profile == "core":
        for column, limit in enumerate((1.0, 0.3, 1.0)):
            if column in ranges:
                low, high = ranges[column]
                ranges[column] = (max(low, -limit), min(high, limit))
                if ranges[column][0] > ranges[column][1]:
                    raise ValueError("saved velocity range does not overlap the core profile")
    for column in range(3):
        if column in ranges:
            low, high = ranges[column]
            base[column] = max(low, min(high, (0.6, 0.0, 0.0)[column]))
    probes = [("baseline", "baseline", base.copy())]

    def add(name, category, changes):
        command = base.copy()
        for column, value in changes.items():
            if column not in ranges:
                if not math.isclose(value, base[column], abs_tol=1e-6):
                    return
            elif not ranges[column][0] - 1e-6 <= value <= ranges[column][1] + 1e-6:
                return
            command[column] = value
        # Keep velocity probes distinct; behavior labels retain their identity.
        if category == "velocity" and any(command == old[2] for old in probes):
            return
        probes.append((name, category, command))

    if 0 in ranges:
        low, high = ranges[0]
        values = (low, -0.6, -0.3, 0.0, 0.3, 0.6, high) if profile == "core" else (low, -0.3, 0.0, 0.3, high)
        for value in dict.fromkeys(values):
            add("vx_{:+.2f}".format(value), "velocity", {0: value, 1: 0.0, 2: 0.0})
    for column, name in ((1, "vy"), (2, "wz")):
        if column in ranges:
            for value in dict.fromkeys(ranges[column]):
                add("{}_{:+.2f}".format(name, value), "velocity",
                    {0: 0.0, 1: 0.0, 2: 0.0, column: value})
    for direction in (-1.0, 1.0):
        add("combined_{:+.0f}".format(direction), "velocity",
            {0: base[0], 1: direction * 0.3, 2: direction * 0.5})
    for column, name, _, _ in COMMAND_RANGES[3:]:
        if column in ranges and ranges[column][0] < ranges[column][1]:
            for side, value in zip(("low", "high"), ranges[column]):
                add(name + "_" + side, "boundary", {column: value})

    # Latin hypercube within the interior 10--90% of each range. Exact bounds
    # are evaluated separately above, so combinations do not all hit extremes.
    rng = random.Random(seed)
    mixed_commands = [base.copy() for _ in range(mixed)]
    for column, (low, high) in ranges.items():
        strata = list(range(mixed))
        rng.shuffle(strata)
        for index, stratum in enumerate(strata):
            unit = 0.1 + 0.8 * (stratum + rng.random()) / mixed
            mixed_commands[index][column] = low + unit * (high - low)
    probes.extend(("mixed_{:02d}".format(i), "mixed", command)
                  for i, command in enumerate(mixed_commands))
    if config.get("gait_free", False):
        gaits = {"gait_free": tuple(base[5:8])}
    elif config.get("gaitwise_curricula", False):
        gaits = GAIT_PHASES
    else:
        gaits = {next((name for name, phases in GAIT_PHASES.items()
                       if tuple(base[5:8]) == phases), "custom"): tuple(base[5:8])}
    cases = []
    for gait, phases in gaits.items():
        for name, category, command in probes:
            for repeat in range(repeats):
                values = command.copy()
                values[5:8] = phases
                cases.append(dict(env_id=len(cases), gait=gait, case=name,
                                  category=category, repeat=repeat, commands=values,
                                  contact_pattern={"pronk": "all_together", "trot": "diagonal",
                                                   "pace": "front_hind", "bound": "left_right"}.get(gait, "unconstrained")))
    return cases


def configure_evaluation_ground(cfg, commands, seconds):
    """Enlarge only flat replay ground, retaining the original mesh vertex count."""
    if cfg.terrain_type != "flat":
        return
    speed = max(math.hypot(command[0], command[1]) for command in commands)
    # Allow twice the commanded travel plus room for the robot and transient motion.
    required = max(20.0, 2.0 * speed * seconds + 5.0)
    margins = []
    for count, length in ((cfg.terrain_num_rows, cfg.terrain_length),
                          (cfg.terrain_num_cols, cfg.terrain_width)):
        lower = count // 2 - cfg.terrain_center_span
        upper = count // 2 + cfg.terrain_center_span - 1
        pixels = int(length / cfg.terrain_horizontal_scale)
        edge = (count * pixels - 1) * cfg.terrain_horizontal_scale
        margins.extend(((lower + 0.5) * length, edge - (upper + 0.5) * length))
    if min(margins) <= 0:
        raise ValueError("Evaluation spawn area must lie inside the terrain")
    # Powers of two preserve the length/resolution ratio exactly in floating point.
    factor = 2 ** max(0, math.ceil(math.log2(required / min(margins))))
    cfg.terrain_length *= factor
    cfg.terrain_width *= factor
    cfg.terrain_horizontal_scale *= factor


def evaluation_materials(config, cases, seed, randomized=False):
    """Pair materials across gaits and policies by command case and repeat."""
    rng = random.Random(seed)
    sampled = {}
    values = []
    for case in cases:
        key = (case["case"], case["repeat"])
        if key not in sampled:
            sampled[key] = ([rng.uniform(*config["friction_range"]),
                             rng.uniform(*config["restitution_range"])]
                            if randomized else [1.0, 0.0])
        values.append(sampled[key])
    return values


def policy_actions(policy, observations, env, cse_input="estimated"):
    if cse_input == "oracle":
        if not hasattr(policy, "act_with_privileged"):
            raise ValueError("--cse-input oracle requires a CSE checkpoint")
        return policy.act_with_privileged(observations, env.get_privileged_observations())
    return policy.act_inference(observations)


CSE_METRICS = tuple("cse_{}_{}".format(parameter, field)
                    for field in ("estimate", "true", "bias", "abs_error", "squared_error", "prior_squared_error")
                    for parameter in ("friction", "restitution"))


def estimator_metrics(policy, observations, env, saved_config):
    """Physical units, from the history that selects this step's action."""
    truth = env.contact_materials
    predicted = (policy.estimate_privileged(observations) + 1.0) * 0.5
    error = predicted - truth
    prior = truth.new_tensor([sum(saved_config[key]) * 0.5
                             for key in ("friction_range", "restitution_range")])
    return torch.cat((predicted, truth, error, error.abs(), error.square(),
                      (prior - truth).square()), dim=-1)


def write_behavior_response(output, rows, config):
    """Endpoint response per gait; a gain is valid only if both endpoints survive."""
    probes = (
        ("width", 12, ("steady_front_width_m", "steady_rear_width_m"), "mean_front_rear_width_m"),
        ("length", 13, ("steady_right_length_m", "steady_left_length_m"), "mean_left_right_length_m"),
        ("body_height_offset", 3, ("steady_height_m",), "base_height_m"),
        ("pitch", 10, ("steady_pitch_up_deg",), "pitch_deg"),
        ("foot_lift", 9, tuple("steady_max_{}_clearance_m".format(leg)
                               for leg in ("FR", "FL", "RR", "RL")), "mean_per_foot_max_clearance_m"),
    )
    results = []
    for gait in dict.fromkeys(row["gait"] for row in rows):
        for name, column, fields, measurement in probes:
            groups = [[row for row in rows if row["gait"] == gait and row["case"] == name + "_" + side]
                      for side in ("low", "high")]
            if not all(groups):
                continue
            targets = [group[0]["command_{}".format(column)] for group in groups]
            if name == "body_height_offset":
                targets = [target + config["body_height_reference"] for target in targets]
            elif name == "pitch":
                targets = [math.degrees(target) for target in targets]
            measured = [sum(row[field] for row in group for field in fields) / (len(group) * len(fields))
                        for group in groups]
            valid = all(row["status"] == "complete" for group in groups for row in group)
            gain = ((measured[1] - measured[0]) / (targets[1] - targets[0])
                    if valid and targets[1] != targets[0] else math.nan)
            results.append(dict(gait=gait, parameter=name, measurement=measurement,
                                target_low=targets[0], target_high=targets[1],
                                measured_low=measured[0], measured_high=measured[1], response_gain=gain,
                                completed_low=sum(row["status"] == "complete" for row in groups[0]),
                                completed_high=sum(row["status"] == "complete" for row in groups[1]),
                                repeats=len(groups[0])))
    if results:
        with (output / "behavior_response.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)


def initial_states(config, repeats, seed):
    """Repeat 0 is nominal; others use paired small perturbations and random yaw."""
    rng = random.Random(seed)
    states = []
    for repeat in range(repeats):
        perturbed = repeat > 0
        def uniform(bound, perturbed=perturbed):
            return rng.uniform(-bound, bound) if perturbed else 0.0
        states.append(dict(
            roll=uniform(math.radians(3)), pitch=uniform(math.radians(3)),
            yaw=uniform(math.pi), height=config["initial_base_height"] + uniform(0.01),
            joint_offsets_sdk=[uniform(0.03) for _ in range(12)],
            body_vx=uniform(0.05), body_vy=uniform(0.05), body_wz=uniform(0.05),
            phase=rng.random() if perturbed else 0.0,
        ))
    return states


def euler_angles(quat):
    x, y, z, w = quat.unbind(-1)
    roll = torch.atan2(2 * (w*x + y*z), 1 - 2 * (x*x + y*y))
    pitch = torch.asin((2 * (w*y - z*x)).clamp(-1, 1))
    yaw = torch.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    return roll, pitch, yaw


@torch.no_grad()
def apply_initial_states(env, policy_env, cases, states):
    from isaacgym import gymtorch

    policy_env.reset()
    records = [states[case["repeat"]] for case in cases]
    data = lambda key: torch.tensor([record[key] for record in records],
                                    dtype=torch.float32, device=env.device)
    roll, pitch, yaw = (data(key) for key in ("roll", "pitch", "yaw"))
    cr, cp, cy = (angle.mul(0.5).cos() for angle in (roll, pitch, yaw))
    sr, sp, sy = (angle.mul(0.5).sin() for angle in (roll, pitch, yaw))
    env.root_states[:, 3:7] = torch.stack((
        sr*cp*cy - cr*sp*sy, cr*sp*cy + sr*cp*sy,
        cr*cp*sy - sr*sp*cy, cr*cp*cy + sr*sp*sy,
    ), dim=-1)
    env.root_states[:, 2] = env.env_origins[:, 2] + data("height")
    def to_world(vector):
        xyz = env.root_states[:, 3:6]
        cross = torch.cross(xyz, vector, dim=-1)
        return vector + 2*(env.root_states[:, 6:7]*cross + torch.cross(xyz, cross, dim=-1))
    zeros = torch.zeros_like(yaw)
    env.root_states[:, 7:10] = to_world(torch.stack((data("body_vx"), data("body_vy"), zeros), -1))
    env.root_states[:, 10:13] = to_world(torch.stack((zeros, zeros, data("body_wz")), -1))
    env.dof_pos[:, env.sdk_indices] += data("joint_offsets_sdk")
    env.dof_pos.clamp_(min=env.joint_lower, max=env.joint_upper)
    actor_ids = env.actor_sim_indices.contiguous()
    if not env.gym.set_actor_root_state_tensor_indexed(
        env.sim, gymtorch.unwrap_tensor(env.root_states),
        gymtorch.unwrap_tensor(actor_ids), env.num_envs,
    ):
        raise RuntimeError("Evaluation root-state initialization rejected")
    if not env.gym.set_dof_state_tensor_indexed(
        env.sim, gymtorch.unwrap_tensor(env.dof_state.view(-1, 2)),
        gymtorch.unwrap_tensor(actor_ids), env.num_envs,
    ):
        raise RuntimeError("Evaluation joint-state initialization rejected")
    env.gait_phase.copy_(data("phase"))
    env.commands.copy_(torch.tensor([case["commands"] for case in cases],
                                    dtype=torch.float32, device=env.device))
    env.compute_observations()
    # 状态和命令设置完成后，清空历史，再由 getter 插入第一帧。
    if policy_env.use_history:
        policy_env.env.obs_history.zero_()
    return policy_env.get_observations()


METRICS = (
    "body_vx", "body_vy", "body_wz", "mae_vx", "mae_vy", "mae_wz",
    "bias_vx", "bias_vy", "bias_wz", "height_m", "height_mae_m",
    "pitch_up_deg", "pitch_mae_deg", "roll_deg", "abs_roll_deg", "roll_squared_deg2",
    "front_width_m", "rear_width_m", "right_length_m", "left_length_m",
    "FR_contact", "FL_contact", "RR_contact", "RL_contact",
    "front_contact_agreement", "rear_contact_agreement",
    "right_contact_agreement", "left_contact_agreement",
    "diagonal_FR_RL_agreement", "diagonal_FL_RR_agreement",
    "foot_clearance_weighted_m2", "target_joint_clip_fraction",
    "last_substep_torque_saturation_fraction", "step_reward", "world_x", "world_y", "yaw_rad",
)
EXTRA_FIELDS = ("FR_clearance_m", "FL_clearance_m", "RR_clearance_m", "RL_clearance_m",
                "heading_error_deg", "straight_cross_track_m", "position_error_m")


@torch.no_grad()
def measure(env, rewards):
    linear, angular = env._get_base_velocities()
    actual = torch.cat((linear[:, :2], angular[:, 2:3]), dim=-1)
    error = actual - env.commands[:, :3]
    roll, pitch, yaw = euler_angles(env.root_states[:, 3:7])
    height = env.root_states[:, 2] - env.env_origins[:, 2]
    pitch_up = -pitch  # Same nose-up-positive convention as the controller/HUD.
    feet = env.rigid_body_state[:, env.feet_indices_sdk, :3]
    relative = feet - env.root_states[:, None, :3]
    x = yaw.cos()[:, None]*relative[:, :, 0] + yaw.sin()[:, None]*relative[:, :, 1]
    y = -yaw.sin()[:, None]*relative[:, :, 0] + yaw.cos()[:, None]*relative[:, :, 1]
    contacts = (env.contact_forces[:, env.feet_indices_sdk, 2]
                > env.cfg.feet_contact_force_threshold)
    contact_agreements = torch.stack([
        (contacts[:, a] == contacts[:, b]).float()
        for a, b in ((0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2))
    ], dim=-1)
    clearance = feet[:, :, 2] - env.env_origins[:, 2:3] - env.cfg.foot_radius
    swing = (2*env._get_foot_phases()[:, env.sdk_feet_order] - 1).clamp(0, 1)
    target_clearance = env.commands[:, 9:10] * (1 - (1 - 2*swing).abs())
    desired_contact = env._get_desired_contact_states()[:, env.sdk_feet_order]
    clearance_error = ((clearance - target_clearance).square() * (1-desired_contact)).mean(-1)
    height_error = (height-env.cfg.body_height_reference-env.commands[:, 3]).abs()
    pitch_error = torch.rad2deg(pitch_up-env.commands[:, 10]).abs()
    if env.cfg.gait_free:
        # No commanded posture/contact schedule exists for the baseline.
        height_error = torch.full_like(height, math.nan)
        pitch_error = torch.full_like(height, math.nan)
        clearance_error = torch.full_like(height, math.nan)
    target_unclipped = env.default_dof_pos + env.action_scales * env.actions
    target_clipped = ((target_unclipped < env.joint_lower)
                      | (target_unclipped > env.joint_upper)).float().mean(-1)
    saturated = (env.torques.abs() >= 0.99*env.torque_limits).float().mean(-1)
    columns = [actual, error.abs(), error, height[:, None],
               height_error[:, None],
               torch.rad2deg(pitch_up)[:, None],
               pitch_error[:, None],
               torch.rad2deg(roll)[:, None], torch.rad2deg(roll).abs()[:, None],
               torch.rad2deg(roll).square()[:, None],
               torch.stack((y[:, 1]-y[:, 0], y[:, 3]-y[:, 2],
                            x[:, 0]-x[:, 2], x[:, 1]-x[:, 3]), dim=-1),
               contacts.float(), contact_agreements,
               clearance_error[:, None], target_clipped[:, None], saturated[:, None],
               rewards[:, None], env.root_states[:, :2], yaw[:, None]]
    return torch.cat(columns, dim=-1), clearance, yaw


class EvaluationStats:
    """Accumulate per robot until its FIRST failure, including the terminal step."""

    def __init__(self, env, warmup=2.0, metric_names=METRICS, horizon_seconds=15.0):
        self.dt = env.cfg.policy_dt
        self.warmup = warmup
        self.metric_names = metric_names
        n, device = env.num_envs, env.device
        self.alive = torch.ones(n, dtype=torch.bool, device=device)
        self.failure_time = torch.full((n,), math.nan, device=device)
        self.boundary_time = torch.full((n,), math.nan, device=device)
        self.termination_causes = torch.zeros(n, dtype=torch.long, device=device)
        self.horizon_steps = round(horizon_seconds / self.dt)
        self.reward_scales = dict(env.cfg.reward_scales)
        self.ground_low = torch.as_tensor(env.terrain.vertices[:, :2].min(axis=0), device=device)
        self.ground_high = torch.as_tensor(env.terrain.vertices[:, :2].max(axis=0), device=device)
        self.count = torch.zeros(n, 2, device=device)
        self.total = torch.zeros(n, 2, len(metric_names), device=device)
        self.maxima = torch.full((n, 2, len(EXTRA_FIELDS)), -math.inf, device=device)
        self.origin = env.root_states[:, :2].clone()
        self.initial_yaw = euler_angles(env.root_states[:, 3:7])[2].clone()
        self.previous_yaw = self.initial_yaw.clone()
        self.heading_change = torch.zeros(n, device=device)
        self.commands = env.commands[:, :3].clone()

    def update(self, time_s, features, clearance, yaw, position, terminated, foot_positions=None,
               termination_causes=None):
        valid = self.alive.clone()
        delta = yaw-self.previous_yaw
        self.heading_change += torch.atan2(delta.sin(), delta.cos())
        self.previous_yaw.copy_(yaw)
        heading_error = torch.rad2deg(self.heading_change - self.commands[:, 2]*time_s)
        vx, vy, wz = self.commands.unbind(-1)
        angle = wz*time_s
        # Integrate the constant commanded body velocity and yaw rate. This is
        # a kinematic diagnostic, not an additional heading control loop.
        turning = wz.abs() > 1e-6
        denominator = torch.where(turning, wz, torch.ones_like(wz))
        local_x = torch.where(turning, (vx*angle.sin()+vy*(angle.cos()-1))/denominator, vx*time_s)
        local_y = torch.where(turning, (vx*(1-angle.cos())+vy*angle.sin())/denominator, vy*time_s)
        cy, sy = self.initial_yaw.cos(), self.initial_yaw.sin()
        desired = torch.stack((cy*local_x-sy*local_y, sy*local_x+cy*local_y), -1)
        displacement = position-self.origin
        position_error = (displacement-desired).norm(dim=-1)
        local_dx = cy*displacement[:, 0]+sy*displacement[:, 1]
        local_dy = -sy*displacement[:, 0]+cy*displacement[:, 1]
        cross_track = (-vy*local_dx+vx*local_dy).abs() / (vx.square()+vy.square()).sqrt().clamp_min(1e-6)
        straight = ~turning & ((vx.abs()+vy.abs()) > 1e-6)
        cross_track = torch.where(straight, cross_track, torch.full_like(cross_track, math.nan))
        extra = torch.cat((clearance, heading_error.abs()[:, None],
                           cross_track[:, None], position_error[:, None]), -1)
        for window in range(2):
            mask = valid & (time_s > self.warmup if window else True)
            self.count[:, window] += mask
            self.total[:, window] += torch.where(mask[:, None], features, torch.zeros_like(features))
            self.maxima[:, window] = torch.where(
                mask[:, None], torch.maximum(self.maxima[:, window], extra), self.maxima[:, window])
        outside = ((position < self.ground_low) | (position > self.ground_high)).any(-1)
        if foot_positions is not None:
            outside |= ((foot_positions[:, :, :2] < self.ground_low)
                        | (foot_positions[:, :, :2] > self.ground_high)).any(dim=-1).any(dim=-1)
        boundary_exit = valid & outside
        failed = valid & terminated & ~outside
        self.failure_time[failed] = time_s
        if termination_causes is not None:
            self.termination_causes[failed] = termination_causes[failed]
        self.boundary_time[boundary_exit] = time_s
        self.alive &= ~(terminated | outside)
        return valid, extra, failed | boundary_exit

    def rows(self, cases, complete):
        counts = self.count.cpu().tolist()
        means = (self.total / self.count.clamp_min(1)[:, :, None]).cpu().tolist()
        maxima = self.maxima.cpu().tolist()
        failures = self.failure_time.cpu().tolist()
        boundaries = self.boundary_time.cpu().tolist()
        causes = self.termination_causes.cpu().tolist()
        for index, case in enumerate(cases):
            row = {key: case[key] for key in ("env_id", "gait", "case", "category", "repeat")}
            failed = math.isfinite(failures[index])
            outside = math.isfinite(boundaries[index])
            row.update(contact_pattern=case.get("contact_pattern", "unknown"),
                       status="out_of_bounds" if outside else ("failed" if failed else ("complete" if complete else "interrupted")),
                       failure_reason="terrain_boundary" if outside else (
                           ("robot_termination", "low_height", "base_contact", "low_height_and_base_contact")[causes[index]]
                           if failed else ""),
                       failure_time_s=failures[index], boundary_exit_time_s=boundaries[index],
                       observed_s=counts[index][0]*self.dt)
            for column, value in enumerate(case["commands"]):
                row["command_{}".format(column)] = value
            for window, prefix in enumerate(("all_", "steady_")):
                row[prefix+"samples"] = int(counts[index][window])
                for name, value in zip(self.metric_names, means[index][window]):
                    row[prefix+name] = value if counts[index][window] else math.nan
                for name, value in zip(EXTRA_FIELDS, maxima[index][window]):
                    row[prefix+"max_"+name] = value if counts[index][window] else math.nan
                row[prefix+"roll_std_deg"] = (math.sqrt(max(0.0,
                    row[prefix+"roll_squared_deg2"]-row[prefix+"roll_deg"]**2))
                    if counts[index][window] else math.nan)
            # Full-horizon scores include startup and assign zero after a robot failure.
            # Boundary exits are censored, since they are not a robot capability result.
            row["horizon_survival_fraction"] = (counts[index][0] / self.horizon_steps
                                                 if complete and not outside else math.nan)
            for name in ("tracking_lin_vel", "tracking_ang_vel",
                         "tracking_contacts_shaped_force", "tracking_contacts_shaped_vel"):
                column = "all_reward_" + name
                if column not in row:
                    continue
                score = row[column] / (self.reward_scales[name] * self.dt)
                if "contacts" in name:
                    score += 1.0
                row["horizon_score_" + name] = (score * counts[index][0] / self.horizon_steps
                                                if complete and not outside else math.nan)
            yield row


class EvaluationViewer:
    """Tab selects a robot; V toggles overview; focus uses a fixed camera height."""

    def __init__(self, env, cases, no_hud):
        from isaacgym import gymapi
        from go2_gym.utils.viewer_hud import ViewerHUD

        self.env, self.cases, self.api = env, cases, gymapi
        self.focus, self.overview = 0, True
        self.yaw, self.pitch, self.distance = math.pi/4, math.radians(25), 3.0
        self.dragging, self.last_mouse = False, None
        self.hud = None if no_hud else ViewerHUD()
        env.viewer = env.gym.create_viewer(env.sim, gymapi.CameraProperties())
        if env.viewer is None:
            raise RuntimeError("Evaluation viewer creation failed")
        gym = env.gym
        gym.subscribe_viewer_keyboard_event(env.viewer, gymapi.KEY_TAB, "next_robot")
        gym.subscribe_viewer_keyboard_event(env.viewer, gymapi.KEY_G, "next_gait")
        gym.subscribe_viewer_keyboard_event(env.viewer, gymapi.KEY_V, "overview")
        for key, name in ((gymapi.MOUSE_RIGHT_BUTTON, "orbit"),
                          (gymapi.MOUSE_SCROLL_UP, "zoom_in"), (gymapi.MOUSE_SCROLL_DOWN, "zoom_out")):
            gym.subscribe_viewer_mouse_event(env.viewer, key, name)
        if self.hud is not None:
            gym.step_graphics(env.sim)
            gym.draw_viewer(env.viewer, env.sim, True)
            gym.poll_viewer_events(env.viewer)
            size = gym.get_viewer_size(env.viewer)
            self.hud.attach(viewer_size=(int(size.x), int(size.y)),
                            poll_events=lambda: gym.poll_viewer_events(env.viewer))
        self.set_overview()

    def set_overview(self):
        origins = self.env.env_origins
        center = (origins.amin(0)+origins.amax(0))*0.5
        extent = max(6.0, (origins.amax(0)-origins.amin(0)).max().item())
        self.env.gym.viewer_camera_look_at(self.env.viewer, None,
            self.api.Vec3(center[0].item()+extent*0.7, center[1].item()-extent*0.7, extent*1.2),
            self.api.Vec3(center[0].item(), center[1].item(), 0.0))

    def draw(self, time_s, stats):
        env, gym = self.env, self.env.gym
        gym.poll_viewer_events(env.viewer)
        if gym.query_viewer_has_closed(env.viewer):
            return False
        mouse = gym.get_viewer_mouse_position(env.viewer)
        for event in gym.query_viewer_action_events(env.viewer):
            if event.action == "next_robot" and event.value > 0:
                self.focus = (self.focus+1) % env.num_envs
                self.overview = False
            elif event.action == "next_gait" and event.value > 0:
                case = self.cases[self.focus]
                matches = [i for i, other in enumerate(self.cases)
                           if other["case"] == case["case"] and other["repeat"] == case["repeat"]]
                self.focus = matches[(matches.index(self.focus)+1) % len(matches)]
                self.overview = False
            elif event.action == "overview" and event.value > 0:
                self.overview = not self.overview
                if self.overview:
                    self.set_overview()
            elif event.action == "orbit":
                self.dragging = event.value > 0
            elif event.action == "zoom_in" and event.value > 0:
                self.distance = max(0.2, self.distance*0.9)
            elif event.action == "zoom_out" and event.value > 0:
                self.distance /= 0.9
        if self.dragging and self.last_mouse is not None and not self.overview:
            self.yaw -= (mouse.x-self.last_mouse[0])*2*math.pi
            self.pitch = max(math.radians(5), min(math.radians(85),
                self.pitch+(mouse.y-self.last_mouse[1])*math.pi))
        self.last_mouse = (mouse.x, mouse.y)
        if not self.overview:
            x, y = env.root_states[self.focus, :2].tolist()
            z = env.cfg.body_height_reference
            horizontal = self.distance*math.cos(self.pitch)
            # World coordinates + None avoid applying an environment offset twice.
            gym.viewer_camera_look_at(env.viewer, None,
                self.api.Vec3(x+horizontal*math.cos(self.yaw), y+horizontal*math.sin(self.yaw),
                              z+self.distance*math.sin(self.pitch)), self.api.Vec3(x, y, z))
        if self.hud is not None:
            from go2_gym.utils.viewer_hud import replay_hud_rows
            index, case = self.focus, self.cases[self.focus]
            linear, angular = env._get_base_velocities()
            pitch = euler_angles(env.root_states[index:index+1, 3:7])[1].item()
            rows = replay_hud_rows(case["gait"], env.commands[index].tolist(),
                [linear[index, 0].item(), linear[index, 1].item(), angular[index, 2].item()],
                (env.root_states[index, 2]-env.env_origins[index, 2]).item(), False,
                pitch=pitch, body_height_reference=env.cfg.body_height_reference,
                gait_free=env.cfg.gait_free)
            rows.extend([
                ("EVAL {}/{}  t={:.1f}s".format(index+1, env.num_envs, time_s), (1.0, 0.8, 0.35)),
                ("{} R{} {}".format(case["case"], case["repeat"],
                    "LIVE" if stats.alive[index].item() else "FAILED"), (0.92, 0.95, 1.0)),
                ("TAB:ROBOT  G:GAIT  V:OVERVIEW", (0.92, 0.95, 1.0)),
            ])
            self.hud.update(rows)
        gym.step_graphics(env.sim)
        gym.draw_viewer(env.viewer, env.sim, True)
        gym.sync_frame_time(env.sim)
        return True

    def close(self):
        if self.hud is not None:
            self.hud.close()


def run_parallel_evaluation(args, load_policy):
    from go2_gym.envs.go2.go2_env import Go2Env

    seconds = 15.0 if args.seconds is None else args.seconds
    if not math.isfinite(seconds) or seconds <= 2.0:
        raise ValueError("parallel evaluation seconds must exceed the 2s warmup")
    checkpoint_path = args.checkpoint.resolve()
    snapshot = json.loads((checkpoint_path.parent/"config.json").read_text(encoding="utf-8"))
    if snapshot.get("environment_implementation") != ENVIRONMENT_IMPLEMENTATION:
        raise ValueError("Checkpoint uses the old SDK-order environment; evaluate a new native-order run")
    saved = snapshot["environment"]
    cases = build_cases(saved, args.eval_repeats, args.eval_random, args.eval_seed, args.eval_profile)
    states = initial_states(saved, args.eval_repeats, args.eval_seed+1)
    cfg = Go2EnvConfig(**saved)
    cfg.add_noise = False
    cfg.randomize_initial_state = False
    cfg.num_envs = len(cases)
    for flag in ("command_sampling", "command_curriculum", "gaitwise_curricula",
                 "randomize_contact_materials", "randomize_base_mass","stance_width_sampling",
                 "randomize_motor_strength", "randomize_motor_offset", "randomize_gravity",
                 "footswing_height_sampling", "behavior_command_sampling"):
        setattr(cfg, flag, False)
    configure_evaluation_ground(cfg, [case["commands"] for case in cases], seconds)
    materials = evaluation_materials(saved, cases, args.eval_seed + 2,
                                    randomized=args.eval_materials == "randomized")
    max_steps = round(seconds/cfg.policy_dt)
    output = args.eval_output or Path("outputs/eval_{}_{}".format(
        checkpoint_path.stem, datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
    # Exclusive directory creation prevents silently overwriting a previous run.
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(checkpoint=str(checkpoint_path), seed=args.eval_seed,
                    environment=saved, eval_environment=dict(**asdict(cfg),
                    auto_reset=False, episode_timeout=False),
                    protocol_version=2, profile=args.eval_profile,
                    cse_input=args.cse_input, materials_mode=args.eval_materials,
                    contact_materials=materials,
                    requested_seconds=seconds, warmup_seconds=2.0, trace_hz=10.0,
                    initial_states=states, cases=cases,
                    notes=["repeat 0 nominal; other repeats paired across cases",
                           "full and post-2s means stop at first failure; no survivor-only averaging",
                           "width/length include swing and stance; clearances subtract foot radius",
                           "heading/position errors use a planar constant-body-command reference",
                           "torque saturation uses the final physics substep of each policy step",
                           "flat mesh enlarged for travel; triangle count retained",
                           "out_of_bounds is censored and not counted as robot failure",
                           "horizon scores include startup and pad robot failures with zero",
                           "CSE errors use physical units and the action-selection history",
                           "legacy gait labels: pace=front/hind pairs; bound=left/right pairs"])
    (output/"manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    torch.manual_seed(args.eval_seed)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if args.cse_input == "oracle" and checkpoint.get("policy_type") != "cse":
        raise ValueError("--cse-input oracle requires a CSE checkpoint")
    env, viewer, stats = None, None, None
    completed, interrupted, finished = 0, False, False
    print("Evaluation: {} environments, {} repeats, {:.1f}s; output={}".format(
        len(cases), args.eval_repeats, max_steps*cfg.policy_dt, output), flush=True)
    try:
        env = Go2Env(cfg, headless=args.headless, auto_reset=False, episode_timeout=False,
                     contact_materials=materials)
        policy_env, policy = load_policy(env, snapshot, checkpoint)
        obs = apply_initial_states(env, policy_env, cases, states)
        reward_names = tuple(env.reward_model.scales)
        has_estimator = hasattr(policy, "estimate_privileged")
        metric_names = (METRICS + tuple("reward_"+name for name in reward_names)
                        + (CSE_METRICS if has_estimator else ()))
        stats = EvaluationStats(env, metric_names=metric_names, horizon_seconds=seconds)
        manifest["applied_root_states"] = env.root_states.cpu().tolist()
        manifest["applied_joint_positions_sdk"] = env.dof_pos[:, env.sdk_indices].cpu().tolist()
        manifest["contact_materials"] = env.contact_materials.cpu().tolist()
        manifest["ground_bounds_xy"] = [stats.ground_low.cpu().tolist(), stats.ground_high.cpu().tolist()]
        if not args.headless:
            viewer = EvaluationViewer(env, cases, args.no_hud)
        trace_stride = max(1, round(0.1/cfg.policy_dt))
        with (output/"tracking.csv").open("w", newline="") as handle, torch.inference_mode():
            writer = csv.writer(handle)
            writer.writerow(("time_s", "env_id", "gait", "case", "repeat", "terminated", "out_of_bounds",
                             *metric_names, *EXTRA_FIELDS))
            for step in range(max_steps):
                estimation = estimator_metrics(policy, obs, env, saved) if has_estimator else None
                actions = policy_actions(policy, obs, env, args.cse_input)
                actions[~stats.alive] = 0.0
                obs, _, rewards, _, infos = policy_env.step(actions)
                completed = step+1
                time_s = completed*cfg.policy_dt
                features, clearance, yaw = measure(env, rewards)
                features = torch.cat((features, torch.stack(
                    [env.reward_terms[name] for name in reward_names], dim=-1)), dim=-1)
                if estimation is not None:
                    features = torch.cat((features, estimation), dim=-1)
                termination_causes = (
                    (env.root_states[:, 2] - env.env_origins[:, 2] < cfg.termination_height).long()
                    + 2 * (env.contact_forces[:, env.base_body_index].norm(dim=-1)
                           > cfg.termination_contact_force).long())
                valid, extra, failed = stats.update(time_s, features, clearance, yaw,
                    env.root_states[:, :2], infos["terminated"],
                    env.rigid_body_state[:, env.feet_indices_sdk, :3], termination_causes)
                log_mask = valid if completed % trace_stride == 0 else failed
                indices = log_mask.nonzero(as_tuple=False).flatten().cpu().tolist()
                if indices:
                    values = torch.cat((features[log_mask], extra[log_mask]), -1).cpu().tolist()
                    terminals = infos["terminated"][log_mask].cpu().tolist()
                    boundaries = torch.isfinite(stats.boundary_time[log_mask]).cpu().tolist()
                    writer.writerows((time_s, i, cases[i]["gait"], cases[i]["case"],
                                      cases[i]["repeat"], bool(terminal), bool(boundary), *row)
                                     for i, terminal, boundary, row in zip(indices, terminals, boundaries, values))
                if viewer is not None and not viewer.draw(time_s, stats):
                    interrupted = True
                    break
            else:
                finished = True
    except KeyboardInterrupt:
        interrupted = True
    finally:
        complete = finished and not interrupted
        manifest.update(completed_seconds=completed*cfg.policy_dt, complete=complete)
        (output/"manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        if stats is not None:
            rows = list(stats.rows(cases, complete))
            for row in rows:
                row.update(cse_input=args.cse_input, materials_mode=args.eval_materials,
                           eval_profile=args.eval_profile)
            with (output/"summary.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            write_behavior_response(output, rows, saved)
            for gait in dict.fromkeys(case["gait"] for case in cases):
                group = [row for row in rows if row["gait"] == gait]
                baseline = [row for row in group if row["category"] == "baseline"]
                def mean(key, baseline=baseline):
                    values = [row[key] for row in baseline if math.isfinite(row[key])]
                    return sum(values)/len(values) if values else math.nan
                print("Eval: gait={} completed={}/{} failed={} out_of_bounds={} | baseline steady MAE "
                      "vx={:.3f} vy={:.3f} wz={:.3f}; max_heading={:.1f}deg".format(
                          gait, sum(row["status"] == "complete" for row in group), len(group),
                          sum(row["status"] == "failed" for row in group),
                          sum(row["status"] == "out_of_bounds" for row in group),
                          mean("steady_mae_vx"), mean("steady_mae_vy"), mean("steady_mae_wz"),
                          max(row["all_max_heading_error_deg"] for row in baseline)), flush=True)
            print("Evaluation results: {}".format(output), flush=True)
        if viewer is not None:
            viewer.close()
        if env is not None:
            env.close()
