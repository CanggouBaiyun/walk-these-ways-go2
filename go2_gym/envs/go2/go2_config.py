"""Model location and canonical SDK2 joint order for the Go2."""

from go2_gym import RESOURCES_DIR
from dataclasses import dataclass

SDK_LEG_ORDER = ("FR", "FL", "RR", "RL")
SDK_JOINT_NAMES = tuple(
    f"{leg}_{joint}_joint"
    for leg in SDK_LEG_ORDER
    for joint in ("hip", "thigh", "calf")
)
DEFAULT_MODEL_PATH = RESOURCES_DIR / "robots" / "go2" / "mjcf" / "scene.xml"
ISAAC_MODEL_PATH = RESOURCES_DIR / "robots" / "go2" / "urdf" / "go2_visual.urdf"

# Initial simulation test posture; these values are not a deployed controller.
DEFAULT_JOINT_POSITIONS = tuple(
    value for _leg in SDK_LEG_ORDER for value in (0.0, 0.8, -1.5)
)

# SDK 顺序：FR、FL、RR、RL；每条腿为 hip、thigh、calf。
REFERENCE_JOINT_POSITIONS = (
    -0.1, 0.8, -1.5,  # FR
     0.1, 0.8, -1.5,  # FL
    -0.1, 1.0, -1.5,  # RR
     0.1, 1.0, -1.5,  # RL
)

# 对齐两版训练入口的 binary_phases 和类别顺序。
GAIT_PHASES = {
    "pronk": (0.0, 0.0, 0.0),
    "trot": (0.5, 0.0, 0.0),
    "pace": (0.0, 0.5, 0.0),
    "bound": (0.0, 0.0, 0.5),
}

# Table 1: augmented auxiliary rewards, removed for the gait-free baseline.
AUGMENTED_REWARD_NAMES = (
    "tracking_contacts_shaped_force",
    "tracking_contacts_shaped_vel",
    "jump",
    "orientation_control",
    "raibert_heuristic",
    "feet_clearance_cmd_linear",
)

@dataclass
class Go2EnvConfig:

    num_envs: int = 1
    # False also allows replaying existing WTW checkpoints on this branch.
    gait_free: bool = False
    default_joint_positions: tuple = REFERENCE_JOINT_POSITIONS
    num_observation_history: int = 30
    env_spacing: float = 2.0
    terrain_num_rows: int = 30
    terrain_num_cols: int = 30
    terrain_length: float = 5.0
    terrain_width: float = 5.0
    terrain_horizontal_scale: float = 0.1
    terrain_vertical_scale: float = 0.005
    terrain_center_span: int = 4
    terrain_type: str = "flat"
    terrain_max_platform_height: float = 0.16
    randomize_contact_materials: bool = False
    friction_range: tuple = (0.1, 3.0)
    restitution_range: tuple = (0.0, 0.4)

    # 基座附加质量： 每个机器人创建时采样一次，单位kg
    randomize_base_mass: bool = False
    added_mass_range: tuple = (-1.0, 3.0)

    # 电机强度： 每台机器人采样一个倍率，12个关节共享
    randomize_motor_strength: bool = False
    motor_strength_range:  tuple = (0.9, 1.1)

    # 电机位置偏置： 12个关节分别采样，单位rad
    randomize_motor_offset: bool = False
    motor_offset_range: tuple = (-0.02, 0.02)

    #电机参数在回合重置及每隔该时间重新采样
    rand_interval_s: float = 4.0

    # 重力扰动： 叠加到名义重力上的三轴加速度,，单位 m/s²
    randomize_gravity: bool = False
    gravity_range: tuple = (-1.0, 1.0)
    gravity_rand_interval_s: float = 8.0

    # 扰动持续时间占更新周期的比例
    gravity_impulse_duration: float = 0.99


    sim_dt: float = 0.005
    decimation: int = 4

    # 按物理步计数，6 × 0.005 = 0.030 s。
    lag_timesteps: int = 6
    control_type: str = "P"


    kp: float = 25.0
    kd: float = 0.6

    action_scale: float = 0.25
    hip_scale_reduction: float = 0.5
    clip_actions: float = 10.0

    dof_pos_scale: float = 1.0
    dof_vel_scale: float = 0.05
    clip_observations: float = 100.0

    add_noise: bool = False

    noise_gravity: float = 0.05
    noise_dof_pos: float = 0.01
    noise_dof_vel: float = 1.5

    command_scales: tuple = (
        2.0, 2.0, 0.25,   # vx、vy、yaw 速度
        2.0,              # 高度偏移
        1.0,              # 步频
        1.0, 1.0, 1.0,   # 三项相位参数
        1.0,              # 支撑占空比
        0.15,             # 抬脚高度
        0.3, 0.3,         # pitch、roll
        1.0, 1.0,         # 站距、站长
        1.0,              # 辅助奖励系数
    )

    initial_base_height: float = 0.34
    randomize_initial_state: bool = False

    initial_joint_scale_range: tuple = (0.5, 1.5)
    initial_yaw_range: tuple = (-3.14, 3.14)
    initial_lin_vel_range: tuple = (-0.5, 0.5)
    initial_ang_vel_range: tuple = (-0.5, 0.5)
    initial_xy_range: float = 0.2
    body_height_reference: float = 0.30
    episode_length_s: float = 20.0
    termination_height: float = 0.05
    # 兼容旧 checkpoint 的配置字段，当前终止判断不使用
    termination_tilt: float = 1.2
    termination_contact_force: float = 1.0

    tracking_sigma: float = 0.25
    tracking_sigma_yaw: float = 0.25
    sigma_rew_neg: float = 0.02
    kappa_gait_probs: float = 0.07
    gait_force_sigma: float = 100.0
    gait_vel_sigma: float = 10.0
    raibert_y_weight: float = 1.0
    foot_radius: float = 0.022
    soft_dof_pos_limit: float = 0.9
    feet_contact_force_threshold: float = 1.0
    collision_force_threshold: float = 0.1
    command_sampling: bool = False
    command_resampling_time: float = 10.0
    gait_frequency_range: tuple = (2.0, 4.0)
    stance_width_sampling: bool = False
    stance_width_range: tuple = (0.10, 0.45)
    footswing_height_sampling: bool = False
    footswing_height_range: tuple = (0.03, 0.35)
    behavior_command_sampling: bool = False
    body_height_range: tuple = (-0.25, 0.15) #相对0.3m的偏移
    body_pitch_range: tuple = (-0.4, 0.4)
    body_roll_range: tuple = (0.0, 0.0)
    stance_length_range: tuple = (0.35, 0.45)
    auxiliary_reward_range: tuple = (0.0, 0.01)
    command_curriculum: bool = False
    gaitwise_curricula: bool = False
    lin_vel_y_range: tuple = (-0.6, 0.6)
    lin_vel_x_range: tuple = (-2.5, 2.5)
    ang_vel_yaw_range: tuple = (-2.0, 2.0)

    curriculum_seed: int = 100
    curriculum_bins: tuple = (21, 1, 21)
    curriculum_initial_low: tuple = (-1.0, -0.6, -1.0)
    curriculum_initial_high: tuple = (1.0, 0.6, 1.0)
    curriculum_local_range: tuple = (0.55, 0.55, 0.55)

    curriculum_thresholds: tuple = (
        ("tracking_lin_vel", 0.8),
        ("tracking_ang_vel", 0.7),
        ("tracking_contacts_shaped_force", 0.9),
        ("tracking_contacts_shaped_vel", 0.9),
    )
    command_deadzone: float = 0.2




    reward_scales: tuple = (
        ("tracking_lin_vel", 1.0),
        ("tracking_ang_vel", 0.5),
        ("lin_vel_z", -0.02),
        ("ang_vel_xy", -0.001),
        ("orientation_control", -5.0),
        ("jump", 10.0),
        ("torques", -0.0001),
        ("dof_vel", -0.0001),
        ("action_rate", -0.01),
        ("tracking_contacts_shaped_force", 4.0),
        ("tracking_contacts_shaped_vel", 4.0),
        ("feet_clearance_cmd_linear", -30.0),
        ("raibert_heuristic", -10.0),
        ("feet_slip", -0.04),
        ("collision", -5.0),
        ("dof_pos_limits", -10.0),
        ("dof_acc", -2.5e-7),
        ("action_smoothness_1", -0.1),
        ("action_smoothness_2", -0.1),
    )

    default_commands: tuple = (
        0.0, 0.0, 0.0,  # 0:3，目标 vx、vy、yaw 速度
        0.0,             # 3，机身高度偏移
        3.0,             # 4，步频
        0.5, 0.0, 0.0,  # 5:8，三项相位参数
        0.5,             # 8，支撑占空比
        0.08,            # 9，抬脚高度
        0.0, 0.0,        # 10:12，pitch、roll
        0.25, 0.40,      # 12:14，站距、站长
        0.0,             # 14，辅助奖励系数
    )

    def __post_init__(self):
        if not self.gait_free:
            return
        self.command_sampling = True
        self.command_curriculum = True
        self.gaitwise_curricula = False
        self.behavior_command_sampling = False
        self.stance_width_sampling = False
        self.footswing_height_sampling = False
        self.reward_scales = tuple(
            (name, scale) for name, scale in self.reward_scales
            if name not in AUGMENTED_REWARD_NAMES
        )
        self.curriculum_thresholds = tuple(
            (name, threshold) for name, threshold in self.curriculum_thresholds
            if name in ("tracking_lin_vel", "tracking_ang_vel")
        )

    @property
    def policy_dt(self) -> float:
        return self.sim_dt * self.decimation
