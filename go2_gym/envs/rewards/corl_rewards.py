from isaacgym.torch_utils import (
    quat_from_angle_axis,
    quat_mul,
    quat_rotate_inverse,
)
import torch


class CoRLRewards:
    def __init__(self, env):
        self.env = env
        self.scales = dict(env.cfg.reward_scales)

        self.roll_axis = torch.zeros_like(env.gravity_world)
        self.roll_axis[:, 0] = 1.0
        self.pitch_axis = torch.zeros_like(env.gravity_world)
        self.pitch_axis[:, 1] = 1.0

        if min(
            env.cfg.tracking_sigma,
            env.cfg.tracking_sigma_yaw,
            env.cfg.sigma_rew_neg,
            env.cfg.kappa_gait_probs,
            env.cfg.gait_force_sigma,
            env.cfg.gait_vel_sigma,
        ) <= 0.0:
            raise ValueError("Reward sigma values must be positive")

    @torch.no_grad()
    def compute(self):
        env = self.env
        cfg = env.cfg
        commands = env.commands

        linear_vel, angular_vel = env._get_base_velocities()
        gravity, _, _ = env._get_robot_observations()

        roll_quat = quat_from_angle_axis(
            -commands[:, 11], self.roll_axis
        )
        pitch_quat = quat_from_angle_axis(
            -commands[:, 10], self.pitch_axis
        )
        desired_quat = quat_mul(roll_quat, pitch_quat)
        desired_gravity = quat_rotate_inverse(
            desired_quat, env.gravity_world
        )

        linear_error = (
            linear_vel[:, :2] - commands[:, :2]
        ).square().sum(dim=-1)
        yaw_error = (
            angular_vel[:, 2] - commands[:, 2]
        ).square()

        height = env.root_states[:, 2] - env.env_origins[:, 2]
        desired_height = cfg.body_height_reference + commands[:, 3]

        desired_contact = env._get_desired_contact_states()
        foot_positions = env.rigid_body_state[:, env.feet_indices, :3]

        foot_force_squared = (
            env.contact_forces[:, env.feet_indices, :]
            .square()
            .sum(dim=-1)
        )

        foot_velocity_squared = (
            env.rigid_body_state[:, env.feet_indices, 7:10]
            .square()
            .sum(dim=-1)
        )

        contact_force_reward = -(
            (1.0 - desired_contact) * (1.0 - torch.exp(-foot_force_squared / cfg.gait_force_sigma))
        ).mean(dim=-1)

        contact_velocity_reward = -(
            desired_contact * ( 1.0 - torch.exp(-foot_velocity_squared / cfg.gait_vel_sigma) )
        ).mean(dim=-1)

        # 实际接触状态：结合上一时刻，减少接触检测抖动
        contacts = (
            env.contact_forces[:, env.feet_indices, 2]
            > cfg.feet_contact_force_threshold
        )
        contact_filter = contacts | env.previous_contacts

        foot_speed_xy_squared = (
            env.rigid_body_state[:, env.feet_indices, 7:9]
            .square()
            .sum(dim=-1)
        )

        feet_slip = (
            contact_filter * foot_speed_xy_squared
        ).sum(dim=-1)

        collision = (
            env.contact_forces[:, env.penalized_contact_indices, :].norm(dim=-1)
            > cfg.collision_force_threshold
        ).float().sum(dim=-1)

        joint_limit_error = (
            (env.soft_joint_lower - env.dof_pos).clamp_min(0.0)
            + (env.dof_pos - env.soft_joint_upper).clamp_min(0.0)
        ).sum(dim=-1)

        joint_acceleration = (
            env.dof_vel - env.previous_dof_vel
        ) / cfg.policy_dt

        # 目标、动作及其历史均采用模型导入顺序。
        target_difference = (
            env.target - env.previous_target
        )

        target_second_difference = (
            env.target - 2.0 * env.previous_target + env.previous_previous_target
        )

        valid_previous = env.previous_actions != 0
        valid_previous_previous = (
            env.previous_previous_actions != 0
        )

        smoothness_1 = (
            target_difference.square() * valid_previous
        ).sum(dim=-1)

        smoothness_2 = (
            target_second_difference.square()
            * valid_previous
            * valid_previous_previous
        ).sum(dim=-1)

        raw_terms = {
            "tracking_lin_vel": torch.exp(
                -linear_error / cfg.tracking_sigma
            ),
            "tracking_ang_vel": torch.exp(
                -yaw_error / cfg.tracking_sigma_yaw
            ),
            "lin_vel_z": linear_vel[:, 2].square(),
            "ang_vel_xy": angular_vel[:, :2].square().sum(dim=-1),
            "orientation_control": (
                gravity[:, :2] - desired_gravity[:, :2]
            ).square().sum(dim=-1),
            "jump": -(height - desired_height).square(),
            "torques": env.torques.square().sum(dim=-1),
            "dof_vel": env.dof_vel.square().sum(dim=-1),
            "action_rate": (
                env.actions - env.previous_actions
            ).square().sum(dim=-1),
            "tracking_contacts_shaped_force": contact_force_reward,
            "tracking_contacts_shaped_vel": contact_velocity_reward,
            "feet_clearance_cmd_linear": (
                self._reward_feet_clearance_cmd_linear(
                    foot_positions, desired_contact
                )
            ),
            "raibert_heuristic": self._reward_raibert_heuristic(
                foot_positions
            ),
            "feet_slip": feet_slip,
            "collision": collision,
            "dof_pos_limits": joint_limit_error,
            "dof_acc": joint_acceleration.square().sum(dim=-1),
            "action_smoothness_1": smoothness_1,
            "action_smoothness_2": smoothness_2,
        }

        positive = torch.zeros_like(height)
        negative = torch.zeros_like(height)
        weighted_terms = {}

        for name, scale in self.scales.items():
            term = raw_terms[name] * (scale * cfg.policy_dt)
            weighted_terms[name] = term
            positive += term.clamp_min(0.0)
            negative += term.clamp_max(0.0)

        rewards = positive * torch.exp(
            negative / cfg.sigma_rew_neg
        )

        if not torch.isfinite(rewards).all().item():
            raise RuntimeError("Nonfinite rewards")

        env.previous_contacts.copy_(contacts)

        return rewards, weighted_terms


    def _reward_feet_clearance_cmd_linear(
        self, foot_positions, desired_contact
    ):
        env = self.env
        phases = env._get_foot_phases()

        #摆动期生成0 → 1 → 0 的三角形高度曲线
        swing_phase = (2.0 * phases - 1.0).clamp(0.0, 1.0)
        height_profile = 1.0 - (1.0 - 2.0*swing_phase).abs()

        target_height = (
            env.commands[:, 9:10] * height_profile + 0.02
        )

        actual_height = (
            foot_positions[:, :, 2] - env.env_origins[:, 2:3]
        )

        error = (actual_height - target_height).square()
        return (error * (1.0 - desired_contact)).sum(dim=-1)

    def _reward_raibert_heuristic(self, foot_positions):
        env = self.env
        commands = env.commands

        #足端位置先减去机身位置
        relative_positions = foot_positions - env.root_states[:, None, :3]

        # 只保留四元数 z、w 分量
        yaw_quat = env.root_states[:, 3:7].clone()
        yaw_quat[:, :2] = 0.0
        yaw_quat = yaw_quat / yaw_quat.norm(
            dim=-1, keepdim=True
        ).clamp_min(1e-8)

        foot_positions_body = quat_rotate_inverse(
            yaw_quat.repeat_interleave(4, dim=0),
            relative_positions.reshape(-1, 3),
        ).reshape(env.num_envs, 4, 3)

        # 原生足序 FL、FR、RL、RR；与上游 Raibert 符号一致。
        front_sign = foot_positions.new_tensor(
            [1.0, 1.0, -1.0, -1.0]
        )
        side_sign = foot_positions.new_tensor(
            [1.0, -1.0, 1.0, -1.0]
        )

        width = commands[:, 12:13]
        length = commands[:, 13:14]

        phases = env._get_foot_phases()
        raibert_phase = (1.0 - 2.0 * phases).abs() - 0.5
        half_period = 0.5 / commands[:, 4:5]

        target_x = (
            0.5 * length * front_sign + raibert_phase * commands[:, 0:1] * half_period
        )

        target_y = (
            0.5 * width * side_sign
            + raibert_phase * commands[:, 2:3] * 0.5 * length * half_period * front_sign
        )

        target_xy = torch.stack((target_x, target_y), dim=-1)
        squared_error = (
            foot_positions_body[:, :, :2] - target_xy
        ).square()

        # 四只脚的误差分别沿 x、y 方向求和，单位 m²。
        self.raibert_error_x = squared_error[:, :, 0].sum(dim=1)
        self.raibert_error_y = squared_error[:, :, 1].sum(dim=1)

        # 原始误差为 Ex + Ey；额外增加 (weight - 1) 倍 Ey。
        return (
            squared_error.sum(dim=(1, 2))
            + (env.cfg.raibert_y_weight - 1.0)
            * self.raibert_error_y
        )
