from isaacgym import gymapi, gymtorch
from isaacgym.torch_utils import quat_rotate_inverse


import numpy as np
import torch
from go2_gym import RESOURCES_DIR
from go2_gym.utils.terrain import Terrain
from go2_gym.envs.go2.go2_config import(
    Go2EnvConfig,
    ISAAC_MODEL_PATH,
    SDK_JOINT_NAMES,
    GAIT_PHASES,
)

from go2_gym.envs.rewards.corl_rewards import CoRLRewards
from go2_gym.envs.base.curriculum import RewardThresholdCurriculum


class Go2Env:
    def __init__(self, cfg:Go2EnvConfig, headless: bool = True,
                 auto_reset: bool = True, episode_timeout: bool = True,
                 contact_materials=None):
        self.cfg = cfg
        self.auto_reset = auto_reset
        self.episode_timeout = episode_timeout
        # Optional prescribed materials for paired evaluation, applied before prepare_sim.
        self._initial_contact_materials = contact_materials
        self.num_envs = self.cfg.num_envs
        if self.num_envs < 1:
            raise ValueError("num_envs must be positive")
        self.gym = gymapi.acquire_gym()
        self.sim = None
        self.viewer = None

        params = gymapi.SimParams()
        params.up_axis = gymapi.UP_AXIS_Z
        params.gravity = gymapi.Vec3(0.0, 0.0, -9.8)
        params.dt = self.cfg.sim_dt
        params.substeps = 1
        params.use_gpu_pipeline = True
        params.physx.num_threads = 10
        params.physx.use_gpu = True
        params.physx.solver_type = 1

        params.physx.num_position_iterations = 4
        params.physx.num_velocity_iterations = 0

        params.physx.contact_offset = 0.01
        params.physx.rest_offset = 0.0
        params.physx.bounce_threshold_velocity = 0.5
        params.physx.max_depenetration_velocity = 1.0

        params.physx.max_gpu_contact_pairs = 2 ** 23
        params.physx.default_buffer_size_multiplier = 5
        params.physx.contact_collection = (
            gymapi.ContactCollection.CC_ALL_SUBSTEPS
        )

        graphics_device = -1 if headless else 0
        self.sim = self.gym.create_sim(
            0, graphics_device, gymapi.SIM_PHYSX, params
        )
        if self.sim is None:
            raise RuntimeError("GPU simulation creation failed")

        try:
            self._create_terrain()
            self._create_robot()
            self._init_buffers()
            self._randomize_gravity()
        except Exception:
            self.close()
            raise

    def _create_terrain(self):
        self.terrain = Terrain(self.cfg)
        self.height_field_raw = self.terrain.height_field_raw

        vertices = self.terrain.vertices
        triangles = self.terrain.triangles

        ground = gymapi.TriangleMeshParams()
        ground.nb_vertices = vertices.shape[0]
        ground.nb_triangles = triangles.shape[0]
        ground.static_friction = 1.0
        ground.dynamic_friction = 1.0
        ground.restitution = 0.0
        self.gym.add_triangle_mesh(
            self.sim, vertices.flatten(), triangles.flatten(), ground,
        )

    def _create_robot(self):
        options = gymapi.AssetOptions()
        options.fix_base_link = False
        options.disable_gravity = False
        options.collapse_fixed_joints = True
        options.flip_visual_attachments = True
        options.use_mesh_materials = True
        options.override_com = False
        options.override_inertia = False
        options.default_dof_drive_mode = int(gymapi.DOF_MODE_EFFORT)

        options.replace_cylinder_with_capsule = True

        options.density = 0.001
        options.angular_damping = 0.0
        options.linear_damping = 0.0
        options.max_angular_velocity = 1000.0
        options.max_linear_velocity = 1000.0
        options.armature = 0.0
        options.thickness = 0.01

        self.asset = self.gym.load_asset(
            self.sim,
            str(ISAAC_MODEL_PATH.parent),
            ISAAC_MODEL_PATH.name,
            options,
        )
        if self.asset is None:
            raise RuntimeError("Go2 URDF import failed")

        self.dof_names = self.gym.get_asset_dof_names(self.asset)
        if (
            len(self.dof_names) != 12
            or set(self.dof_names) != set(SDK_JOINT_NAMES)
        ):
            raise ValueError(f"Unexpected joints: {self.dof_names}")

        self.sdk_to_sim = [
            self.dof_names.index(name) for name in SDK_JOINT_NAMES
        ]

        self.dof_props = self.gym.get_asset_dof_properties(self.asset)
        self.dof_props["driveMode"].fill(int(gymapi.DOF_MODE_EFFORT))
        self.dof_props["stiffness"].fill(0.0)
        self.dof_props["damping"].fill(0.0)

        # 配置使用SDK顺序：FR、FL、RR、RL
        nominal_sdk = np.asarray(self.cfg.default_joint_positions, dtype=np.float32)

        if nominal_sdk.shape != (12,) or not np.isfinite(nominal_sdk).all():
            raise ValueError("default_joint_positions requires 12 finite values")

        # 转换为仿真器关节顺序
        self.nominal = np.zeros(12, dtype=np.float32)
        for sdk_index, sim_index in enumerate(self.sdk_to_sim):
            self.nominal[sim_index] = nominal_sdk[sdk_index]

        states = np.zeros(12, dtype=gymapi.DofState.dtype)
        states["pos"] = self.nominal

        self.env_handles = []
        self.actor_handles = []
        cfg = self.cfg
        span = cfg.terrain_center_span
        row_ids = torch.randint(
            cfg.terrain_num_rows // 2 - span,
            cfg.terrain_num_rows // 2 + span,
            (self.num_envs,), device="cuda:0",
        ).cpu().numpy()
        col_ids = torch.randint(
            cfg.terrain_num_cols // 2 - span,
            cfg.terrain_num_cols // 2 + span,
            (self.num_envs,), device="cuda:0",
        ).cpu().numpy()
        self.env_origins_np = np.column_stack(
            (
                (row_ids + 0.5) * cfg.terrain_length,
                (col_ids + 0.5) * cfg.terrain_width,
                np.zeros(self.num_envs),
            )
        ).astype(np.float32)
        num_per_row = int(np.sqrt(self.num_envs))
        pose = gymapi.Transform()

        # 每行对应一台机器人：[摩擦系数，恢复系数]
        self.contact_materials_np = np.tile(
            np.array([1.0, 0.0], dtype=np.float32),
            (self.num_envs, 1),
        )

        if self.cfg.randomize_contact_materials:
            self.contact_materials_np[:, 0] = torch.empty(
                self.num_envs, device="cpu"
            ).uniform_(*self.cfg.friction_range).numpy()

            self.contact_materials_np[:, 1] = torch.empty(
                self.num_envs, device="cpu"
            ).uniform_(*self.cfg.restitution_range).numpy()

        if self._initial_contact_materials is not None:
            materials = np.asarray(self._initial_contact_materials, dtype=np.float32)
            if (materials.shape != (self.num_envs, 2)
                    or not np.isfinite(materials).all()
                    or (materials[:, 0] < 0).any()
                    or ((materials[:, 1] < 0) | (materials[:, 1] > 1)).any()):
                raise ValueError("contact_materials requires N x 2 finite friction/restitution values")
            self.contact_materials_np = materials.copy()

        asset_body_names = self.gym.get_asset_rigid_body_names(self.asset)
        base_index = asset_body_names.index("base")
        # 每个机器人对应一个附加质量，单位为kg
        self.added_base_masses_np = np.zeros(
            self.num_envs, dtype=np.float32
        )
        if self.cfg.randomize_base_mass:
            self.added_base_masses_np[:] = torch.empty(self.num_envs, device="cpu").uniform_(*self.cfg.added_mass_range).numpy()


        for env_id in range(self.num_envs):
            env_handle = self.gym.create_env(
                self.sim,
                gymapi.Vec3(0.0, 0.0, 0.0),
                gymapi.Vec3(0.0, 0.0, 0.0),
                num_per_row,
            )

            position = self.env_origins_np[env_id].copy()
            position[2] += self.cfg.initial_base_height
            pose.p = gymapi.Vec3(*position.tolist())
            actor_handle = self.gym.create_actor(
                env_handle,
                self.asset,
                pose,
                "go2",
                env_id,
                0,  # Enable self-collisions, matching WTW-Go2.
            )
            if actor_handle < 0:
                raise RuntimeError(
                    f"Go2 actor creation failed in env {env_id}"
                )

            body_props = self.gym.get_actor_rigid_body_properties(
                env_handle, actor_handle
            )

            body_props[base_index].mass += float(
                self.added_base_masses_np[env_id]
            )

            body_props[base_index].com = gymapi.Vec3(0.0, 0.0, 0.0)

            if not self.gym.set_actor_rigid_body_properties(
                env_handle,
                actor_handle,
                body_props,
                recomputeInertia=True,
            ):
                raise RuntimeError(
                    f"Rigid body property assignment failed in env {env_id}"
                )


            shape_props = self.gym.get_actor_rigid_shape_properties(
                env_handle, actor_handle
            )
            friction, restitution = self.contact_materials_np[env_id]
            for prop in shape_props:
                prop.friction = float(friction)
                prop.restitution = float(restitution)

            if not self.gym.set_actor_rigid_shape_properties(
                env_handle, actor_handle, shape_props
            ):
                raise RuntimeError(
                    f"Contact material assignment failed in env {env_id}"
                )

            self.gym.set_actor_dof_properties(
                env_handle, actor_handle, self.dof_props
            )
            self.gym.set_actor_dof_states(
                env_handle,
                actor_handle,
                states,
                gymapi.STATE_ALL,
            )

            self.env_handles.append(env_handle)
            self.actor_handles.append(actor_handle)

        if not self.gym.prepare_sim(self.sim):
            raise RuntimeError("Go2 tensor preparation failed")

    def _init_buffers(self):
        self.num_actions = 12
        self.num_obs = 70
        self.body_names = self.gym.get_actor_rigid_body_names(
            self.env_handles[0], self.actor_handles[0]
        )

        self.dof_state = gymtorch.wrap_tensor(
            self.gym.acquire_dof_state_tensor(self.sim)
        ).view(self.num_envs, self.num_actions, 2)

        self.root_states = gymtorch.wrap_tensor(
            self.gym.acquire_actor_root_state_tensor(self.sim)
        ).view(self.num_envs, 13)

        self.contact_forces = gymtorch.wrap_tensor(
            self.gym.acquire_net_contact_force_tensor(self.sim)
        ).view(self.num_envs, len(self.body_names), 3)

        self.rigid_body_state = gymtorch.wrap_tensor(
            self.gym.acquire_rigid_body_state_tensor(self.sim)
        ).view(self.num_envs, len(self.body_names), 13)


        for tensor in (
            self.dof_state, self.root_states, self.contact_forces
        ):
            if not tensor.is_cuda:
                raise RuntimeError("Expected GPU state tensors")

        self.device = self.dof_state.device
        self.num_privileged_obs = 2

        self.contact_materials = torch.tensor(
            self.contact_materials_np,
            dtype=self.dof_state.dtype,
            device=self.device,
        )

        self.feet_indices = torch.tensor(
            [i for i, name in enumerate(self.body_names) if name.endswith("_foot")],
            dtype=torch.long,
            device=self.device,
        )
        self.feet_indices_sdk = torch.tensor(
            [self.body_names.index(f"{leg}_foot") for leg in ("FR", "FL", "RR", "RL")],
            dtype=torch.long, device=self.device,
        )
        foot_names = [self.body_names[i] for i in self.feet_indices.tolist()]
        if foot_names != ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]:
            raise ValueError(f"Unexpected reference foot order: {foot_names}")
        self.sdk_feet_order = torch.tensor(
            [foot_names.index(f"{leg}_foot") for leg in ("FR", "FL", "RR", "RL")],
            dtype=torch.long, device=self.device,
        )
        self.penalized_contact_indices = torch.tensor(
            [
                self.body_names.index(f"{leg}_{part}")
                for leg in ("FR", "FL", "RR", "RL")
                for part in ("thigh", "calf")
            ],
            dtype=torch.long,
            device=self.device,
        )
        self.env_origins = torch.tensor(
            self.env_origins_np,
            dtype=self.dof_state.dtype,
            device=self.device,
        )
        self.actor_sim_indices = torch.tensor(
            [
                self.gym.get_actor_index(
                    env_handle, actor_handle, gymapi.DOMAIN_SIM
                )
                for env_handle, actor_handle in zip(
                    self.env_handles, self.actor_handles
                )
            ],
            dtype=torch.int32,
            device=self.device,
        )
        self.gravity_world = torch.zeros(
            (self.num_envs, 3),
            dtype=self.dof_state.dtype,
            device=self.device,
        )
        self.gravity_world[:, 2] = -1.0

        # 全部环境共享一个三轴重力扰动，单位 m/s²。
        self.gravity_offset = torch.zeros(
            3, dtype=self.dof_state.dtype, device=self.device
        )

        self.gravity_rand_interval_steps = max(
            1,
            int(np.ceil(
                self.cfg.gravity_rand_interval_s / self.cfg.policy_dt
            )),
        )

        self.gravity_rand_duration_steps = int(np.ceil(
            self.gravity_rand_interval_steps * self.cfg.gravity_impulse_duration
        ))

        self.dof_pos = self.dof_state[:, :, 0]
        self.dof_vel = self.dof_state[:, :, 1]

        self.sdk_indices = torch.tensor(
            self.sdk_to_sim, dtype=torch.long, device=self.device
        )
        self.default_dof_pos = torch.tensor(
            self.nominal, dtype=torch.float32, device=self.device
        ).view(1, self.num_actions).repeat(self.num_envs, 1)

        self.target = torch.zeros_like(self.default_dof_pos)
        self.torques = torch.zeros_like(self.target)
        self.torques_flat = self.torques.view(-1)
        self.actions = torch.zeros_like(self.target)
        self.previous_actions = torch.zeros_like(self.actions)
        self.previous_previous_actions = torch.zeros_like(self.actions)

        # 仿真器关节顺序，形状均为 (num_envs, 12)。
        self.motor_strengths = torch.ones_like(self.actions)
        self.motor_offsets = torch.zeros_like(self.actions)

        self.motor_rand_interval_steps = max(
            1, int(np.ceil(self.cfg.rand_interval_s / self.cfg.policy_dt))
        )

        # 训练、观测、动作和执行器统一采用模型导入顺序。
        # 长度为 delay + 1，队首是当前真正执行的命令
        self.lag_buffer = [
            torch.zeros_like(self.actions)
            for _ in range(self.cfg.lag_timesteps + 1)
        ]

        actuator_path = (
            RESOURCES_DIR / "actuator_nets" / "unitree_go1.pt"
        )

        self.actuator_network = torch.jit.load(
            str(actuator_path), map_location =self.device
        )
        self.actuator_network.eval()

        #执行器模型固定，不参与走路策略的训练
        for parameter in self.actuator_network.parameters():
            parameter.requires_grad_(False)

        # 执行器网络需要前两个物理步的误差和速度
        # 这四个缓冲区均采用仿真器关节顺序
        self.joint_pos_err_last = torch.zeros_like(self.target)
        self.joint_pos_err_last_last = torch.zeros_like(self.target)
        self.joint_vel_last = torch.zeros_like(self.target)
        self.joint_vel_last_last = torch.zeros_like(self.target)

        # 对应已经缩放、拼接完成的 70D 观测
        self.noise_scale_vec = torch.zeros(
            self.num_obs,
            dtype=self.actions.dtype,
            device=self.device,
        )
        self.noise_scale_vec[0:3] = self.cfg.noise_gravity

        self.noise_scale_vec[18:30] = (
            self.cfg.noise_dof_pos * self.cfg.dof_pos_scale
        )

        self.noise_scale_vec[30:42] = (
            self.cfg.noise_dof_vel * self.cfg.dof_vel_scale
        )

        # 保存当前帧的噪声，重复读取观测时复用
        self.observation_noise = torch.zeros(
            (self.num_envs, self.num_obs),
            dtype=self.actions.dtype,
            device=self.device,
        )

        self.previous_target = self.target.clone()
        self.previous_previous_target = self.target.clone()
        self.previous_dof_vel = torch.zeros_like(self.dof_vel)

        self.previous_contacts = torch.zeros(
            (self.num_envs,4),
            dtype=torch.bool,
            device=self.device,
        )

        if len(self.cfg.default_commands) != 15:
            raise ValueError("Expected 15 command values")

        self.commands = torch.tensor(
            self.cfg.default_commands,
            dtype=self.actions.dtype,
            device=self.device,
        ).view(1, 15).repeat(self.num_envs, 1)

        if len(self.cfg.command_scales) != 15:
            raise ValueError("Expected 15 command scales")

        self.command_scales = torch.tensor(
            self.cfg.command_scales,
            dtype=self.actions.dtype,
            device=self.device,
        )

        self.command_resampling_steps = max(
            1, round(self.cfg.command_resampling_time / self.cfg.policy_dt)
        )


        self.gait_phase = torch.zeros(
            self.num_envs,
            dtype=self.actions.dtype,
            device=self.device,
        )

        self.torque_limits = torch.tensor(
            self.dof_props["effort"].copy(), device=self.device
        )
        self.joint_lower = torch.tensor(
            self.dof_props["lower"].copy(), device=self.device
        )
        self.joint_upper = torch.tensor(
            self.dof_props["upper"].copy(), device=self.device
        )

        joint_center = 0.5*(self.joint_lower + self.joint_upper)
        soft_half_range = 0.5*(self.joint_upper - self.joint_lower)*self.cfg.soft_dof_pos_limit
        self.soft_joint_lower = joint_center - soft_half_range
        self.soft_joint_upper = joint_center + soft_half_range



        self.action_scales = torch.tensor(
            [self.cfg.action_scale * (
                self.cfg.hip_scale_reduction if name.endswith("_hip_joint") else 1.0
            ) for name in self.dof_names],
            device=self.device,
        )

        self.base_body_index = self.body_names.index("base")

        self.episode_steps = torch.zeros(
            self.num_envs,
            dtype=torch.long,
            device=self.device,
        )
        self.max_episode_steps = int(
            np.ceil(self.cfg.episode_length_s / self.cfg.policy_dt)
        )

        self.physics_steps = 0
        self.action_updates = 0
        self.rew_buf = torch.zeros(
            self.num_envs,
            dtype=self.actions.dtype,
            device=self.device,
        )
        self.reward_terms = {}
        self.reward_model = CoRLRewards(self)
        self.episode_returns = torch.zeros_like(self.rew_buf)
        self.episode_reward_sums = {
            name: torch.zeros_like(self.rew_buf)
            for name in self.reward_model.scales
        }
        self._init_command_curriculum()
        self._refresh_tensors()
        self.obs_buf = torch.zeros(
            (self.num_envs, self.num_obs), device=self.device,
        )

    def _refresh_tensors(self):
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)

    @torch.no_grad()
    def step(self, actions):
        # 对齐上游顺序：物理 -> 命令/相位 -> 结束判断 -> 奖励 -> 重置 -> 观测。
        self._advance_physics(actions)
        observation_gravity = self._get_robot_observations()[0]
        observation_clock = self._get_clock_inputs()
        terminated, truncated = self.get_termination_flags()
        rewards, self.reward_terms = self.reward_model.compute()
        self.rew_buf.copy_(rewards)

        # 保留本次动作的奖励，后续重置不会改变返回结果。
        rewards = self.rew_buf.clone()
        self.episode_returns.add_(rewards)
        for name, term in self.reward_terms.items():
            self.episode_reward_sums[name].add_(term)

        self._accumulate_command_scores()
        dones = terminated | truncated
        finished_ids = dones.nonzero(as_tuple=False).flatten()

        infos = {
            "terminated": terminated,
            "truncated": truncated,
            "time_outs": truncated,
            "terminal_env_ids": finished_ids,
        }

        if finished_ids.numel() > 0 and self.auto_reset:
            lengths = self.episode_steps[finished_ids].float()
            durations = lengths * self.cfg.policy_dt

            # 供训练日志使用，不在环境内部打印。
            episode_info = {
                "return": self.episode_returns[finished_ids].mean(),
                "length": lengths.mean(),
                "terminated_fraction": (
                    terminated[finished_ids].float().mean()
                ),
                "timeout_fraction": (
                    truncated[finished_ids].float().mean()
                ),
            }
            for name, sums in self.episode_reward_sums.items():
                episode_info["rew_" + name] = (
                    sums[finished_ids] / durations
                ).mean()

            infos["episode"] = episode_info

            # 结束的环境返回新回合初始观测；
            # 其他环境保留刚刚执行动作后的观测。
            self._reset_idx(finished_ids)

        # 上游在重置后拼接关节状态/命令，保留本步计算的重力和时钟。
        self._resample_observation_noise()
        obs = self.compute_observations(
            gravity=observation_gravity, clock=observation_clock,
        )
        self._finish_step_history()

        return obs, None, rewards, dones, infos

    @torch.no_grad()
    def _randomize_gravity(self, offset=None):
        if offset is None:
            self.gravity_offset.zero_()

            if self.cfg.randomize_gravity:
                self.gravity_offset.uniform_(*self.cfg.gravity_range)
        else:
            self.gravity_offset.copy_(
                self.gravity_offset.new_tensor(offset)
            )

        gravity = (
            self.gravity_offset
            + self.gravity_offset.new_tensor((0.0, 0.0, -9.8))
        )

        params = self.gym.get_sim_params(self.sim)
        params.gravity = gymapi.Vec3(*gravity.cpu().tolist())
        self.gym.set_sim_params(self.sim, params)

        # 观测使用实际重力的单位方向，而不是加速度大小
        self.gravity_world.copy_(
            gravity / gravity.norm()
        )


    @torch.no_grad()
    def _randomize_motor_props(self, env_ids):
        count = env_ids.numel()
        if count == 0:
            return
        if self.cfg.randomize_motor_strength:
            # 每台机器人采样一个值，给它的12个关节
            self.motor_strengths[env_ids] = torch.empty(
                (count, 1),
                device=self.device,
                dtype=self.actions.dtype,
            ).uniform_(*self.cfg.motor_strength_range)

        if self.cfg.randomize_motor_offset:
            # 每个关节分别采样
            self.motor_offsets[env_ids] = torch.empty(
                (count, self.num_actions),
                device=self.device,
                dtype=self.actions.dtype,
            ).uniform_(*self.cfg.motor_offset_range)

    @torch.no_grad()
    def _advance_physics(self, actions: torch.Tensor):
        expected_shape = (self.num_envs, self.num_actions)
        if tuple(actions.shape) != expected_shape:
            raise ValueError(f"Expected actions shape {expected_shape}")

        if(actions.device != self.device or actions.dtype != self.actions.dtype):
            raise ValueError("Actions must match buffer device and dtype")

        if not torch.isfinite(actions).all().item():
            raise ValueError("Nonfinite actions")

        actions_exec = actions.clamp(
            -self.cfg.clip_actions, self.cfg.clip_actions
        )
        self.actions.copy_(actions_exec)
        scaled_actions = self.action_scales * self.actions
        self.action_updates += 1

        # 一个动作目标持续 decimation 个物理步。
        for _ in range(self.cfg.decimation):
            self.lag_buffer = (
                self.lag_buffer[1:] + [scaled_actions.clone()]
            )

            delayed_actions = self.lag_buffer[0]

            self.target.copy_(self.default_dof_pos + delayed_actions)

            if self.cfg.control_type == "actuator_net":
                # 与预训练模型保持相同符号：实际角度 - 目标角度
                joint_pos_err = (
                    self.dof_pos - self.target + self.motor_offsets
                )

                actuator_inputs = torch.stack(
                    (
                        joint_pos_err,
                        self.joint_pos_err_last,
                        self.joint_pos_err_last_last,
                        self.dof_vel,
                        self.joint_vel_last,
                        self.joint_vel_last_last,
                    ),
                    dim=-1,
                )

                torques = self.actuator_network(
                    actuator_inputs.reshape(-1, 6)
                ).reshape_as(self.torques)

                #先保存更早的历史， 再写入当前状态
                self.joint_pos_err_last_last.copy_(
                    self.joint_pos_err_last
                )
                self.joint_pos_err_last.copy_(joint_pos_err)

                self.joint_vel_last_last.copy_(
                    self.joint_vel_last
                )
                self.joint_vel_last.copy_(self.dof_vel)

            elif self.cfg.control_type == "P":
                torques = (
                    self.cfg.kp
                    * (self.target - self.dof_pos + self.motor_offsets)
                    - self.cfg.kd * self.dof_vel
                )
            else:
                raise ValueError(
                    f"Unknown control type: {self.cfg.control_type}"
                )

            #两种控制方式都执行最终力矩限幅
            torques = torques * self.motor_strengths

            self.torques.copy_(
                torques.clamp(-self.torque_limits, self.torque_limits)
            )

            if not self.gym.set_dof_actuation_force_tensor(
                self.sim, gymtorch.unwrap_tensor(self.torques_flat)
            ):
                raise RuntimeError("GPU joint torque command rejected")

            self.gym.simulate(self.sim)
            self.gym.fetch_results(self.sim, True)
            self.physics_steps += 1
            self.gym.refresh_dof_state_tensor(self.sim)

        self._refresh_tensors()

        if not (
            torch.isfinite(self.dof_state).all() & torch.isfinite(self.root_states).all()
        ).item():
            raise RuntimeError("Nonfinite simulated states")
        self.episode_steps.add_(1)
        if self.cfg.command_sampling:
            resample_ids = (
                self.episode_steps % self.command_resampling_steps == 0
            ).nonzero(as_tuple=False).flatten()
            self._resample_commands(resample_ids)

        self.gait_phase.add_(
            self.commands[:, 4] * self.cfg.policy_dt
        ).remainder_(1.0)

        # 与上游一致：按各环境的回合计时，每 4 秒更新电机参数。
        motor_rand_ids = (
            self.episode_steps % self.motor_rand_interval_steps == 0
        ).nonzero(as_tuple=False).flatten()
        self._randomize_motor_props(motor_rand_ids)

        if self.cfg.randomize_gravity:
            # 重力属于整个仿真，按全局控制步计时，回合重置不清零。
            if self.action_updates % self.gravity_rand_interval_steps == 0:
                self._randomize_gravity()

            if (
                self.action_updates - self.gravity_rand_duration_steps
            ) % self.gravity_rand_interval_steps == 0:
                self._randomize_gravity((0.0, 0.0, 0.0))

    def _finish_step_history(self):
        # 必须放在重置及观测计算之后，与上游 last_* 更新位置一致。
        self.previous_previous_actions.copy_(self.previous_actions)
        self.previous_actions.copy_(self.actions)
        self.previous_previous_target.copy_(self.previous_target)
        self.previous_target.copy_(self.target)
        self.previous_dof_vel.copy_(self.dof_vel)

    def _get_robot_observations(self):
        # 四元数 xyzw，描述机身相对世界的姿态
        base_quat = self.root_states[:, 3:7]
        gravity_body = quat_rotate_inverse(
            base_quat, self.gravity_world
        )

        return gravity_body, self.dof_pos - self.default_dof_pos, self.dof_vel
    def _get_base_velocities(self):
        base_quat = self.root_states[:, 3:7]

        linear_vel_body = quat_rotate_inverse(
            base_quat,
            self.root_states[:, 7:10],
        )
        angular_vel_body = quat_rotate_inverse(
            base_quat,
            self.root_states[:, 10:13],
        )

        return linear_vel_body, angular_vel_body

    def _get_action_history(self):
        return torch.cat(
            (self.actions, self.previous_actions), dim=-1
        )

    def _get_foot_phases(self):
        phase = self.commands[:, 5]
        offset = self.commands[:, 6]
        bound = self.commands[:, 7]

        # 对齐 pacing_offset=False；原生足序 FL、FR、RL、RR。
        offsets = torch.stack(
            (
                phase + offset + bound,
                offset,
                bound,
                phase,
            ),
            dim=-1,
        )
        return (
            self.gait_phase.unsqueeze(-1) + offsets
        ).remainder(1.0)

    def _get_gait_phases(self):
        foot_phases = self._get_foot_phases()
        duty = self.commands[:, 8:9]

        if not ((duty > 0.0) & (duty < 1.0)).all().item():
            raise ValueError("Duty factor must be between 0 and 1")

        return torch.where(
            foot_phases < duty,
            0.5 * foot_phases / duty,
            0.5 + 0.5 * (foot_phases - duty) / (1.0 - duty),
        )


    def _get_clock_inputs(self):
        phases = self._get_gait_phases()
        return torch.sin(2.0 * torch.pi * phases)

    def _get_desired_contact_states(self):
        phases = self._get_gait_phases()
        kappa = self.cfg.kappa_gait_probs

        # 正态分布 CDF：让支撑与摆动之间平滑过渡。
        def cdf(x):
            return 0.5 * (
                1.0 + torch.erf(x / (kappa * 2.0 ** 0.5))
            )

        return (
            cdf(phases) * (1.0 - cdf(phases - 0.5))
            + cdf(phases - 1.0)
            * (1.0 - cdf(phases - 1.5))
        )
    @torch.no_grad()
    def _resample_observation_noise(self, env_ids=None):
        if not self.cfg.add_noise:
            return
        if env_ids is None:
            env_ids = torch.arange(
                self.num_envs, device=self.device
            )

        self.observation_noise[env_ids] = (
            2.0 * torch.rand_like(self.observation_noise[env_ids]) - 1.0
        ) * self.noise_scale_vec

    def _get_command_observations(self):
        commands = self.commands * self.command_scales
        if self.cfg.gait_free:
            commands[:, 3:] = 0.0
        return commands

    @torch.no_grad()
    def compute_observations(self, gravity=None, clock=None):
        current_gravity, joint_offset, joint_vel = (
            self._get_robot_observations()
        )
        if gravity is None:
            gravity = current_gravity
        if clock is None:
            clock = self._get_clock_inputs()

        obs = torch.cat(
            (
                gravity,                                   # 0:3
                self._get_command_observations(),          # 3:18
                joint_offset * self.cfg.dof_pos_scale,      # 18:30
                joint_vel * self.cfg.dof_vel_scale,         # 30:42
                self._get_action_history(),                # 42:66
                clock,                                    # 66:70
            ),
            dim=-1,
        )

        expected_shape = (self.num_envs, self.num_obs)
        if tuple(obs.shape) != expected_shape:
            raise RuntimeError(
                f"Expected observation shape {expected_shape}, "
                f"got {tuple(obs.shape)}"
            )

        if self.cfg.add_noise:
            obs = obs + self.observation_noise

        if self.cfg.gait_free:
            # Keep the same 70D network size; behavior and clock slots are padding.
            obs[:, 6:18] = 0.0
            obs[:, 66:70] = 0.0

        if not torch.isfinite(obs).all().item():
            raise RuntimeError("Nonfinite observations")

        self.obs_buf = obs.clamp(
            -self.cfg.clip_observations,
            self.cfg.clip_observations,
        )
        return self.obs_buf

    def get_observations(self):
        """读取本步已生成的观测，不重新拼接或抽取噪声。"""
        return self.obs_buf

    @torch.no_grad()
    def get_termination_flags(self):
        height = (
            self.root_states[:, 2] - self.env_origins[:, 2]
        )

        too_low = (
            height < self.cfg.termination_height
        )

        base_contact_force = self.contact_forces[ :, self.base_body_index].norm(dim=-1)
        body_collision = (
            base_contact_force > self.cfg.termination_contact_force
        )
        terminated = too_low | body_collision

        truncated = (
            self.episode_steps > self.max_episode_steps
        ) & self.episode_timeout

        return terminated, truncated

    @torch.no_grad()
    def reset(self, env_ids=None):
        """全量重置后执行零动作一步；局部重置不推进其他环境。"""
        if env_ids is None:
            self._reset_idx(torch.arange(self.num_envs, device=self.device))
            obs, _, _, _, _ = self.step(torch.zeros_like(self.actions))
            return obs
        previous_obs = self.obs_buf
        self._reset_idx(env_ids)
        self._resample_observation_noise(env_ids)
        updated_obs = self.compute_observations()
        self.obs_buf = previous_obs.clone()
        self.obs_buf[env_ids] = updated_obs[env_ids]
        return self.obs_buf

    @torch.no_grad()
    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = torch.arange(
                self.num_envs, dtype=torch.long, device=self.device
            )
        else:
            env_ids = torch.as_tensor(env_ids, device=self.device)

        if env_ids.ndim != 1:
            raise ValueError("env_ids must be a 1D integer sequence")
        if env_ids.numel() == 0:
            return
        if env_ids.dtype not in (
            torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64
        ):
            raise TypeError("env_ids must contain integers")
        if ((env_ids < 0) | (env_ids >= self.num_envs)).any().item():
            raise ValueError("env_ids out of range")

        env_ids = env_ids.to(dtype=torch.long).unique()
        # Keep the int32 index tensor alive through both native calls.
        actor_ids = self.actor_sim_indices[env_ids].contiguous()

        # 先用上一段命令的成绩更新课程，再抽取重置状态。
        if self.cfg.command_sampling:
            self._resample_commands(env_ids)

        self._randomize_motor_props(env_ids)

        # 根状态使用世界坐标，只恢复选中环境的位置、姿态和速度。
        self.root_states[env_ids] = 0.0
        self.root_states[env_ids, :3] = self.env_origins[env_ids]
        self.root_states[env_ids, 2] = (
            self.env_origins[env_ids, 2] + self.cfg.initial_base_height
        )
        self.root_states[env_ids, 6] = 1.0  # xyzw = [0, 0, 0, 1]
        self.dof_pos[env_ids] = self.default_dof_pos[env_ids]
        self.dof_vel[env_ids] = 0.0

        if self.cfg.randomize_initial_state:
            count = env_ids.numel()

            # 实际初始关节角： 默认角度乘随机系数
            self.dof_pos[env_ids] = (
                self.default_dof_pos[env_ids] * (
                    torch.rand((count, self.num_actions), device=self.device)
                    * (self.cfg.initial_joint_scale_range[1] - self.cfg.initial_joint_scale_range[0])
                    + self.cfg.initial_joint_scale_range[0]
                )
            )

            for column in (0, 1):
                self.root_states[env_ids, column] += (
                    torch.rand((count, 1), device=self.device).squeeze(1)
                    * (2.0 * self.cfg.initial_xy_range) - self.cfg.initial_xy_range
                )

            # 绕世界z轴随机旋转， 四元数顺序为xyzw
            yaw = (
                torch.rand((count, 1), device=self.device).squeeze(1)
                * (self.cfg.initial_yaw_range[1] - self.cfg.initial_yaw_range[0])
                + self.cfg.initial_yaw_range[0]
            )

            self.root_states[env_ids, 5] = torch.sin(0.5*yaw)
            self.root_states[env_ids, 6] = torch.cos(0.5*yaw)

            # 根状态中的线速度和角速度采用世界坐标
            low = self.root_states.new_tensor(
                [self.cfg.initial_lin_vel_range[0]] * 3 + [self.cfg.initial_ang_vel_range[0]] * 3
            )
            high = self.root_states.new_tensor(
                [self.cfg.initial_lin_vel_range[1]] * 3 + [self.cfg.initial_ang_vel_range[1]] * 3
            )
            self.root_states[env_ids, 7:13] = (
                torch.rand((count, 6), device=self.device) * (high - low) + low
            )

        # 传入完整状态缓冲区，物理引擎只应用 actor_ids 对应的状态。
        if not self.gym.set_actor_root_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.root_states),
            gymtorch.unwrap_tensor(actor_ids),
            actor_ids.numel(),
        ):
            raise RuntimeError("Indexed root-state reset rejected")

        if not self.gym.set_dof_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.dof_state.view(-1, 2)),
            gymtorch.unwrap_tensor(actor_ids),
            actor_ids.numel(),
        ):
            raise RuntimeError("Indexed joint-state reset rejected")

        # 与 reset_idx 一致：不清执行器、目标、接触历史或当前动作。
        self.previous_actions[env_ids] = 0.0
        self.previous_previous_actions[env_ids] = 0.0
        for delayed_actions in self.lag_buffer:
            delayed_actions[env_ids] = 0.0
        self.previous_dof_vel[env_ids] = 0.0
        self.gait_phase[env_ids] = 0.0
        self.episode_steps[env_ids] = 0
        self.episode_returns[env_ids] = 0.0
        for sums in self.episode_reward_sums.values():
            sums[env_ids] = 0.0

    def close(self):
        if self.viewer is not None:
            self.gym.destroy_viewer(self.viewer)
            self.viewer = None

        if self.sim is not None:
            self.gym.destroy_sim(self.sim)
            self.sim = None

    @torch.no_grad()
    def _resample_commands(self, env_ids):
        count = env_ids.numel()
        if count == 0:
            return

        if not self.command_curricula:
            self.commands[env_ids, 0] = torch.empty(
                count, device=self.device
            ).uniform_(*self.cfg.lin_vel_x_range)
        else:
            # 先根据旧命令的成绩更新旧区间。
            previous_ids = env_ids

            if previous_ids.numel() > 0:
                old_bins = self.command_bin_ids[
                    previous_ids.cpu().numpy()
                ]

                expected_steps = min(
                    self.max_episode_steps,
                    self.command_resampling_steps,
                )
                mean_scores = (
                    self.command_score_sums[previous_ids]
                    / expected_steps
                )

                success = (
                    mean_scores > self.command_thresholds
                ).all(dim=-1).cpu().numpy()
                success &= old_bins >= 0

                old_gaits = (
                    self.command_gait_ids[previous_ids]
                    .cpu().numpy()
                )
                for gait_id, curriculum in enumerate(
                    self.command_curricula.values()
                ):
                    selected = old_gaits == gait_id
                    if not selected.any():
                        continue
                    curriculum.update(
                        old_bins[selected],
                        success[selected],
                        self.command_local_range,
                    )

            # 旧步态的成绩更新完成后，再选择新步态及其速度命令。
            random_categories = torch.rand(count, device=self.device)
            new_gaits = (random_categories * len(self.gait_names)).long()

            for gait_id, curriculum in enumerate(
                self.command_curricula.values()
            ):
                selected_ids = env_ids[new_gaits == gait_id]
                if selected_ids.numel() == 0:
                    continue

                sampled, bin_ids = curriculum.sample(selected_ids.numel())
                self.commands[selected_ids] = torch.as_tensor(
                    sampled,
                    dtype=self.commands.dtype,
                    device=self.device,
                )
                if self.cfg.gaitwise_curricula:
                    name = self.gait_names[gait_id]
                    if name == "pronk":
                        self.commands[selected_ids, 5:8] = (
                            self.commands[selected_ids, 5:8] / 2.0 - 0.25
                        ).remainder(1.0)
                    else:
                        phase_column = {"trot": 5, "pace": 6, "bound": 7}[name]
                        phase = self.commands[selected_ids, phase_column] / 2.0 + 0.25
                        self.commands[selected_ids, 5:8] = 0.0
                        self.commands[selected_ids, phase_column] = phase
                self.command_bin_ids[
                    selected_ids.cpu().numpy()
                ] = bin_ids

            self.command_gait_ids[env_ids] = new_gaits
            self.commands[env_ids, 5:8] = (
                torch.round(2.0 * self.commands[env_ids, 5:8]) / 2.0
            ).remainder(1.0)

            # 原项目对较小的平移命令设置死区。
            moving = (
                self.commands[env_ids, :2].norm(dim=-1)
                > self.cfg.command_deadzone
            )
            self.commands[env_ids, :2] *= moving.unsqueeze(-1)

            self.command_score_sums[env_ids] = 0.0
            self.command_steps[env_ids] = 0
            return

        self.commands[env_ids, 4] = torch.empty(
            count, device=self.device
        ).uniform_(*self.cfg.gait_frequency_range)

        if self.cfg.stance_width_sampling:
            self.commands[env_ids,12] = torch.empty(count, device=self.device).uniform_(*self.cfg.stance_width_range)

        if self.cfg.footswing_height_sampling:
            self.commands[env_ids, 9] = torch.empty(count, device=self.device).uniform_(*self.cfg.footswing_height_range)

        if self.cfg.behavior_command_sampling:
            for column, bounds in (
                (3, self.cfg.body_height_range),
                (10, self.cfg.body_pitch_range),
                (11, self.cfg.body_roll_range),
                (13, self.cfg.stance_length_range),
                (14, self.cfg.auxiliary_reward_range),
            ):
                self.commands[env_ids, column] = torch.empty(
                    count, device=self.device
                ).uniform_(*bounds)
    @torch.no_grad()
    def get_privileged_observations(self):
        # 原项目默认配置对这两项使用：
        # normalized = (value - 0.5) * 2.0
        return 2.0 * self.contact_materials - 1.0

    def _init_command_curriculum(self):
        self.command_curricula = {}

        if self.cfg.gaitwise_curricula and not self.cfg.command_curriculum:
            raise ValueError("Gaitwise curricula require command curriculum")

        if not self.cfg.command_curriculum:
            return
        if not self.cfg.command_sampling:
            raise ValueError("Command curriculum requires command sampling")

        self.gait_names = (
            ("gait_free",) if self.cfg.gait_free else (
                tuple(GAIT_PHASES) if self.cfg.gaitwise_curricula else ("trot",)
            )
        )

        bins = self.cfg.curriculum_bins
        cfg = self.cfg
        def bounds(enabled, interval, column):
            return interval if enabled else (cfg.default_commands[column],) * 2

        ranges = {
            "x_vel": (*cfg.lin_vel_x_range, bins[0]),
            "y_vel": (*cfg.lin_vel_y_range, bins[1]),
            "yaw_vel": (*cfg.ang_vel_yaw_range, bins[2]),
            "body_height": (*bounds(cfg.behavior_command_sampling, cfg.body_height_range, 3), 1),
            "gait_frequency": (*cfg.gait_frequency_range, 1),
            "gait_phase": (0.0, 1.0, 1),
            "gait_offset": (0.0, 1.0, 1),
            "gait_bounds": (0.0, 1.0, 1),
            "gait_duration": (0.5, 0.5, 1),
            "footswing_height": (*bounds(cfg.footswing_height_sampling, cfg.footswing_height_range, 9), 1),
            "body_pitch": (*bounds(cfg.behavior_command_sampling, cfg.body_pitch_range, 10), 1),
            "body_roll": (*cfg.body_roll_range, 1),
            "stance_width": (*bounds(cfg.stance_width_sampling, cfg.stance_width_range, 12), 1),
            "stance_length": (*bounds(cfg.behavior_command_sampling, cfg.stance_length_range, 13), 1),
            "aux_reward_coef": (*cfg.auxiliary_reward_range, 1),
        }
        if cfg.gait_free:
            # Only vx/vy/wz are sampled; retain the shared 15D storage layout.
            for column, name in enumerate(ranges):
                if column >= 3:
                    value = cfg.default_commands[column]
                    ranges[name] = (value, value, 1)
        self.command_ranges = ranges
        low = (*cfg.curriculum_initial_low, *(value[0] for value in list(ranges.values())[3:]))
        high = (*cfg.curriculum_initial_high, *(value[1] for value in list(ranges.values())[3:]))
        self.command_local_range = (
            *cfg.curriculum_local_range,
            0.55, 0.35, 0.25, 0.25, 0.25, 0.25,
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
        )

        for name in self.gait_names:
            curriculum = RewardThresholdCurriculum(
                seed=self.cfg.curriculum_seed,
                ranges=ranges,
            )
            curriculum.set_to(
                low, high,
            )
            self.command_curricula[name] = curriculum

        thresholds = dict(self.cfg.curriculum_thresholds)
        self.command_keys = tuple(thresholds)
        self.command_thresholds = torch.tensor(
            list(thresholds.values()),
            dtype=self.actions.dtype,
            device=self.device,
        )
        self.command_reward_scales = dict(
            self.cfg.reward_scales
        )

        self.command_score_sums = torch.zeros(
            self.num_envs,
            len(self.command_keys),
            dtype=self.actions.dtype,
            device=self.device,
        )
        self.command_steps = torch.zeros(
            self.num_envs,
            dtype=torch.long,
            device=self.device,
        )
        self.command_bin_ids = np.zeros(self.num_envs, dtype=np.int64)
        self.command_gait_ids = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device,
        )

    @torch.no_grad()
    def _accumulate_command_scores(self):
        if not self.command_curricula:
            return

        for column, name in enumerate(self.command_keys):
            scale = (
                self.command_reward_scales[name]
                * self.cfg.policy_dt
            )
            score = self.reward_terms[name] / scale

            # 接触奖励原本为负，转换成越大越好的分数。
            if name in (
                "tracking_contacts_shaped_force",
                "tracking_contacts_shaped_vel",
            ):
                score = 1.0 + score

            self.command_score_sums[:, column].add_(score)

        self.command_steps.add_(1)
