"""Visualize Go2 free-base PD standing and report contact and joint tracking."""

import math
import xml.etree.ElementTree as ET

from go2_gym.envs.go2.go2_config import (
    DEFAULT_JOINT_POSITIONS, ISAAC_MODEL_PATH, SDK_JOINT_NAMES,
)


def main() -> None:
    from isaacgym import gymapi, gymtorch
    import numpy as np
    import torch

    source = ET.parse(ISAAC_MODEL_PATH).getroot()
    joints = {node.attrib["name"]: node for node in source.findall("joint")
              if node.attrib["type"] != "fixed"}
    assert set(joints) == set(SDK_JOINT_NAMES), list(joints)
    expected_mass = sum(float(node.attrib["value"]) for node in source.findall("link/inertial/mass"))
    gym = gymapi.acquire_gym()
    params = gymapi.SimParams()
    params.up_axis = gymapi.UP_AXIS_Z
    params.gravity = gymapi.Vec3(0.0, 0.0, -9.81)
    params.dt = 0.002
    params.substeps = 1
    params.use_gpu_pipeline = True
    params.physx.use_gpu = True
    params.physx.solver_type = 1
    params.physx.num_position_iterations = 6
    params.physx.num_velocity_iterations = 1
    params.physx.contact_collection = gymapi.ContactCollection.CC_ALL_SUBSTEPS
    sim = gym.create_sim(0, 0, gymapi.SIM_PHYSX, params)
    if sim is None:
        raise RuntimeError("GPU simulation creation failed")
    viewer = None
    try:
        actual = gym.get_sim_params(sim)
        assert actual.use_gpu_pipeline and actual.physx.use_gpu
        ground = gymapi.PlaneParams()
        ground.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        ground.distance = 0.0
        ground.static_friction = 1.0
        ground.dynamic_friction = 1.0
        ground.restitution = 0.0
        gym.add_ground(sim, ground)
        options = gymapi.AssetOptions()
        options.fix_base_link = False
        options.disable_gravity = False
        options.collapse_fixed_joints = True
        options.override_com = False
        options.override_inertia = False
        options.default_dof_drive_mode = gymapi.DOF_MODE_EFFORT
        asset = gym.load_asset(sim, str(ISAAC_MODEL_PATH.parent), ISAAC_MODEL_PATH.name, options)
        if asset is None:
            raise RuntimeError("Go2 URDF import failed")
        names = gym.get_asset_dof_names(asset)
        if len(names) != 12 or set(names) != set(SDK_JOINT_NAMES):
            raise ValueError(f"Unexpected imported joints: {names}")
        sdk_to_sim = [names.index(name) for name in SDK_JOINT_NAMES]
        props = gym.get_asset_dof_properties(asset)
        nominal = np.zeros(12, dtype=np.float32)
        effort = np.zeros(12, dtype=np.float32)
        print("SDK  simulator  joint                  lower     upper    effort", flush=True)
        for sdk, (name, index) in enumerate(zip(SDK_JOINT_NAMES, sdk_to_sim)):
            limit = joints[name].find("limit").attrib
            for key in ("lower", "upper", "effort"):
                if not math.isclose(float(props[key][index]), float(limit[key]), abs_tol=1e-4):
                    raise ValueError(f"Imported {key} differs from URDF: {name}")
            nominal[index] = DEFAULT_JOINT_POSITIONS[sdk]
            effort[index] = float(limit["effort"])
            assert float(limit["lower"]) < nominal[index] < nominal[index] + 0.05 < float(limit["upper"])
            print(f"{sdk:3d}  {index:9d}  {name:21s} {props['lower'][index]:8.4f} "
                  f"{props['upper'][index]:8.4f} {effort[index]:8.2f}", flush=True)
        props["driveMode"].fill(gymapi.DOF_MODE_EFFORT)
        props["stiffness"].fill(0.0)
        props["damping"].fill(0.0)
        env = gym.create_env(sim, gymapi.Vec3(-1, -1, 0), gymapi.Vec3(1, 1, 2), 1)
        pose = gymapi.Transform()
        pose.p = gymapi.Vec3(0.0, 0.0, 0.34)
        # Free-base standing check; self-collisions remain disabled for now.
        actor = gym.create_actor(env, asset, pose, "go2", 0, 1)
        assert actor >= 0
        gym.set_actor_dof_properties(env, actor, props)
        body_names = gym.get_actor_rigid_body_names(env, actor)
        masses = gym.get_actor_rigid_body_properties(env, actor)
        imported_mass = sum(body.mass for body in masses)
        if not math.isclose(imported_mass, expected_mass, rel_tol=1e-4, abs_tol=1e-4):
            raise ValueError(f"Imported mass {imported_mass} differs from URDF mass {expected_mass}")
        for foot in ("FR_foot", "FL_foot", "RR_foot", "RL_foot"):
            assert foot in body_names, (foot, body_names)
        print(f"bodies={len(body_names)}, source/imported mass={expected_mass:.6f}/{imported_mass:.6f} kg",
              flush=True)
        states = np.zeros(12, dtype=gymapi.DofState.dtype)
        states["pos"] = nominal
        gym.set_actor_dof_states(env, actor, states, gymapi.STATE_ALL)
        if not gym.prepare_sim(sim):
            raise RuntimeError("Go2 tensor preparation failed")
        viewer = gym.create_viewer(sim, gymapi.CameraProperties())
        if viewer is None:
            raise RuntimeError("Viewer creation failed")
        gym.viewer_camera_look_at(
            viewer,
            env,
            gymapi.Vec3(1.5, 1.5, 0.9),
            gymapi.Vec3(0.0, 0.0, 0.2),
        )
        dofs = gymtorch.wrap_tensor(gym.acquire_dof_state_tensor(sim))
        assert dofs.is_cuda and tuple(dofs.shape) == (12, 2), (dofs.device, dofs.shape)
        gym.refresh_dof_state_tensor(sim)

        roots = gymtorch.wrap_tensor(
            gym.acquire_actor_root_state_tensor(sim)
        )
        contacts = gymtorch.wrap_tensor(
            gym.acquire_net_contact_force_tensor(sim)
        )
        assert roots.is_cuda and contacts.is_cuda
        assert tuple(roots.shape) == (1, 13)
        assert tuple(contacts.shape) == (len(body_names), 3)

        gym.refresh_actor_root_state_tensor(sim)

        foot_names = ("FR_foot", "FL_foot", "RR_foot", "RL_foot")
        foot_indices = [body_names.index(name) for name in foot_names]
        nonfoot_indices = [
            i for i in range(len(body_names)) if i not in foot_indices
        ]
        rest = torch.tensor(nominal, device=dofs.device)
        limits = torch.tensor(effort, device=dofs.device)
        target = rest.clone()
        torques = torch.zeros(12, device=dofs.device)

        # 动作和缩放采用 SDK 顺序。
        actions_sdk = torch.zeros(12, device=dofs.device)
        action_scales_sdk = torch.full_like(actions_sdk, 0.25)
        action_scales_sdk[0::3] *= 0.5

        # props 中的关节限位采用仿真器顺序。
        joint_lower = torch.tensor(
            props["lower"].copy(), device=dofs.device
        )
        joint_upper = torch.tensor(
            props["upper"].copy(), device=dofs.device
        )

        num_steps = round(10.0 / params.dt)
        print_interval = round(0.5 / params.dt)

        decimation = 10
        policy_dt = decimation * params.dt
        action_updates = 0
        physics_steps = 0
        for frame in range(num_steps):
            if gym.query_viewer_has_closed(viewer):
                break
            
            # 每 10 个物理步处理一次动作、更新关节目标
            if frame % decimation == 0:
                sim_time = frame * params.dt

                # 人工测试信号；以后这里由策略网络提供动作。
                actions_sdk.zero_()
                if 3.0 <= sim_time < 6.0 :
                    actions_sdk[1] = 0.2

                action_exec_sdk = actions_sdk.clamp(-10.0, 10.0)
                target[sdk_to_sim] = (rest[sdk_to_sim] + action_scales_sdk * action_exec_sdk)
                target.clamp_(min=joint_lower, max=joint_upper)
                action_updates += 1

                if frame in (
                    0,
                    round(3.0 / params.dt),
                    round(6.0 / params.dt),
                ):
                    print(
                        f"Action switch: t={sim_time:.2f}s, "
                        f"FR_thigh target="
                        f"{target[sdk_to_sim[1]].item():.3f} rad",
                        flush=True,
                    )


            # 每个物理步都根据最新状态重新计算 PD 力矩
            torques.copy_(
                (40.0 * (target - dofs[:, 0]) - 0.7 * dofs[:, 1])
                .clamp(-limits, limits)
            )
            if not gym.set_dof_actuation_force_tensor(
                sim, gymtorch.unwrap_tensor(torques)
            ):
                raise RuntimeError("GPU joint torque command rejected")

            gym.simulate(sim)
            gym.fetch_results(sim, True)
            physics_steps += 1

            gym.refresh_dof_state_tensor(sim)
            gym.refresh_actor_root_state_tensor(sim)
            gym.refresh_net_contact_force_tensor(sim)

            # 物理步长 0.002 s，每 10 步绘制一次，约 50 FPS。
            if (frame + 1) % 10 == 0:
                gym.step_graphics(sim)
                gym.draw_viewer(viewer, sim, True)

            # 让仿真按接近真实时间的速度播放。
            gym.sync_frame_time(sim)

            if (frame + 1) % print_interval == 0 :
                assert torch.isfinite(dofs).all().item()
                assert torch.isfinite(roots).all().item()
                assert torch.isfinite(contacts).all().item()

                height = roots[0, 2].item()
                speed = roots[0, 7:10].norm().item()

                # 四元数顺序为 xyzw，计算机身竖直轴偏离世界竖直轴的角度。
                qx = roots[0, 3]
                qy = roots[0, 4]
                up_z = (1.0 - 2.0 * (qx * qx + qy * qy)).clamp(-1.0, 1.0)
                tilt = math.acos(up_z.item())

                feet_fz = contacts[foot_indices, 2].tolist()
                other_contact = (
                    contacts[nonfoot_indices].norm(dim=1).max().item()
                )

                print(
                    f"t={(frame + 1) * params.dt:.1f}s "
                    f"height={height:.3f}m "
                    f"tilt={math.degrees(tilt):.1f}deg "
                    f"speed={speed:.3f}m/s "
                    f"feet_fz={[round(f, 1) for f in feet_fz]} "
                    f"other_contact={other_contact:.1f}N",
                    flush=True,
                )

                if height < 0.12 or tilt > 1.2:
                    raise RuntimeError("Robot fell or tilted excessively")
                print("\nFinal contact forces:", flush=True)
                
                for index, name in enumerate(body_names):
                    force = contacts[index]
                    if force.norm().item() > 1.0:
                        values = [round(v, 2) for v in force.tolist()]
                        print(f"  {name}: {values} N", flush=True)

                total_fz = contacts[:, 2].sum().item()
                weight = imported_mass * 9.81
                print(
                    f"total contact Fz={total_fz:.2f} N, "
                    f"robot weight={weight:.2f} N",
                    flush=True,
                )
        print(
            f"\nTiming: physics_steps={physics_steps}, "
            f"action_updates={action_updates}, "
            f"policy_dt={policy_dt:.3f}s",
            flush=True,
        )
        print("\nFinal joint tracking:", flush=True)
        for name, index in zip(SDK_JOINT_NAMES, sdk_to_sim):
            desired = target[index].item()
            actual = dofs[index, 0].item()
            tau = torques[index].item()
            limit = limits[index].item()

            print(
                f"{name}: target={desired:+.3f} "
                f"actual={actual:+.3f} "
                f"error={desired - actual:+.3f} rad "
                f"tau={tau:+.2f}/{limit:.2f} Nm",
                flush=True,
            )
    finally:
        if viewer is not None:
            gym.destroy_viewer(viewer)
        gym.destroy_sim(sim)
    print("Finished: PD standing visualization.", flush=True)


if __name__ == "__main__":
    main()
