"""Check Go2 URDF import, SDK2 mapping and explicit PD torque on GPU."""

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
    params.gravity = gymapi.Vec3(0.0, 0.0, 0.0)
    params.dt = 0.002
    params.substeps = 1
    params.use_gpu_pipeline = True
    params.physx.use_gpu = True
    params.physx.solver_type = 1
    params.physx.num_position_iterations = 6
    params.physx.num_velocity_iterations = 1
    sim = gym.create_sim(0, -1, gymapi.SIM_PHYSX, params)
    if sim is None:
        raise RuntimeError("GPU simulation creation failed")
    try:
        actual = gym.get_sim_params(sim)
        assert actual.use_gpu_pipeline and actual.physx.use_gpu
        options = gymapi.AssetOptions()
        options.fix_base_link = True
        options.disable_gravity = True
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
            limit_element = joints[name].find("limit")
            if limit_element is None:
                raise ValueError(f"Joint has no URDF limit: {name}")
            limit = limit_element.attrib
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
        pose.p = gymapi.Vec3(0.0, 0.0, 1.0)
        # Disable self-collisions for this isolated actuator test. No ground is
        # added: collisions and standing are checked in the following milestone.
        actor = gym.create_actor(env, asset, pose, "go2", 0, 0)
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
        dofs = gymtorch.wrap_tensor(gym.acquire_dof_state_tensor(sim))
        assert dofs.is_cuda and tuple(dofs.shape) == (12, 2), (dofs.device, dofs.shape)
        gym.refresh_dof_state_tensor(sim)
        rest = torch.tensor(nominal, device=dofs.device)
        limits = torch.tensor(effort, device=dofs.device)
        target = rest.clone()
        torques = torch.zeros(12, device=dofs.device)

        def settle() -> None:
            for frame in range(500):
                # Initial simulation-only gains, applied as explicit joint
                # torques rather than the engine's built-in position drive.
                torques.copy_((20.0 * (target - dofs[:, 0]) - 0.5 * dofs[:, 1]).clamp(-limits, limits))
                if not gym.set_dof_actuation_force_tensor(sim, gymtorch.unwrap_tensor(torques)):
                    raise RuntimeError("GPU joint torque command rejected")
                gym.simulate(sim)
                gym.fetch_results(sim, True)
                gym.refresh_dof_state_tensor(sim)
                if frame % 100 == 0:
                    assert torch.isfinite(dofs).all().item(), "Nonfinite Go2 joint states"
            torch.cuda.synchronize()

        settle()
        torch.testing.assert_close(dofs[:, 0], rest, atol=0.02, rtol=0.0)
        for name, index in zip(SDK_JOINT_NAMES, sdk_to_sim):
            target.copy_(rest)
            target[index] += 0.05
            settle()
            delta = (dofs[index, 0] - rest[index]).item()
            error = (dofs[:, 0] - target).abs().max().item()
            assert delta > 0.01, f"No positive joint response: {name}, delta={delta}"
            assert error < 0.02, f"PD tracking failed: {name}, max error={error}"
            print(f"  {name}: commanded +0.050 rad, measured {delta:+.4f} rad, max error={error:.5f}",
                  flush=True)
    finally:
        gym.destroy_sim(sim)
    print("PASS: Go2 URDF import, mass/limits, SDK joint mapping and 12 GPU PD responses", flush=True)


if __name__ == "__main__":
    main()
