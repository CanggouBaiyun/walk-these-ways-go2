"""Check headless GPU PhysX, GPU state/contact tensors and a tensor reset."""

import argparse
import json
import math
import time


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=1)
    args = parser.parse_args()
    if args.num_envs < 1:
        parser.error("--num-envs must be positive")

    # Isaac Gym explicitly requires its native bindings to load before torch.
    from isaacgym import gymapi, gymtorch
    import torch

    assert torch.__version__ == "2.3.1+cu128sm120", torch.__version__
    assert torch.cuda.is_available(), "CUDA unavailable"
    assert torch.cuda.get_device_capability(0) == (12, 0)
    print(f"Checking GPU PhysX: {args.num_envs} environments", flush=True)
    gym = gymapi.acquire_gym()
    params = gymapi.SimParams()
    params.up_axis = gymapi.UP_AXIS_Z
    params.gravity = gymapi.Vec3(0.0, 0.0, -9.81)
    params.dt = 1.0 / 120.0
    params.substeps = 1
    params.use_gpu_pipeline = True
    params.physx.use_gpu = True
    params.physx.solver_type = 1
    params.physx.num_position_iterations = 6
    params.physx.num_velocity_iterations = 1
    params.physx.contact_collection = gymapi.ContactCollection.CC_ALL_SUBSTEPS
    params.physx.contact_offset = 0.01
    params.physx.rest_offset = 0.0
    # Graphics device -1: no viewer, camera, Vulkan rendering or display needed.
    sim = gym.create_sim(0, -1, gymapi.SIM_PHYSX, params)
    if sim is None:
        raise RuntimeError("GPU PhysX simulation creation failed")
    try:
        actual = gym.get_sim_params(sim)
        assert actual.use_gpu_pipeline, "GPU pipeline was disabled"
        assert actual.physx.use_gpu, "PhysX fell back to CPU"
        ground = gymapi.PlaneParams()
        ground.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        ground.restitution = 0.0
        gym.add_ground(sim, ground)
        options = gymapi.AssetOptions()
        options.fix_base_link = False
        options.disable_gravity = False
        options.density = 1000.0
        asset = gym.create_box(sim, 0.2, 0.2, 0.2, options)
        if asset is None:
            raise RuntimeError("Box asset creation failed")
        envs = []
        for index in range(args.num_envs):
            env = gym.create_env(
                sim, gymapi.Vec3(-1.0, -1.0, 0.0),
                gymapi.Vec3(1.0, 1.0, 2.0), math.ceil(math.sqrt(args.num_envs)),
            )
            if env is None:
                raise RuntimeError(f"Environment {index} creation failed")
            pose = gymapi.Transform()
            pose.p = gymapi.Vec3(0.0, 0.0, 1.0)
            actor = gym.create_actor(env, asset, pose, f"box_{index}", index, 0)
            assert actor >= 0, (index, actor)
            envs.append(env)
        if not gym.prepare_sim(sim):
            raise RuntimeError("GPU simulation tensor preparation failed")
        roots = gymtorch.wrap_tensor(gym.acquire_actor_root_state_tensor(sim))
        contacts = gymtorch.wrap_tensor(gym.acquire_net_contact_force_tensor(sim))
        assert roots.is_cuda and contacts.is_cuda, "CPU tensors cannot pass this check"
        assert tuple(roots.shape) == (args.num_envs, 13), roots.shape
        assert tuple(contacts.shape) == (args.num_envs, 3), contacts.shape
        gym.refresh_actor_root_state_tensor(sim)
        assert torch.isfinite(roots).all().item(), "Nonfinite initial states"
        initial = roots.clone()
        assert torch.all((initial[:, 2] - 1.0).abs() < 1e-3).item()
        contact_seen = torch.zeros(args.num_envs, device=roots.device, dtype=torch.bool)

        def step() -> None:
            gym.simulate(sim)
            gym.fetch_results(sim, True)
            gym.refresh_actor_root_state_tensor(sim)
            gym.refresh_net_contact_force_tensor(sim)
            contact_seen.logical_or_(contacts[:, 2] > 0.1)

        torch.cuda.synchronize()
        started = time.perf_counter()
        for frame in range(360):
            step()
            if frame == 29:
                assert torch.all(roots[:, 2] < initial[:, 2] - 0.1).item(), "No free fall"
            if (frame + 1) % 120 == 0:
                assert torch.isfinite(roots).all().item(), "Nonfinite simulated states"
                assert torch.isfinite(contacts).all().item(), "Nonfinite contact forces"
                print(f"  steps={frame + 1}, height range="
                      f"[{roots[:, 2].min().item():.4f}, {roots[:, 2].max().item():.4f}]",
                      flush=True)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        assert contact_seen.all().item(), "Some boxes never registered ground contact"
        assert torch.all((roots[:, 2] - 0.1).abs() < 0.06).item(), "Ground support failed"
        assert torch.all(roots[:, 7:10].norm(dim=1) < 0.2).item(), "Boxes did not settle"

        # Write a named, live CUDA tensor back to PhysX, then verify the next
        # refreshed states reflect that reset and subsequently fall again.
        reset = initial.clone()
        reset[:, 7:13] = 0.0
        torch.cuda.synchronize()
        if not gym.set_actor_root_state_tensor(sim, gymtorch.unwrap_tensor(reset)):
            raise RuntimeError("GPU root-state reset was rejected")
        step()
        assert torch.all(roots[:, 2] > initial[:, 2] - 0.05).item(), "Reset did not take effect"
        for _ in range(29):
            step()
        assert torch.isfinite(roots).all().item()
        assert torch.all(roots[:, 2] < initial[:, 2] - 0.1).item(), "No motion after reset"
        torch.cuda.synchronize()
        print(json.dumps({
            "num_envs": args.num_envs, "steps": 390, "tensor_device": str(roots.device),
            "gpu_physx": bool(actual.physx.use_gpu),
            "gpu_pipeline": bool(actual.use_gpu_pipeline),
            "measured_steps": 360, "elapsed_seconds": elapsed,
            "actor_steps_per_second": 360 * args.num_envs / elapsed,
        }), flush=True)
    finally:
        gym.destroy_sim(sim)
    print(f"PASS: Isaac Gym GPU PhysX + GPU pipeline, {args.num_envs} envs, 390 steps, contacts and reset",
          flush=True)


if __name__ == "__main__":
    main()
