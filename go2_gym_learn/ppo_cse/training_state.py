"""Save rollout-boundary state without changing PPO or environment stepping."""

import copy
import os
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch


def cpu_copy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, dict):
        return {key: cpu_copy(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_copy(item) for item in value)
    return copy.deepcopy(value)


def atomic_save(value, path):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(str(temporary), str(path))


def random_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_random_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def config_state(env):
    # Normalize tuples/lists to the same representation used by config.json.
    import json
    return json.loads(json.dumps(asdict(env.cfg)))


def _restore_buffer(target, source):
    if isinstance(source, torch.Tensor):
        if target.shape != source.shape or target.dtype != source.dtype:
            raise ValueError("Environment tensor shape/dtype changed during resume")
        target.copy_(source.to(target.device))
        return target
    if isinstance(source, np.ndarray):
        if target.shape != source.shape or target.dtype != source.dtype:
            raise ValueError("Environment array shape/dtype changed during resume")
        target[:] = source
        return target
    if isinstance(source, dict):
        if set(target) != set(source):
            raise ValueError("Environment buffer keys changed during resume")
        return {key: _restore_buffer(target[key], value) for key, value in source.items()}
    if isinstance(source, list):
        if len(target) != len(source):
            raise ValueError("Environment history length changed during resume")
        return [_restore_buffer(old, new) for old, new in zip(target, source)]
    raise TypeError("Unsupported environment buffer: " + type(source).__name__)


def capture_physics(env):
    if not hasattr(env, "gym"):
        return None
    bases = []
    for handle, actor in zip(env.env_handles, env.actor_handles):
        prop = env.gym.get_actor_rigid_body_properties(handle, actor)[env.base_body_index]
        bases.append([prop.mass, prop.com.x, prop.com.y, prop.com.z,
                      *[getattr(getattr(prop.inertia, axis), coordinate)
                        for axis in "xyz" for coordinate in "xyz"]])
    return np.asarray(bases, dtype=np.float64)


def capture_environment(adapter, physics):
    wrapped = adapter.env
    env = wrapped.env
    # Native root/DOF tensor views are copied back in place when restoring.
    buffers = {name: cpu_copy(value) for name, value in vars(env).items()
               if isinstance(value, (torch.Tensor, np.ndarray))
               and name not in ("height_field_raw", "dof_props", "nominal")}
    for name in ("lag_buffer", "episode_reward_sums", "reward_terms"):
        buffers[name] = cpu_copy(getattr(env, name))
    return {
        "buffers": buffers,
        "obs_history": cpu_copy(wrapped.obs_history),
        "physics_steps": env.physics_steps,
        "action_updates": env.action_updates,
        "base_properties": physics,
    }


@torch.no_grad()
def restore_environment(adapter, state):
    wrapped = adapter.env
    env = wrapped.env
    for name, value in state["buffers"].items():
        # reward_terms can be empty before the first step of a new process.
        if name == "reward_terms":
            env.reward_terms = {key: tensor.to(env.device) for key, tensor in value.items()}
        else:
            setattr(env, name, _restore_buffer(getattr(env, name), value))
    wrapped.obs_history.copy_(state["obs_history"].to(env.device))
    env.physics_steps = state["physics_steps"]
    env.action_updates = state["action_updates"]
    if state["base_properties"] is None:
        return

    from isaacgym import gymapi, gymtorch
    for index, (handle, actor) in enumerate(zip(env.env_handles, env.actor_handles)):
        shapes = env.gym.get_actor_rigid_shape_properties(handle, actor)
        friction, restitution = env.contact_materials_np[index]
        for prop in shapes:
            prop.friction, prop.restitution = float(friction), float(restitution)
        if not env.gym.set_actor_rigid_shape_properties(handle, actor, shapes):
            raise RuntimeError("Failed to restore contact materials")
        bodies = env.gym.get_actor_rigid_body_properties(handle, actor)
        saved = state["base_properties"][index]
        body = bodies[env.base_body_index]
        body.mass = float(saved[0])
        body.com = gymapi.Vec3(*saved[1:4].tolist())
        inertia = body.inertia
        for offset, axis in enumerate("xyz"):
            setattr(inertia, axis, gymapi.Vec3(*saved[4+3*offset:7+3*offset].tolist()))
        body.inertia = inertia
        if not env.gym.set_actor_rigid_body_properties(handle, actor, bodies, recomputeInertia=False):
            raise RuntimeError("Failed to restore randomized mass/inertia")
    env._randomize_gravity(env.gravity_offset.cpu().tolist())
    if not env.gym.set_actor_root_state_tensor(env.sim, gymtorch.unwrap_tensor(env.root_states)):
        raise RuntimeError("Failed to restore root states")
    if not env.gym.set_dof_state_tensor(env.sim, gymtorch.unwrap_tensor(env.dof_state.view(-1, 2))):
        raise RuntimeError("Failed to restore joint states")
    # Preview 4 does not expose PhysX's internal contact/solver caches.
