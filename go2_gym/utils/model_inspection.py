"""Validate the Go2 model and resolve SDK2 joints by name."""

from dataclasses import dataclass
from typing import Tuple

import mujoco

from go2_gym.envs.go2.go2_config import SDK_JOINT_NAMES


@dataclass(frozen=True)
class JointMapping:
    sdk_index: int
    name: str
    qpos_index: int
    qvel_index: int
    actuator_index: int


def inspect_model(model: mujoco.MjModel) -> Tuple[JointMapping, ...]:
    """Return mappings in SDK2 order, rejecting incomplete transmissions."""
    if (model.nq, model.nv, model.nu) != (19, 18, 12):
        raise ValueError(f"Unexpected Go2 dimensions: {(model.nq, model.nv, model.nu)}")
    if model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("Expected one free base joint first")

    joint_names = [model.joint(i).name for i in range(1, model.njnt)]
    if len(joint_names) != 12 or set(joint_names) != set(SDK_JOINT_NAMES):
        raise ValueError(f"Unexpected joint names: {joint_names}")

    mappings = []
    for sdk_index, name in enumerate(SDK_JOINT_NAMES):
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        actuator_ids = [
            i
            for i in range(model.nu)
            if model.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT
            and model.actuator_trnid[i, 0] == joint_id
        ]
        if len(actuator_ids) != 1:
            raise ValueError(f"Expected one joint actuator for {name}: {actuator_ids}")
        mappings.append(
            JointMapping(
                sdk_index=sdk_index,
                name=name,
                qpos_index=int(model.jnt_qposadr[joint_id]),
                qvel_index=int(model.jnt_dofadr[joint_id]),
                actuator_index=actuator_ids[0],
            )
        )

    if len({mapping.actuator_index for mapping in mappings}) != 12:
        raise ValueError("Two SDK joints map to the same actuator")
    return tuple(mappings)
