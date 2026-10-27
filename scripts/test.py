"""Validate the bundled Go2 MJCF and its SDK2 actuator mapping."""

import argparse
from pathlib import Path

from go2_gym.envs.go2.go2_config import DEFAULT_MODEL_PATH


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"Model file does not exist: {args.model}")

    import mujoco

    from go2_gym.utils.model_inspection import inspect_model

    model = mujoco.MjModel.from_xml_path(str(args.model.resolve()))
    mappings = inspect_model(model)
    print(f"model: {args.model.resolve()}")
    print(f"mujoco={mujoco.__version__}")
    print(f"nq={model.nq}, nv={model.nv}, nu={model.nu}, dt={model.opt.timestep:g} s")
    print("SDK  joint                 qpos  qvel  actuator")
    for mapping in mappings:
        print(
            f"{mapping.sdk_index:>3}  {mapping.name:<20} {mapping.qpos_index:>4} "
            f"{mapping.qvel_index:>5} {mapping.actuator_index:>9}"
        )
    print("PASS: 12 SDK joints map one-to-one to 12 MuJoCo actuators")


if __name__ == "__main__":
    main()
