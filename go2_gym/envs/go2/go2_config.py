"""Model location and canonical SDK2 joint order for the Go2."""

from go2_gym import RESOURCES_DIR


SDK_LEG_ORDER = ("FR", "FL", "RR", "RL")
SDK_JOINT_NAMES = tuple(
    f"{leg}_{joint}_joint"
    for leg in SDK_LEG_ORDER
    for joint in ("hip", "thigh", "calf")
)
DEFAULT_MODEL_PATH = RESOURCES_DIR / "robots" / "go2" / "mjcf" / "scene.xml"
ISAAC_MODEL_PATH = RESOURCES_DIR / "robots" / "go2" / "urdf" / "go2_primitives.urdf"

# Initial simulation test posture; these values are not a deployed controller.
DEFAULT_JOINT_POSITIONS = tuple(
    value for _leg in SDK_LEG_ORDER for value in (0.0, 0.8, -1.5)
)
