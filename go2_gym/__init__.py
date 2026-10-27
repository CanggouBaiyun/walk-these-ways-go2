"""Go2 simulation environments and robot interfaces."""

from pathlib import Path


GO2_GYM_ROOT_DIR = Path(__file__).resolve().parent.parent
GO2_GYM_ENVS_DIR = GO2_GYM_ROOT_DIR / "go2_gym" / "envs"
RESOURCES_DIR = GO2_GYM_ROOT_DIR / "resources"
