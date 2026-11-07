"""Go2 simulation environments and robot interfaces."""

from pathlib import Path


GO2_GYM_ROOT_DIR = Path(__file__).resolve().parent.parent
GO2_GYM_ENVS_DIR = GO2_GYM_ROOT_DIR / "go2_gym" / "envs"
RESOURCES_DIR = GO2_GYM_ROOT_DIR / "resources"

# 关节排列、命令课程和回合更新时序共同组成策略的输入/输出约定。
ENVIRONMENT_IMPLEMENTATION = "wtw-go2-native-v1"
