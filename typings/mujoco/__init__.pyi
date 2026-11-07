"""Native symbols used by the optional Go2 model-inspection tools."""
from typing import Any
import numpy as np

__version__: str

class MjOption:
    timestep: float

class MjModel:
    opt: MjOption
    nq: int
    nv: int
    nu: int
    njnt: int
    jnt_type: np.ndarray
    jnt_qposadr: np.ndarray
    jnt_dofadr: np.ndarray
    actuator_trntype: np.ndarray
    actuator_trnid: np.ndarray
    @staticmethod
    def from_xml_path(filename: str) -> MjModel: ...
    def joint(self, key: int) -> Any: ...

class mjtJoint:
    mjJNT_FREE: int

class mjtObj:
    mjOBJ_JOINT: int

class mjtTrn:
    mjTRN_JOINT: int

def mj_name2id(model: MjModel, type: int, name: str) -> int: ...
