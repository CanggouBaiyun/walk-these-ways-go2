from typing import Optional, Tuple
import numpy as np

def convert_heightfield_to_trimesh(height_field_raw: np.ndarray,
                                   horizontal_scale: float, vertical_scale: float,
                                   slope_threshold: Optional[float] = ...) -> Tuple[np.ndarray, np.ndarray]: ...
