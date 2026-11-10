from typing import Optional, Tuple
import numpy as np

def convert_heightfield_to_trimesh(height_field_raw: np.ndarray,
                                   horizontal_scale: float, vertical_scale: float,
                                   slope_threshold: Optional[float] = ...) -> Tuple[np.ndarray, np.ndarray]: ...


class SubTerrain:
    height_field_raw: np.ndarray

    def __init__(
        self, terrain_name: str = ..., width: int = ...,
        length: int = ..., vertical_scale: float = ...,
        horizontal_scale: float = ...,
    ) -> None: ...

def discrete_obstacles_terrain(
    terrain: SubTerrain, max_height: float,
    min_size: float, max_size: float, num_rects: int,
    platform_size: float = ...,
) -> SubTerrain: ...