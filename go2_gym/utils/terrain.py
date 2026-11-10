import numpy as np
from isaacgym import terrain_utils

class Terrain:
    def __init__(self, cfg):
        self.cfg = cfg

        #每个地形块在高度图中占多少个像素
        self.length_pixels = int(cfg.terrain_length / cfg.terrain_horizontal_scale)
        self.width_pixels = int(cfg.terrain_width / cfg.terrain_horizontal_scale)

        #整张地图的高度图，先保持当前的平地
        self.height_field_raw = np.zeros(
            (
                cfg.terrain_num_rows * self.length_pixels,
                cfg.terrain_num_cols * self.width_pixels,
            ),
            dtype=np.int16,
        )

        if cfg.terrain_type == "platforms":
            self._make_platforms()
        elif cfg.terrain_type != "flat":
            raise ValueError(f"Unknown terrain type: {cfg.terrain_type}")

        self.vertices, self.triangles = (
            terrain_utils.convert_heightfield_to_trimesh(
                self.height_field_raw,
                cfg.terrain_horizontal_scale,
                cfg.terrain_vertical_scale,
                slope_threshold=0.75,
            )
        )

    def _make_platforms(self):
        cfg = self.cfg

        # 障碍边长为1~2m， 中央预留3米平坦出生区
        # 障碍边长为1～2米，中央预留3米平坦出生区。
        if min(cfg.terrain_length, cfg.terrain_width) < 5.0:
            raise ValueError(
                "Platform terrain requires tiles of at least 5 x 5 m"
            )
        if not 0.0 < cfg.terrain_max_platform_height <= 0.5:
            raise ValueError(
                "Platform height must be in (0, 0.5] m"
            )

        for row in range(cfg.terrain_num_rows):
            for col in range(cfg.terrain_num_cols):
                tile = terrain_utils.SubTerrain(
                    terrain_name="platforms",
                    width=self.length_pixels,
                    length=self.width_pixels,
                    vertical_scale=cfg.terrain_vertical_scale,
                    horizontal_scale=cfg.terrain_horizontal_scale,
                )

                terrain_utils.discrete_obstacles_terrain(
                    tile,
                    max_height=cfg.terrain_max_platform_height,
                    min_size=1.0,
                    max_size=2.0,
                    num_rects=20,
                    platform_size=3.0,
                )

                x0 = row * self.length_pixels
                y0 = col * self.width_pixels

                self.height_field_raw[
                    x0:x0 + self.length_pixels,
                    y0:y0 + self.width_pixels,
                ] = tile.height_field_raw
