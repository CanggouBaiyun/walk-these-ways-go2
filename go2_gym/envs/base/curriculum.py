import numpy as np

class RewardThresholdCurriculum:
    def __init__(self, seed, ranges):
        self.rng = np.random.RandomState(seed)
        self.keys = tuple(ranges)

        self.lower = np.array(
            [ranges[key][0] for key in self.keys],
            dtype=np.float64,
        )
        self.upper = np.array(
            [ranges[key][1] for key in self.keys],
            dtype=np.float64,
        )
        counts = np.array(
            [ranges[key][2] for key in self.keys],
            dtype=np.int64,
        )

        if (
            np.any(self.upper < self.lower) or np.any(counts < 1)
        ):
            raise ValueError("Invalid curriculum grid ranges")

        self.bin_width = (self.upper - self.lower) / counts

        axes = [np.linspace(low + width / 2.0, high - width / 2.0, count)
            for low, high, count, width in zip(
                self.lower, self.upper, counts, self.bin_width
            )
        ]

        # 每行是完整命令区间的中心；固定命令允许零宽区间。
        mesh = np.meshgrid(*axes, indexing="ij")
        self.centers = np.stack(mesh, axis=-1).reshape(-1, len(self.keys))
        self.weights = np.zeros(len(self.centers), dtype=np.float64)

    def set_to(self, low, high, value=1.0):
        low = np.asarray(low, dtype=np.float64)
        high = np.asarray(high, dtype=np.float64)

        selected = ((self.centers >= low) & (self.centers <= high)).all(axis=1)

        if not selected.any():
            raise ValueError(
                "Initial region contains no curriculum bins"
            )

        self.weights[selected] = value

    def sample(self, batch_size):
        total = self.weights.sum()
        if total <= 0.0:
            raise ValueError("Initialize curriculum weights before sampling")
        bin_ids = self.rng.choice(
            len(self.weights),
            size=batch_size,
            p=self.weights / total,
        )

        # 保持上游 RandomState 的抽样方向和逐样本调用顺序。
        half_width = self.bin_width / 2.0
        commands = np.stack([
            self.rng.uniform(center + half_width, center - half_width)
            for center in self.centers[bin_ids]
        ]) if batch_size else np.empty((0, len(self.keys)))
        return commands, bin_ids

    def update(self, bin_ids, success, local_range):
        bin_ids = np.asarray(bin_ids, dtype=np.int64)
        success = np.asarray(success, dtype=bool)
        radius = np.asarray(
            local_range, dtype=np.float64
        )

        successful_bins = bin_ids[success]
        if successful_bins.size == 0:
            return

        # 成功区间自身增加权重。
        self.weights[successful_bins] = np.minimum(
            self.weights[successful_bins] + 0.2,
            1.0,
        )

        # 每次成功也提高邻近区间的权重。
        for bin_id in successful_bins:
            nearby = (
                np.abs(self.centers - self.centers[bin_id]) <= radius).all(axis=1)

            self.weights[nearby] = np.minimum(
                self.weights[nearby] + 0.2,
                1.0,
            )

    def state_dict(self):
        return {
            "weights": self.weights.copy(),
            "rng_state": self.rng.get_state(),
        }

    def load_state_dict(self, state):
        weights = np.asarray(
            state["weights"], dtype=self.weights.dtype
        )

        if weights.shape != self.weights.shape:
            raise ValueError("Curriculum grid shape mismatch")
        if not np.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("Invalid curriculum weights")

        self.weights[:] = weights
        self.rng.set_state(state["rng_state"])
