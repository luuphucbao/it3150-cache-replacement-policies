"""Module sinh và lưu trữ các luồng truy cập bộ nhớ đệm (trace) cho thực nghiệm.

Tổng quan lớp TraceGenerator:
- generate_uniform(): phân bố đều trên [0, num_keys - 1].
- generate_zipfian(): phân bố Zipfian hữu hạn P(k) ~ 1 / k^alpha bằng phương pháp biến đổi ngược (CDF + searchsorted).
- generate_sequential(): truy cập tuần tự lặp vòng theo chu kỳ loop_size (kiểm tra trường hợp quét tuần tự).
- generate_locality_shift(): dịch chuyển đột ngột tập làm việc giữa pha 1 và pha 2 rời nhau hoàn toàn.
- generate(): hàm điều phối theo tên phân bố.
- save_trace() / load_trace(): đọc/ghi file .trace (mỗi dòng chứa 1 khóa nguyên).
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np


class TraceGenerator:
    """Bộ sinh luồng truy cập bộ nhớ đệm: Uniform, Zipfian, Sequential và Locality Shift."""

    def __init__(self, num_keys: int = 1000, seed: int | None = None) -> None:
        """Khởi tạo bộ sinh trace với không gian khóa `num_keys` và `seed` tái lặp."""
        if num_keys <= 0:
            raise ValueError("num_keys must be a positive integer.")
        self.num_keys = num_keys
        self.seed = seed
        self._rng = np.random.default_rng(seed)

    def generate_uniform(self, length: int) -> list[int]:
        """Sinh chuỗi truy cập phân bố đều trên [0, num_keys - 1]."""
        self._validate_length(length)
        return self._rng.integers(0, self.num_keys, size=length, dtype=np.int64).tolist()

    def generate_zipfian(self, length: int, alpha: float = 1.0) -> list[int]:
        """Sinh chuỗi truy cập theo phân bố Zipfian hữu hạn P(k) ~ 1 / k^alpha."""
        self._validate_length(length)
        if alpha <= 0:
            raise ValueError("alpha must be positive.")

        # Xây dựng hàm phân bố tích lũy chuẩn hóa (CDF) theo trọng số Zipf: P(k) ~ 1 / k^alpha
        ranks = np.arange(1, self.num_keys + 1, dtype=np.float64)
        weights = 1.0 / np.power(ranks, alpha)
        cdf = np.cumsum(weights)
        cdf /= cdf[-1]

        # Lấy mẫu ngẫu nhiên đều trong [0, 1) rồi tìm chỉ số khóa tương ứng bằng tìm kiếm nhị phân (inverse transform sampling)
        samples = self._rng.random(length)
        keys = np.searchsorted(cdf, samples, side="right")
        np.clip(keys, 0, self.num_keys - 1, out=keys)
        return keys.tolist()

    def generate_sequential(self, length: int, loop_size: int | None = None) -> list[int]:
        """Sinh chuỗi truy cập tuần tự lặp lại trên [0, loop_size - 1]."""
        self._validate_length(length)
        effective_loop = self.num_keys if loop_size is None else loop_size
        if not (1 <= effective_loop <= self.num_keys):
            raise ValueError("loop_size must be between 1 and num_keys.")

        return (np.arange(length, dtype=np.int64) % effective_loop).tolist()

    def generate_locality_shift(
        self,
        length: int,
        alpha: float = 1.05,
        shift_ratio: float = 0.5,
        working_set_size: int | None = None,
    ) -> list[int]:
        """
        Sinh chuỗi truy cập có dịch chuyển tập làm việc đột ngột (Locality Shift):
        - Pha 1: phân bố Zipfian(alpha) trên tập khóa [0, ws_size - 1].
        - Pha 2: phân bố Zipfian(alpha) trên tập khóa [ws_size, 2 * ws_size - 1] rời nhau hoàn toàn.
        """
        self._validate_length(length)
        if alpha <= 0:
            raise ValueError("alpha must be positive.")
        if not (0.0 < shift_ratio < 1.0):
            raise ValueError("shift_ratio must be strictly between 0 and 1.")
        if self.num_keys < 2:
            raise ValueError("num_keys must be at least 2 for locality_shift.")

        ws_size = self.num_keys // 2 if working_set_size is None else working_set_size
        if not (1 <= ws_size <= self.num_keys // 2):
            raise ValueError("working_set_size must be between 1 and num_keys // 2.")

        # Chia tổng chiều dài thành 2 pha theo tỷ lệ shift_ratio
        phase1_len = int(length * shift_ratio)
        phase2_len = length - phase1_len

        ranks = np.arange(1, ws_size + 1, dtype=np.float64)
        weights = 1.0 / np.power(ranks, alpha)
        cdf = np.cumsum(weights)
        cdf /= cdf[-1]

        # Pha 1: các khóa nằm trong [0, ws_size - 1]
        keys_p1 = np.searchsorted(cdf, self._rng.random(phase1_len), side="right")
        np.clip(keys_p1, 0, ws_size - 1, out=keys_p1)

        # Pha 2: dịch chuyển sang tập khóa rời nhau [ws_size, 2 * ws_size - 1] để kiểm tra khả năng thích nghi (Cache Pollution)
        keys_p2 = np.searchsorted(cdf, self._rng.random(phase2_len), side="right")
        np.clip(keys_p2, 0, ws_size - 1, out=keys_p2)
        keys_p2 = keys_p2 + ws_size

        return np.concatenate((keys_p1, keys_p2)).tolist()

    def generate(
        self,
        distribution: str,
        length: int,
        alpha: float = 1.0,
        loop_size: int | None = None,
        shift_ratio: float = 0.5,
        working_set_size: int | None = None,
    ) -> list[int]:
        """Sinh chuỗi truy cập theo tên phân bố ('uniform', 'zipfian', 'sequential', 'locality_shift')."""
        dist = distribution.strip().lower()
        if dist == "uniform":
            return self.generate_uniform(length)
        if dist == "zipfian":
            return self.generate_zipfian(length, alpha=alpha)
        if dist == "sequential":
            return self.generate_sequential(length, loop_size=loop_size)
        if dist == "locality_shift":
            return self.generate_locality_shift(
                length,
                alpha=alpha,
                shift_ratio=shift_ratio,
                working_set_size=working_set_size,
            )
        raise ValueError(f"Unsupported distribution: {distribution!r}")

    @staticmethod
    def save_trace(trace: Sequence[int], filepath: str | Path) -> Path:
        """Lưu chuỗi truy cập ra file .trace (mỗi dòng một khóa nguyên)."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            f.write("\n".join(map(str, trace)))
            if trace:
                f.write("\n")
        return path

    @staticmethod
    def load_trace(filepath: str | Path) -> list[int]:
        """Đọc chuỗi truy cập từ file .trace."""
        path = Path(filepath)
        with path.open("r", encoding="utf-8") as f:
            return [int(line) for line in f if line.strip()]

    @staticmethod
    def _validate_length(length: int) -> None:
        """Kiểm tra độ dài chuỗi truy cập phải là số nguyên dương."""
        if length <= 0:
            raise ValueError("length must be a positive integer.")
