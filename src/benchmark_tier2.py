"""Script chạy thực nghiệm mở rộng Tầng 2 so sánh FIFO, LRU và LFU trên Zipfian tĩnh và Locality Shift.

Tổng quan nội dung file:
- Hằng số cấu hình: 3 thuật toán (FIFO, LRU, LFU) x 4 dung lượng (10, 50, 100, 500) x 2 kịch bản x 5 seed = 120 cấu hình.
- ensure_locality_shift_traces(): kiểm tra và tự sinh các file locality_shift nếu chưa tồn tại.
- run_single_configuration_pure(): đo benchmark thuần (track_time=False để bỏ overhead timer từng lượt truy cập)
  và đo thêm tỷ lệ trúng tách riêng cho pha 1 / pha 2 của chuỗi.
- compute_windowed_hit_ratio(): tính Hit Ratio theo cửa sổ trượt (window_size = 2.000) để thấy hiệu ứng Cache Pollution.
- run_tier2_benchmark(): chạy toàn bộ thực nghiệm và xuất 2 file CSV (tổng hợp + cửa sổ trượt).
- main(): thực thi benchmark và in bảng tóm tắt trung bình / độ lệch chuẩn theo từng kịch bản.
"""

from __future__ import annotations

import csv
from pathlib import Path
import statistics
import time
from typing import Type

import pandas as pd

from src.base_cache import BaseCache
from src.fifo_cache import FIFOCache
from src.lfu_cache import LFUCache
from src.lru_cache import LRUCache
from src.trace_generator import TraceGenerator

# --- HẰNG SỐ CẤU HÌNH THỰC NGHIỆM TẦNG 2 ---
ALGORITHMS: dict[str, Type[BaseCache]] = {
    "FIFO": FIFOCache,
    "LRU": LRUCache,
    "LFU": LFUCache,
}
CAPACITIES: tuple[int, ...] = (10, 50, 100, 500)
SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
TRACE_LENGTH: int = 100_000   # Chỉ khảo sát chuỗi dài 100.000 truy cập
ZIPF_ALPHA: float = 1.05
NUM_KEYS: int = 1_000
WINDOW_SIZE: int = 2_000      # Kích thước cửa sổ trượt để theo dõi diễn biến Hit Ratio theo thời gian
WINDOWED_CAPACITY: int = 100  # Dung lượng cache cố định khi vẽ biểu đồ cửa sổ trượt Locality Shift

# Tên cột file CSV kết quả tổng hợp (bổ sung phase1_hit_ratio và phase2_hit_ratio so với Tầng 1)
SUMMARY_FIELDNAMES: tuple[str, ...] = (
    "algorithm",
    "distribution",
    "length",
    "capacity",
    "seed",
    "hits",
    "misses",
    "hit_ratio",
    "phase1_hit_ratio",
    "phase2_hit_ratio",
    "evictions",
    "sim_time_ms",
    "avg_latency_us",
)

# Tên cột file CSV dữ liệu cửa sổ trượt trên kịch bản Locality Shift
WINDOWED_FIELDNAMES: tuple[str, ...] = (
    "algorithm",
    "capacity",
    "seed",
    "window_end",
    "window_hit_ratio",
)


def ensure_locality_shift_traces(
    traces_dir: Path = Path("traces"),
    seeds: tuple[int, ...] = SEEDS,
    length: int = TRACE_LENGTH,
    alpha: float = ZIPF_ALPHA,
    num_keys: int = NUM_KEYS,
) -> list[Path]:
    """Đảm bảo các file .trace cho kịch bản Locality Shift đã được sinh và lưu trên đĩa."""
    traces_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    length_label = f"{length // 1000}k" if length % 1000 == 0 else str(length)
    for seed in seeds:
        path = traces_dir / f"locality_shift_{length_label}_seed{seed}.trace"
        if not path.exists():
            gen = TraceGenerator(num_keys=num_keys, seed=seed)
            trace = gen.generate_locality_shift(length=length, alpha=alpha, shift_ratio=0.5)
            TraceGenerator.save_trace(trace, path)
        paths.append(path)
    return paths


def run_single_configuration_pure(
    cache_cls: Type[BaseCache],
    capacity: int,
    trace: list[int],
    warmup_runs: int = 1,
    repeat_runs: int = 5,
) -> dict[str, int | float]:
    """
    Chạy benchmark thuần (tắt timer từng bước trong BaseCache) để đo chính xác
    Hit Ratio, Evictions và độ trễ trung bình mỗi thao tác (us/op).
    """
    if warmup_runs < 0 or repeat_runs <= 0:
        raise ValueError("warmup_runs must be >= 0 and repeat_runs must be > 0.")

    for _ in range(warmup_runs):
        warmup_cache = cache_cls(capacity, track_time=False)
        for key in trace:
            warmup_cache.access(key)

    elapsed_ms_list: list[float] = []
    final_stats = None
    for _ in range(repeat_runs):
        cache = cache_cls(capacity, track_time=False)
        start = time.perf_counter()
        for key in trace:
            cache.access(key)
        elapsed_ms_list.append((time.perf_counter() - start) * 1000.0)
        final_stats = cache.get_stats()

    assert final_stats is not None
    mean_sim_time_ms = statistics.mean(elapsed_ms_list)
    avg_latency_us = (mean_sim_time_ms * 1000.0) / len(trace)

    # Một lượt riêng (không bấm giờ) để ghi nhận Hit Ratio của nửa đầu và nửa sau chuỗi
    # nhằm đánh giá định lượng mức độ thích nghi sau khi đổi tập khóa nóng
    mid = len(trace) // 2
    phase_cache = cache_cls(capacity, track_time=False)
    p1_hits = 0
    for key in trace[:mid]:
        if phase_cache.access(key):
            p1_hits += 1
    p2_hits = 0
    for key in trace[mid:]:
        if phase_cache.access(key):
            p2_hits += 1

    phase1_ratio = (p1_hits / mid) * 100.0 if mid > 0 else 0.0
    phase2_len = len(trace) - mid
    phase2_ratio = (p2_hits / phase2_len) * 100.0 if phase2_len > 0 else 0.0

    return {
        "hits": final_stats.hits,
        "misses": final_stats.misses,
        "hit_ratio": round(final_stats.hit_ratio, 4),
        "phase1_hit_ratio": round(phase1_ratio, 4),
        "phase2_hit_ratio": round(phase2_ratio, 4),
        "evictions": final_stats.evictions,
        "sim_time_ms": round(mean_sim_time_ms, 4),
        "avg_latency_us": round(avg_latency_us, 4),
    }


def compute_windowed_hit_ratio(
    cache_cls: Type[BaseCache],
    capacity: int,
    trace: list[int],
    window_size: int = WINDOW_SIZE,
) -> list[tuple[int, float]]:
    """Tính Hit Ratio (%) trên từng cửa sổ liên tiếp kích thước `window_size`."""
    if window_size <= 0:
        raise ValueError("window_size must be positive.")

    cache = cache_cls(capacity, track_time=False)
    results: list[tuple[int, float]] = []
    hits_in_window = 0
    count_in_window = 0

    for idx, key in enumerate(trace, start=1):
        if cache.access(key):
            hits_in_window += 1
        count_in_window += 1

        if count_in_window == window_size or idx == len(trace):
            ratio = (hits_in_window / count_in_window) * 100.0
            results.append((idx, round(ratio, 4)))
            hits_in_window = 0
            count_in_window = 0

    return results


def run_tier2_benchmark(
    traces_dir: Path = Path("traces"),
    output_csv: Path = Path("data/benchmark_tier2_results.csv"),
    windowed_csv: Path = Path("data/benchmark_tier2_windowed.csv"),
    capacities: tuple[int, ...] = CAPACITIES,
    seeds: tuple[int, ...] = SEEDS,
    length: int = TRACE_LENGTH,
    warmup_runs: int = 1,
    repeat_runs: int = 5,
    window_size: int = WINDOW_SIZE,
    windowed_capacity: int = WINDOWED_CAPACITY,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chạy toàn bộ thực nghiệm chuyên sâu Tầng 2 (FIFO vs LRU vs LFU) và lưu CSV."""
    ensure_locality_shift_traces(traces_dir=traces_dir, seeds=seeds, length=length)
    length_label = f"{length // 1000}k" if length % 1000 == 0 else str(length)

    summary_rows: list[dict[str, object]] = []
    windowed_rows: list[dict[str, object]] = []

    for dist in ("zipfian", "locality_shift"):
        for seed in seeds:
            filepath = traces_dir / f"{dist}_{length_label}_seed{seed}.trace"
            if not filepath.exists():
                raise FileNotFoundError(f"Missing trace file: {filepath}")

            trace = TraceGenerator.load_trace(filepath)

            for algo_name, cache_cls in ALGORITHMS.items():
                for capacity in capacities:
                    metrics = run_single_configuration_pure(
                        cache_cls=cache_cls,
                        capacity=capacity,
                        trace=trace,
                        warmup_runs=warmup_runs,
                        repeat_runs=repeat_runs,
                    )
                    summary_rows.append(
                        {
                            "algorithm": algo_name,
                            "distribution": dist,
                            "length": len(trace),
                            "capacity": capacity,
                            "seed": seed,
                            **metrics,
                        }
                    )

                # Với kịch bản Locality Shift, ghi thêm dữ liệu cửa sổ trượt tại dung lượng windowed_capacity
                if dist == "locality_shift":
                    windows = compute_windowed_hit_ratio(
                        cache_cls=cache_cls,
                        capacity=windowed_capacity,
                        trace=trace,
                        window_size=window_size,
                    )
                    for window_end, win_ratio in windows:
                        windowed_rows.append(
                            {
                                "algorithm": algo_name,
                                "capacity": windowed_capacity,
                                "seed": seed,
                                "window_end": window_end,
                                "window_hit_ratio": win_ratio,
                            }
                        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDNAMES)
        writer.writeheader()
        writer.writerows(summary_rows)

    windowed_csv.parent.mkdir(parents=True, exist_ok=True)
    with windowed_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=WINDOWED_FIELDNAMES)
        writer.writeheader()
        writer.writerows(windowed_rows)

    return pd.DataFrame(summary_rows), pd.DataFrame(windowed_rows)


def main() -> None:
    """Chạy benchmark Tầng 2 (tắt timer từng bước), lưu CSV tổng hợp/cửa sổ trượt và in tóm tắt."""
    output_csv = Path("data/benchmark_tier2_results.csv")
    windowed_csv = Path("data/benchmark_tier2_windowed.csv")
    df, win_df = run_tier2_benchmark(output_csv=output_csv, windowed_csv=windowed_csv)

    summary = (
        df.groupby(["distribution", "capacity", "algorithm"], as_index=False)
        .agg(
            hit_ratio_mean=("hit_ratio", "mean"),
            hit_ratio_std=("hit_ratio", "std"),
            p1_mean=("phase1_hit_ratio", "mean"),
            p2_mean=("phase2_hit_ratio", "mean"),
            evictions_mean=("evictions", "mean"),
            latency_us_mean=("avg_latency_us", "mean"),
        )
        .fillna(0.0)
    )
    print(f"Saved {len(df)} rows to '{output_csv}' and {len(win_df)} rows to '{windowed_csv}'.")
    print("\nTier 2 Summary (length = 100,000, track_time=False):")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
