"""Script chạy ma trận thực nghiệm Tầng 1 so sánh hai thuật toán thay thế cache FIFO và LRU.

Tổng quan nội dung file:
- Hằng số cấu hình ma trận thực nghiệm: 2 thuật toán x 4 dung lượng x 33 file .trace = 264 cấu hình.
- Lớp dữ liệu TraceSpec và hàm build_trace_specs(): tạo danh sách siêu dữ liệu cho 33 file .trace.
- Hàm run_single_configuration(): chạy warm-up và lặp đo thời gian mô phỏng cho 1 cấu hình cụ thể.
- Hàm run_benchmark(): nạp dữ liệu, chạy toàn bộ 264 cấu hình và xuất kết quả ra file CSV.
- Hàm main(): gọi benchmark, gom nhóm tính trung bình/độ lệch chuẩn và in bảng tóm tắt cho chuỗi 100.000 truy cập.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import statistics
import time
from typing import Type

import pandas as pd

from src.base_cache import BaseCache
from src.fifo_cache import FIFOCache
from src.lru_cache import LRUCache
from src.trace_generator import TraceGenerator

# --- HẰNG SỐ CẤU HÌNH THỰC NGHIỆM ---
# Ánh xạ tên thuật toán sang lớp cài đặt tương ứng (đều kế thừa từ BaseCache)
ALGORITHMS: dict[str, Type[BaseCache]] = {
    "FIFO": FIFOCache,
    "LRU": LRUCache,
}
# 4 mức dung lượng cache cần khảo sát (số phần tử tối đa lưu trong cache)
CAPACITIES: tuple[int, ...] = (10, 50, 100, 500)
# 3 độ dài chuỗi truy cập: nhãn ngắn (dùng trong tên file) -> số lượt truy cập thực tế
LENGTHS: dict[str, int] = {
    "10k": 10_000,
    "50k": 50_000,
    "100k": 100_000,
}
# 5 hạt giống ngẫu nhiên (seed) cho các phân phối ngẫu nhiên (uniform, zipfian) để lấy trung bình khách quan
SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)

# Danh sách tên cột xuất ra file CSV kết quả:
# - Cấu hình: algorithm, distribution, length, capacity, seed
# - Chỉ số cache: hits (trúng), misses (trượt), hit_ratio (tỷ lệ trúng), evictions (số lần đẩy phần tử)
# - Chỉ số hiệu năng: sim_time_ms (thời gian mô phỏng trung bình, ms), avg_latency_us (độ trễ trung bình mỗi truy cập, µs)
CSV_FIELDNAMES: tuple[str, ...] = (
    "algorithm",
    "distribution",
    "length",
    "capacity",
    "seed",
    "hits",
    "misses",
    "hit_ratio",
    "evictions",
    "sim_time_ms",
    "avg_latency_us",
)


@dataclass(frozen=True)
class TraceSpec:
    """Mô tả siêu dữ liệu bất biến (frozen=True) của một file .trace phục vụ thực nghiệm Tầng 1.

    Các thuộc tính:
    - distribution: loại phân phối truy cập ('uniform', 'zipfian' hoặc 'sequential').
    - length_label: nhãn độ dài dùng để ghép tên file ('10k', '50k', '100k').
    - length: số lượng khóa truy cập trong chuỗi (10_000, 50_000, 100_000).
    - seed: giá trị seed sinh ngẫu nhiên; là None đối với 'sequential' vì chuỗi tuần tự là tất định.
    - filepath: đường dẫn đầy đủ tới file .trace trên đĩa.
    """

    distribution: str
    length_label: str
    length: int
    seed: int | None
    filepath: Path


def build_trace_specs(traces_dir: Path = Path("traces")) -> list[TraceSpec]:
    """Liệt kê toàn bộ 33 cấu hình file .trace cho Uniform, Zipfian và Sequential.

    Cách tính số lượng 33 file:
    - Với mỗi độ dài (3 mức: 10k, 50k, 100k):
      + uniform: 5 seed -> 5 file
      + zipfian: 5 seed -> 5 file
      + sequential: không cần seed -> 1 file
    => Tổng cộng: 3 x (5 + 5 + 1) = 33 file .trace.
    """
    specs: list[TraceSpec] = []
    for label, length in LENGTHS.items():
        # Sinh 10 cấu hình ngẫu nhiên (5 uniform + 5 zipfian) theo mẫu tên: <dist>_<label>_seed<seed>.trace
        for dist in ("uniform", "zipfian"):
            for seed in SEEDS:
                specs.append(
                    TraceSpec(
                        distribution=dist,
                        length_label=label,
                        length=length,
                        seed=seed,
                        filepath=traces_dir / f"{dist}_{label}_seed{seed}.trace",
                    )
                )
        # Sinh 1 cấu hình tuần tự (không có seed) theo mẫu tên: sequential_<label>.trace
        specs.append(
            TraceSpec(
                distribution="sequential",
                length_label=label,
                length=length,
                seed=None,
                filepath=traces_dir / f"sequential_{label}.trace",
            )
        )
    return specs


def run_single_configuration(
    cache_cls: Type[BaseCache],
    capacity: int,
    trace: list[int],
    warmup_runs: int = 1,
    repeat_runs: int = 5,
) -> dict[str, int | float]:
    """Chạy warm-up và lặp đo thời gian mô phỏng cho một cấu hình (thuật toán, dung lượng, chuỗi).

    Tham số:
    - cache_cls: lớp thuật toán cache cần đo (FIFOCache hoặc LRUCache).
    - capacity: dung lượng tối đa của cache.
    - trace: danh sách khóa truy cập đã được nạp sẵn vào RAM.
    - warmup_runs: số lần chạy làm nóng (không bấm giờ) để ổn định hệ thống trước khi đo.
    - repeat_runs: số lần lặp đo chính thức để lấy thời gian chạy trung bình.

    Trả về dictionary chứa: hits, misses, hit_ratio, evictions, sim_time_ms, avg_latency_us.
    """
    # Kiểm tra tính hợp lệ của tham số lặp trước khi chạy
    if warmup_runs < 0 or repeat_runs <= 0:
        raise ValueError("warmup_runs must be >= 0 and repeat_runs must be > 0.")

    # Bước 1: Chạy làm nóng (warm-up) nhằm ổn định bộ đệm CPU / trình thông dịch Python;
    # kết quả và thời gian của các lượt này bị bỏ qua, không đưa vào thống kê.
    for _ in range(warmup_runs):
        warmup_cache = cache_cls(capacity)
        for key in trace:
            warmup_cache.access(key)

    # Bước 2: Chạy đo chính thức repeat_runs lần bằng đồng hồ độ phân giải cao time.perf_counter()
    elapsed_ms_list: list[float] = []
    final_stats = None
    for _ in range(repeat_runs):
        # Khởi tạo đối tượng cache mới ở mỗi lần lặp để trạng thái luôn sạch
        cache = cache_cls(capacity)
        start = time.perf_counter()
        for key in trace:
            cache.access(key)
        # Quy đổi thời gian chạy từ giây sang mili-giây (ms)
        elapsed_ms_list.append((time.perf_counter() - start) * 1000.0)
        # Vì FIFO và LRU đều là thuật toán tất định, hits/misses/evictions giống hệt nhau ở mọi lần chạy
        final_stats = cache.get_stats()

    assert final_stats is not None
    # Tính thời gian mô phỏng trung bình (ms) qua các lần lặp
    mean_sim_time_ms = statistics.mean(elapsed_ms_list)
    # Quy đổi sang micro-giây (x1000) rồi chia cho số lượt truy cập để ra độ trễ trung bình mỗi truy cập (µs)
    avg_latency_us = (mean_sim_time_ms * 1000.0) / len(trace)

    # Làm tròn các chỉ số số thực đến 4 chữ số thập phân để bảng CSV gọn gàng, dễ đọc
    return {
        "hits": final_stats.hits,
        "misses": final_stats.misses,
        "hit_ratio": round(final_stats.hit_ratio, 4),
        "evictions": final_stats.evictions,
        "sim_time_ms": round(mean_sim_time_ms, 4),
        "avg_latency_us": round(avg_latency_us, 4),
    }


def run_benchmark(
    traces_dir: Path = Path("traces"),
    output_csv: Path = Path("data/benchmark_tier1_results.csv"),
    warmup_runs: int = 1,
    repeat_runs: int = 5,
) -> pd.DataFrame:
    """Chạy toàn bộ ma trận thực nghiệm Tầng 1 và lưu kết quả ra file CSV.

    Quy trình thực hiện:
    1. Lấy danh sách 33 TraceSpec từ thư mục traces_dir.
    2. Với từng file .trace: kiểm tra tồn tại -> nạp dữ liệu vào RAM 1 lần.
    3. Chạy qua mọi cặp (thuật toán, dung lượng) và gom kết quả vào list rows (tổng 264 dòng).
    4. Tạo thư mục đích (nếu chưa có), ghi file CSV mã hóa UTF-8 và trả về pandas DataFrame.
    """
    specs = build_trace_specs(traces_dir)
    rows: list[dict[str, object]] = []

    for spec in specs:
        if not spec.filepath.exists():
            raise FileNotFoundError(f"Missing trace file: {spec.filepath}")

        # Nạp toàn bộ chuỗi vào RAM một lần trước khi bấm giờ các thuật toán
        # (đảm bảo thời gian đọc file từ ổ đĩa I/O không bị cộng nhầm vào thời gian chạy thuật toán)
        trace = TraceGenerator.load_trace(spec.filepath)

        for algo_name, cache_cls in ALGORITHMS.items():
            for capacity in CAPACITIES:
                metrics = run_single_configuration(
                    cache_cls=cache_cls,
                    capacity=capacity,
                    trace=trace,
                    warmup_runs=warmup_runs,
                    repeat_runs=repeat_runs,
                )
                # Gộp thông tin cấu hình với các chỉ số đo được thành 1 dòng CSV
                # (seed để chuỗi rỗng "" nếu là dữ liệu sequential không dùng seed)
                rows.append(
                    {
                        "algorithm": algo_name,
                        "distribution": spec.distribution,
                        "length": spec.length,
                        "capacity": capacity,
                        "seed": "" if spec.seed is None else spec.seed,
                        **metrics,
                    }
                )

    # Đảm bảo thư mục cha của file đầu ra đã tồn tại trước khi mở file ghi
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    # dùng newline="" để module csv trên Windows không tự chèn thêm dòng trống giữa các bản ghi
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    return pd.DataFrame(rows)


def main() -> None:
    """Điểm vào chính của script: chạy benchmark Tầng 1, xuất CSV và in bảng tóm tắt chuỗi 100.000 truy cập."""
    output_csv = Path("data/benchmark_tier1_results.csv")
    df = run_benchmark(output_csv=output_csv)

    # Gom nhóm theo (phân phối, độ dài, dung lượng, thuật toán) để tổng hợp qua các seed:
    # - hit_ratio_mean / hit_ratio_std: trung bình và độ lệch chuẩn của tỷ lệ trúng cache
    # - evictions_mean: số lần đẩy phần tử trung bình
    # - sim_time_ms_mean: thời gian mô phỏng trung bình (ms)
    # Dùng fillna(0.0) vì phân phối sequential chỉ có 1 file nên pandas trả độ lệch chuẩn std = NaN
    summary = (
        df.groupby(["distribution", "length", "capacity", "algorithm"], as_index=False)
        .agg(
            hit_ratio_mean=("hit_ratio", "mean"),
            hit_ratio_std=("hit_ratio", "std"),
            evictions_mean=("evictions", "mean"),
            sim_time_ms_mean=("sim_time_ms", "mean"),
        )
        .fillna(0.0)
    )
    print(f"Saved {len(df)} rows to '{output_csv}'.")
    # Chỉ lọc và in ra bảng tóm tắt cho trường hợp chuỗi dài nhất (100.000 truy cập) để dễ quan sát nhanh
    print("\nSummary (length = 100,000):")
    print(summary[summary["length"] == 100_000].to_string(index=False))


if __name__ == "__main__":
    main()
