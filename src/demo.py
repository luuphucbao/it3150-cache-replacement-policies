"""Chương trình dòng lệnh (CLI) mô phỏng và so sánh các chính sách thay thế bộ nhớ đệm.

Tổng quan nội dung file:
- Hằng số cấu hình: ánh xạ tên thuật toán (fifo, lru, lfu) -> lớp cache, màu vẽ, phân bố hỗ trợ
  và thư mục đầu ra mặc định DEFAULT_OUTPUT_DIR = 'demo_results'.
- DemoResult (dataclass): lưu kết quả đo của một thuật toán trong phiên chạy demo.
- build_parser() & validate_args(): định nghĩa và kiểm tra tham số dòng lệnh CLI.
- evaluate_algorithm() & run_demo(): chạy warm-up, lặp đo thời gian thuần (track_time=False)
  và tách Hit Ratio pha 1 / pha 2 nếu phân bố là locality_shift.
- format_results_table() & plot_demo_results(): in bảng kết quả terminal và xuất biểu đồ PNG.
- resolve_plot_path(): đảm bảo file output mặc định được lưu gọn trong thư mục demo_results/.
- main(): điểm vào chính khi chạy bằng lệnh `python -m src.demo ...`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import statistics
import time
from typing import Sequence, Type

import matplotlib.pyplot as plt
import numpy as np

from src.base_cache import BaseCache
from src.benchmark_tier2 import compute_windowed_hit_ratio
from src.fifo_cache import FIFOCache
from src.lfu_cache import LFUCache
from src.lru_cache import LRUCache
from src.trace_generator import TraceGenerator

# --- HẰNG SỐ CẤU HÌNH CHƯƠNG TRÌNH DEMO ---
# Ánh xạ tên thuật toán viết thường (nhận từ CLI) sang lớp cài đặt tương ứng (kế thừa BaseCache)
ALGO_REGISTRY: dict[str, Type[BaseCache]] = {
    "fifo": FIFOCache,
    "lru": LRUCache,
    "lfu": LFUCache,
}
# Tên hiển thị in hoa trong bảng kết quả và trên biểu đồ
ALGO_LABELS: dict[str, str] = {
    "fifo": "FIFO",
    "lru": "LRU",
    "lfu": "LFU",
}
# Bảng màu đồng bộ 100% với các biểu đồ Tầng 1, Tầng 2 và slide báo cáo
ALGO_COLORS: dict[str, str] = {
    "FIFO": "#1f77b4",
    "LRU": "#d62728",
    "LFU": "#2ca02c",
}
# Danh sách 4 kiểu phân bố luồng truy cập được hỗ trợ qua cờ --dist
DISTRIBUTIONS: tuple[str, ...] = (
    "uniform",
    "zipfian",
    "sequential",
    "locality_shift",
)
# Thư mục mặc định lưu toàn bộ file đầu ra (ảnh biểu đồ) của demo.py
DEFAULT_OUTPUT_DIR: Path = Path("demo_results")


@dataclass(frozen=True)
class DemoResult:
    """Lưu trữ bất biến (frozen=True) kết quả mô phỏng của một thuật toán trong phiên chạy demo.

    Các thuộc tính:
    - algorithm, capacity, distribution, length: thông tin cấu hình lần chạy.
    - hits, misses, hit_ratio (%), evictions: chỉ số hiệu quả bộ nhớ đệm.
    - sim_time_ms: thời gian mô phỏng trung bình (ms) qua `repeat` lần đo.
    - avg_latency_us: độ trễ xử lý trung bình mỗi truy cập (µs/op).
    - phase1_hit_ratio / phase2_hit_ratio: tỷ lệ trúng nửa đầu / nửa sau (chỉ tính cho locality_shift).
    """

    algorithm: str
    capacity: int
    distribution: str
    length: int
    hits: int
    misses: int
    hit_ratio: float
    evictions: int
    sim_time_ms: float
    avg_latency_us: float
    phase1_hit_ratio: float | None = None
    phase2_hit_ratio: float | None = None


def build_parser() -> argparse.ArgumentParser:
    """Khởi tạo bộ phân tích tham số dòng lệnh cho `python -m src.demo`.

    Các cờ chính:
    - --algo: chọn 'fifo', 'lru', 'lfu' hoặc 'all' (mặc định: all).
    - -c / --capacity: dung lượng cache C (> 0, mặc định: 100).
    - -d / --dist: kiểu phân bố ('uniform', 'zipfian', 'sequential', 'locality_shift').
    - -n / --length: số lượt truy cập trong chuỗi (> 0, mặc định: 50_000).
    - --num-keys: kích thước không gian khóa N (> 0, mặc định: 1_000).
    - --alpha: hệ số lệch Zipfian (> 0, mặc định: 1.05).
    - --seed: hạt giống PRNG để tái lập chuỗi truy cập (mặc định: 0).
    - --repeat: số lần lặp đo thời gian lấy trung bình (> 0, mặc định: 3).
    - --output-dir: thư mục chứa ảnh xuất ra (mặc định: demo_results).
    - --plot: tên/đường dẫn ảnh PNG nếu muốn xuất biểu đồ so sánh.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Mô phỏng và so sánh hiệu năng các thuật toán thay thế bộ nhớ đệm "
            "(FIFO, LRU, LFU) trên nhiều kiểu phân bố truy cập."
        )
    )
    parser.add_argument(
        "--algo",
        choices=("fifo", "lru", "lfu", "all"),
        default="all",
        help="Thuật toán muốn chạy (mặc định: all - so sánh cả 3 thuật toán).",
    )
    parser.add_argument(
        "-c",
        "--capacity",
        type=int,
        default=100,
        help="Dung lượng tối đa của cache (mặc định: 100).",
    )
    parser.add_argument(
        "-d",
        "--dist",
        choices=DISTRIBUTIONS,
        default="zipfian",
        help="Kiểu phân bố luồng truy cập (mặc định: zipfian).",
    )
    parser.add_argument(
        "-n",
        "--length",
        type=int,
        default=50_000,
        help="Số lượt truy cập trong chuỗi mô phỏng (mặc định: 50000).",
    )
    parser.add_argument(
        "--num-keys",
        type=int,
        default=1_000,
        help="Kích thước không gian khóa N (mặc định: 1000).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=1.05,
        help="Tham số Zipfian alpha > 0 (dùng cho zipfian và locality_shift; mặc định: 1.05).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed ngẫu nhiên để đảm bảo tính tái lặp (mặc định: 0).",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=3,
        help="Số lần lặp đo thời gian lấy trung bình (mặc định: 3).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Thư mục lưu file output của demo (mặc định: demo_results).",
    )
    parser.add_argument(
        "--plot",
        type=Path,
        default=None,
        help=(
            "Tên file hoặc đường dẫn ảnh (.png) để lưu biểu đồ kết quả. "
            "Nếu truyền đường dẫn tương đối, file sẽ được đặt trong --output-dir (mặc định: demo_results)."
        ),
    )
    return parser


def validate_args(args: argparse.Namespace) -> None:
    """Kiểm tra tính hợp lệ của các tham số đầu vào; ném ValueError nếu vi phạm."""
    if args.capacity <= 0:
        raise ValueError("capacity phải là số nguyên dương (> 0).")
    if args.length <= 0:
        raise ValueError("length phải là số nguyên dương (> 0).")
    if args.num_keys <= 0:
        raise ValueError("num_keys phải là số nguyên dương (> 0).")
    # locality_shift chia không gian khóa thành 2 tập rời nhau nên cần ít nhất 2 khóa
    if args.dist == "locality_shift" and args.num_keys < 2:
        raise ValueError("num_keys phải >= 2 khi dùng phân bố locality_shift.")
    if args.alpha <= 0:
        raise ValueError("alpha phải lớn hơn 0.")
    if args.repeat <= 0:
        raise ValueError("repeat phải là số nguyên dương (> 0).")


def resolve_plot_path(plot_arg: Path, output_dir: Path = DEFAULT_OUTPUT_DIR) -> Path:
    """Chuẩn hóa đường dẫn lưu biểu đồ: ưu tiên đưa đường dẫn tương đối vào thư mục `output_dir`.

    3 trường hợp xử lý:
    1. Đường dẫn tuyệt đối (ví dụ khi test bằng tmp_path) -> giữ nguyên.
    2. Đường dẫn tương đối đã bắt đầu bằng tên `output_dir` (vd 'demo_results/a.png') -> giữ nguyên để tránh lặp thư mục.
    3. Đường dẫn tương đối khác (vd 'demo_locality_shift.png') -> ghép vào bên trong `output_dir`.
    """
    if plot_arg.is_absolute():
        return plot_arg
    if plot_arg.parts and plot_arg.parts[0] == output_dir.name:
        return plot_arg
    return output_dir / plot_arg


def evaluate_algorithm(
    algo_key: str,
    capacity: int,
    distribution: str,
    trace: list[int],
    repeat: int = 3,
) -> DemoResult:
    """Chạy một thuật toán trên chuỗi `trace` với `track_time=False` để đo hiệu năng thuần.

    Quy trình 3 bước:
    1. Warm-up 1 lượt (bỏ qua kết quả và thời gian) để ổn định CPU / trình thông dịch Python.
    2. Đo lặp `repeat` lượt bằng `time.perf_counter()`, lấy thời gian trung bình (ms) và độ trễ (µs/op);
       `hits/misses/evictions` được lấy từ lượt lặp cuối (do thuật toán cache là tất định).
    3. Nếu là `locality_shift`, chạy thêm 1 lượt không bấm giờ để tách riêng Hit Ratio Pha 1 và Pha 2.
    """
    cache_cls = ALGO_REGISTRY[algo_key]

    # 1 lượt warm-up để ổn định CPU / trình thông dịch Python trước khi bấm giờ (bỏ qua kết quả lượt này)
    warmup_cache = cache_cls(capacity, track_time=False)
    for key in trace:
        warmup_cache.access(key)

    elapsed_ms_list: list[float] = []
    final_stats = None
    for _ in range(repeat):
        cache = cache_cls(capacity, track_time=False)
        start = time.perf_counter()
        for key in trace:
            cache.access(key)
        elapsed_ms_list.append((time.perf_counter() - start) * 1000.0)
        final_stats = cache.get_stats()

    assert final_stats is not None
    mean_ms = statistics.mean(elapsed_ms_list)
    avg_latency_us = (mean_ms * 1000.0) / len(trace)

    # Với locality_shift, chạy riêng 1 lượt không bấm giờ để đo Hit Ratio tách pha 1 và pha 2
    phase1_ratio: float | None = None
    phase2_ratio: float | None = None
    if distribution == "locality_shift" and len(trace) >= 2:
        mid = len(trace) // 2
        phase_cache = cache_cls(capacity, track_time=False)
        p1_hits = sum(1 for key in trace[:mid] if phase_cache.access(key))
        p2_hits = sum(1 for key in trace[mid:] if phase_cache.access(key))
        phase1_ratio = round((p1_hits / mid) * 100.0, 2)
        phase2_ratio = round((p2_hits / (len(trace) - mid)) * 100.0, 2)

    return DemoResult(
        algorithm=ALGO_LABELS[algo_key],
        capacity=capacity,
        distribution=distribution,
        length=len(trace),
        hits=final_stats.hits,
        misses=final_stats.misses,
        hit_ratio=round(final_stats.hit_ratio, 2),
        evictions=final_stats.evictions,
        sim_time_ms=round(mean_ms, 2),
        avg_latency_us=round(avg_latency_us, 3),
        phase1_hit_ratio=phase1_ratio,
        phase2_hit_ratio=phase2_ratio,
    )


def run_demo(
    algo: str = "all",
    capacity: int = 100,
    distribution: str = "zipfian",
    length: int = 50_000,
    num_keys: int = 1_000,
    alpha: float = 1.05,
    seed: int = 0,
    repeat: int = 3,
) -> tuple[list[DemoResult], list[int]]:
    """Sinh chuỗi truy cập theo cấu hình và chạy đánh giá cho các thuật toán được chọn.

    Chuỗi `trace` chỉ được sinh đúng 1 lần theo `seed` rồi dùng chung cho mọi thuật toán được chọn,
    đảm bảo phép so sánh giữa FIFO, LRU và LFU hoàn toàn công bằng.
    """
    selected = ("fifo", "lru", "lfu") if algo == "all" else (algo,)
    generator = TraceGenerator(num_keys=num_keys, seed=seed)
    trace = generator.generate(distribution=distribution, length=length, alpha=alpha)

    results = [
        evaluate_algorithm(
            algo_key=key,
            capacity=capacity,
            distribution=distribution,
            trace=trace,
            repeat=repeat,
        )
        for key in selected
    ]
    return results, trace


def format_results_table(results: Sequence[DemoResult]) -> str:
    """Định dạng danh sách kết quả mô phỏng thành bảng ASCII dễ đọc trên terminal.

    - Tự động thêm cột `P1 / P2 (%)` khi có dữ liệu tách pha (phân bố `locality_shift`).
    - Tính độ rộng tối đa của từng cột; căn trái tên thuật toán và căn phải toàn bộ cột số.
    """
    if not results:
        return ""

    show_phases = any(r.phase1_hit_ratio is not None for r in results)
    headers = ["Thuật toán", "Hits", "Misses", "Hit Ratio (%)"]
    if show_phases:
        headers.append("P1 / P2 (%)")
    headers.extend(["Evictions", "Thời gian (ms)", "Độ trễ (us/op)"])

    rows: list[list[str]] = []
    for r in results:
        row = [
            r.algorithm,
            f"{r.hits:,}",
            f"{r.misses:,}",
            f"{r.hit_ratio:.2f}",
        ]
        if show_phases:
            p1 = f"{r.phase1_hit_ratio:.2f}" if r.phase1_hit_ratio is not None else "-"
            p2 = f"{r.phase2_hit_ratio:.2f}" if r.phase2_hit_ratio is not None else "-"
            row.append(f"{p1} / {p2}")
        row.extend(
            [
                f"{r.evictions:,}",
                f"{r.sim_time_ms:.2f}",
                f"{r.avg_latency_us:.3f}",
            ]
        )
        rows.append(row)

    widths = [
        max(len(headers[i]), *(len(row[i]) for row in rows))
        for i in range(len(headers))
    ]

    def fmt_row(items: Sequence[str]) -> str:
        cells = [items[0].ljust(widths[0])]
        cells.extend(items[i].rjust(widths[i]) for i in range(1, len(items)))
        return "| " + " | ".join(cells) + " |"

    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    lines = [sep, fmt_row(headers), sep]
    lines.extend(fmt_row(row) for row in rows)
    lines.append(sep)
    return "\n".join(lines)


def plot_demo_results(
    results: Sequence[DemoResult],
    trace: list[int],
    output_path: Path,
) -> Path:
    """Vẽ và lưu biểu đồ trực quan kết quả chạy demo ra file ảnh PNG.

    Bố cục biểu đồ:
    - Biểu đồ 1: cột so sánh Hit Ratio (%).
    - Biểu đồ 2: cột so sánh độ trễ xử lý thuần (µs/op).
    - Biểu đồ 3 (chỉ vẽ khi `dist == 'locality_shift'` và `length >= 20`):
      đường Hit Ratio theo cửa sổ trượt để trực quan hóa hiện tượng Cache Pollution của LFU.
    """
    if not results:
        raise ValueError("results must not be empty.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    dist = results[0].distribution
    capacity = results[0].capacity
    length = results[0].length
    algos = [r.algorithm for r in results]
    colors = [ALGO_COLORS[a] for a in algos]
    x = np.arange(len(algos))

    include_windowed = dist == "locality_shift" and length >= 20
    ncols = 3 if include_windowed else 2
    fig, axes = plt.subplots(1, ncols, figsize=(5.2 * ncols, 4.5), dpi=150)

    # Biểu đồ 1: Hit Ratio (%)
    hit_vals = [r.hit_ratio for r in results]
    bars1 = axes[0].bar(x, hit_vals, color=colors, width=0.52, alpha=0.9)
    for bar, val in zip(bars1, hit_vals):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.5,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    axes[0].set_title("So sánh Hit Ratio (%)", fontsize=11, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(algos)
    axes[0].set_ylabel("Hit Ratio (%)")
    axes[0].set_ylim(0, max(105.0, max(hit_vals) * 1.15))
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.4)

    # Biểu đồ 2: Độ trễ trung bình (us/op)
    lat_vals = [r.avg_latency_us for r in results]
    bars2 = axes[1].bar(x, lat_vals, color=colors, width=0.52, alpha=0.9)
    max_lat = max(max(lat_vals, default=0.0), 1e-6)
    for bar, val in zip(bars2, lat_vals):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            val + max_lat * 0.03,
            f"{val:.3f} us",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    axes[1].set_title("Độ trễ xử lý thuần (us/op)", fontsize=11, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(algos)
    axes[1].set_ylabel("Độ trễ (us/op)")
    axes[1].set_ylim(0, max_lat * 1.22)
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.4)

    # Biểu đồ 3 (tùy chọn cho Locality Shift): Hit Ratio theo cửa sổ trượt
    if include_windowed:
        window_size = max(1, length // 25)
        ax_win = axes[2]
        for r in results:
            algo_key = r.algorithm.lower()
            windows = compute_windowed_hit_ratio(
                cache_cls=ALGO_REGISTRY[algo_key],
                capacity=capacity,
                trace=trace,
                window_size=window_size,
            )
            xs = [pt[0] / 1000.0 for pt in windows]
            ys = [pt[1] for pt in windows]
            ax_win.plot(xs, ys, label=r.algorithm, color=ALGO_COLORS[r.algorithm], linewidth=1.8)
        ax_win.axvline(
            (length / 2) / 1000.0,
            color="#333333",
            linestyle=":",
            linewidth=1.5,
            label="Đổi pha",
        )
        ax_win.set_title("Hit Ratio theo cửa sổ (Locality Shift)", fontsize=11, fontweight="bold")
        ax_win.set_xlabel("Tiến trình (nghìn truy cập)")
        ax_win.set_ylabel("Hit Ratio (%)")
        ax_win.set_ylim(0, 102)
        ax_win.grid(True, linestyle="--", alpha=0.4)
        ax_win.legend(loc="lower left", fontsize=8.5)

    fig.suptitle(
        f"Demo chính sách thay thế bộ nhớ đệm | Phân bố: {dist} | C = {capacity} | N_req = {length:,}",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main(argv: Sequence[str] | None = None) -> int:
    """Điểm vào chính của chương trình CLI `src/demo.py`.

    Luồng thực thi:
    1. Phân tích và kiểm tra tính hợp lệ của tham số dòng lệnh.
    2. Chạy `run_demo()` sinh trace và đo các thuật toán được chọn.
    3. In thông tin cấu hình và bảng kết quả ra terminal.
    4. Nếu có truyền `--plot`, chuẩn hóa đường dẫn qua `resolve_plot_path()` và lưu ảnh PNG.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        validate_args(args)
    except ValueError as exc:
        parser.error(str(exc))

    results, trace = run_demo(
        algo=args.algo,
        capacity=args.capacity,
        distribution=args.dist,
        length=args.length,
        num_keys=args.num_keys,
        alpha=args.alpha,
        seed=args.seed,
        repeat=args.repeat,
    )

    print(
        f"=== DEMO CACHE REPLACEMENT ===\n"
        f"Phân bố: {args.dist} | Dung lượng C = {args.capacity} | "
        f"Độ dài = {args.length:,} | Không gian khóa N = {args.num_keys:,} | "
        f"Seed = {args.seed}"
        + (f" | alpha = {args.alpha}" if args.dist in ("zipfian", "locality_shift") else "")
    )
    print(format_results_table(results))

    if args.plot is not None:
        plot_path = resolve_plot_path(args.plot, args.output_dir)
        saved = plot_demo_results(results=results, trace=trace, output_path=plot_path)
        print(f"Đã lưu biểu đồ tại: {saved}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
