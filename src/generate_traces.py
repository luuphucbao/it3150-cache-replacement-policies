"""Script sinh sẵn 33 file .trace chuẩn và vẽ biểu đồ phân bố tần suất khóa (Rank-Frequency).

Tổng quan nội dung file:
- Hằng số cấu hình: 3 độ dài (10k, 50k, 100k), 5 seed (0..4), không gian N = 1.000 khóa, hệ số Zipf alpha = 1.05.
- generate_all_traces(): sinh 33 file .trace vào thư mục traces/ (15 uniform + 15 zipfian + 3 sequential).
- plot_rank_frequency(): vẽ biểu đồ minh họa phân bố tần suất khóa trên tập 50.000 truy cập ra images/trace_distributions.png.
- main(): gọi lần lượt hai hàm trên.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.trace_generator import TraceGenerator

# --- HẰNG SỐ SINH DỮ LIỆU TẦNG 1 ---
LENGTHS = {
    "10k": 10_000,
    "50k": 50_000,
    "100k": 100_000,
}
SEEDS = [0, 1, 2, 3, 4]  # 5 hạt giống ngẫu nhiên cho uniform và zipfian để đảm bảo tái lặp
NUM_KEYS = 1000          # Không gian khóa gồm 1.000 khóa nguyên [0, 999]
ZIPF_ALPHA = 1.05        # Hệ số lệch của phân bố Zipfian (> 1 giúp tập khóa nóng rõ rệt)


def generate_all_traces(output_dir: Path = Path("traces")) -> None:
    """Sinh toàn bộ các file .trace cho 3 phân bố và 3 kích thước chuẩn."""
    output_dir.mkdir(parents=True, exist_ok=True)

    for label, length in LENGTHS.items():
        for seed in SEEDS:
            gen_u = TraceGenerator(num_keys=NUM_KEYS, seed=seed)
            uniform_trace = gen_u.generate_uniform(length)
            TraceGenerator.save_trace(
                uniform_trace, output_dir / f"uniform_{label}_seed{seed}.trace"
            )

            gen_z = TraceGenerator(num_keys=NUM_KEYS, seed=seed)
            zipf_trace = gen_z.generate_zipfian(length, alpha=ZIPF_ALPHA)
            TraceGenerator.save_trace(
                zipf_trace, output_dir / f"zipfian_{label}_seed{seed}.trace"
            )

        gen_s = TraceGenerator(num_keys=NUM_KEYS)
        seq_trace = gen_s.generate_sequential(length, loop_size=NUM_KEYS)
        TraceGenerator.save_trace(seq_trace, output_dir / f"sequential_{label}.trace")


def plot_rank_frequency(
    traces_dir: Path = Path("traces"),
    output_path: Path = Path("images/trace_distributions.png"),
) -> None:
    """Vẽ biểu đồ Rank-Frequency cho 3 phân bố trên tập 50.000 truy cập."""
    datasets = [
        ("Uniform (50k, seed=0)", traces_dir / "uniform_50k_seed0.trace", "#1f77b4"),
        (f"Zipfian (50k, alpha={ZIPF_ALPHA}, seed=0)", traces_dir / "zipfian_50k_seed0.trace", "#d62728"),
        ("Sequential (50k, K=1000)", traces_dir / "sequential_50k.trace", "#2ca02c"),
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=150)

    for ax, (title, filepath, color) in zip(axes, datasets):
        trace = TraceGenerator.load_trace(filepath)
        # Đếm tần suất xuất hiện của từng khóa và sắp xếp giảm dần theo thứ hạng (Rank)
        counts = Counter(trace)
        freqs = np.array(sorted(counts.values(), reverse=True), dtype=np.int64)
        ranks = np.arange(1, len(freqs) + 1)

        ax.plot(ranks, freqs, color=color, linewidth=1.6)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Thứ hạng khóa (Rank)")
        ax.set_ylabel("Tần suất xuất hiện")
        ax.grid(True, linestyle="--", alpha=0.4)

        # Với Zipfian, dùng trục log-log để quan sát trực quan quan hệ tuyến tính đặc trưng
        if "Zipfian" in title:
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("Thứ hạng khóa (Rank - log)")
            ax.set_ylabel("Tần suất xuất hiện (log)")

    fig.suptitle(
        "Biểu đồ phân bố tần suất khóa - N = 1.000 khóa",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Sinh toàn bộ bộ dữ liệu .trace Tầng 1 và vẽ biểu đồ Rank-Frequency."""
    generate_all_traces()
    plot_rank_frequency()
    print("Generated all 33 trace files in 'traces/' and plot in 'images/trace_distributions.png'.")


if __name__ == "__main__":
    main()
