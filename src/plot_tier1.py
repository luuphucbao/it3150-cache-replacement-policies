"""Script vẽ bộ 3 biểu đồ phân tích kết quả thực nghiệm Tầng 1 (FIFO vs LRU).

Tổng quan các biểu đồ được sinh ra (từ data/benchmark_tier1_results.csv):
1. plot_hit_ratio_vs_capacity() -> images/tier1_hit_ratio_vs_capacity.png
   So sánh Hit Ratio (mean ± std) theo dung lượng C = 10, 50, 100, 500 trên 3 phân bố ở độ dài 100k.
2. plot_hit_ratio_by_length() -> images/tier1_hit_ratio_by_length.png
   Minh họa ảnh hưởng của độ dài chuỗi (10k, 50k, 100k) tới Hit Ratio tại C = 500 (hiệu ứng Cold-Start).
3. plot_sim_time_comparison() -> images/tier1_sim_time_comparison.png
   Biểu đồ cột so sánh thời gian mô phỏng trung bình (ms) giữa FIFO và LRU theo độ dài chuỗi.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Cấu hình màu, kiểu đường và marker riêng cho từng thuật toán
# (FIFO nét đứt nhỏ hơn + zorder cao hơn để không bị đường LRU che khuất khi hai đường trùng nhau)
ALGO_STYLES = {
    "FIFO": {"color": "#1f77b4", "marker": "o", "linestyle": "--", "markersize": 4.8, "zorder": 4},
    "LRU": {"color": "#d62728", "marker": "s", "linestyle": "-", "markersize": 6.5, "zorder": 3},
}
DIST_TITLES = {
    "uniform": "Phân bố Uniform",
    "zipfian": "Phân bố Zipfian (alpha = 1,05)",
    "sequential": "Phân bố Sequential (K = 1.000)",
}
CAPACITIES = [10, 50, 100, 500]
LENGTHS = [10_000, 50_000, 100_000]
LENGTH_LABELS = ["10k", "50k", "100k"]


def plot_hit_ratio_vs_capacity(
    df: pd.DataFrame,
    output_path: Path = Path("images/tier1_hit_ratio_vs_capacity.png"),
    target_length: int = 100_000,
) -> Path:
    """Vẽ biểu đồ Hit Ratio (%) theo dung lượng cache trên 3 dạng phân bố (mean ± std)."""
    sub = df[df["length"] == target_length]
    grouped = (
        sub.groupby(["distribution", "algorithm", "capacity"], as_index=False)
        .agg(mean=("hit_ratio", "mean"), std=("hit_ratio", "std"))
        .fillna(0.0)
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=150, sharey=True)
    x_positions = np.arange(len(CAPACITIES))

    for ax, dist in zip(axes, ("uniform", "zipfian", "sequential")):
        for algo in ("FIFO", "LRU"):
            part = grouped[
                (grouped["distribution"] == dist) & (grouped["algorithm"] == algo)
            ].set_index("capacity").reindex(CAPACITIES)
            style = ALGO_STYLES[algo]
            ax.errorbar(
                x_positions,
                part["mean"],
                yerr=part["std"],
                label=algo,
                capsize=4,
                linewidth=1.8,
                **style,
            )

        ax.set_title(DIST_TITLES[dist], fontsize=11, fontweight="bold")
        ax.set_xticks(x_positions)
        ax.set_xticklabels([str(c) for c in CAPACITIES])
        ax.set_xlabel("Dung lượng cache (C)")
        ax.set_ylim(-3, 103)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="upper left")

    axes[0].set_ylabel("Tỷ lệ trúng đệm - Hit Ratio (%)")
    fig.suptitle(
        f"So sánh Hit Ratio giữa FIFO và LRU theo dung lượng cache (độ dài {target_length:,} truy cập)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_hit_ratio_by_length(
    df: pd.DataFrame,
    output_path: Path = Path("images/tier1_hit_ratio_by_length.png"),
    target_capacity: int = 500,
) -> Path:
    """Vẽ biểu đồ ảnh hưởng của độ dài chuỗi (10k, 50k, 100k) lên Hit Ratio tại C = 500."""
    sub = df[df["capacity"] == target_capacity]
    grouped = (
        sub.groupby(["distribution", "algorithm", "length"], as_index=False)
        .agg(mean=("hit_ratio", "mean"), std=("hit_ratio", "std"))
        .fillna(0.0)
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=150)
    x_positions = np.arange(len(LENGTHS))

    for ax, dist in zip(axes, ("uniform", "zipfian")):
        for algo in ("FIFO", "LRU"):
            part = grouped[
                (grouped["distribution"] == dist) & (grouped["algorithm"] == algo)
            ].set_index("length").reindex(LENGTHS)
            style = ALGO_STYLES[algo]
            ax.errorbar(
                x_positions,
                part["mean"],
                yerr=part["std"],
                label=algo,
                capsize=4,
                linewidth=1.8,
                **style,
            )

        ax.set_title(DIST_TITLES[dist], fontsize=11, fontweight="bold")
        ax.set_xticks(x_positions)
        ax.set_xticklabels(LENGTH_LABELS)
        ax.set_xlabel("Độ dài chuỗi truy cập")
        ax.set_ylabel("Hit Ratio (%)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="lower right")

    fig.suptitle(
        f"Ảnh hưởng của độ dài chuỗi tới Hit Ratio tại dung lượng C = {target_capacity} (hiệu ứng Cold-Start)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_sim_time_comparison(
    df: pd.DataFrame,
    output_path: Path = Path("images/tier1_sim_time_comparison.png"),
) -> Path:
    """Vẽ biểu đồ cột so sánh thời gian mô phỏng trung bình (ms) giữa FIFO và LRU theo độ dài chuỗi."""
    grouped = (
        df.groupby(["length", "algorithm"], as_index=False)
        .agg(mean=("sim_time_ms", "mean"), std=("sim_time_ms", "std"))
        .fillna(0.0)
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=150)
    x_positions = np.arange(len(LENGTHS))
    bar_width = 0.34

    for offset, algo in zip((-bar_width / 2, bar_width / 2), ("FIFO", "LRU")):
        part = grouped[grouped["algorithm"] == algo].set_index("length").reindex(LENGTHS)
        bars = ax.bar(
            x_positions + offset,
            part["mean"],
            yerr=part["std"],
            width=bar_width,
            label=algo,
            color=ALGO_STYLES[algo]["color"],
            capsize=4,
            alpha=0.88,
        )
        for bar, val in zip(bars, part["mean"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{val:.1f} ms",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_title(
        "So sánh thời gian mô phỏng trung bình giữa FIFO và LRU theo độ dài chuỗi",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xticks(x_positions)
    ax.set_xticklabels(LENGTH_LABELS)
    ax.set_xlabel("Độ dài chuỗi truy cập")
    ax.set_ylabel("Thời gian mô phỏng trung bình (ms)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend()

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_all_plots(
    csv_path: Path = Path("data/benchmark_tier1_results.csv"),
    output_dir: Path = Path("images"),
) -> list[Path]:
    """Đọc dữ liệu CSV Tầng 1 và xuất toàn bộ 3 biểu đồ phân tích."""
    df = pd.read_csv(csv_path)
    return [
        plot_hit_ratio_vs_capacity(df, output_dir / "tier1_hit_ratio_vs_capacity.png"),
        plot_hit_ratio_by_length(df, output_dir / "tier1_hit_ratio_by_length.png"),
        plot_sim_time_comparison(df, output_dir / "tier1_sim_time_comparison.png"),
    ]


def main() -> None:
    """Xuất toàn bộ 3 biểu đồ phân tích Tầng 1 vào thư mục images/."""
    paths = generate_all_plots()
    for path in paths:
        print(f"Saved plot: '{path}'")


if __name__ == "__main__":
    main()
