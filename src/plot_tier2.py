"""Script vẽ bộ 3 biểu đồ phân tích kết quả thực nghiệm Tầng 2 (FIFO vs LRU vs LFU).

Tổng quan các biểu đồ được sinh ra (từ benchmark_tier2_results.csv và benchmark_tier2_windowed.csv):
1. plot_hit_ratio_comparison() -> images/tier2_hit_ratio_vs_capacity.png
   So sánh Hit Ratio (mean ± std) theo dung lượng cache trên Zipfian tĩnh và Locality Shift.
2. plot_locality_shift_windowed() -> images/tier2_locality_shift_windowed.png
   Diễn biến Hit Ratio theo cửa sổ trượt (kèm vùng tô bóng ± std) để trực quan hóa hiệu ứng Cache Pollution của LFU.
3. plot_latency_comparison() -> images/tier2_latency_comparison.png
   Biểu đồ cột so sánh độ trễ xử lý thuần trung bình (us/op) giữa FIFO, LRU và LFU.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ALGO_ORDER = ("FIFO", "LRU", "LFU")
ALGO_STYLES = {
    "FIFO": {"color": "#1f77b4", "marker": "o", "linestyle": "--"},
    "LRU": {"color": "#d62728", "marker": "s", "linestyle": "-"},
    "LFU": {"color": "#2ca02c", "marker": "^", "linestyle": "-."},
}
CAPACITIES = [10, 50, 100, 500]


def plot_hit_ratio_comparison(
    df: pd.DataFrame,
    output_path: Path = Path("images/tier2_hit_ratio_vs_capacity.png"),
) -> Path:
    """Vẽ biểu đồ Hit Ratio (%) theo dung lượng trên Zipfian tĩnh và Locality Shift (mean ± std)."""
    grouped = (
        df.groupby(["distribution", "algorithm", "capacity"], as_index=False)
        .agg(mean=("hit_ratio", "mean"), std=("hit_ratio", "std"))
        .fillna(0.0)
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.7), dpi=150, sharey=True)
    x_positions = np.arange(len(CAPACITIES))
    titles = {
        "zipfian": "Zipfian tĩnh (alpha = 1,05)",
        "locality_shift": "Locality Shift (đổi tập khóa tại 50k)",
    }

    for ax, dist in zip(axes, ("zipfian", "locality_shift")):
        for algo in ALGO_ORDER:
            part = (
                grouped[(grouped["distribution"] == dist) & (grouped["algorithm"] == algo)]
                .set_index("capacity")
                .reindex(CAPACITIES)
            )
            ax.errorbar(
                x_positions,
                part["mean"],
                yerr=part["std"],
                label=algo,
                capsize=4,
                linewidth=1.9,
                markersize=6,
                **ALGO_STYLES[algo],
            )

        ax.set_title(titles[dist], fontsize=11.5, fontweight="bold")
        ax.set_xticks(x_positions)
        ax.set_xticklabels([str(c) for c in CAPACITIES])
        ax.set_xlabel("Dung lượng cache (C)")
        ax.set_ylim(0, 102)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="lower right")

    axes[0].set_ylabel("Tỷ lệ trúng đệm - Hit Ratio (%)")
    fig.suptitle(
        "So sánh Hit Ratio giữa FIFO, LRU và LFU trên dữ liệu tĩnh và động (100.000 truy cập)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_locality_shift_windowed(
    win_df: pd.DataFrame,
    output_path: Path = Path("images/tier2_locality_shift_windowed.png"),
) -> Path:
    """Vẽ Hit Ratio theo cửa sổ trượt trên Locality Shift để trực quan hóa Cache Pollution."""
    grouped = (
        win_df.groupby(["algorithm", "window_end"], as_index=False)
        .agg(mean=("window_hit_ratio", "mean"), std=("window_hit_ratio", "std"))
        .fillna(0.0)
    )
    capacity = int(win_df["capacity"].iloc[0])
    max_x = int(grouped["window_end"].max())
    shift_point = max_x // 2

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=150)

    for algo in ALGO_ORDER:
        part = grouped[grouped["algorithm"] == algo].sort_values("window_end")
        style = ALGO_STYLES[algo]
        x = part["window_end"] / 1000.0
        y = part["mean"]
        err = part["std"]
        ax.plot(
            x,
            y,
            label=algo,
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=2.0,
        )
        ax.fill_between(x, y - err, y + err, color=style["color"], alpha=0.12)

    # Đường kẻ dọc đánh dấu mốc chuyển đổi tập khóa nóng (nửa chuỗi, 50k)
    ax.axvline(
        shift_point / 1000.0,
        color="#333333",
        linestyle=":",
        linewidth=1.8,
        label="Điểm chuyển tập làm việc",
    )
    ax.set_title(
        f"Diễn biến Hit Ratio theo cửa sổ trượt trên kịch bản Locality Shift (C = {capacity})",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Tiến trình chuỗi truy cập (nghìn yêu cầu)")
    ax.set_ylabel("Hit Ratio theo cửa sổ (%)")
    ax.set_ylim(0, 100)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower left")

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_latency_comparison(
    df: pd.DataFrame,
    output_path: Path = Path("images/tier2_latency_comparison.png"),
) -> Path:
    """Vẽ biểu đồ cột so sánh độ trễ xử lý thuần (us/op) của FIFO, LRU và LFU."""
    grouped = (
        df.groupby(["distribution", "algorithm"], as_index=False)
        .agg(mean=("avg_latency_us", "mean"), std=("avg_latency_us", "std"))
        .fillna(0.0)
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.8, 4.8), dpi=150)
    distributions = ("zipfian", "locality_shift")
    dist_labels = ["Zipfian tĩnh", "Locality Shift"]
    x_positions = np.arange(len(distributions))
    bar_width = 0.24
    offsets = (-bar_width, 0.0, bar_width)

    max_top = 0.0
    for offset, algo in zip(offsets, ALGO_ORDER):
        part = (
            grouped[grouped["algorithm"] == algo]
            .set_index("distribution")
            .reindex(distributions)
        )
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
        for bar, val, err in zip(bars, part["mean"], part["std"]):
            top = val + err
            max_top = max(max_top, top)
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                top + 0.04,
                f"{val:.2f} us",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    # Mở rộng trần trục Y thêm 18% để nhãn số liệu trên đỉnh cột không bị chạm viền biểu đồ
    ax.set_ylim(0, max_top * 1.18)

    ax.set_title(
        "So sánh độ trễ xử lý thuần trung bình (us/op) của FIFO, LRU và LFU (track_time=False)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.set_xticks(x_positions)
    ax.set_xticklabels(dist_labels)
    ax.set_xlabel("Kịch bản dữ liệu (100.000 truy cập)")
    ax.set_ylabel("Độ trễ trung bình mỗi thao tác (us/op)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend()

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_all_tier2_plots(
    summary_csv: Path = Path("data/benchmark_tier2_results.csv"),
    windowed_csv: Path = Path("data/benchmark_tier2_windowed.csv"),
    output_dir: Path = Path("images"),
) -> list[Path]:
    """Đọc dữ liệu CSV Tầng 2 và xuất toàn bộ 3 biểu đồ phân tích."""
    df = pd.read_csv(summary_csv)
    win_df = pd.read_csv(windowed_csv)
    return [
        plot_hit_ratio_comparison(df, output_dir / "tier2_hit_ratio_vs_capacity.png"),
        plot_locality_shift_windowed(win_df, output_dir / "tier2_locality_shift_windowed.png"),
        plot_latency_comparison(df, output_dir / "tier2_latency_comparison.png"),
    ]


def main() -> None:
    """Xuất toàn bộ 3 biểu đồ phân tích Tầng 2 vào thư mục images/."""
    paths = generate_all_tier2_plots()
    for path in paths:
        print(f"Saved plot: '{path}'")


if __name__ == "__main__":
    main()
