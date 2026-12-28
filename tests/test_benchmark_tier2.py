from pathlib import Path

import pandas as pd

from src.benchmark_tier2 import (
    SUMMARY_FIELDNAMES,
    WINDOWED_FIELDNAMES,
    compute_windowed_hit_ratio,
    run_tier2_benchmark,
)
from src.fifo_cache import FIFOCache
from src.lfu_cache import LFUCache
from src.lru_cache import LRUCache
from src.plot_tier2 import generate_all_tier2_plots
from src.trace_generator import TraceGenerator


def test_tier2_benchmark_and_plot_pipeline(tmp_path):
    traces_dir = tmp_path / "traces"
    # Tao 1 file zipfian nho va de benchmark tu sinh locality_shift
    gen = TraceGenerator(num_keys=200, seed=0)
    TraceGenerator.save_trace(
        gen.generate_zipfian(2_000, alpha=1.05),
        traces_dir / "zipfian_2k_seed0.trace",
    )

    summary_csv = tmp_path / "tier2_summary.csv"
    windowed_csv = tmp_path / "tier2_windowed.csv"
    df, win_df = run_tier2_benchmark(
        traces_dir=traces_dir,
        output_csv=summary_csv,
        windowed_csv=windowed_csv,
        capacities=(10, 50),
        seeds=(0,),
        length=2_000,
        warmup_runs=0,
        repeat_runs=1,
        window_size=200,
        windowed_capacity=50,
    )

    assert summary_csv.exists()
    assert windowed_csv.exists()
    assert tuple(df.columns) == SUMMARY_FIELDNAMES
    assert tuple(win_df.columns) == WINDOWED_FIELDNAMES
    # 2 distributions * 1 seed * 3 algos * 2 capacities = 12 rows
    assert len(df) == 12
    # 1 seed * 3 algos * (2000 / 200) windows = 30 rows
    assert len(win_df) == 30
    assert (df["hits"] + df["misses"] == df["length"]).all()

    plot_paths = generate_all_tier2_plots(
        summary_csv=summary_csv,
        windowed_csv=windowed_csv,
        output_dir=tmp_path / "images",
    )
    assert len(plot_paths) == 3
    for path in plot_paths:
        assert path.exists()
        assert path.stat().st_size > 0


def test_locality_shift_cache_pollution_observed_on_lfu():
    # Kiem chung hien tuong Cache Pollution: LFU bi tut manh o pha 2 so voi LRU
    trace = TraceGenerator(num_keys=1_000, seed=0).generate_locality_shift(
        length=20_000, alpha=1.05, shift_ratio=0.5
    )
    lru_windows = compute_windowed_hit_ratio(LRUCache, capacity=100, trace=trace, window_size=2_000)
    lfu_windows = compute_windowed_hit_ratio(LFUCache, capacity=100, trace=trace, window_size=2_000)
    fifo_windows = compute_windowed_hit_ratio(FIFOCache, capacity=100, trace=trace, window_size=2_000)

    # Cua so ngay sau diem chuyen pha (index 5: requests 10_001..12_000)
    lru_post_shift = lru_windows[5][1]
    lfu_post_shift = lfu_windows[5][1]
    fifo_post_shift = fifo_windows[5][1]

    assert lru_post_shift > lfu_post_shift
    assert fifo_post_shift > lfu_post_shift


def test_existing_tier2_csv_if_generated():
    csv_path = Path("data/benchmark_tier2_results.csv")
    win_path = Path("data/benchmark_tier2_windowed.csv")
    if csv_path.exists() and win_path.exists():
        df = pd.read_csv(csv_path)
        win_df = pd.read_csv(win_path)
        # 2 distributions * 5 seeds * 3 algorithms * 4 capacities = 120 rows
        assert len(df) == 120
        assert (df["hits"] + df["misses"] == df["length"]).all()
        # 5 seeds * 3 algorithms * 50 windows = 750 rows
        assert len(win_df) == 750
