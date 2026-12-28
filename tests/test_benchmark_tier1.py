from pathlib import Path

from src.benchmark_tier1 import (
    CSV_FIELDNAMES,
    build_trace_specs,
    run_benchmark,
    run_single_configuration,
)
from src.fifo_cache import FIFOCache
from src.lru_cache import LRUCache
from src.plot_tier1 import generate_all_plots


def test_build_trace_specs_count():
    specs = build_trace_specs(Path("traces"))
    # 3 lengths * (5 uniform + 5 zipfian + 1 sequential) = 33 files
    assert len(specs) == 33


def test_run_single_configuration_invariants():
    trace = [1, 2, 3, 1, 2, 4, 1, 2, 3, 4]
    res_fifo = run_single_configuration(
        FIFOCache, capacity=2, trace=trace, warmup_runs=1, repeat_runs=2
    )
    res_lru = run_single_configuration(
        LRUCache, capacity=2, trace=trace, warmup_runs=1, repeat_runs=2
    )

    for res in (res_fifo, res_lru):
        assert res["hits"] + res["misses"] == len(trace)
        assert 0.0 <= res["hit_ratio"] <= 100.0
        assert res["evictions"] >= 0
        assert res["sim_time_ms"] > 0.0
        assert res["avg_latency_us"] > 0.0


def test_run_benchmark_and_plots_end_to_end(tmp_path):
    csv_path = tmp_path / "benchmark_tier1_results.csv"
    df = run_benchmark(
        traces_dir=Path("traces"),
        output_csv=csv_path,
        warmup_runs=0,
        repeat_runs=1,
    )

    assert csv_path.exists()
    assert list(df.columns) == list(CSV_FIELDNAMES)
    # 33 traces * 2 algorithms * 4 capacities = 264 rows
    assert len(df) == 264

    seq_rows = df[df["distribution"] == "sequential"]
    assert (seq_rows["hit_ratio"] == 0.0).all()

    plots = generate_all_plots(csv_path=csv_path, output_dir=tmp_path / "images")
    assert len(plots) == 3
    for p in plots:
        assert p.exists() and p.stat().st_size > 0
