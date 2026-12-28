from collections import Counter

import pytest

from src import TraceGenerator


class TestTraceGeneratorValidation:
    def test_invalid_num_keys(self):
        with pytest.raises(ValueError):
            TraceGenerator(num_keys=0)
        with pytest.raises(ValueError):
            TraceGenerator(num_keys=-10)

    def test_invalid_length(self):
        gen = TraceGenerator(num_keys=100, seed=42)
        for dist in ("uniform", "zipfian", "sequential"):
            with pytest.raises(ValueError):
                gen.generate(dist, 0)
            with pytest.raises(ValueError):
                gen.generate(dist, -5)

    def test_invalid_zipfian_alpha(self):
        gen = TraceGenerator(num_keys=100, seed=42)
        with pytest.raises(ValueError):
            gen.generate_zipfian(100, alpha=0.0)
        with pytest.raises(ValueError):
            gen.generate_zipfian(100, alpha=-1.0)

    def test_invalid_sequential_loop_size(self):
        gen = TraceGenerator(num_keys=100, seed=42)
        with pytest.raises(ValueError):
            gen.generate_sequential(100, loop_size=0)
        with pytest.raises(ValueError):
            gen.generate_sequential(100, loop_size=101)

    def test_unsupported_distribution(self):
        gen = TraceGenerator(num_keys=100, seed=42)
        with pytest.raises(ValueError):
            gen.generate("gaussian", 100)


class TestTraceGeneratorDistributions:
    @pytest.mark.parametrize("length", [10_000, 50_000, 100_000])
    @pytest.mark.parametrize("dist", ["uniform", "zipfian", "sequential"])
    def test_length_and_key_bounds(self, dist, length):
        gen = TraceGenerator(num_keys=1000, seed=0)
        trace = gen.generate(dist, length)
        assert len(trace) == length
        assert min(trace) >= 0
        assert max(trace) < 1000

    @pytest.mark.parametrize("dist", ["uniform", "zipfian"])
    def test_reproducibility_with_seed(self, dist):
        trace_a = TraceGenerator(num_keys=1000, seed=123).generate(dist, 1000)
        trace_b = TraceGenerator(num_keys=1000, seed=123).generate(dist, 1000)
        trace_c = TraceGenerator(num_keys=1000, seed=456).generate(dist, 1000)

        assert trace_a == trace_b
        assert trace_a != trace_c

    def test_uniform_distribution_spread(self):
        gen = TraceGenerator(num_keys=1000, seed=0)
        trace = gen.generate_uniform(50_000)
        counts = Counter(trace)
        assert len(counts) == 1000
        # Ky vong moi khoa xuat hien ~50 lan; kiem tra khong bi lech cuc bo
        assert 20 <= min(counts.values()) <= max(counts.values()) <= 90

    @pytest.mark.parametrize("alpha", [0.8, 1.0, 1.2])
    def test_zipfian_pareto_concentration(self, alpha):
        gen = TraceGenerator(num_keys=1000, seed=0)
        trace = gen.generate_zipfian(50_000, alpha=alpha)
        counts = Counter(trace)
        top_20_percent = sum(freq for _, freq in counts.most_common(200))
        ratio = top_20_percent / len(trace)
        # Voi alpha in [0.8, 1.2] va N=1000, top 20% khoa luon chiem phan lon luu luong
        assert ratio > 0.60
        if alpha >= 1.05:
            assert ratio >= 0.80

    def test_sequential_cyclic_pattern(self):
        gen = TraceGenerator(num_keys=1000)
        trace = gen.generate_sequential(2500, loop_size=1000)
        assert trace[:1000] == list(range(1000))
        assert trace[1000:2000] == list(range(1000))
        assert trace[2000:2500] == list(range(500))

    def test_locality_shift_disjoint_phases_and_reproducibility(self):
        trace_a = TraceGenerator(num_keys=1000, seed=7).generate_locality_shift(
            10_000, alpha=1.05, shift_ratio=0.5
        )
        trace_b = TraceGenerator(num_keys=1000, seed=7).generate(
            "locality_shift", 10_000, alpha=1.05, shift_ratio=0.5
        )
        assert trace_a == trace_b
        assert len(trace_a) == 10_000

        phase1 = set(trace_a[:5_000])
        phase2 = set(trace_a[5_000:])
        assert phase1.isdisjoint(phase2)
        assert max(phase1) < 500
        assert min(phase2) >= 500
        assert max(phase2) < 1000

    def test_locality_shift_validation(self):
        gen = TraceGenerator(num_keys=100, seed=0)
        with pytest.raises(ValueError):
            gen.generate_locality_shift(1000, alpha=0.0)
        with pytest.raises(ValueError):
            gen.generate_locality_shift(1000, shift_ratio=0.0)
        with pytest.raises(ValueError):
            gen.generate_locality_shift(1000, shift_ratio=1.0)
        with pytest.raises(ValueError):
            gen.generate_locality_shift(1000, working_set_size=51)


class TestTracePersistence:
    def test_save_and_load_roundtrip(self, tmp_path):
        gen = TraceGenerator(num_keys=500, seed=7)
        original = gen.generate_zipfian(1000, alpha=1.0)
        file_path = tmp_path / "nested" / "sample.trace"

        saved_path = TraceGenerator.save_trace(original, file_path)
        loaded = TraceGenerator.load_trace(saved_path)

        assert saved_path == file_path
        assert file_path.exists()
        assert loaded == original
