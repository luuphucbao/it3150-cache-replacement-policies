import pytest

from src import demo


class TestDemoValidation:
    @pytest.mark.parametrize(
        "argv",
        [
            ["--capacity", "0"],
            ["--capacity", "-5"],
            ["--length", "0"],
            ["--num-keys", "0"],
            ["--dist", "locality_shift", "--num-keys", "1"],
            ["--alpha", "0"],
            ["--repeat", "0"],
        ],
    )
    def test_invalid_cli_arguments_raise_system_exit(self, argv):
        with pytest.raises(SystemExit) as exc_info:
            demo.main(argv)
        assert exc_info.value.code == 2


class TestDemoExecution:
    @pytest.mark.parametrize("algo", ["fifo", "lru", "lfu"])
    def test_single_algorithm_mode(self, algo):
        results, trace = demo.run_demo(
            algo=algo,
            capacity=20,
            distribution="zipfian",
            length=1_000,
            num_keys=100,
            alpha=1.05,
            seed=0,
            repeat=1,
        )
        assert len(trace) == 1_000
        assert len(results) == 1
        res = results[0]
        assert res.algorithm == algo.upper()
        assert res.hits + res.misses == 1_000
        assert 0.0 <= res.hit_ratio <= 100.0
        assert res.evictions >= 0
        assert res.sim_time_ms >= 0.0
        assert res.phase1_hit_ratio is None
        assert res.phase2_hit_ratio is None

    @pytest.mark.parametrize("dist", ["uniform", "zipfian", "sequential", "locality_shift"])
    def test_all_algorithms_across_all_distributions(self, dist):
        results, trace = demo.run_demo(
            algo="all",
            capacity=25,
            distribution=dist,
            length=2_000,
            num_keys=200,
            alpha=1.05,
            seed=1,
            repeat=1,
        )
        assert len(trace) == 2_000
        assert [r.algorithm for r in results] == ["FIFO", "LRU", "LFU"]
        for r in results:
            assert r.hits + r.misses == 2_000
            assert 0.0 <= r.hit_ratio <= 100.0
            if dist == "sequential":
                # Vong lap K=200 > C=25 nen moi thuat toan deu miss 100%
                assert r.hit_ratio == 0.0
            if dist == "locality_shift":
                assert r.phase1_hit_ratio is not None
                assert r.phase2_hit_ratio is not None

    def test_table_formatting_and_cli_stdout(self, capsys):
        code = demo.main(
            [
                "--algo",
                "all",
                "--capacity",
                "20",
                "--dist",
                "locality_shift",
                "--length",
                "1000",
                "--num-keys",
                "100",
                "--seed",
                "0",
                "--repeat",
                "1",
            ]
        )
        assert code == 0
        out = capsys.readouterr().out
        assert "FIFO" in out
        assert "LRU" in out
        assert "LFU" in out
        assert "P1 / P2 (%)" in out

    @pytest.mark.parametrize("dist", ["zipfian", "locality_shift"])
    def test_cli_plot_export(self, tmp_path, dist):
        plot_file = tmp_path / f"demo_{dist}.png"
        code = demo.main(
            [
                "--algo",
                "all",
                "--capacity",
                "20",
                "--dist",
                dist,
                "--length",
                "1000",
                "--num-keys",
                "100",
                "--seed",
                "0",
                "--repeat",
                "1",
                "--plot",
                str(plot_file),
            ]
        )
        assert code == 0
        assert plot_file.exists()
        assert plot_file.stat().st_size > 0

    def test_relative_plot_path_goes_to_demo_results(self, tmp_path):
        custom_dir = tmp_path / "demo_results"
        assert demo.resolve_plot_path(demo.Path("demo_test.png"), custom_dir) == custom_dir / "demo_test.png"
        assert demo.resolve_plot_path(demo.Path("demo_results/demo_test.png")) == demo.Path(
            "demo_results/demo_test.png"
        )
