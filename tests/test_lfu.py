import pytest

from src import FIFOCache, LFUCache, LRUCache


class TestLFUCorrectness:
    def test_step_by_step_trace(self):
        cache = LFUCache(capacity=3)
        trace = [1, 2, 1, 3, 2, 4, 1, 5]
        expected_steps = [
            (False, [1]),
            (False, [2, 1]),
            (True, [1, 2]),
            (False, [1, 3, 2]),
            (True, [2, 1, 3]),
            (False, [2, 1, 4]),  # 3 bi duoi (freq=1)
            (True, [1, 2, 4]),   # 1 len freq=3
            (False, [1, 2, 5]),  # 4 bi duoi (freq=1)
        ]

        for key, (expected_hit, expected_keys) in zip(trace, expected_steps):
            hit = cache.access(key)
            assert hit is expected_hit
            assert cache.get_keys() == expected_keys

        stats = cache.get_stats()
        assert stats.total_requests == 8
        assert stats.hits == 3
        assert stats.misses == 5
        assert stats.evictions == 2

    def test_min_frequency_increment_and_lru_tie_breaking(self):
        cache = LFUCache(capacity=2)
        assert cache.access(1) is False
        assert cache.access(2) is False
        # Tang ca 1 va 2 len tan suat 2 -> min_freq phai tang len 2
        assert cache.access(1) is True
        assert cache.access(2) is True
        assert cache._min_freq == 2

        # Ca 1 va 2 cung freq=2, nhung 1 cu hon (LRU) -> 1 bi duoi khi chen 3
        assert cache.access(3) is False
        assert cache.get_keys() == [2, 3]
        assert cache._min_freq == 1
        assert cache.get_stats().evictions == 1

    def test_put_existing_key_when_full_updates_and_promotes_without_eviction(self):
        cache = LFUCache(capacity=2)
        cache.put(1, "a")
        cache.put(2, "b")
        cache.put(1, "a_new")

        assert cache.get_stats().evictions == 0
        assert cache.get_keys() == [1, 2]
        assert cache.get(1) == "a_new"

        # Bay gio 1 co freq=3, 2 co freq=1 -> chen 3 phai duoi 2
        cache.put(3, "c")
        assert cache.get_keys() == [1, 3]
        assert cache.get_stats().evictions == 1

    def test_capacity_one(self):
        cache = LFUCache(capacity=1)
        assert cache.access(10) is False
        assert cache.access(10) is True
        assert cache.access(10) is True
        assert cache.get_keys() == [10]

        assert cache.access(20) is False
        assert cache.get_keys() == [20]
        assert cache._min_freq == 1
        assert cache.get_stats().evictions == 1

    def test_key_zero_and_invalid_capacity(self):
        with pytest.raises(ValueError):
            LFUCache(0)
        with pytest.raises(ValueError):
            LFUCache(-5)

        cache = LFUCache(capacity=2)
        assert cache.access(0) is False
        assert cache.access(0) is True
        assert cache.get(0) == 0
        assert cache.get_keys() == [0]

    def test_consecutive_manual_evictions_and_reset(self):
        cache = LFUCache(capacity=3)
        assert cache.evict() is None

        cache.access(1)
        cache.access(1)  # freq=2
        cache.access(2)  # freq=1
        cache.access(3)  # freq=1

        assert cache.evict() == 2
        assert cache.evict() == 3
        assert cache.evict() == 1
        assert cache.evict() is None
        assert cache.get_keys() == []
        assert cache.get_stats().evictions == 3

        cache.access(99)
        cache.reset()
        assert cache.get_keys() == []
        assert cache._min_freq == 0
        assert cache.get_stats().total_requests == 0
        assert cache.get_stats().evictions == 0


class TestTrackTimeOption:
    @pytest.mark.parametrize("cache_cls", [FIFOCache, LRUCache, LFUCache])
    def test_track_time_false_disables_per_step_timing(self, cache_cls):
        cache = cache_cls(capacity=3, track_time=False)
        for key in [1, 2, 1, 3, 4]:
            cache.access(key)

        stats = cache.get_stats()
        assert stats.total_requests == 5
        assert stats.total_time_ns == 0
        assert stats.avg_latency_us == 0.0

    @pytest.mark.parametrize("cache_cls", [FIFOCache, LRUCache, LFUCache])
    def test_track_time_default_matches_identical_hit_miss_behavior(self, cache_cls):
        trace = [1, 2, 3, 1, 2, 4, 1, 5, 2, 3]
        c_on = cache_cls(capacity=3, track_time=True)
        c_off = cache_cls(capacity=3, track_time=False)

        for key in trace:
            assert c_on.access(key) == c_off.access(key)

        assert c_on.get_keys() == c_off.get_keys()
        assert c_on.get_stats().hits == c_off.get_stats().hits
        assert c_on.get_stats().misses == c_off.get_stats().misses
        assert c_on.get_stats().evictions == c_off.get_stats().evictions
