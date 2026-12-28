import pytest

from src import FIFOCache, LRUCache

TEXTBOOK_TRACE = [7, 0, 1, 2, 0, 3, 0, 4, 2, 3, 0, 3, 2, 1, 2, 0, 1, 7, 0, 1]
BELADY_TRACE = [1, 2, 3, 4, 1, 2, 5, 1, 2, 3, 4, 5]


def run_trace(cache, trace):
    history = []
    for key in trace:
        hit = cache.access(key)
        history.append((key, hit, cache.get_keys()))
    return history


class TestTextbookTrace:
    def test_fifo_capacity_3(self):
        cache = FIFOCache(capacity=3)
        history = run_trace(cache, TEXTBOOK_TRACE)
        stats = cache.get_stats()

        assert stats.total_requests == 20
        assert stats.misses == 15
        assert stats.hits == 5
        assert stats.evictions == 12
        assert history[-1][2] == [7, 0, 1]
        assert history[0] == (7, False, [7])
        assert history[3] == (2, False, [0, 1, 2])
        assert history[4] == (0, True, [0, 1, 2])

    def test_fifo_capacity_4(self):
        cache = FIFOCache(capacity=4)
        run_trace(cache, TEXTBOOK_TRACE)
        stats = cache.get_stats()

        assert stats.total_requests == 20
        assert stats.misses == 10
        assert stats.hits == 10
        assert stats.evictions == 6

    def test_lru_capacity_3(self):
        cache = LRUCache(capacity=3)
        history = run_trace(cache, TEXTBOOK_TRACE)
        stats = cache.get_stats()

        assert stats.total_requests == 20
        assert stats.misses == 12
        assert stats.hits == 8
        assert stats.evictions == 9
        # MRU -> LRU o buoc cuoi: 1 moi truy cap nhat, roi den 0, roi den 7
        assert history[-1][2] == [1, 0, 7]
        # Kiem tra hit dua phan tu len dau (MRU)
        assert history[3] == (2, False, [2, 1, 0])
        assert history[4] == (0, True, [0, 2, 1])

    def test_lru_capacity_4(self):
        cache = LRUCache(capacity=4)
        run_trace(cache, TEXTBOOK_TRACE)
        stats = cache.get_stats()

        assert stats.total_requests == 20
        assert stats.misses == 8
        assert stats.hits == 12
        assert stats.evictions == 4


class TestBeladyAnomaly:
    def test_fifo_exhibits_belady_anomaly(self):
        fifo_c3 = FIFOCache(capacity=3)
        run_trace(fifo_c3, BELADY_TRACE)

        fifo_c4 = FIFOCache(capacity=4)
        run_trace(fifo_c4, BELADY_TRACE)

        assert fifo_c3.get_stats().misses == 9
        assert fifo_c4.get_stats().misses == 10
        assert fifo_c4.get_stats().misses > fifo_c3.get_stats().misses

    def test_lru_does_not_exhibit_belady_anomaly(self):
        lru_c3 = LRUCache(capacity=3)
        run_trace(lru_c3, BELADY_TRACE)

        lru_c4 = LRUCache(capacity=4)
        run_trace(lru_c4, BELADY_TRACE)

        assert lru_c3.get_stats().misses == 10
        assert lru_c4.get_stats().misses == 8
        assert lru_c4.get_stats().misses < lru_c3.get_stats().misses


class TestEdgeCases:
    @pytest.mark.parametrize("cache_cls", [FIFOCache, LRUCache])
    def test_invalid_capacity(self, cache_cls):
        with pytest.raises(ValueError):
            cache_cls(0)
        with pytest.raises(ValueError):
            cache_cls(-3)

    @pytest.mark.parametrize("cache_cls", [FIFOCache, LRUCache])
    def test_capacity_one(self, cache_cls):
        cache = cache_cls(capacity=1)
        assert cache.access(10) is False
        assert cache.get_keys() == [10]
        assert cache.access(10) is True
        assert cache.get_keys() == [10]
        assert cache.access(20) is False
        assert cache.get_keys() == [20]
        assert cache.get_stats().evictions == 1

    @pytest.mark.parametrize("cache_cls", [FIFOCache, LRUCache])
    def test_key_zero_handling(self, cache_cls):
        cache = cache_cls(capacity=2)
        assert cache.access(0) is False
        assert cache.access(0) is True
        assert cache.get(0) == 0
        assert cache.get_keys() == [0]

    def test_put_existing_key_when_full_updates_without_eviction(self):
        fifo = FIFOCache(capacity=2)
        fifo.put(1, "a")
        fifo.put(2, "b")
        fifo.put(1, "a_new")
        assert fifo.get(1) == "a_new"
        assert fifo.get_keys() == [1, 2]
        assert fifo.get_stats().evictions == 0

        lru = LRUCache(capacity=2)
        lru.put(1, "a")
        lru.put(2, "b")
        lru.put(1, "a_new")
        assert lru.get(1) == "a_new"
        assert lru.get_keys() == [1, 2]
        assert lru.get_stats().evictions == 0

    @pytest.mark.parametrize("cache_cls", [FIFOCache, LRUCache])
    def test_evict_empty_and_reset(self, cache_cls):
        cache = cache_cls(capacity=2)
        assert cache.evict() is None
        assert cache.get_stats().evictions == 0

        cache.access(1)
        cache.access(2)
        cache.access(3)
        assert len(cache.get_keys()) == 2
        assert cache.get_stats().total_requests == 3

        cache.reset()
        assert cache.get_keys() == []
        assert cache.get_stats().total_requests == 0
        assert cache.get_stats().hits == 0
        assert cache.get_stats().misses == 0
        assert cache.get_stats().evictions == 0
