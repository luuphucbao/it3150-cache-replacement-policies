"""Gói cài đặt các thuật toán thay thế bộ nhớ đệm và công cụ sinh luồng truy cập.

Các thành phần được export công khai (qua __all__):
- BaseCache, CacheStats: lớp trừu tượng và cấu trúc lưu thống kê dùng chung.
- FIFOCache, LRUCache, LFUCache: 3 thuật toán thay thế cache đều đạt độ phức tạp O(1).
- TraceGenerator: bộ sinh và đọc/ghi luồng truy cập bộ nhớ đệm (.trace).
"""

from .base_cache import BaseCache, CacheStats
from .fifo_cache import FIFOCache
from .lfu_cache import LFUCache
from .lru_cache import LRUCache
from .trace_generator import TraceGenerator

__all__ = [
    "BaseCache",
    "CacheStats",
    "FIFOCache",
    "LFUCache",
    "LRUCache",
    "TraceGenerator",
]
