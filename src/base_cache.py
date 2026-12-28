"""Định nghĩa lớp cơ sở trừu tượng BaseCache và cấu trúc thống kê CacheStats.

Tổng quan nội dung file:
- CacheStats (dataclass): lưu số lượt truy cập, hits, misses, evictions, tổng thời gian (ns)
  và cung cấp các thuộc tính tính sẵn: hit_ratio (%), miss_ratio (%), avg_latency_us (µs).
- BaseCache (ABC): định nghĩa giao diện chung cho các thuật toán cache (FIFO, LRU, LFU):
  + access(): xử lý trọn gói một lượt truy cập (tra cứu -> tính hit/miss -> chèn mới nếu miss).
  + get(), put(), evict(), get_keys(): các phương thức trừu tượng bắt buộc lớp con cài đặt.
  + reset(), get_stats(): đặt lại và trích xuất kết quả thống kê.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import time
from typing import Any, List, Optional


@dataclass
class CacheStats:
    """Lưu trữ các chỉ số thống kê hiệu năng của một lần chạy mô phỏng cache."""

    capacity: int
    total_requests: int = 0
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    total_time_ns: int = 0

    @property
    def hit_ratio(self) -> float:
        """
        Tỷ lệ truy cập trúng cache (%).

        Ví dụ:
            Với 100 lượt truy cập và 75 lượt trúng (hits=75, total_requests=100),
            hit_ratio trả về 75.0 (%).
        """
        if self.total_requests == 0:
            return 0.0
        return (self.hits / self.total_requests) * 100.0

    @property
    def miss_ratio(self) -> float:
        """
        Tỷ lệ truy cập trượt cache (%).

        Ví dụ:
            Với 100 lượt truy cập và 25 lượt trượt (misses=25, total_requests=100),
            miss_ratio trả về 25.0 (%).
        """
        if self.total_requests == 0:
            return 0.0
        return (self.misses / self.total_requests) * 100.0

    @property
    def avg_latency_us(self) -> float:
        """
        Độ trễ xử lý trung bình mỗi lượt truy cập (microseconds).

        Ví dụ:
            Với 1000 lượt truy cập mất tổng cộng 850_000 ns (total_time_ns=850_000),
            avg_latency_us = (850_000 / 1000) / 1000.0 = 0.85 us.
        """
        if self.total_requests == 0:
            return 0.0
        # Đổi từ nanoseconds sang microseconds
        return (self.total_time_ns / self.total_requests) / 1000.0


class BaseCache(ABC):
    """Lớp cơ sở cho các thuật toán thay thế bộ nhớ đệm (FIFO, LRU, LFU)."""

    def __init__(self, capacity: int, track_time: bool = True):
        """
        Khởi tạo cache với dung lượng tối đa `capacity` phần tử.

        Tham số:
            capacity: Dung lượng tối đa của cache (phải > 0).
            track_time: Bật/tắt đo thời gian từng lượt truy cập bằng perf_counter_ns().
                        Đặt False khi chạy benchmark hàng loạt để loại bỏ overhead timer.

        Ví dụ:
            cache = LRUCache(capacity=100)  # Lưu tối đa 100 trang web/bản ghi trong RAM.
            LRUCache(0) -> Ném ValueError vì dung lượng phải > 0.
        """
        if capacity <= 0:
            raise ValueError("Dung lượng cache phải lớn hơn 0")
        self.capacity = capacity
        self.track_time = track_time
        self.stats = CacheStats(capacity=capacity)

    def access(self, key: int, value: Any = None) -> bool:
        """
        Mô phỏng một lần truy cập khóa vào cache.
        Trả về True nếu Cache Hit, False nếu Cache Miss.

        Ví dụ:
            Giả sử cache dung lượng 2 đang rỗng (ví dụ trên FIFOCache):
            - cache.access(101, "Trang chủ") -> False (Miss, tự nạp 101 vào cache).
            - cache.access(101)              -> True  (Hit, vì 101 đã có trong cache).
            - cache.access(205)              -> False (Miss, không truyền value nên lưu value=205).
        """
        if value is None:
            value = key

        if self.track_time:
            start_ns = time.perf_counter_ns()
            self.stats.total_requests += 1

            res = self.get(key)
            if res is not None:
                self.stats.hits += 1
                hit = True
            else:
                self.stats.misses += 1
                self.put(key, value)
                hit = False

            self.stats.total_time_ns += time.perf_counter_ns() - start_ns
            return hit

        self.stats.total_requests += 1
        res = self.get(key)
        if res is not None:
            self.stats.hits += 1
            return True

        self.stats.misses += 1
        self.put(key, value)
        return False

    @abstractmethod
    def get(self, key: int) -> Optional[Any]:
        """
        Kiểm tra và lấy giá trị của key trong cache. Trả về None nếu không có.

        Ví dụ:
            - cache.get(101) -> "Trang chủ" (nếu key 101 đang nằm trong cache).
            - cache.get(999) -> None (nếu key 999 chưa có hoặc đã bị đẩy ra).
            Lưu ý: Hàm này chỉ thao tác tra cứu (và cập nhật thứ tự nếu là LRU),
            không tự động tăng biến đếm stats.hits hay stats.misses.
        """
        pass

    @abstractmethod
    def put(self, key: int, value: Any) -> None:
        """
        Chèn hoặc cập nhật key-value vào cache. Gọi evict() nếu đầy.

        Ví dụ:
            Với cache dung lượng 2 đang chứa {101: "A", 102: "B"}:
            - cache.put(101, "A_mới") -> Cập nhật giá trị của 101, không gọi evict().
            - cache.put(103, "C")     -> Cache đầy nên gọi evict() đuổi 1 khóa cũ rồi chèn 103.
        """
        pass

    @abstractmethod
    def evict(self) -> Optional[int]:
        """
        Loại bỏ một phần tử khỏi cache theo chính sách thay thế.

        Ví dụ:
            - Cache đang có [101, 102] (FIFO: 101 vào trước): cache.evict() trả về 101 và tăng evictions.
            - Cache đang rỗng: cache.evict() trả về None, không làm gì thêm.
        """
        pass

    @abstractmethod
    def get_keys(self) -> List[int]:
        """
        Trả về danh sách các key hiện có trong cache (dùng để kiểm thử).

        Ví dụ:
            - FIFOCache sau khi nạp 1, 2, 3: get_keys() -> [1, 2, 3] (cũ nhất -> mới nhất).
            - LRUCache sau khi nạp 1, 2, 3 rồi truy cập lại 1: get_keys() -> [1, 3, 2] (MRU -> LRU).
        """
        pass

    def reset(self) -> None:
        """
        Đặt lại thống kê của cache.

        Ví dụ:
            Trước khi chạy kịch bản benchmark mới trên cùng đối tượng cache:
            cache.reset() -> Đưa hits, misses, evictions, total_requests về 0
            (lớp con phải ghi đè để xóa thêm dữ liệu đang lưu).
        """
        self.stats = CacheStats(capacity=self.capacity)

    def get_stats(self) -> CacheStats:
        """
        Trả về đối tượng thống kê kết quả chạy.

        Ví dụ:
            stats = cache.get_stats()
            print(f"Hit Ratio: {stats.hit_ratio:.2f}%, Evictions: {stats.evictions}")
        """
        return self.stats
