"""Cài đặt chính sách thay thế bộ nhớ đệm First-In First-Out (FIFO) với độ phức tạp O(1).

Ý tưởng cấu trúc dữ liệu:
- _queue (collections.deque): lưu thứ tự thời gian nạp vào của các key (vào trước ở đầu, ra trước ở popleft).
- _store (dict): ánh xạ key -> value để tra cứu, kiểm tra tồn tại và cập nhật trong O(1).
Đặc điểm: thao tác get() (hit) KHÔNG làm thay đổi thứ tự trong hàng đợi.
"""

from collections import deque
from typing import Any, Deque, Dict, List, Optional

from .base_cache import BaseCache


class FIFOCache(BaseCache):
    """Cài đặt thuật toán thay thế bộ nhớ đệm First-In First-Out (FIFO) đạt độ phức tạp O(1)."""

    def __init__(self, capacity: int, track_time: bool = True):
        """
        Khởi tạo FIFOCache với hàng đợi hai đầu (deque) và bảng băm (dict).

        Ví dụ:
            cache = FIFOCache(capacity=3)  # Bộ đệm chứa tối đa 3 trang web.
            Ban đầu _queue = deque([]) và _store = {}.
        """
        
        super().__init__(capacity, track_time=track_time)
        self._queue: Deque[int] = deque()
        self._store: Dict[int, Any] = {}

    def get(self, key: int) -> Optional[Any]:
        """
        Trả về giá trị của key nếu có trong cache, giữ nguyên thứ tự hàng đợi.

        Ví dụ:
            Giả sử cache đang có thứ tự vào [101, 102] với 101: "Trang A", 102: "Trang B":
            - cache.get(101) -> "Trang A", thứ tự hàng đợi VẪN giữ nguyên [101, 102] (khác với LRU).
            - cache.get(999) -> None (không có trong cache).
        """
        return self._store.get(key)

    def put(self, key: int, value: Any) -> None:
        """
        Chèn mới hoặc cập nhật giá trị của key; gọi evict() nếu cache đã đầy.

        Ví dụ:
            Với FIFOCache(capacity=2) đang chứa [101: "A", 102: "B"]:
            - cache.put(101, "A_mới") -> Cập nhật giá trị của 101, KHÔNG gọi evict(), thứ tự vẫn là [101, 102].
            - cache.put(103, "C")     -> Cache đầy nên gọi evict() đuổi 101, rồi chèn 103 thành [102, 103].
        """
        if key in self._store:
            self._store[key] = value
            return

        if len(self._store) >= self.capacity:
            self.evict()

        self._queue.append(key)
        self._store[key] = value

    def evict(self) -> Optional[int]:
        """
        Loại bỏ phần tử được nạp vào cache sớm nhất (đầu hàng đợi).

        Ví dụ:
            - Hàng đợi đang có [101, 102, 103] (101 vào sớm nhất):
              cache.evict() -> Xóa 101 khỏi _queue và _store, tăng stats.evictions lên 1, trả về 101.
            - Hàng đợi rỗng []: cache.evict() -> Trả về None, stats.evictions không đổi.
        """
        if not self._queue:
            return None

        oldest_key = self._queue.popleft()
        del self._store[oldest_key]
        self.stats.evictions += 1
        return oldest_key

    def get_keys(self) -> List[int]:
        """
        Trả về danh sách các key hiện có trong cache theo thứ tự FIFO (cũ nhất -> mới nhất).

        Ví dụ:
            Sau khi nạp lần lượt các trang 10, 20, 30 vào FIFOCache(3):
            cache.get_keys() -> [10, 20, 30] (10 là phần tử sẽ bị đuổi tiếp theo nếu cache đầy).
        """
        return list(self._queue)

    def reset(self) -> None:
        """
        Đặt lại toàn bộ thống kê và dữ liệu lưu trữ trong cache.

        Ví dụ:
            cache.reset() -> Đưa stats về 0, đồng thời làm rỗng _queue ([]) và _store ({}).
        """
        super().reset()
        self._queue.clear()
        self._store.clear()
