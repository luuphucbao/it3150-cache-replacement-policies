"""Cài đặt chính sách thay thế bộ nhớ đệm Least Frequently Used (LFU) với độ phức tạp O(1).

Tổng quan nội dung file:
- _LFUNode: nút dữ liệu có thêm trường freq (tần suất truy cập), dùng __slots__ để tối ưu RAM.
- _FreqDoublyLinkedList: danh sách liên kết đôi cho các phần tử cùng mức tần suất (duy trì thứ tự MRU -> LRU).
- LFUCache (kế thừa BaseCache): kết hợp:
  + _key_map: tra cứu key -> node trong O(1).
  + _freq_map: ánh xạ tần suất (int) -> danh sách liên kết đôi các node có cùng tần suất.
  + _min_freq: lưu tần suất nhỏ nhất hiện có để evict() không cần duyệt toàn bộ bảng băm.
Tie-breaking: khi nhiều phần tử cùng tần suất nhỏ nhất, đuổi phần tử ít được dùng gần nhất (cuối danh sách).
"""

from typing import Any, Dict, List, Optional

from .base_cache import BaseCache


class _LFUNode:
    """Node trong danh sách liên kết đôi của LFU, lưu thêm tần suất truy cập."""

    __slots__ = ("key", "value", "freq", "prev", "next")

    def __init__(self, key: Optional[int] = None, value: Any = None, freq: int = 1):
        """Khởi tạo node lưu cặp key-value cùng tần suất truy cập ban đầu."""
        self.key: Optional[int] = key
        self.value: Any = value
        self.freq: int = freq
        self.prev: Optional[_LFUNode] = None
        self.next: Optional[_LFUNode] = None


class _FreqDoublyLinkedList:
    """Danh sách liên kết đôi có 2 sentinel node cho các phần tử có cùng tần suất."""

    def __init__(self) -> None:
        """Khởi tạo danh sách rỗng gồm hai sentinel nodes head và tail."""
        self.head = _LFUNode()
        self.tail = _LFUNode()
        self.head.next = self.tail
        self.tail.prev = self.head
        self.size: int = 0

    def add_to_head(self, node: _LFUNode) -> None:
        """Chèn node vào đầu danh sách (mới dùng gần nhất trong cùng mức tần suất)."""
        first = self.head.next
        node.prev = self.head
        node.next = first
        self.head.next = node
        if first is not None:
            first.prev = node
        self.size += 1

    def remove_node(self, node: _LFUNode) -> None:
        """Gỡ một node khỏi danh sách trong O(1)."""
        prev_node = node.prev
        next_node = node.next
        if prev_node is not None:
            prev_node.next = next_node
        if next_node is not None:
            next_node.prev = prev_node
        node.prev = None
        node.next = None
        self.size -= 1

    def pop_tail(self) -> Optional[_LFUNode]:
        """Lấy và gỡ node ít dùng gần nhất (LRU) trong cùng mức tần suất."""
        lru_node = self.tail.prev
        if lru_node is None or lru_node is self.head:
            return None
        self.remove_node(lru_node)
        return lru_node

    def is_empty(self) -> bool:
        """Kiểm tra danh sách tần suất hiện tại có rỗng hay không."""
        return self.size == 0

    def to_keys(self) -> List[int]:
        """Xuất danh sách các key trong cùng mức tần suất theo thứ tự MRU -> LRU."""
        keys: List[int] = []
        curr = self.head.next
        while curr is not None and curr is not self.tail:
            if curr.key is not None:
                keys.append(curr.key)
            curr = curr.next
        return keys


class LFUCache(BaseCache):
    """
    Cài đặt thuật toán thay thế bộ nhớ đệm Least Frequently Used (LFU) đạt độ phức tạp O(1).

    Khi nhiều phần tử có cùng tần suất nhỏ nhất, phần tử ít được truy cập gần nhất
    (LRU tie-breaking) sẽ bị loại bỏ trước.
    """

    def __init__(self, capacity: int, track_time: bool = True):
        """
        Khởi tạo LFUCache gồm bảng băm khóa (_key_map), bảng băm tần suất (_freq_map)
        và biến theo dõi tần suất nhỏ nhất (_min_freq).
        """
        super().__init__(capacity, track_time=track_time)
        self._key_map: Dict[int, _LFUNode] = {}
        self._freq_map: Dict[int, _FreqDoublyLinkedList] = {}
        self._min_freq: int = 0

    def _promote(self, node: _LFUNode) -> None:
        """Tăng tần suất của node từ f lên f + 1 và cập nhật _min_freq trong O(1)."""
        old_freq = node.freq
        old_list = self._freq_map[old_freq]
        old_list.remove_node(node)

        # Nếu nhóm tần suất cũ đã rỗng thì xóa hẳn khỏi _freq_map để tránh rò rỉ bộ nhớ;
        # nếu đây chính là _min_freq thì _min_freq chắc chắn tăng lên đúng 1 đơn vị (chính node này vừa lên f + 1)
        if old_list.is_empty():
            del self._freq_map[old_freq]
            if old_freq == self._min_freq:
                self._min_freq += 1

        new_freq = old_freq + 1
        node.freq = new_freq
        new_list = self._freq_map.get(new_freq)
        if new_list is None:
            new_list = _FreqDoublyLinkedList()
            self._freq_map[new_freq] = new_list
        # Chèn vào đầu nhóm tần suất mới (coi là MRU trong nhóm đó)
        new_list.add_to_head(node)

    def get(self, key: int) -> Optional[Any]:
        """Trả về giá trị của key và tăng tần suất truy cập nếu có trong cache."""
        node = self._key_map.get(key)
        if node is None:
            return None
        self._promote(node)
        return node.value

    def put(self, key: int, value: Any) -> None:
        """Chèn mới hoặc cập nhật key-value; gọi evict() nếu cache đã đầy."""
        existing = self._key_map.get(key)
        if existing is not None:
            existing.value = value
            self._promote(existing)
            return

        if len(self._key_map) >= self.capacity:
            self.evict()

        new_node = _LFUNode(key=key, value=value, freq=1)
        freq_list = self._freq_map.get(1)
        if freq_list is None:
            freq_list = _FreqDoublyLinkedList()
            self._freq_map[1] = freq_list
        freq_list.add_to_head(new_node)
        self._key_map[key] = new_node
        # Phần tử mới chèn luôn có tần suất = 1 nên _min_freq đặt lại về 1
        self._min_freq = 1

    def evict(self) -> Optional[int]:
        """Loại bỏ phần tử có tần suất thấp nhất (và cũ nhất nếu cùng tần suất)."""
        if not self._key_map:
            return None

        # Nhánh phòng vệ: nếu _min_freq hiện tại bị rỗng/lệch, lấy lại khóa nhỏ nhất trong _freq_map
        min_list = self._freq_map.get(self._min_freq)
        if min_list is None or min_list.is_empty():
            self._min_freq = min(self._freq_map)
            min_list = self._freq_map[self._min_freq]

        # Lấy phần tử ở cuối danh sách (LRU trong cùng mức tần suất nhỏ nhất) làm nạn nhân
        victim = min_list.pop_tail()
        if victim is None or victim.key is None:
            return None

        if min_list.is_empty():
            del self._freq_map[self._min_freq]
            if not self._freq_map:
                self._min_freq = 0

        del self._key_map[victim.key]
        self.stats.evictions += 1
        return victim.key

    def get_keys(self) -> List[int]:
        """Trả về danh sách key theo thứ tự tần suất giảm dần (MRU -> LRU trong cùng tần suất)."""
        keys: List[int] = []
        for freq in sorted(self._freq_map.keys(), reverse=True):
            keys.extend(self._freq_map[freq].to_keys())
        return keys

    def reset(self) -> None:
        """Đặt lại toàn bộ thống kê và dữ liệu lưu trữ trong cache."""
        super().reset()
        self._key_map.clear()
        self._freq_map.clear()
        self._min_freq = 0
