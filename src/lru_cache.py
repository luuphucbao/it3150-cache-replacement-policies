"""Cài đặt chính sách thay thế bộ nhớ đệm Least Recently Used (LRU) với độ phức tạp O(1).

Tổng quan nội dung file:
- _Node: nút trong danh sách liên kết đôi (dùng __slots__ để tiết kiệm bộ nhớ RAM và tăng tốc truy cập).
- DoublyLinkedList: danh sách liên kết đôi có 2 sentinel node (head và tail) giúp chèn/xóa không cần rẽ nhánh biên.
  + Ngay sau head là MRU (vừa dùng gần nhất); ngay trước tail là LRU (lâu chưa dùng nhất).
- LRUCache (kế thừa BaseCache): kết hợp dict (_map) để tìm node O(1) + DoublyLinkedList (_dll) để đổi thứ tự O(1).
"""

from typing import Any, Dict, List, Optional

from .base_cache import BaseCache


class _Node:
    """Node trong danh sách liên kết đôi lưu trữ cặp key-value."""

    __slots__ = ("key", "value", "prev", "next")

    def __init__(self, key: Optional[int] = None, value: Any = None):
        """
        Khởi tạo một node dữ liệu hoặc node canh gác (sentinel node).

        Ví dụ:
            - Node dữ liệu: _Node(key=101, value="Trang A")
            - Sentinel node: _Node() -> key=None, value=None (dùng làm head/tail giả).
        """
        self.key: Optional[int] = key
        self.value: Any = value
        self.prev: Optional[_Node] = None
        self.next: Optional[_Node] = None


class DoublyLinkedList:
    """Danh sách liên kết đôi sử dụng hai Sentinel Nodes (head và tail) để thao tác O(1)."""

    def __init__(self):
        """
        Khởi tạo danh sách rỗng chỉ gồm 2 sentinel nodes nối trực tiếp với nhau.

        Ví dụ:
            Trạng thái ban đầu: head <-> tail (không có node dữ liệu ở giữa).
        """
        self.head = _Node()
        self.tail = _Node()
        self.head.next = self.tail
        self.tail.prev = self.head

    def add_to_head(self, node: _Node) -> None:
        """
        Chèn node ngay sau sentinel head (vị trí Most Recently Used).

        Ví dụ:
            Danh sách đang là: head <-> [20] <-> [10] <-> tail.
            Gọi add_to_head(node_30) -> head <-> [30] <-> [20] <-> [10] <-> tail.
        """
        first = self.head.next
        node.prev = self.head
        node.next = first
        self.head.next = node
        if first is not None:
            first.prev = node

    def remove_node(self, node: _Node) -> None:
        """
        Gỡ bỏ một node bất kỳ khỏi danh sách liên kết đôi.

        Ví dụ:
            Danh sách đang là: head <-> [30] <-> [20] <-> [10] <-> tail.
            Gọi remove_node(node_20) -> Nối trực tiếp [30] <-> [10] và ngắt con trỏ của node_20.
        """
        prev_node = node.prev
        next_node = node.next
        if prev_node is not None:
            prev_node.next = next_node
        if next_node is not None:
            next_node.prev = prev_node
        node.prev = None
        node.next = None

    def move_to_head(self, node: _Node) -> None:
        """
        Di chuyển node hiện có lên đầu danh sách (MRU).

        Ví dụ:
            Danh sách đang là: head <-> [30] <-> [20] <-> [10] <-> tail.
            Khi truy cập lại 10: move_to_head(node_10) -> head <-> [10] <-> [30] <-> [20] <-> tail.
        """
        self.remove_node(node)
        self.add_to_head(node)

    def pop_tail(self) -> Optional[_Node]:
        """
        Lấy và gỡ bỏ node ngay trước sentinel tail (vị trí Least Recently Used).

        Ví dụ:
            - Danh sách head <-> [10] <-> [30] <-> [20] <-> tail:
              pop_tail() -> Gỡ và trả về node_20, danh sách còn [10] <-> [30].
            - Danh sách rỗng (head <-> tail): pop_tail() -> Trả về None.
        """
        lru_node = self.tail.prev
        if lru_node is None or lru_node is self.head:
            return None
        self.remove_node(lru_node)
        return lru_node

    def to_keys(self) -> List[int]:
        """
        Xuất danh sách các key theo thứ tự từ MRU đến LRU.

        Ví dụ:
            Danh sách head <-> [10] <-> [30] <-> [20] <-> tail -> trả về [10, 30, 20].
        """
        keys: List[int] = []
        curr = self.head.next
        while curr is not None and curr is not self.tail:
            if curr.key is not None:
                keys.append(curr.key)
            curr = curr.next
        return keys

    def clear(self) -> None:
        """
        Xóa toàn bộ node dữ liệu, đưa danh sách về trạng thái rỗng.

        Ví dụ:
            Đưa danh sách bất kỳ về lại head <-> tail.
        """
        self.head.next = self.tail
        self.tail.prev = self.head


class LRUCache(BaseCache):
    """Cài đặt thuật toán thay thế bộ nhớ đệm Least Recently Used (LRU) đạt độ phức tạp O(1)."""

    def __init__(self, capacity: int, track_time: bool = True):
        """
        Khởi tạo LRUCache gồm bảng băm (_map) và danh sách liên kết đôi (_dll).

        Ví dụ:
            cache = LRUCache(capacity=3)  # Lưu tối đa 3 trang web, tự động đẩy trang ít dùng nhất.
        """
        super().__init__(capacity, track_time=track_time)
        self._map: Dict[int, _Node] = {}
        self._dll = DoublyLinkedList()

    def get(self, key: int) -> Optional[Any]:
        """
        Trả về giá trị của key và đưa node lên đầu danh sách (MRU) nếu có.

        Ví dụ:
            Giả sử cache đang có [20: "B", 10: "A"] (20 mới dùng hơn 10):
            - cache.get(10)  -> Trả về "A" và đẩy 10 lên đầu thành [10, 20] (khác với FIFO).
            - cache.get(999) -> Trả về None (không thay đổi danh sách).
        """
        node = self._map.get(key)
        if node is None:
            return None
        self._dll.move_to_head(node)
        return node.value

    def put(self, key: int, value: Any) -> None:
        """
        Chèn mới hoặc cập nhật key-value và đưa lên đầu; gọi evict() nếu cache đầy.

        Ví dụ:
            Với LRUCache(capacity=2) đang có [20: "B", 10: "A"] (MRU -> LRU):
            - cache.put(10, "A_mới") -> Cập nhật value của 10, đưa lên đầu thành [10, 20], KHÔNG evict.
            - cache.put(30, "C")     -> Đầy nên gọi evict() đuổi 20 (LRU), chèn 30 lên đầu thành [30, 10].
        """
        if key in self._map:
            node = self._map[key]
            node.value = value
            self._dll.move_to_head(node)
            return

        if len(self._map) >= self.capacity:
            self.evict()

        new_node = _Node(key=key, value=value)
        self._dll.add_to_head(new_node)
        self._map[key] = new_node

    def evict(self) -> Optional[int]:
        """
        Loại bỏ phần tử lâu nhất chưa được truy cập (cuối danh sách).

        Ví dụ:
            - Cache đang có [30, 10, 20] (MRU -> LRU):
              cache.evict() -> Gỡ 20 ở cuối _dll, xóa 20 khỏi _map, tăng stats.evictions lên 1, trả về 20.
            - Cache rỗng: cache.evict() -> Trả về None.
        """
        lru_node = self._dll.pop_tail()
        if lru_node is None or lru_node.key is None:
            return None

        del self._map[lru_node.key]
        self.stats.evictions += 1
        return lru_node.key

    def get_keys(self) -> List[int]:
        """
        Trả về danh sách các key hiện có trong cache theo thứ tự MRU -> LRU.

        Ví dụ:
            Sau khi nạp 10, 20, 30 rồi truy cập lại 10:
            cache.get_keys() -> [10, 30, 20] (10 mới dùng nhất ở đầu, 20 sẽ bị đuổi tiếp theo).
        """
        return self._dll.to_keys()

    def reset(self) -> None:
        """
        Đặt lại toàn bộ thống kê và dữ liệu lưu trữ trong cache.

        Ví dụ:
            cache.reset() -> Đưa stats về 0, xóa sạch _map ({}) và đưa _dll về head <-> tail.
        """
        super().reset()
        self._map.clear()
        self._dll.clear()
