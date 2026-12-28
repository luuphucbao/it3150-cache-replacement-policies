# Khảo sát Chính sách Thay thế Bộ nhớ đệm (Cache Replacement Policies)

- **Học phần:** Project I (IT3150) — Đề tài 17 (Hướng Nghiên cứu thực nghiệm)
- **Sinh viên thực hiện:** Lưu Phúc Bảo (MSSV: 202416131)
- **Giảng viên hướng dẫn:** Thầy Nguyễn Hoàng Long

## 1. Giới thiệu

Dự án cài đặt, kiểm chứng và đánh giá thực nghiệm ba thuật toán thay thế bộ nhớ đệm với độ phức tạp $O(1)$ cho các thao tác tra cứu, chèn và loại bỏ:

- **FIFO (First-In First-Out):** `collections.deque` + `dict`
- **LRU (Least Recently Used):** Danh sách liên kết đôi (2 sentinel nodes) + `dict`
- **LFU (Least Frequently Used):** Hai bảng băm (`_key_map`, `_freq_map`) kết hợp danh sách liên kết đôi theo từng mức tần suất (phá hòa theo LRU)

Hệ thống đánh giá hiệu năng (Hit Ratio, Evictions, độ trễ xử lý thuần) trên 4 kịch bản truy cập mô phỏng: **Uniform**, **Zipfian** ($\alpha = 1{,}05$), **Sequential** (Cache Thrashing) và **Locality Shift** (Cache Pollution).

## 2. Cấu trúc thư mục

```text
.
├── pytest.ini                   # Cấu hình pytest (pythonpath = .)
├── requirements.txt             # Danh sách thư viện Python cần thiết
├── README.md                    # Tài liệu hướng dẫn sử dụng dự án
├── src/
│   ├── __init__.py              # Export các lớp cache và TraceGenerator
│   ├── base_cache.py            # Lớp trừu tượng BaseCache và thống kê CacheStats (có track_time)
│   ├── fifo_cache.py            # Cài đặt FIFOCache O(1)
│   ├── lru_cache.py             # Cài đặt LRUCache O(1) với DoublyLinkedList
│   ├── lfu_cache.py             # Cài đặt LFUCache O(1) với _min_freq
│   ├── demo.py                  # Chương trình dòng lệnh chạy thử và so sánh nhanh FIFO / LRU / LFU
│   ├── trace_generator.py       # Bộ sinh luồng truy cập (Uniform, Zipfian, Sequential, Locality Shift)
│   ├── generate_traces.py       # Sinh 33 file .trace chuẩn Tầng 1 và biểu đồ phân bố tần suất
│   ├── benchmark_tier1.py       # Thực nghiệm Tầng 1 (FIFO vs LRU, 264 cấu hình)
│   ├── plot_tier1.py            # Xuất 3 biểu đồ phân tích Tầng 1
│   ├── benchmark_tier2.py       # Thực nghiệm Tầng 2 (FIFO vs LRU vs LFU, track_time=False)
│   └── plot_tier2.py            # Xuất 3 biểu đồ phân tích Tầng 2 (gồm cửa sổ trượt Locality Shift)
├── tests/
│   ├── test_correctness.py      # Kiểm thử từng bước FIFO/LRU, nghịch lý Bélády, test biên (15 tests)
│   ├── test_trace_generator.py  # Kiểm thử bộ sinh trace và lưu/đọc file .trace (24 tests)
│   ├── test_benchmark_tier1.py  # Kiểm thử pipeline benchmark & vẽ biểu đồ Tầng 1 (3 tests)
│   ├── test_lfu.py              # Kiểm thử LFU từng bước, _min_freq và cờ track_time (12 tests)
│   ├── test_benchmark_tier2.py  # Kiểm thử pipeline Tầng 2 và hiện tượng Cache Pollution (3 tests)
│   └── test_demo.py             # Kiểm thử CLI demo.py, kiểm tra tham số và xuất biểu đồ (17 tests)
├── data/                        # Kết quả thực nghiệm dạng CSV (Tầng 1, Tầng 2 tổng hợp & cửa sổ trượt)
├── demo_results/                # Biểu đồ xuất ra từ công cụ CLI src/demo.py
└── images/                      # Các biểu đồ phân tích và ảnh kết quả kiểm thử
```

> Lưu ý: Thư mục `traces/` (~9,5 MB, 38 file `.trace`) không đưa lên Git để giữ repository gọn nhẹ; có thể tái tạo nhanh bằng lệnh ở Mục 4.2 và 4.4.

## 3. Yêu cầu môi trường & Cài đặt

- Python **3.10+**
- Các thư viện cần thiết: `numpy`, `pandas`, `matplotlib`, `pytest`

Cài đặt nhanh bằng `pip`:

```bash
pip install -r requirements.txt
```

## 4. Hướng dẫn chạy

### 4.1. Chạy toàn bộ bộ kiểm thử tự động

```bash
pytest -v
```

### 4.2. Tái tạo dữ liệu `.trace` (Tầng 1)

Sinh lại toàn bộ 33 file `.trace` trong `traces/` (độ dài `10k`, `50k`, `100k` cho Uniform, Zipfian và Sequential) cùng biểu đồ phân bố tần suất `images/trace_distributions.png`:

```bash
python -m src.generate_traces
```

### 4.3. Chạy benchmark và vẽ biểu đồ Tầng 1 (FIFO vs. LRU)

```bash
python -m src.benchmark_tier1
python -m src.plot_tier1
```

- Số liệu lưu tại: `data/benchmark_tier1_results.csv` (264 dòng).
- Biểu đồ xuất vào: `images/tier1_hit_ratio_vs_capacity.png`, `images/tier1_hit_ratio_by_length.png`, `images/tier1_sim_time_comparison.png`.

### 4.4. Chạy benchmark và vẽ biểu đồ Tầng 2 (FIFO vs. LRU vs. LFU)

Script tự động sinh 5 file `locality_shift_100k_seed{0..4}.trace` nếu chưa có, sau đó chạy đo đồng bộ cả 3 thuật toán với `track_time=False`:

```bash
python -m src.benchmark_tier2
python -m src.plot_tier2
```

- Số liệu lưu tại: `data/benchmark_tier2_results.csv` (120 dòng) và `data/benchmark_tier2_windowed.csv` (750 dòng).
- Biểu đồ xuất vào: `images/tier2_hit_ratio_vs_capacity.png`, `images/tier2_locality_shift_windowed.png`, `images/tier2_latency_comparison.png`.

### 4.5. Chạy chương trình trình diễn dòng lệnh (`src/demo.py`)

Xem danh sách đầy đủ tham số:

```bash
python -m src.demo --help
```

Một số lệnh ví dụ:

```bash
# So sánh cả 3 thuật toán trên Zipfian (mặc định: C=100, N_req=50.000, alpha=1.05, seed=0)
python -m src.demo

# Khảo sát hiện tượng Cache Pollution trên Locality Shift và lưu biểu đồ PNG vào demo_results/
python -m src.demo --algo all --dist locality_shift -c 100 -n 100000 --seed 0 --plot demo_locality_shift.png

# Chạy riêng thuật toán LRU trên phân bố Uniform với dung lượng C=50
python -m src.demo --algo lru --dist uniform -c 50 -n 20000 --seed 42
```

## 5. Tóm tắt kết quả thực nghiệm & Khuyến nghị

Trên bộ dữ liệu 100.000 truy cập ($N = 1.000$ khóa, trung bình qua 5 `seed`, tắt timer từng bước ở Tầng 2):

| Kịch bản | $C$ | FIFO Hit Ratio (%) | LRU Hit Ratio (%) | LFU Hit Ratio (%) | Ghi chú |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Uniform | 100 | 9,99 | 10,00 | — | Tiệm cận tỷ lệ $C/N$ |
| Sequential ($K=1000$) | $\le 500$ | 0,00 | 0,00 | — | Hiện tượng Cache Thrashing |
| Zipfian tĩnh ($\alpha=1{,}05$) | 10 | 22,00 | 25,59 | **38,45** | LFU vượt trội rõ nhất khi cache nhỏ |
| Zipfian tĩnh ($\alpha=1{,}05$) | 100 | 56,93 | 62,53 | **69,59** | LFU giữ tập khóa nóng ổn định nhất |
| Locality Shift (P1 / P2) | 100 | 65,00 / 65,16 | **70,39 / 70,55** | 75,87 / **4,49** | LFU bị Cache Pollution nặng ở pha 2 |
| Độ trễ thuần TB (Zipfian) | 10–500 | **0,37 $\mu\text{s/op}$** | 0,66 $\mu\text{s/op}$ | 1,43 $\mu\text{s/op}$ | FIFO nhanh hơn LRU ~1,8x, LFU ~3,9x |

**Khuyến nghị lựa chọn thực tiễn:**

- **LRU:** Lựa chọn cân bằng nhất cho hệ thống có tập dữ liệu nóng thay đổi theo thời gian (như Web Caching, Memcached/Redis thường dùng LRU hoặc biến thể xấp xỉ) nhờ Hit Ratio cao, thích ứng nhanh khi chuyển pha và độ trễ vừa phải.
- **LFU:** Phù hợp khi phân bố truy cập ổn định lâu dài và dung lượng cache nhỏ; với workload biến đổi theo thời gian cần kết hợp cơ chế suy giảm tần suất (*LFU-Aging* / *W-TinyLFU*) để tránh *Cache Pollution*.
- **FIFO:** Có độ trễ thấp nhất và cài đặt đơn giản nhất, thích hợp cho hệ thống tài nguyên hạn chế hoặc dữ liệu gần phân bố đều, nhưng chịu hạn chế về nghịch lý Bélády và Hit Ratio thấp trên dữ liệu lệch phân bố.
