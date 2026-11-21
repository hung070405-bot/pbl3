# NTN DRL — Bắt đầu từ đây

Project học tập cho đề tài **Ứng dụng DRL vào thiết bị mạng NTN**. Bài toán cụ thể: điều khiển vị trí ngang của 3 UAV để phục vụ người dùng qua RF, trong khi backhaul UAV–HAP dùng FSO và chịu ảnh hưởng của mây.

Bạn có thể chạy demo ngay bằng model đi kèm. Sau đó tự huấn luyện, so sánh DQN với Double DQN và đọc từng phần code. Cần Internet lúc cài thư viện; mô phỏng và huấn luyện hoạt động offline sau khi cài xong.

## 1. Những gì đã có

| Chức năng | Cách sử dụng |
|---|---|
| Giao diện bản đồ, phát/tạm dừng, tua từng bước | `run.py demo` |
| DQN, Double DQN đã huấn luyện để demo | `models/` |
| UAV đứng yên, ngẫu nhiên, greedy | Chọn trong giao diện |
| Tự huấn luyện model | `run.py train` |
| So sánh trên cùng kịch bản test | `run.py evaluate` |
| Xuất CSV, biểu đồ, GIF, thông tin thực nghiệm | `outputs/` |
| Kiểm tra cài đặt và kiểm thử chức năng | `run.py doctor`, `run.py test` |
| Học cấu trúc code và chuẩn bị bảo vệ | `docs/HOC_VA_BAO_VE.md` |

**Bản chạy này là bản chuẩn hóa và phát triển từ source thầy, không phải bản tái hiện nguyên trạng kết quả bài báo.** Xem `docs/THAY_DOI_SOURCE.md` trước khi viết báo cáo. Source gốc được giữ riêng trong `provenance/source_teacher/` để đối chiếu.

## 2. Chạy trên Windows

1. Cài Python **3.11 hoặc 3.12** từ https://www.python.org/downloads/windows/ và chọn **Add Python to PATH**. Nếu máy đã có Python phù hợp thì bỏ qua bước này.
2. Giải nén ZIP. Mở thư mục `NTN_DRL_Project` (thư mục chứa `run.py`).
3. Nhấp đúp **`setup_windows.bat`**. Chờ cài đặt đến khi có dòng “Cai dat xong”.
4. Nhấp đúp **`start_windows.bat`**. Trình duyệt mở giao diện.
5. Nếu không tự mở, truy cập **http://127.0.0.1:8765**. Giữ cửa sổ terminal đang chạy.

Không cần cài Jupyter, VS Code hoặc CUDA để chạy demo. Nếu dùng VS Code: File → Open Folder → chọn `NTN_DRL_Project`; chọn interpreter `.venv\Scripts\python.exe`.

Lệnh trong PowerShell, khi terminal đang ở thư mục project:

```powershell
.\.venv\Scripts\python.exe run.py doctor
.\.venv\Scripts\python.exe run.py test
.\.venv\Scripts\python.exe run.py demo
```

## 3. Chạy trên Linux

Mở terminal trong thư mục project:

```bash
bash setup_linux.sh
bash start_linux.sh
```

Nếu báo thiếu `venv`, trên Ubuntu/Debian có thể cài:

```bash
sudo apt install python3-venv
```

Lệnh kiểm tra và khởi chạy trực tiếp:

```bash
.venv/bin/python run.py doctor
.venv/bin/python run.py test
.venv/bin/python run.py demo
```

Để dùng các lệnh ngắn `python ...` trong các phần sau:

```bash
source .venv/bin/activate
```

Trên Windows, thay `python` bằng `.\.venv\Scripts\python.exe` nếu chưa kích hoạt môi trường. Trong CMD có thể chạy `.venv\Scripts\activate.bat`.

## 4. Lần đầu mở demo, làm gì?

1. Chọn **Fixed**, seed **30000**, **120 bước**, nhấn **Chạy mô phỏng**.
2. Nhấn **Phát**. Quan sát người dùng, vùng phủ và mây; UAV đứng yên.
3. Đổi sang **Random**, giữ nguyên seed và số bước. UAV di chuyển ngẫu nhiên.
4. Đổi sang **DQN**, rồi **Double DQN**, vẫn cùng seed và số bước.
5. Tua thanh thời gian: xem tốc độ qua từng UAV có bị giới hạn bởi backhaul không.
6. Mở tab **Kết quả mẫu** để so sánh trung bình nhiều kịch bản; không kết luận chỉ từ một animation.

Người dùng màu xám đang được HAP phục vụ trực tiếp, không đồng nghĩa mất kết nối. Vòng tròn là phạm vi phủ RF trên mặt đất. Dấu sao ở giữa là **hình chiếu của HAP**, không phải trạm ở mặt đất. Reward có thể âm do các thành phần phạt; không phải lỗi chương trình.

## 5. Huấn luyện thử trước

Lệnh sau đủ kiểm tra tiến trình học, chưa đủ đánh giá chất lượng:

```bash
python run.py train --algorithm dqn --episodes 10 --steps 30 --out runs/thu_dqn --backend numpy --device cpu
```

Terminal hiển thị episode, epsilon, return và tốc độ qua UAV. Trong `runs/thu_dqn/` có:

| File / thư mục | Ý nghĩa |
|---|---|
| `config.json` | Tham số thực nghiệm |
| `training.csv` | Các giá trị qua từng episode |
| `best/weights.npz` | Model tốt nhất theo reward validation |
| `best/metadata.json` | Model được chọn ở episode nào, cấu hình, seed, backend |
| `latest/` | Model cuối cùng, hoặc model khi Ctrl+C |

**Best không nhất thiết được chọn ở episode cuối.** Chỉ số chọn là reward trên validation, không dùng dữ liệu test. Một episode là một lượt mô phỏng nhiều bước; một bước môi trường không đồng nghĩa một lần cập nhật mạng. Model được lưu dạng NPZ không cần GPU để nạp.

Thư mục đã có model không bị tự ghi đè: hãy chọn tên `--out` mới. Ctrl+C sẽ lưu model hiện tại, nhưng không có chức năng tiếp tục đầy đủ optimizer/replay từ checkpoint trong bản này.

## 6. Huấn luyện hai phương án để làm thực nghiệm

Giữ cùng cấu hình, số episode, seed và backend để so sánh:

```bash
python run.py train --algorithm dqn --episodes 500 --out runs/dqn_01 --seed 42
python run.py train --algorithm double --episodes 500 --out runs/double_01 --seed 42
```

Đây là điểm bắt đầu; quan sát validation trước khi quyết định tăng số episode. Không có một số episode đảm bảo hội tụ cho mọi cấu hình. Thời gian thực tế tùy máy, backend và số bước.

Đánh giá trên 10 kịch bản test riêng:

```bash
python run.py evaluate --dqn runs/dqn_01/best --double runs/double_01/best --seeds 20000,20001,20002,20003,20004,20005,20006,20007,20008,20009 --out outputs/thu_nghiem_01
```

Chạy giao diện với model bạn vừa huấn luyện:

```bash
python run.py demo --dqn runs/dqn_01/best --double runs/double_01/best
```

Tab “Kết quả mẫu” luôn là kết quả đi kèm; kết quả mới nằm ở thư mục `--out` bạn chọn. Giao diện sử dụng cấu hình mạng mặc định; nếu đã đổi cấu hình mạng thì đánh giá bằng CLI với `--config` tương ứng.

## 7. Đọc kết quả đúng cách

| Kết quả | Nội dung |
|---|---|
| `per_seed.csv` | Trung bình theo thời gian của từng policy trên từng scenario |
| `summary.csv` | Mean và sample std giữa các scenario |
| `comparison.png` | Biểu đồ so sánh các phương án |
| `training_dqn.png`, `training_double.png` | Return, epsilon và loss |
| `simulation_dqn.gif` | Quỹ đạo của DQN trên scenario test đầu |
| `manifest.json` | Cấu hình, test seed, nguồn model và thời điểm chạy |
| `demo_traces.json` | Dữ liệu từng bước của scenario đầu cho tất cả policy |

`network_gbps` = tốc độ của toàn bộ người dùng, bao gồm user qua HAP và user qua UAV. `uav_gbps` = tổng tốc độ qua ba UAV. `backhaul_gbps` = tổng dung lượng FSO. `uav_users` = số user được UAV phục vụ. `jain` = Jain fairness của tốc độ toàn bộ user, chỉ là chỉ số đánh giá, chưa nằm trong reward. `distance_m` = tổng quãng đường ngang của cả ba UAV trong episode, không phải năng lượng (J).

So sánh cùng seed để giữ cùng người dùng, mây và vị trí ban đầu. Test mặc định bắt đầu từ 20000; validation dùng 10000–10002; train bắt đầu từ seed cấu hình +100. Chương trình kiểm tra trùng seed train/validation đối với model được nạp.

Mean ± std **không phải khoảng tin cậy 95%**. Bộ model demo chỉ có một seed huấn luyện. Trước khi viết kết luận mạnh, nên huấn luyện lại với 3 seed, đánh giá trên 20 kịch bản chung, xem cả throughput và reward. Double DQN có thể tốt hơn hoặc kém hơn DQN trong thực nghiệm cụ thể.

`decision_ms` đo thời gian chọn action trên máy đang chạy, không gồm bước thực thi môi trường. Greedy cần tính thử nhiều action; mạng DQN chỉ suy luận Q. Chỉ số này phụ thuộc phần cứng, backend và cách triển khai; không xem là độ trễ mạng thực.

Khi đã quen các lệnh, có thể chạy tự động 3 seed huấn luyện và 20 scenario test cho mỗi seed:

```bash
python study.py --episodes 500 --training-seeds 42,43,44 --out outputs/study_01
```

Script chạy tuần tự và có thể mất thời gian đáng kể. `summary_between_training_seeds.csv` thể hiện biến động giữa các seed huấn luyện, không nhân số seed test thành số lần huấn luyện độc lập. Không dùng script này ngay trong buổi đầu làm quen.

## 8. Thực nghiệm thêm: thông tin mây có ích không?

```bash
python run.py train --algorithm dqn --no-cloud --episodes 500 --out runs/dqn_no_cloud --seed 42
python run.py evaluate --dqn runs/dqn_01/best --double runs/double_01/best --no-cloud-model runs/dqn_no_cloud/best --out outputs/cloud_ablation
```

`--no-cloud` chỉ làm các đặc trưng mây trong observation bằng 0. Mây **vẫn ảnh hưởng FSO**. Đây là ablation về thông tin quan sát, không phải môi trường không có mây.

## 9. GPU NVIDIA — tùy chọn

Bản CPU NumPy đủ chạy tất cả chức năng. Backend PyTorch hỗ trợ CPU và CUDA; không cần `torchvision` hoặc `torchaudio` cho project này.

Cài PyTorch đúng hệ điều hành và CUDA theo công cụ chính thức: https://pytorch.org/get-started/locally/ . Thực hiện lệnh cài trong `.venv`, sau đó chạy `python run.py doctor`. Nếu hiện `CUDA: True`:

```bash
python run.py train --algorithm double --episodes 500 --out runs/double_gpu --backend torch --device cuda
```

`--backend auto --device auto` chọn PyTorch khi có, dùng CUDA khi PyTorch thấy GPU; nếu chưa có PyTorch sẽ dùng NumPy CPU. Môi trường vật lý vẫn tính bằng NumPy trên CPU, nên GPU không nhất thiết nhanh hơn với mạng nhỏ này. Model demo được train bằng PyTorch CPU, nhưng giao diện nạp trọng số bằng NumPy CPU.

## 10. Lỗi thường gặp

| Triệu chứng | Cách xử lý |
|---|---|
| Windows không thấy `py` | Cài Python từ python.org, bật PATH, mở terminal mới |
| `ModuleNotFoundError` | Dùng đúng Python trong `.venv`; chạy lại setup |
| Trình duyệt không mở | Giữ terminal chạy, mở http://127.0.0.1:8765 |
| Cổng đã được dùng | `python run.py demo --port 8766` |
| Model không tồn tại | Chọn đúng thư mục `best` / `latest`, chứa cả metadata và weights |
| Cấu hình model không khớp | Dùng `evaluate --config` theo cấu hình lúc train, hoặc train lại |
| Phương án học chưa thắng Fixed/Greedy | Đọc validation, kiểm tra nhiều seed, tăng huấn luyện; không sửa số liệu |
| CPU NumPy chạy chậm | Thử PyTorch CPU; giảm episode/steps khi học cách dùng |
| Giao diện báo lỗi khi tính | Xem terminal; giữ seed không âm và số bước hợp lệ |

## 11. Chuẩn bị nộp bài

Thành viên nhóm cần hiểu mô hình, chạy lại ít nhất một lần train/evaluate và giải thích phần mình phụ trách. Bộ nộp nên có code, cấu hình, model nhóm đã train, log/CSV/biểu đồ, báo cáo, slide và demo. Không cần đưa `.venv` vào bộ nộp.

Chưa có rubric thầy nên project này chưa thể xác nhận đủ mọi yêu cầu chấm điểm. Nó cung cấp nền tảng mô phỏng chạy được, biến thể cải tiến và quy trình thực nghiệm để nhóm hoàn thiện nội dung môn học.

Đọc tiếp: `docs/HOC_VA_BAO_VE.md` → `docs/THAY_DOI_SOURCE.md` → `docs/MODEL_ASSUMPTIONS.md` → `docs/KET_QUA_MAU.md`.
