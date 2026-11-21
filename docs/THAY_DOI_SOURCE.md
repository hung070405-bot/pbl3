# Bản đồ source và thay đổi có chủ đích

## 1. Phần kế thừa

- Mô hình 3 UAV, 200 user, HAP, access RF và backhaul FSO.
- Điều khiển vị trí ngang bằng năm action, bước 20 m, độ cao UAV 250 m.
- Giới hạn vùng phủ 250 m và ràng buộc dung lượng FSO khi gán user.
- Reward kết hợp toàn cục / cục bộ, ngưỡng 0,6 Gbps, phạt vùng phủ chồng lấn.
- Ý tưởng observation gồm vị trí UAV, heatmap user và bản đồ mây.
- Q-learning với replay buffer, target network, epsilon-greedy.

Không tái sử dụng model cũ để kết luận về môi trường mới. Các model `q_net_uav*.pth` đã kiểm tra có lớp đầu nhận **292** đặc trưng, trong khi nhánh `testing_multi_true.py` tạo **142** đặc trưng. Cấu hình và các module nguồn chưa thống nhất. Model gốc được lưu để đối chiếu, không tự chuyển hoặc gắn nhãn thành model của bản mới.

## 2. Ánh xạ file

| Source thầy | Bản chạy chuẩn hóa |
|---|---|
| `formular/parameters.py` | `ntn/config.py`, `configs/default.json` |
| `formular/RF_Link.py` | `ntn/physics.py::rf_rates` |
| `formular/vector_FSO.py` | `ntn/physics.py::FSOModel` |
| Mobility, mây, observation, reward trong `testing_multi_true.py` | `ntn/environment.py` |
| Huấn luyện trong `train.py` / notebook | `ntn/agent.py`, `ntn/experiment.py::train` |
| Testing / biểu đồ / GIF | `rollout`, `evaluate`, `ntn/visuals.py` |
| Không có một điểm vào thống nhất | `run.py` |
| Kết quả animation rời | `web/index.html`, server local |

## 3. Sửa lỗi và sự không thống nhất

| Điểm trong source | Cách xử lý |
|---|---|
| `train.py` dùng QNetwork nhưng `training.py` hiện đã chuyển sang Actor/Critic | Xây dựng nhánh QNetwork độc lập và đồng bộ |
| Nhiều hàm mặc định CUDA, hằng số nằm trên device toàn cục | Môi trường NumPy CPU; mạng chọn backend và device rõ ràng |
| HAP 20 km nhưng PARAMS FSO đặt 500 km | Thống nhất độ cao HAP = 20 km trong cả hình học và tích phân |
| `N=200` cố định trong công thức RF | Dùng số user thực tế trong cấu hình |
| `dx=5/(n-1)` nhưng gamma bắt đầu 0,01 | Tích phân trực tiếp theo vector gamma |
| Cloud wrap-around có thể vượt chiều rộng sau thời gian dài | Dải mây tuần hoàn bằng nội suy với tọa độ wrap |
| Nhiều phiên bản state và mạng | Một định nghĩa observation: 6+36+100=142 chiều |
| Có khả năng dùng user/mây của thời điểm cũ trong next observation | `step` tăng thời gian rồi tính cả reward và next observation ở t+1 |
| Công thức PDF FSO có tích giữa exp rất lớn và erfc rất nhỏ | Tính tương đương trong log-space, kiểm tra giá trị hữu hạn |

## 4. Những thay đổi mô hình / huấn luyện, không gọi là “sửa lỗi”

- Heatmap user chuẩn hóa theo tổng số user cấu hình, thay cho chia theo max của heatmap. Định nghĩa “user của UAV i hoặc HAP” được giữ lại. Cả DQN và Double DQN dùng cùng observation này.
- Mạng mặc định 142 → 128 → 64 → 5 để chạy CPU thuận tiện; nhánh QNetwork `testing_multi_true.py` dùng 256 → 128 → 64. Có thể chỉnh `hidden` thành `[256,128,64]` trong JSON rồi train lại để thử kiến trúc đó.
- Dải mây biểu diễn trực tiếp trên lưới 10×50 và nội suy dịch chuyển thay cho sinh ảnh 1500×7500. Observation cloud 10×10; tại UAV lấy giá trị ô đang chứa nó. Đây là giảm độ phân giải mô phỏng, cần nêu trong báo cáo.
- Mobility vẫn có 20% user di động, dạng cập nhật Gauss–Markov, nhưng vector hóa, không cho tốc độ âm và clip tại biên. Không tuyên bố giống từng quỹ đạo ngẫu nhiên của source.
- Tích phân theo độ cao FSO dùng 2048 điểm thay cho 512 điểm ở module vector gốc. Phần tích phân gamma vẫn dùng 200 điểm, miền [0.01,5].
- Train mặc định 120 bước/episode để thực nghiệm ban đầu; có thể dùng `--steps 300` giống thời lượng ở nhánh source.
- Adam, Huber loss, gradient clipping và lịch epsilon được dùng thống nhất. Các tham số mới nằm trong `configs/default.json`; không gán là tham số gốc của thầy.
- Lưu model NPZ cùng metadata; cho phép nạp giữa NumPy và PyTorch. Hai backend có thể có sai khác số học và khởi tạo, nên một cặp thực nghiệm phải dùng cùng backend.

## 5. Đóng góp mở rộng của bản này

1. **Dueling Double DQN (D3QN) & Dueling DQN**: Bổ sung kiến trúc Dueling tách luồng State-Value $V(s)$ và Advantage $A(s,a)$, bám sát thuật toán của bài báo Wang & Farooq 2023. Hỗ trợ đầy đủ cả backend NumPy CPU và PyTorch.
2. **Double DQN**: chỉ thay cách tính target, giữ cùng architecture / observation / reward để so sánh.
3. **Mô hình Năng lượng UAV & Hiệu quả Năng lượng (EE)**: Tính công suất tiêu thụ thực tế (Hovering 120W, Moving 160W, Communication 3.5W) và chỉ số Energy Efficiency (Mbit/Joule) trong suốt quá trình hoạt động.
4. **Hỗ trợ Parameter Sharing (Shared Q-Network)**: Cho phép cả 3 UAV chia sẻ cùng một mạng Q-Network, giúp tăng gấp 3 lần tốc độ tích lũy trải nghiệm.
5. **Baseline**: fixed, random, greedy một bước.
6. **Quy trình đánh giá**: seed train, validation, test riêng; cùng scenario cho mọi policy; mean/std, manifest và log.
7. **Ablation thông tin mây**: ẩn cloud ở observation nhưng giữ mây trong môi trường vật lý.
8. **Khả năng dùng và học**: giao diện local mở rộng chọn D3QN, launcher Windows/Linux, hướng dẫn và kiểm thử (19 unit tests).

Double DQN là thuật toán đã có trong tài liệu nghiên cứu, không phải thuật toán mới do nhóm phát minh. Đóng góp của nhóm trong môn học có thể là áp dụng, tích hợp và đánh giá nó trong mô hình cụ thể này, cùng các phần nhóm tự thực hiện và hiểu được.

Trong báo cáo, cần chia rõ: “kế thừa từ source giảng viên”, “chuẩn hóa để chạy”, “biến thể / thực nghiệm nhóm bổ sung”.
