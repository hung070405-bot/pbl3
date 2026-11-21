# Phạm vi khoa học và định nghĩa mô hình

## Observation và action

Mỗi UAV nhận 142 giá trị: vị trí ngang của chính nó và hai UAV khác (6), heatmap user 6×6 (36), cloud 10×10 (100). Vị trí chia cho 1500, heatmap chia cho N, cloud chia cho 7.5. Không có độ cao / phân bổ công suất trong action. Năm action là +x, -x, +y, -y, đứng yên.

Các agent học độc lập, mỗi UAV có một mạng online / target riêng. Các agent khác cũng thay đổi chính sách trong quá trình học; môi trường quan sát của từng agent không hoàn toàn dừng. Heatmap và cloud grid là quan sát rút gọn, không phải toàn bộ state vật lý. Đây là cách mô hình hóa thực dụng cho đồ án, chưa có chứng minh Markov đầy đủ.

## Liên kết RF

Dùng mô hình LoS/NLoS của source, tần số 2 GHz, công suất UAV 35 dBm và HAP 40 dBm, băng thông 600 MHz. Mỗi user nhận B_RF/N như quy ước gốc. N0=-80.4 dBm được giữ là **công suất nhiễu hiệu dụng** ở mẫu tính SNR; comment trong source nói W/Hz không khớp các dòng thực thi vì không nhân thêm băng thông. Bản này không tự diễn giải đó là noise PSD đã được hiệu chuẩn.

Không mô phỏng đầy đủ scheduler theo tải, interference giữa UAV, packet queue, TCP, routing hoặc giao thức IAB 3GPP. Bài toán giữ sự cân bằng access/backhaul nhưng không tuyên bố là một mô phỏng giao thức IAB chuẩn, đặc biệt access RF và backhaul FSO là hai công nghệ khác nhau.

## Liên kết FSO

Kế thừa các công thức cloud attenuation, turbulence, pointing/jitter và PDF SNR trong module vector. HAP20 km/UAV250 m được dùng nhất quán. Công suất FSO6 dBm, băng thông3 GHz, bước sóng1.55 µm, receiver diameter8 cm và độ dày mây2 km được giữ từ source.

Tích phân dung lượng hiện tại chỉ trên gamma ∈ [0.01,5] theo miền source, **không phải tích phân toàn miền [0,∞)**. Chưa chứng minh phần tail bị cắt bỏ là nhỏ trong mọi cấu hình. Công thức `sigma_mod`, đơn vị nhiễu quang và các tham số thực nghiệm được kế thừa; chưa được hiệu chuẩn bằng đo đạc thiết bị. Bản20 km khắc phục sự không thống nhất cấu hình nhưng không chứng minh toàn bộ mô hình quang đã khớp một hệ NTN thật.

Đối chiếu công thức mới với module vector gốc sau khi đồng bộ HAP20 km, số điểm tích phân2048 và dx cho ba vị trí/CLWC thử nghiệm cho sai lệch tương đối dưới 1e-5. Kiểm tra này xác nhận việc chuyển công thức số học, không xác nhận tính đúng của mọi giả thiết vật lý. Xem `test_reference.py`.

Cloud là một lưới đại diện được dịch chuyển trên mặt phẳng. Hàm suy hao dùng CLWC tại ô chứa UAV và đường xiên hình học. Không tích phân bản đồ CLWC ba chiều dọc toàn bộ tia quang. Không có dữ liệu thời tiết thực.

## Gán người dùng và reward

Một user được UAV nhận nếu nằm trong bán kính250 m, tốc độ RF qua UAV tốt hơn qua HAP và dung lượng backhaul còn lại đủ. Xét user theo thứ tự chỉ số như source; lựa chọn này có thể gây thiên lệch ưu tiên user đầu. User chưa được UAV nhận được HAP phục vụ trực tiếp theo mô hình RF; không có giới hạn tổng dung lượng HAP trong bản hiện tại.

Gọi R_i là tổng tốc độ user qua UAVi; C_i là dung lượng FSO; T=0.6 Gbps; n_i là số UAV khác có vùng phủ chồng lấn:

```text
r_global = sqrt(sum(R_i)*sum(C_i)/(3*T)^2) - 1 nếu có UAV không đạt R_i>T
r_local_i = sqrt((R_i/T)*(C_i/T)) - 0.5*n_i - 1 nếu R_i<=T
r_i = 0.3*r_global + 0.7*r_local_i
```

Vùng phủ chồng lấn khi khoảng cách ngang<2*radius. Đây là penalty về **vùng phủ**, không phải mô hình va chạm hay bộ bảo đảm an toàn bay. Không tính pin hoặc Joule; quãng đường chỉ là một chỉ số bổ sung. Reward dựa trên tốc độ qua UAV và backhaul, không trực tiếp tối đa hóa tổng tốc độ mạng gồm HAP. Vì thế xếp hạng reward và network throughput có thể khác nhau.

## Quy trình học

Mỗi step: lấy action từ observation t → di chuyển → cập nhật user/mây t+1 → association/reward → observation t+1 → lưu replay → tối ưu khi đủ batch. Tại bước cuối episode, done=True và target không bootstrap qua reset.

DQN:

```text
y = r + gamma*(1-done)*max_a Q_target(next_obs,a)
```

Double DQN:

```text
a_star = argmax_a Q_online(next_obs,a)
y = r + gamma*(1-done)*Q_target(next_obs,a_star)
```

Double DQN được thiết kế để xử lý hiện tượng overestimation của Q-learning. Không có bảo đảm nó thắng DQN trong mọi kịch bản NTN. Mọi tuyên bố cải thiện trong báo cáo phải dựa trên dữ liệu của thực nghiệm nhóm.

## Nguồn để đọc và trích trong báo cáo

1. Source giảng viên trong `provenance/source_teacher/`; manifest chứa SHA256 của archive gốc.
2. Wang & Farooq, *Deep Reinforcement Learning Based Placement for Integrated Access Backhauling in UAV-Assisted Wireless Networks*, https://arxiv.org/abs/2312.14247 . Bài này là nền tảng UAV/IAB; không suy ra rằng toàn bộ cấu hình HAP/FSO của source nằm trong bài này.
3. Mnih et al., *Human-level control through deep reinforcement learning*, Nature 2015, doi:10.1038/nature14236. PDF được cung cấp cùng source.
4. Van Hasselt, Guez & Silver, *Deep Reinforcement Learning with Double Q-learning*, https://arxiv.org/abs/1509.06461 .
5. Hướng dẫn DQN chính thức của PyTorch: https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html .

Tài liệu nền không thay thế việc tìm nguồn riêng cho mô hình FSO nếu thầy yêu cầu dẫn xuất/kiểm chứng từng công thức.
