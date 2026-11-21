# Học dự án theo từng bước

## Bạn đang xây dựng gì?

Một hệ mô phỏng mạng, một bộ học cách đặt UAV, một quy trình đo hiệu quả và một giao diện để quan sát. “Thiết bị mạng” là UAV mang chức năng cung cấp kết nối trong mô hình. Project hiện chưa điều khiển drone thật và không làm nhận diện ảnh camera.

Không cần biết hết DRL để bắt đầu. Mỗi buổi dưới đây có một việc làm cụ thể và câu hỏi bạn phải tự trả lời.

## Buổi 1 — Quan sát mạng

Chạy Fixed, Random, DQN trên cùng seed 30000. Xem lúc nào user đổi màu, tốc độ từng UAV và dung lượng FSO. Tua một bước có ít user qua UAV.

Tự trả lời: user màu xám có bị mất mạng không? Vì sao UAV gần user mà chưa chắc nhận được user? Vì sao mây có liên quan đến FSO? Access và backhaul nằm ở đâu?

Kết quả học: vẽ lại mô hình user → UAV → HAP và user → HAP. Ghi rõ RF/FSO, độ cao và phạm vi phủ.

## Buổi 2 — Đọc một bước môi trường

Mở `ntn/environment.py`. Đọc theo thứ tự `move` → `measure` → `observation` → `step`, rồi xem `ntn/physics.py` khi muốn hiểu cách tính rate.

Trong `measure`, tìm ba điều kiện nhận user: phạm vi phủ, tốt hơn HAP, còn backhaul. Theo dõi biến `remaining`: mỗi lần nhận user sẽ trừ phần tốc độ mà user sử dụng. Đó là cách chương trình thực thi ràng buộc backhaul.

Tự trả lời: action điều khiển gì? Điều gì là tự động theo quy tắc gán user? Nếu không có người dùng trong vùng phủ thì R_i và reward thay đổi thế nào?

Kết quả học: chú thích được luồng “action vào, observation/reward ra”. Không cần học thuộc toàn bộ công thức FSO ngay.

## Buổi 3 — Hiểu việc học

Mở `ntn/agent.py`. `act` là chọn hành động; `learn` là cập nhật mạng; `td_targets` là nơi DQN và Double DQN khác nhau.

Replay buffer lưu `(obs, action, reward, next_obs, done)`. Mỗi batch lấy nhiều trải nghiệm cũ để học. Mạng target được cập nhật định kỳ từ mạng online. Epsilon lớn thì thử nhiều action ngẫu nhiên; epsilon nhỏ thì ưu tiên action mạng Q dự đoán tốt.

Chạy10 episode30 step như README. Quan sát epsilon và loss. Đọc metadata. Tự trả lời: mạng có học chưa? Có bao nhiêu gradient update? Vì sao10 episode chỉ kiểm tra được luồng mà chưa chứng minh hiệu quả?

Bạn có thể đọc implementation PyTorch trong `TorchNetwork` trước. NumPy backend có phần backprop tự viết để hỗ trợ CPU không cài torch; không bắt buộc học hết Adam để giải thích ý tưởng DQN.

## Buổi 4 — Làm thực nghiệm

Train DQN và Double DQN cùng seed, episode và backend. Evaluate trên10seed test mới. Đọc `summary.csv`, mở `comparison.png`.

Tự trả lời: phương án nào tốt nhất về tốc độ qua UAV? Về reward? Có khác nhau không? Có scenario nào Double DQN thua DQN? Sai số giữa các scenario có lớn không? Greedy dùng bao nhiêu lần tính môi trường để chọn một action?

Kết quả học: viết một đoạn kết luận dựa trên số liệu thật, có giới hạn. Nếu kết quả kém, phân tích và đề xuất tăng huấn luyện / cải thiện observation; không tự bỏ baseline tốt khỏi báo cáo.

## Buổi 5 — Kiểm tra cải tiến và hoàn thiện bài

Huấn luyện lại3 seed hoặc làm ablation `--no-cloud`. Tạo một bảng ghi đủ model, số bước học, seed train/test, config, backend và chỉ số. Những thực nghiệm chưa chạy phải ghi là kế hoạch, không viết như kết quả đã có.

Chọn hình topology, training curve, comparison và trajectory để đưa vào báo cáo/slide. Khi demo, trình bày câu chuyện: vấn đề → cơ chế học → thực nghiệm → kết quả → hạn chế.

## Gợi ý phân công theo công việc

| Phần | Sản phẩm cần phụ trách |
|---|---|
| Mô hình mạng | Sơ đồ, RF/FSO, assumption, ràng buộc backhaul |
| DRL | Observation/action/reward, replay/target, DQN vs Double DQN |
| Thực nghiệm | Train, seed, CSV, biểu đồ, diễn giải và hạn chế |
| Tích hợp / trình bày | Demo, hướng dẫn chạy, báo cáo và slide |

Nếu nhóm ít người thì gộp các phần. Mọi người nên biết cách chạy demo và giải thích một step môi trường.

## Câu hỏi bảo vệ và cách trả lời

**1. Nhóm dùng DRL để giải quyết vấn đề gì?**

Chọn vị trí ngang của UAV trong môi trường có người dùng và mây biến động, cân bằng khả năng phục vụ user với giới hạn backhaul. Chưa điều khiển công suất hoặc độ cao.

**2. Vì sao cần backhaul, chỉ cần UAV gần user chưa đủ sao?**

Access tốt chỉ giúp đoạn user–UAV. Dữ liệu còn phải đi qua UAV–HAP. Khi FSO có dung lượng thấp, UAV không thể nhận thêm mọi user dù RF mạnh.

**3. DQN nằm ở đâu trong chương trình?**

Mạng trong `ntn/network.py`, chọn action/cập nhật Q trong `ntn/agent.py`, vòng train trong `ntn/experiment.py`. Mô hình vật lý thuộc môi trường và không được mạng neural học thay.

**4. Nhóm cải tiến gì?**

Đã thêm biến thể Double DQN vào nhánh DQN chuẩn hóa, cùng quy trình so sánh fixed/random/greedy, test seeds riêng, số liệu và giao diện. Cần phân biệt phần hỗ trợ được tạo sẵn với phần nhóm đã tự chạy, kiểm tra, chỉnh và hiểu.

**5. Double DQN có luôn tốt hơn không?**

Không. Nó thay cách tạo target nhằm xử lý overestimation. Hiệu quả ở bài toán này phải được đánh giá qua thực nghiệm nhiều seed; nói đúng kết quả nhóm thu được.

**6. Dữ liệu train lấy ở đâu?**

Không dùng nhãn ảnh hay CSV có đáp án. Môi trường sinh vị trí user/mây theo seed; agent tương tác và thu reward, tạo trải nghiệm cho replay buffer.

**7. Trên bản đồ có HAP ở mặt đất à?**

Không. Dấu sao là hình chiếu ngang; độ cao HAP nằm trong công thức liên kết.

**8. Nhiều user qua HAP có nghĩa là mất kết nối không?**

Không trong mô hình này. Họ vẫn có rate RF trực tiếp từ HAP. Cần phân biệt số user qua UAV với tổng user được phục vụ.

**9. Mô phỏng có thể triển khai lên UAV thật ngay không?**

Chưa. Cần tích hợp telemetry, đo kênh, autopilot, các giới hạn bay và phần cứng liên kết; mô hình hiện chưa được hiệu chuẩn bằng đo thực tế.

**10. Nhóm kiểm tra chương trình thế nào?**

Kiểm thử giới hạn dung lượng backhaul, gán mỗi user tối đa một UAV, tái lập scenario theo seed, thời điểm next observation, target DQN/Double, gradient, lưu/nạp model và giao diện. Sau đó so sánh các policy trên cùng scenario test.

**11. Reward âm là lỗi không?**

Không. Reward gồm cả phạt khi không đạt ngưỡng tốc độ hoặc chồng lấn vùng phủ. Cần đọc đúng công thức và so sánh cùng cấu hình.

**12. Vì sao giữ source gốc riêng?**

Để truy vết phần kế thừa và thay đổi. Các cấu hình/state/model nguồn chưa thống nhất nên nhóm chuẩn hóa một nhánh, không tuyên bố tái hiện nguyên trạng toàn bộ source hay bài báo.

## Bố cục báo cáo đề xuất

1. Đặt vấn đề, mục tiêu và phạm vi.
2. Mô hình UAV–HAP, RF/FSO, mây và user, các giả thiết.
3. Mô hình DRL: observation, action, reward, DQN.
4. Triển khai và phần mở rộng Double DQN; phân biệt với source thầy.
5. Thiết kế thực nghiệm: baselines, budgets, seeds và chỉ số.
6. Kết quả thực tế, phân tích, hạn chế và hướng phát triển.

Không cần diễn giải mọi dòng code trong báo cáo. Cần giải thích được đường đi dữ liệu, các quyết định mô hình và số liệu chứng minh kết luận.
