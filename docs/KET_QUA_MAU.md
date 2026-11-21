# Kết quả mẫu đã chạy thực tế

## Cấu hình và quy trình

- 3 UAV, 200 user, HAP20 km, UAV250 m, 120 bước/episode.
- DQN và Double DQN: cùng seed 42, backend PyTorch CPU, architecture142→128→64→5, ngân sách1.000 episode (120.000 bước môi trường mỗi phương án).
- Validation seeds 10000,10001,10002. Chọn checkpoint theo mean reward validation, không theo test throughput.
- Test cuối: 10 scenario seeds 30000–30009, dùng chung cho tất cả policy. Trước đó có thực nghiệm thăm dò200 episode trên seeds 20000–20004; dữ liệu được giữ trong `outputs/exploratory_200/`.
- Chỉ có **một training seed**. Các con số là kết quả ban đầu, không phải kết luận thống kê tổng quát.

| Phương án | Throughput toàn mạng (Gbps), mean ± std | Qua UAV (Gbps), mean ± std | Reward trung bình | Thời gian chọn action (ms) |
|---|---:|---:|---:|---:|
| fixed | 0.828 ± 0.444 | 0.622 ± 0.464 | -0.577 | 0.003 |
| random | 0.888 ± 0.443 | 0.685 ± 0.463 | -0.550 | 0.012 |
| greedy | 1.756 ± 0.626 | 1.594 ± 0.656 | 0.229 | 17.378 |
| dqn | 1.425 ± 0.251 | 1.248 ± 0.263 | -0.075 | 0.052 |
| double | 1.681 ± 0.345 | 1.515 ± 0.361 | 0.039 | 0.053 |

## Diễn giải

- Double DQN có throughput toàn mạng trung bình cao hơn DQN **17.9%** trên bộ test này.
- Cả hai model1.000 episode có throughput trung bình cao hơn Fixed và Random trên bộ test cuối.
- Greedy vẫn có throughput/reward trung bình cao nhất; không bỏ baseline này khỏi báo cáo.
- DQN/Double DQN chọn action bằng suy luận mạng, trong khi Greedy tính nhiều vị trí thử. Thời gian chọn action đo trên môi trường kiểm thử này; không phải độ trễ mạng và không suy ra tốc độ trên UAV thật.
- Biểu đồ return có xu hướng cải thiện nhưng vẫn dao động mạnh. Huber loss tăng theo quá trình học; không tuyên bố đã hội tụ chỉ vì model chạy được hoặc throughput tốt hơn baseline.
- Cần chạy nhiều training seed để đánh giá độ ổn định của chênh lệch.

## Checkpoint được chọn

| Model | Episode được chọn | Số bước học đến checkpoint | Reward validation | Ngân sách đầy đủ |
|---|---:|---:|---:|---:|
| dqn | 540 | 64800 | -0.00617 | 1000 episode |
| double | 980 | 117600 | 0.00465 | 1000 episode |

`latest` là model cuối ở1.000 episode; `best` là model được chọn ở episode ghi trên bảng. Giao diện mặc định sử dụng `best`.

## Hình và dữ liệu

![So sánh phương án](../outputs/example_evaluation/comparison.png)

![Huấn luyện Double DQN](../outputs/example_evaluation/training_double.png)

Dữ liệu đầy đủ: `per_seed.csv`, `summary.csv`, `manifest.json` trong `outputs/example_evaluation/`.

## Việc nhóm cần làm tiếp

1. Cài project và chạy cùng model để xác nhận máy của nhóm hoạt động.
2. Tự train/evaluate ít nhất một lần, ghi lại cấu hình và log.
3. Chạy study nhiều training seed khi đã hiểu quy trình.
4. Từ số liệu thật của nhóm, viết báo cáo và chuẩn bị demo.
