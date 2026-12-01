# Kết quả concurrency và autoscaling

## 1. Dự đoán so với số đo

Speedup là thời gian tuần tự chia cho thời gian ở chế độ tương ứng; phép đo dùng workload W1–W3 với **8 worker** (`n=8`, trường `matrix.n` trong `results/s2.json`).

| Workload | Dự đoán threads / processes / async | Đo được threads / processes / async |
| --- | --- | --- |
| W1 | 1.0 / 3.5 / 1.0 | 1.03 / 2.08 / 1.00 |
| W2 | 5.0 / 3.5 / 1.0 | 5.63 / 2.26 / 0.96 |
| W3 | 5.5 / 5.0 / 6.0 | 8.52 / 5.96 / 8.72 |

W1 là số học Python thuần: GIL giữ các thread ở gần tuần tự; processes có speedup nhưng thấp hơn 3.5 vì overhead khởi chạy và chuyển dữ liệu. W2 dùng `hashlib`, phần băm chạy bằng C và nhả GIL nên threads đạt 5.63, nhỉnh hơn dự đoán 5.0. Processes chỉ đạt 2.26 vì overhead chia sẻ dữ liệu/khởi chạy làm mất một phần lợi ích. Async không làm CPU-bound checksum chạy đồng thời, nên 0.96 gần như tuần tự. W3 chủ yếu chờ I/O mạng khoảng 60 ms mỗi tác vụ. Khi các worker chờ, threads và async có thể chồng lấp gần như toàn bộ thời gian chờ, nên speedup lý tưởng xấp xỉ `n=8`; kết quả 8.52× và 8.72× sát mức đó. Processes đạt 5.96× vì thời gian spawn làm giảm phần thời gian hữu ích.

## 2. Định luật Amdahl

| Worker `n` | Speedup đo được `S(n)` |
| ---: | ---: |
| 1 | 1.00 |
| 2 | 1.66 |
| 4 | 2.11 |
| 8 | 2.63 |

Dùng `S(n) = 1 / (s + (1−s)/n)`, suy ra `s = (1/S(n) − 1/n) / (1 − 1/n)`:

- `S(2)=1.66`: `s ≈ (1/1.66 − 1/2)/(1/2) ≈ 0.205` (**0.20**).
- `S(4)=2.11`: `s ≈ (1/2.11 − 1/4)/(3/4) ≈ 0.299` (**0.30**).
- `S(8)=2.63`: `s ≈ (1/2.63 − 1/8)/(7/8) ≈ 0.292` (**0.29**).

Ước lượng s tăng từ 2 lên 4 worker, phù hợp với overhead tăng khi tạo và điều phối thêm process. Phần không song song hóa được gồm việc tuần tự, điều phối/chia shard, gom kết quả, spawn, pickle/unpickle và truyền dữ liệu. Đây là mô hình gần đúng: một s không đổi giả định overhead cố định, trong khi overhead thực tế phụ thuộc vào n.

## 3. Policy CPU so với queue

Cả hai mô phỏng dùng seed 1668 và cùng workload.

| Policy | p95 chờ | Worker-giây | Chi phí mô phỏng | Số lần scale |
| --- | ---: | ---: | ---: | ---: |
| CPU | 176 s | 261 | 36819 | 0 |
| Queue | 1 s | 535 | 535 | 10 |

Chi phí mô phỏng là `worker-giây + 0.2 × số giây chờ vượt SLO`. Policy CPU không scale vì worker I/O-bound chỉ dùng khoảng 15% CPU: hàng đợi và độ trễ tăng mạnh nhưng CPU utilization vẫn thấp, nên tín hiệu CPU không vượt ngưỡng. Phần phạt chờ của CPU là `0.2 × 182,790 = 36,558`, chiếm gần hết chi phí **36,819** (cộng 261 worker-giây). `T_cold = 0.21 s` lấy từ S1 nên cold start gần như không đáng kể so với các thời gian chờ hàng trăm giây. Policy queue quan sát backlog trực tiếp và scale 10 lần, kéo p95 chờ từ 176 s xuống 1 s; tổng chi phí **535** chủ yếu là 535 worker-giây, gần như không có phạt trễ. Đây là đơn vị chi phí mô phỏng, không phải USD.
