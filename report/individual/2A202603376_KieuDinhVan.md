# Báo cáo cá nhân · Lab 17

Tài liệu này tóm tắt kết quả và dẫn tới các bằng chứng S1–S3 của bài lab.

## 1. Thông tin học viên

- Họ và tên:Kiều Đình Văn
- MSSV: 2A202603376
- Lớp: L3-track2 
- Email: 26ai.vankd@vinuni.edu.vn
- Link repo bài nộp: https://github.com/vankd2307/K5-L3L4-Track2-DAY17-KieuDinhVan-2A202603376-GPU-Platform
- Ngày học Day17 theo lịch lớp: 1/12/2026
- Môi trường S1 và laptop S2:Colab Tesla T4, PyTorch 2.14.1+cu130; laptop Windows 11, Python 3.12.6, 12 CPU.
- Nguồn S1: số đo GPU thật trên Colab, không dùng fixture.
## 2. Tóm tắt cách làm

Đã hoàn thành CP1–CP5: kiểm tra môi trường GPU; profile baseline và tối ưu pipeline đến mixed precision; so sánh threads/processes/async, scaling và shard; mô phỏng policy autoscale theo CPU và queue; thiết kế ứng dụng cùng sizing và manifest Kubernetes. S1 được đo trên Colab Tesla T4 thật, S2 trên laptop Windows.

## 3. Kết quả và bằng chứng

### S1 — GPU

Dẫn đến [STACK.md](../../submission/s1/STACK.md), [OPTIMISE.md](../../submission/s1/OPTIMISE.md) và [s1.json](../../results/s1.json). Các benchmark và profile chi tiết nằm trong [`results/s1/`](../../results/s1/). Tag được export là **`amp`**; train đạt 2,999 img/s và infer 22,451 img/s trên T4.

### S2 — Cụm worker

Dẫn đến [dự đoán ban đầu](../../submission/s2/predictions.yaml), [FINDINGS.md](../../submission/s2/FINDINGS.md) và [s2.json](../../results/s2.json). Commit lưu dự đoán trước khi chạy matrix là **`a59babb`**. Các kết quả spawn, matrix, shard và hai policy được ghi trong [`results/s2/`](../../results/s2/).

### S3 — Thiết kế scale

Dẫn đến [design.yaml](../../submission/s3/design.yaml), [DESIGN.md](../../submission/s3/DESIGN.md) và ba manifest trong [`submission/s3/manifests/`](../../submission/s3/manifests/). DESIGN mô tả ứng dụng phân loại kiện hàng và trả lời đủ tám câu hỏi về tải, nút thắt, sizing, kiến trúc, GPU, manifest, lỗi và chi phí.

## 4. Quyết định kỹ thuật

Con số mình có thể giải thích khi vấn đáp là **22,451 img/s**: throughput infer đo bằng ảnh/giây trên Tesla T4 ở tag `amp`, batch 256 và FP16; số đo nằm trong `results/s1/bench_amp.json`. Batch lớn hơn thường tăng throughput nhưng cũng có thể tăng latency mỗi batch; FP16 tận dụng Tensor Core của T4 và thay đổi precision có thể làm throughput lẫn agreement thay đổi. Vì vậy cần so sánh cùng workload và kiểm tra agreement khi đổi batch hoặc precision.

## 5. Khó khăn và cách xử lý

Trên Windows, ký tự ✓ gặp lỗi encoding; đặt `PYTHONUTF8=1` để bật UTF-8. `run_processes` không pickle được lambda, nên công việc gửi qua process cần dùng hàm có thể pickle. Shard dựa trên `hash()` không ổn định giữa các process do hash randomization; cần dùng cách băm ổn định để phân chia nhất quán.

## 6. Tự đánh giá

Script ước tính **67/67** điểm; **33 điểm** còn lại do TA chấm. Mình đã dùng **Claude** để sửa code S1/S2, viết `design.yaml` và các manifest, và chạy các lệnh đo. Phần mình tự làm là chạy Colab, ghi dự đoán trước khi chạy matrix và biên soạn các tài liệu; mình đối chiếu nội dung với kết quả đo và cấu hình trong repo.

## 7. Tài liệu tham khảo

Tài liệu tham khảo ngoài repo: [PyTorch Automatic Mixed Precision](https://pytorch.org/docs/stable/amp.html) cho AMP/GradScaler; [KEDA ScaledObject](https://keda.sh/docs/latest/concepts/scaling-deployments/) cho autoscaling theo tín hiệu; [KServe InferenceService](https://kserve.github.io/website/latest/) cho manifest phục vụ mô hình.
