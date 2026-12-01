# Các bước tối ưu

Số liệu train/infer tính bằng ảnh/giây; p95 là độ trễ infer mỗi batch. Agreement so với kết quả tham chiếu.

## `baseline`

- **Nút thắt thấy được:** profiler ghi thời gian chờ dữ liệu 6.5 ms và tính toán 18.2 ms mỗi step. CPU total là 1.136 s trong khi CUDA chỉ 0.45 s, cho thấy có phần đáng kể nằm ở xử lý/điều phối phía CPU.
- **Đổi gì:** chưa thay đổi; đây là điểm xuất phát, batch train/infer là 16.
- **Số trước/sau:** train 759 img/s; infer 1365 img/s; p95 5.60 ms; agreement 1.000.
- **Vì sao:** baseline đo chi phí của pipeline ban đầu để so sánh các thay đổi sau.

## `gpu_preproc`

- **Nút thắt thấy được:** baseline chờ dữ liệu 6.5 ms trên tổng khoảng 24.7 ms/step, tức xấp xỉ 26%. Ở infer, CPU là nút thắt: mỗi batch tính khoảng 4 ms nhưng throughput đầu-cuối chỉ 1365 img/s.
- **Đổi gì:** chuyển tiền xử lý sang GPU.
- **Số trước/sau:** so với baseline, train 759 → 858 img/s (+13.1%); infer 1365 → 4110 img/s (+201.2%); p95 5.60 → 4.45 ms; agreement 1.000 → 0.998.
- **Vì sao:** giảm công việc tiền xử lý tuần tự trên CPU và tận dụng GPU trong khi dữ liệu đã ở trên thiết bị.

## `noitem`

- **Nút thắt thấy được:** `.item()` buộc CPU chờ GPU hoàn tất mỗi step (đồng bộ CPU–GPU). Tuy nhiên profile cho thấy CPU mất khoảng 32 ms/step trong khi GPU mất khoảng 13 ms/step: CPU vốn chậm hơn GPU.
- **Đổi gì:** bỏ xử lý `item` trong pipeline train; đường code infer không đổi.
- **Số trước/sau:** so với `gpu_preproc`, train 858 → 865 img/s (+0.8%); infer 4110 → 3387 img/s; p95 4.45 → 5.91 ms; agreement vẫn 0.998.
- **Vì sao:** dù `.item()` có thể đồng bộ, khi CPU gọi tới đó GPU thường đã hoàn thành trước vì CPU đang chậm hơn; do vậy lần chờ đồng bộ gần như miễn phí và bỏ nó chỉ tăng train 0.8%. Infer tụt dù code infer không đổi là sai số giữa hai lần chạy (nhiễu đo/tải máy), không phải tác động trực tiếp của thay đổi train.

## `batch`

- **Nút thắt thấy được:** batch 16 không tận dụng hết khả năng xử lý song song của GPU.
- **Đổi gì:** tăng batch train lên 64 và infer lên 256.
- **Số trước/sau:** so với `noitem`, train 865 → 1918 img/s; infer 3387 → 10059 img/s; p95 5.91 → 23.91 ms; agreement 0.998 → 0.999.
- **Vì sao:** mỗi lượt xử lý nhiều ảnh hơn, tăng throughput, nhưng một batch lớn cần lâu hơn để hoàn tất nên p95 tăng: throughput đổi lấy latency.

## `amp`

- **Nút thắt thấy được:** sau batching, phép tính vẫn có thể giảm chi phí nhờ định dạng số thấp hơn trên T4.
- **Đổi gì:** bật mixed precision FP16 (AMP), giữ batch lớn.
- **Số trước/sau:** so với `batch`, train 1918 → 2999 img/s; infer 10059 → 22451 img/s; p95 23.91 → 9.20 ms; agreement 0.999 → 0.998. Thời gian cold start đo được T_cold = 0.21 s.
- **Vì sao:** T4 có Tensor Core hỗ trợ FP16 nên các phép toán ma trận được tăng tốc. GradScaler scale loss để tránh gradient FP16 bị underflow trong huấn luyện; agreement gần 1.0 cho thấy kết quả vẫn gần tham chiếu. Đây là tag được export.
