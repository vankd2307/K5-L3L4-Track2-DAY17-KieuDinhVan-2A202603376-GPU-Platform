# LogiX-VN: phân loại ảnh kiện hàng cho băng chuyền

## 1. Ứng dụng và tải

Camera tại các line chụp ảnh từng kiện; dịch vụ phân loại trả nhãn để bộ diverter chuyển kiện vào đúng cửa trước khi kiện tới cổng. Thiết kế lấy tải đỉnh **λ = 600 request/giây**: 300 line × 2 kiện/giây trong đợt dỡ hàng đầu ca. Đây là 100 lần quy mô pilot ba line. Tỷ lệ peak/average là **3** do đợt cao điểm tập trung 06:00–09:00, còn ban đêm yên hơn. SLO p95 là **200 ms**: kiện di chuyển khoảng 0.4 m ở 2 m/s, nên quyết định phải tới trước khi kiện tới diverter. Nếu tốc độ line hoặc số line thay đổi, công suất ingest được nhân theo λ đỉnh.

## 2. Nút thắt nằm ở đâu, và bạn biết bằng cách nào

S1 cho thấy tag `amp` đạt **22,451 ảnh/giây** trên T4, p95 9.20 ms và T_cold **0.21 s**. Năng lực tính toán classifier dư nhiều so với 600 rps; lúc khởi động, batching và thời gian sẵn sàng mới cần được quản lý để không dồn backlog.

S2 cho thấy tăng worker có lợi ích hữu hạn: **S(8) = 2.63**, một phần do công việc tuần tự và overhead spawn/pickle. Mô phỏng autoscale làm rõ tín hiệu cần theo dõi: policy dựa CPU cho p95 queue **176 s**, trong khi policy queue cho **1 s**. Worker I/O-bound chỉ dùng khoảng 15% CPU nên CPU không phản ánh backlog; ingest/router nên scale theo concurrency/queue, classifier theo độ sâu queue.

## 3. Sizing

Sizing dùng tải đỉnh λ = 600 rps, nhân load share rồi chia năng lực mỗi replica ở utilization mục tiêu, làm tròn lên:

| Tầng | Công thức tại peak | Replica peak | Lý do/đầu vào |
| --- | --- | ---: | --- |
| Ingest | `ceil(600 × 1.0 / (150 × 0.6)) = ceil(6.67)` | **7** | 150 rps/replica, mục tiêu 60% utilization |
| Classifier | `ceil(600 × 1.0 / (22,451 × 0.5)) = 1` | **1** theo capacity | 22,451 ảnh/s đo trên T4, mục tiêu 50%; chạy 2 replica thực tế để dự phòng |
| Router | `ceil(600 × 1.0 / (500 × 0.7)) = ceil(1.72)` | **2** | 500 rps/replica, mục tiêu 70% utilization |

Theo Little `L = λW`, số request đồng thời kỳ vọng trong từng tầng ở peak là:

| Tầng | `λ` | `W` | `L = λW` (`in_flight`) |
| --- | ---: | ---: | ---: |
| Ingest | 600 rps | 0.02 s | **12** |
| Classifier | 600 rps | 0.03 s | **18** |
| Router | 600 rps | 0.01 s | **6** |

Headroom trong thời gian nạp model tính theo `λ × T_cold`: `600 request/s × 0.208 s = 124.8`, tức khoảng **125 request** trong thời gian model load + batch đầu đo ở S1. Nhưng cold start toàn pod là 60 s do node/image pull và CUDA init: `600 × 60 =` **36,000 request** có thể đến trước khi pod mới sẵn sàng. Vì vậy cần lịch scale trước ca 15 phút và readiness chỉ thành công sau khi weights được nạp, warm-up batch hoàn tất; không thể trông chờ autoscale phản ứng kịp sau khi burst bắt đầu.

## 4. Kiến trúc (vẽ đi)

```mermaid
flowchart LR
  C[Camera tại line] --> I[Ingest<br/>decode JPEG + crop<br/>7 replica peak]
  I --> Q[Queue / batching]
  Q --> G[Classifier<br/>T4, FP16, batch 256<br/>2 replica dự phòng]
  G --> R[Router<br/>2 replica]
  R --> D[Diverter / PLC]
  R --> DB[(Tracking DB)]
  I -. lỗi ảnh / fallback .-> M[Manual lane]
  G -. không có quyết định .-> M
```

Queue tách ingest khỏi tốc độ xử lý batch, classifier gom batch tối đa 256 với cửa sổ chờ 20 ms. Router gửi quyết định tới PLC/diverter và lưu tracking; khi ảnh không đọc được hoặc classifier không sẵn sàng, kiện được chuyển làn thủ công.

## 5. GPU: loại nào, bao nhiêu, chia sẻ thế nào

Dùng **NVIDIA T4 chuyên dụng**, một GPU cho mỗi classifier replica; quota GPU được dành riêng cho team LogiX, không dùng chung node/GPU với team khác và không đặt dưới quota Kueue chia sẻ. Chọn dedicated để có hiệu năng và latency ổn định, tránh tranh chấp tài nguyên làm sai giả định throughput và p95. Time-slicing/MPS sẽ cho workload khác cùng tranh chấp GPU, khó bảo đảm SLO; MIG không phải lựa chọn vì T4 không hỗ trợ MIG. Một replica đủ capacity peak theo phép tính trên; chạy **2 replica ở hai zone** để N+1 và tiếp tục phục vụ nếu một node T4 bị preempt hoặc gặp Xid. Khi một replica mất, replica còn lại gánh tải tạm thời; readiness chỉ báo sẵn sàng sau khi model được nạp và warm-up.

## 6. Manifest (đặt trong `manifests/`)

- [`manifests/ingest.yaml`](manifests/ingest.yaml): Deployment ingest cùng KEDA ScaledObject. Scale theo số request đang bay, tối thiểu 2 replica, tối đa 12; cron chuẩn bị 7 replica trước giờ cao điểm.
- [`manifests/classifier.yaml`](manifests/classifier.yaml): KServe InferenceService chạy FP16, batch 256 và max batch wait 20 ms; yêu cầu một T4/replica, readiness/liveness probe và trải replica theo zone. Tối thiểu 2 replica để dự phòng.
- [`manifests/router.yaml`](manifests/router.yaml): Deployment router, hai replica, timeout tới diverter 150 ms và cấu hình fallback manual lane.

## 7. Khi nó hỏng

1. **Lóa sáng hoặc ống kính bẩn làm ảnh một line không đọc được.** Theo dõi tỷ lệ dự đoán confidence dưới 0.6 theo từng line; nếu vượt 10% trong 2 phút, chuyển kiện của line đó sang manual lane và báo trưởng ca. Các line khác tiếp tục chạy.
2. **Burst đầu ca đến nhanh hơn pod mới Ready.** Cảnh báo khi queue vượt `λ × cold_start` hoặc p95 vượt 200 ms. Lên lịch scale trước ca 15 phút, dùng KEDA theo queue depth và chỉ scale down sau 10 phút ổn định.
3. **Node T4 bị thu hồi hoặc gặp lỗi Xid giữa ca.** Phát hiện qua readiness fail, số classifier Ready dưới 1 hoặc Xid trong log node. Replica thứ hai ở zone khác nhận traffic; kiện không có quyết định được chuyển manual lane, không gửi nhầm cửa.
4. **Loại kiện mới làm phân phối dự đoán lệch.** Theo dõi dịch chuyển phân phối lớp hàng ngày so với tuần trước và tỷ lệ correction từ manual lane. Canary model mới trên 5% line; rollback nếu correction rate tăng.

## 8. Chi phí và một phương án rẻ hơn

Ở mức **$0.53/GPU-giờ**, một classifier replica chạy liên tục là **24 GPU-giờ/ngày**; hai replica N+1 là **48 GPU-giờ/ngày**. Với 48 GPU-giờ/ngày và average load `600/3 = 200 rps`, có `200 × 86,400 / 1,000 = 17,280` nghìn-request units mỗi ngày; chi phí xấp xỉ `(48 GPU-giờ × $0.53/GPU-giờ) / 17,280 = $0.00147`, làm tròn **$0.0015 cho mỗi 1,000 request**. Đây chỉ là phần chi phí GPU classifier, chưa gồm ingest/router, CPU, lưu trữ và mạng.

Phương án rẻ hơn là chạy **một replica T4** liên tục, giảm từ 48 xuống 24 GPU-giờ/ngày và khoảng một nửa chi phí GPU. Một replica vẫn đủ capacity theo benchmark, nhưng mất dự phòng: khi node hỏng hoặc bị preempt, classifier ngừng phục vụ cho tới khi có node thay thế, tăng nguy cơ trễ SLO. Spot GPU có thể giảm giá thêm, nhưng khả năng bị thu hồi cũng làm gián đoạn inference; cần giữ manual lane và chấp nhận rủi ro vận hành đó.
