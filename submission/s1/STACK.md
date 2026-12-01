# Chuỗi stack trên Colab

Đọc từ `results/env.json`, từ phần cứng đi lên:

```text
┌─────────────────────────────────────────────────────────┐
│ Framework: PyTorch 2.14.1+cu130 · Python 3.13.16       │
├─────────────────────────────────────────────────────────┤
│ cuDNN: 9.28.0 (92800)                                   │
├─────────────────────────────────────────────────────────┤
│ CUDA runtime: 13.0                                      │
├─────────────────────────────────────────────────────────┤
│ NVIDIA driver: 580.82.07                                │
├─────────────────────────────────────────────────────────┤
│ Tesla T4 · 15 GB · compute capability 7.5 (sm_75)       │
│ 2 vCPU                                                  │
└─────────────────────────────────────────────────────────┘
```

Trong cuDNN 9, `92800 = 9×10000 + 28×100 + 0`, tức **9.28.0**.

### Nếu wheel PyTorch cần CUDA mới hơn driver hỗ trợ

CUDA runtime không khởi tạo được vì driver không hỗ trợ phiên bản CUDA mà wheel yêu cầu. Thường sẽ thấy lỗi kiểu `CUDA driver version is insufficient for CUDA runtime version` khi khởi tạo CUDA hoặc gọi phép tính GPU. Lỗi nằm ở **tầng tương thích driver/runtime**; code Python của ứng dụng chưa phải nguyên nhân.

### Nếu image chỉ có kernel `sm_90` chạy trên T4 (`sm_75`)

T4 không thể chạy kernel chỉ được biên dịch cho `sm_90`: image không có mã kernel tương thích `sm_75` và GPU không hỗ trợ kiến trúc đó. Thường CUDA báo `no kernel image is available for execution on the device`. Cần build kèm kernel cho `sm_75` (hoặc PTX tương thích mà driver có thể JIT cho GPU này).
