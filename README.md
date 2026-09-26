# flashattention-hip

Fused FlashAttention-2-style attention kernel written from scratch in HIP, targeting NVIDIA (RTX 4070 Laptop, sm_89) and AMD (CDNA) GPUs. Work in progress.

## Layout

- `ref/` NumPy reference (float64 ground truth) and the streaming online-softmax oracle
- `src/` HIP sources

## Run

```
python3 ref/test_oracle.py
make && ./build/device_query
```
