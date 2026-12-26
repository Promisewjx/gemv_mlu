# Decoder Decode GEMV Profiling Report

- hidden: `512`
- intermediate: `2048`
- layers: `1`
- measured tokens per repeat: `1000`
- warmup tokens: `20`
- repeats: `3`
- seed: `20260925`
- configured MLU architecture: `mtp_592`
- CNRT version: `7.1.1`
- GEMV_NRAM_CHUNK_FLOATS: `256`
- GEMV_TILE_SRAM_BLOCK_ROWS: `16`
- GEMV_UNROLL_FACTOR: `1`
- note: attention and KV cache are CPU reference paths in this prototype; all single-row projections use GEMV.

## End-to-end latency

| backend | avg total ms | ms/token | speedup | GEMV % | attention % | other % | verify |
|---|---:|---:|---:|---:|---:|---:|---|
| mlu_baseline | 102600.8384 | 102.6008 | 1.0000 | 99.3814 | 0.5565 | 0.0615 | PASS |
| mlu_tile_nram | 4200.2461 | 4.2002 | 24.4273 | 85.8116 | 12.7974 | 1.3780 | PASS |
| mlu_tile_nram_db | 4061.2237 | 4.0612 | 25.2635 | 85.2907 | 13.2518 | 1.4413 | PASS |
| mlu_tile_sram | 4274.3442 | 4.2743 | 24.0039 | 86.0066 | 12.6369 | 1.3415 | PASS |
| mlu_tile_sram_db | 4146.3190 | 4.1463 | 24.7450 | 85.5065 | 13.0709 | 1.4096 | PASS |
| mlu_tile_sram_xreuse | 4264.5861 | 4.2646 | 24.0588 | 85.9669 | 12.6491 | 1.3712 | PASS |
| mlu_blas_style | 4153.1793 | 4.1532 | 24.7042 | 85.6733 | 12.9343 | 1.3794 | PASS |

## Interpretation

- GEMV time includes the host-to-device/device-to-host overhead inside the current BLAS_sGEMV wrapper and the measured MLU kernel path.
- `tile_sram_db` is selected through `GEMV_IMPL` for the optimized MLU path.
- cnBLAS is reported only when the build was configured with `-DGEMV_ENABLE_CNBLAS=ON` and a usable cnBLAS installation.
- Prefill-vs-decode GEMM comparison is not measured in this phase because the repository currently provides GEMV but no GEMM implementation; this is an explicit limitation of the prototype.
