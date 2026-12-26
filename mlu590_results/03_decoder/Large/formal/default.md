# Decoder Decode GEMV Profiling Report

- hidden: `1024`
- intermediate: `4096`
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
| mlu_baseline | 404938.5097 | 404.9385 | 1.0000 | 99.6669 | 0.3058 | 0.0272 | PASS |
| mlu_tile_nram | 8944.7707 | 8.9448 | 45.2710 | 86.6724 | 12.1894 | 1.1372 | PASS |
| mlu_tile_nram_db | 8295.6446 | 8.2956 | 48.8134 | 85.4565 | 13.3116 | 1.2307 | PASS |
| mlu_tile_sram | 9083.5268 | 9.0835 | 44.5794 | 86.6708 | 12.2067 | 1.1215 | PASS |
| mlu_tile_sram_db | 8361.2881 | 8.3613 | 48.4302 | 85.4600 | 13.3156 | 1.2231 | PASS |
| mlu_tile_sram_xreuse | 8936.6869 | 8.9367 | 45.3119 | 86.5460 | 12.3088 | 1.1440 | PASS |
| mlu_blas_style | 8370.7530 | 8.3708 | 48.3754 | 85.5795 | 13.1986 | 1.2208 | PASS |

## Interpretation

- GEMV time includes the host-to-device/device-to-host overhead inside the current BLAS_sGEMV wrapper and the measured MLU kernel path.
- `tile_sram_db` is selected through `GEMV_IMPL` for the optimized MLU path.
- cnBLAS is reported only when the build was configured with `-DGEMV_ENABLE_CNBLAS=ON` and a usable cnBLAS installation.
- Prefill-vs-decode GEMM comparison is not measured in this phase because the repository currently provides GEMV but no GEMM implementation; this is an explicit limitation of the prototype.
