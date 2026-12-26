# Decoder Decode GEMV Profiling Report

- hidden: `256`
- intermediate: `1024`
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
| mlu_baseline | 27113.3311 | 27.1133 | 1.0000 | 98.7490 | 1.1143 | 0.1350 | PASS |
| mlu_tile_nram | 2807.7924 | 2.8078 | 9.6565 | 88.0275 | 10.7391 | 1.2206 | PASS |
| mlu_tile_nram_db | 2805.0700 | 2.8051 | 9.6658 | 88.1299 | 10.6018 | 1.2536 | PASS |
| mlu_tile_sram | 2794.3279 | 2.7943 | 9.7030 | 88.4804 | 10.2793 | 1.2258 | PASS |
| mlu_tile_sram_db | 2790.4389 | 2.7904 | 9.7165 | 88.3879 | 10.3301 | 1.2699 | PASS |
| mlu_tile_sram_xreuse | 2807.0546 | 2.8071 | 9.6590 | 88.3172 | 10.4507 | 1.2198 | PASS |
| mlu_blas_style | 2785.2358 | 2.7852 | 9.7347 | 88.4486 | 10.3075 | 1.2310 | PASS |

## Interpretation

- GEMV time includes the host-to-device/device-to-host overhead inside the current BLAS_sGEMV wrapper and the measured MLU kernel path.
- `tile_sram_db` is selected through `GEMV_IMPL` for the optimized MLU path.
- cnBLAS is reported only when the build was configured with `-DGEMV_ENABLE_CNBLAS=ON` and a usable cnBLAS installation.
- Prefill-vs-decode GEMM comparison is not measured in this phase because the repository currently provides GEMV but no GEMM implementation; this is an explicit limitation of the prototype.
