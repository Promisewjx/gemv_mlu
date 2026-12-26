# Decoder Decode GEMV Profiling Report

- hidden: `1024`
- intermediate: `4096`
- layers: `1`
- measured tokens per repeat: `100`
- warmup tokens: `10`
- repeats: `1`
- seed: `20260925`
- configured MLU architecture: `mtp_592`
- CNRT version: `7.1.1`
- GEMV_NRAM_CHUNK_FLOATS: `256`
- GEMV_TILE_SRAM_BLOCK_ROWS: `16`
- GEMV_UNROLL_FACTOR: `2`
- note: attention and KV cache are CPU reference paths in this prototype; all single-row projections use GEMV.

## End-to-end latency

| backend | avg total ms | ms/token | speedup | GEMV % | attention % | other % | verify |
|---|---:|---:|---:|---:|---:|---:|---|
| mlu_tile_sram_db | 1007.3921 | 10.0739 | 1.0000 | 97.8824 | 1.0872 | 1.0294 | PASS |

## Interpretation

- GEMV time includes the host-to-device/device-to-host overhead inside the current BLAS_sGEMV wrapper and the measured MLU kernel path.
- `tile_sram_db` is selected through `GEMV_IMPL` for the optimized MLU path.
- cnBLAS is reported only when the build was configured with `-DGEMV_ENABLE_CNBLAS=ON` and a usable cnBLAS installation.
- Prefill-vs-decode GEMM comparison is not measured in this phase because the repository currently provides GEMV but no GEMM implementation; this is an explicit limitation of the prototype.
