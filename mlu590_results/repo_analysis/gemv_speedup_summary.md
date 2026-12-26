# GEMV Averaged Speedup Summary

- Baseline: `default/baseline`
- Cases: 33
- Repeats: 3
- Details CSV: `/root/gemv_mlu/mlu590_results/repo_analysis/gemv_speedup_details.csv`

## Overall

| impl | pass_count | gmean_speedup | p50 | p90 | min | max |
|---|---:|---:|---:|---:|---:|---:|
| default/baseline | 33/33 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| default/tile_nram | 33/33 | 7.7426 | 4.6492 | 136.1616 | 1.0000 | 141.0539 |
| default/tile_nram_db | 33/33 | 8.3576 | 4.6672 | 185.8785 | 1.0000 | 197.2941 |
| default/tile_sram | 33/33 | 9.7667 | 4.1429 | 125.1433 | 1.0000 | 126.9351 |
| default/tile_sram_db | 33/33 | 10.5272 | 4.1407 | 168.9115 | 1.0000 | 172.6691 |
| default/tile_sram_xreuse | 33/33 | 12.2584 | 4.1571 | 152.1019 | 1.0000 | 160.8425 |
| default/blas_style | 33/33 | 10.2654 | 4.1363 | 167.3574 | 0.6667 | 171.9416 |
| bo/tile_sram_db | 33/33 | 11.9655 | 4.6547 | 177.6555 | 1.0000 | 180.0905 |
| bo/tile_sram_xreuse | 33/33 | 13.6604 | 4.7896 | 154.6930 | 1.0000 | 160.2449 |
| legacy/tile_sram_db | 33/33 | 12.4173 | 4.5082 | 278.3602 | 1.0000 | 290.8148 |
| legacy/tile_sram_xreuse | 33/33 | 14.6496 | 4.5263 | 267.1365 | 1.0000 | 280.4286 |

## Grouped by shape_bucket

| group | impl | gmean_speedup | avg_speedup | cases |
|---|---|---:|---:|---:|
| 宽扁矩阵 | default/baseline | 1.0000 | 1.0000 | 8 |
| 宽扁矩阵 | default/tile_nram | 8.7085 | 38.4155 | 8 |
| 宽扁矩阵 | default/tile_nram_db | 9.5359 | 52.6413 | 8 |
| 宽扁矩阵 | default/tile_sram | 11.4988 | 36.1060 | 8 |
| 宽扁矩阵 | default/tile_sram_db | 12.5206 | 47.5453 | 8 |
| 宽扁矩阵 | default/tile_sram_xreuse | 14.5814 | 46.1647 | 8 |
| 宽扁矩阵 | default/blas_style | 12.4458 | 47.0550 | 8 |
| 宽扁矩阵 | bo/tile_sram_db | 13.7089 | 47.2891 | 8 |
| 宽扁矩阵 | bo/tile_sram_xreuse | 15.5758 | 46.3129 | 8 |
| 宽扁矩阵 | legacy/tile_sram_db | 15.3390 | 77.5978 | 8 |
| 宽扁矩阵 | legacy/tile_sram_xreuse | 17.7390 | 76.5166 | 8 |
| 方阵 | default/baseline | 1.0000 | 1.0000 | 17 |
| 方阵 | default/tile_nram | 6.9291 | 31.6284 | 17 |
| 方阵 | default/tile_nram_db | 7.3937 | 39.8929 | 17 |
| 方阵 | default/tile_sram | 8.3655 | 34.0412 | 17 |
| 方阵 | default/tile_sram_db | 8.9672 | 43.8693 | 17 |
| 方阵 | default/tile_sram_xreuse | 10.4208 | 38.2806 | 17 |
| 方阵 | default/blas_style | 8.5637 | 43.5997 | 17 |
| 方阵 | bo/tile_sram_db | 10.5462 | 52.1375 | 17 |
| 方阵 | bo/tile_sram_xreuse | 12.0565 | 45.6104 | 17 |
| 方阵 | legacy/tile_sram_db | 10.1748 | 61.3874 | 17 |
| 方阵 | legacy/tile_sram_xreuse | 12.2406 | 60.0442 | 17 |
| 高瘦矩阵 | default/baseline | 1.0000 | 1.0000 | 8 |
| 高瘦矩阵 | default/tile_nram | 8.7151 | 38.5802 | 8 |
| 高瘦矩阵 | default/tile_nram_db | 9.5035 | 52.1153 | 8 |
| 高瘦矩阵 | default/tile_sram | 11.5282 | 36.1811 | 8 |
| 高瘦矩阵 | default/tile_sram_db | 12.4460 | 47.2875 | 8 |
| 高瘦矩阵 | default/tile_sram_xreuse | 14.5530 | 46.0793 | 8 |
| 高瘦矩阵 | default/blas_style | 12.4453 | 47.1391 | 8 |
| 高瘦矩阵 | bo/tile_sram_db | 13.6577 | 47.0485 | 8 |
| 高瘦矩阵 | bo/tile_sram_xreuse | 15.6221 | 46.4392 | 8 |
| 高瘦矩阵 | legacy/tile_sram_db | 15.3487 | 77.7268 | 8 |
| 高瘦矩阵 | legacy/tile_sram_xreuse | 17.7227 | 76.6169 | 8 |

## Grouped by trans

| group | impl | gmean_speedup | avg_speedup | cases |
|---|---|---:|---:|---:|
| 否 | default/baseline | 1.0000 | 1.0000 | 17 |
| 否 | default/tile_nram | 7.3222 | 33.9221 | 17 |
| 否 | default/tile_nram_db | 7.8989 | 44.7392 | 17 |
| 否 | default/tile_sram | 9.1769 | 34.0475 | 17 |
| 否 | default/tile_sram_db | 9.8908 | 44.3526 | 17 |
| 否 | default/tile_sram_xreuse | 11.4604 | 40.8809 | 17 |
| 否 | default/blas_style | 9.5246 | 43.9698 | 17 |
| 否 | bo/tile_sram_db | 11.2148 | 48.3537 | 17 |
| 否 | bo/tile_sram_xreuse | 12.7275 | 44.6289 | 17 |
| 否 | legacy/tile_sram_db | 11.6022 | 67.2445 | 17 |
| 否 | legacy/tile_sram_xreuse | 13.6348 | 66.1170 | 17 |
| 是 | default/baseline | 1.0000 | 1.0000 | 16 |
| 是 | default/tile_nram | 8.2157 | 36.0607 | 16 |
| 是 | default/tile_nram_db | 8.8741 | 47.2291 | 16 |
| 是 | default/tile_sram | 10.4349 | 36.1369 | 16 |
| 是 | default/tile_sram_db | 11.2483 | 46.9029 | 16 |
| 是 | default/tile_sram_xreuse | 13.1673 | 43.3592 | 16 |
| 是 | default/blas_style | 11.1158 | 46.7038 | 16 |
| 是 | bo/tile_sram_db | 12.8181 | 51.1890 | 16 |
| 是 | bo/tile_sram_xreuse | 14.7266 | 47.4189 | 16 |
| 是 | legacy/tile_sram_db | 13.3462 | 71.4391 | 16 |
| 是 | legacy/tile_sram_xreuse | 15.8108 | 70.1145 | 16 |

## Grouped by lda_factor

| group | impl | gmean_speedup | avg_speedup | cases |
|---|---|---:|---:|---:|
| lda_factor=1 | default/baseline | 1.0000 | 1.0000 | 17 |
| lda_factor=1 | default/tile_nram | 7.3332 | 33.9237 | 17 |
| lda_factor=1 | default/tile_nram_db | 7.8797 | 44.6297 | 17 |
| lda_factor=1 | default/tile_sram | 9.1627 | 34.0943 | 17 |
| lda_factor=1 | default/tile_sram_db | 9.8657 | 44.3406 | 17 |
| lda_factor=1 | default/tile_sram_xreuse | 11.4209 | 40.9440 | 17 |
| lda_factor=1 | default/blas_style | 9.4985 | 43.9119 | 17 |
| lda_factor=1 | bo/tile_sram_db | 11.1827 | 48.3482 | 17 |
| lda_factor=1 | bo/tile_sram_xreuse | 12.7243 | 44.6430 | 17 |
| lda_factor=1 | legacy/tile_sram_db | 11.5504 | 67.2436 | 17 |
| lda_factor=1 | legacy/tile_sram_xreuse | 13.5892 | 66.1180 | 17 |
| lda_factor=20 | default/baseline | 1.0000 | 1.0000 | 16 |
| lda_factor=20 | default/tile_nram | 8.2027 | 36.0591 | 16 |
| lda_factor=20 | default/tile_nram_db | 8.8971 | 47.3454 | 16 |
| lda_factor=20 | default/tile_sram | 10.4520 | 36.0871 | 16 |
| lda_factor=20 | default/tile_sram_db | 11.2788 | 46.9157 | 16 |
| lda_factor=20 | default/tile_sram_xreuse | 13.2158 | 43.2921 | 16 |
| lda_factor=20 | default/blas_style | 11.1482 | 46.7653 | 16 |
| lda_factor=20 | bo/tile_sram_db | 12.8572 | 51.1949 | 16 |
| lda_factor=20 | bo/tile_sram_xreuse | 14.7305 | 47.4040 | 16 |
| lda_factor=20 | legacy/tile_sram_db | 13.4098 | 71.4400 | 16 |
| lda_factor=20 | legacy/tile_sram_xreuse | 15.8671 | 70.1133 | 16 |

## Grouped by incx_incy

| group | impl | gmean_speedup | avg_speedup | cases |
|---|---|---:|---:|---:|
| incx=1,incy=1 | default/baseline | 1.0000 | 1.0000 | 17 |
| incx=1,incy=1 | default/tile_nram | 18.0391 | 63.3439 | 17 |
| incx=1,incy=1 | default/tile_nram_db | 20.5780 | 84.5919 | 17 |
| incx=1,incy=1 | default/tile_sram | 16.9257 | 59.8765 | 17 |
| incx=1,incy=1 | default/tile_sram_db | 19.2661 | 80.0326 | 17 |
| incx=1,incy=1 | default/tile_sram_xreuse | 18.1629 | 69.2838 | 17 |
| incx=1,incy=1 | default/blas_style | 18.5619 | 79.4876 | 17 |
| incx=1,incy=1 | bo/tile_sram_db | 20.2761 | 83.8409 | 17 |
| incx=1,incy=1 | bo/tile_sram_xreuse | 18.9300 | 71.8394 | 17 |
| incx=1,incy=1 | legacy/tile_sram_db | 24.3730 | 124.6111 | 17 |
| incx=1,incy=1 | legacy/tile_sram_xreuse | 24.0166 | 118.6974 | 17 |
| incx=3,incy=2 | default/baseline | 1.0000 | 1.0000 | 16 |
| incx=3,incy=2 | default/tile_nram | 3.1521 | 4.8001 | 16 |
| incx=3,incy=2 | default/tile_nram_db | 3.2085 | 4.8856 | 16 |
| incx=3,incy=2 | default/tile_sram | 5.4453 | 8.6936 | 16 |
| incx=3,incy=2 | default/tile_sram_db | 5.5390 | 8.9929 | 16 |
| incx=3,incy=2 | default/tile_sram_xreuse | 8.0726 | 13.1811 | 16 |
| incx=3,incy=2 | default/blas_style | 5.4708 | 8.9661 | 16 |
| incx=3,incy=2 | bo/tile_sram_db | 6.8322 | 13.4839 | 16 |
| incx=3,incy=2 | bo/tile_sram_xreuse | 9.6587 | 18.5077 | 16 |
| incx=3,incy=2 | legacy/tile_sram_db | 6.0651 | 10.4870 | 16 |
| incx=3,incy=2 | legacy/tile_sram_xreuse | 8.6641 | 14.2478 | 16 |

