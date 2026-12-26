# 复核与复现

## 从归档离线复算

先在压缩包及其校验文件所在目录执行以下命令。同名压缩包存在时，使用本轮实际文件名。

~~~bash
sha256sum -c mlu590_experiment_results.tar.gz.sha256
tar -xzf mlu590_experiment_results.tar.gz
cd mlu590_results
sha256sum -c SHA256SUMS
python3 -B reproduce/check.py
~~~

最后一条命令在新临时目录从原始记录重算，逐字节对照所有汇总 CSV、JSON、环境信息、SVG 和报告。离线复核仅依赖 Python 标准库，使用 Python 3.10.14 生成。若要保留复算结果，向 report.py 传入一个尚不存在的路径。

~~~bash
python3 -B reproduce/report.py /tmp/gemv590_review
~~~

## 数据索引

| 位置 | 内容与边界 |
|---|---|
| 00_env_info.txt、00_probes/ | 环境摘要、完整探测、初始 Git/文件哈希、原样构建、主机语法和对象、运行时探针、指令与读回、结束复核 |
| 01_gemv_default/ | 默认构建和 21 份正式程序输出，含第 33 例 |
| 02_gemv_bo_ablation/retest/ | 本次 BO 入选参数的 db 及 xreuse 独立三轮 |
| 02_gemv_bo_ablation/mlu270_best_on_590/ | 同一张 MLU590 上指定历史参数的两个实现。下属 cnrt_only 仅为较早的失败构建 |
| 03_decoder/{Large,Small,Medium}/formal/ | 每个形状默认 all 的 7 行、两次 BO 构建的单实现调用，原生 CSV 仍使用程序自己的基线 |
| 各任务的 search/ | 仅 CNRT 适配时的失败历史。1e6 是惩罚值。这里的终端最优值和收敛图不提供性能证据 |
| 各任务的 search_adapted/ | 两项同步接口也适配后的正式搜索，预算彼此独立。使用该目录选择候选 |
| 各搜索的 commands/eval_NNN/ | 配置、构建、实际命令、缓存和原始子进程流。缓存命中查 search_audit.csv 的 cache_of，回到原评估 |
| 各搜索的 logs/ | 仓库脚本生成的微基准日志或单形状 Decoder 的 MD、CSV |
| 04_optional_cnblas/ | 依赖探测，CMake 失败输出 |
| commands.csv | 实验程序、构建、依赖、采样等实际命令索引。与每行同名 .json 组成 UTC 时间、工作目录、环境、返回码和原始流的记录。CMake/make 内部编译与链接命令在 verbose 输出中 |
| run_status.csv、command_issues.csv | 各阶段状态和失败、无效、补救命令的原因。程序返回 0 仍检查实际输出 |
| build_audit.csv | 对照缓存和实际 cncc 命令。增量构建无新命令时检查前一次配置和对象 SHA-256 |
| device_samples.csv | 原始 cnmon all 宿主采样索引。程序运行中按 PID 识别本轮，程序外利用率有滞后时保留重复查询。沙箱无驱动的两次失败另见 00_probes/ |
| search_audit.csv、search_gemv_cases.csv、search_decoder.csv | 逐评估状态、微基准全部 33 例及 Decoder 单次实测。缓存条目不复制测量值 |
| gemv_observations.csv、gemv_runs.csv | 程序原始时间数字串 raw、编号、形状、步长、正确性和计时有效性。单轮与末尾汇总分别核验 |
| gemv_cases.csv、gemv_summary.csv | 三轮毫秒、算术平均、样本标准差及两个共同分子下的加速比 |
| paired_cases.csv、paired_summary.csv | 同实现旧/新及固定参数 db/xreuse 的独立配对比较 |
| throughput.csv | 两种指定形状的所有组合。逻辑 GB/s、GFLOP/s 由均值推导 |
| decoder_measured.csv、decoder_pairs.csv | 统一同规模默认标量基线的正式结果及实现对照，run1 至 run3 为终端 ms/token。原生 CSV 的 speedup_vs_baseline 不作跨调用比较 |
| decoder_deltas.csv | 各规模同实现 BO 减默认参数的每步总耗时与分项变化，正数表示变慢。Medium 两次构建的三元组相同 |
| repo_analysis/ | 用原仓库 analyze_gemv_repeats.py 独立复算。其带宽列不用于逻辑带宽表 |
| pipeline/ | 适配后 BO 及后续串行任务的外层记录 |

原始 CSV 不重写。汇总 CSV 空字段表示缺失或不适用，状态与原因另列。JSON 中缺失测量用 null 表示。候选被缓存、惩罚、失败或排除时不补测量值。原始数字精度按程序打印，统计时不先对逐轮值或逐例均值做舍入。汇总表中派生数值最多保留 10 位有效数字供复算，不改变原始测量精度。首次环境探测和各次失败都予保留。

## 重新执行实验

下述命令会启动真实编译、调优和真机测速。离线复核无需执行。运行需要同一提交及可访问该 MLU590 的宿主环境，物理 0 的 PCI 地址和可见性须与归档匹配。脚本预检并在条件不符时停止。复现时需保证空闲窗口。先核对包内的 00_env_info.txt、00_probes/packages_final.log 和 reproduce/requirements.txt。主机 CMake 选择 GNU 8.5.0，独立命令 g++ 为 11.4.0。

在干净的 gemv_mlu 源码树根目录运行，使用解压后的脚本绝对路径。

~~~bash
python3 -B /root/gemv_mlu/mlu590_results/reproduce/replay.py
~~~

脚本通过 mkdtemp 在 /tmp 创建新源码与构建目录，数据进入新的 mlu590_results/run_* 目录。安装缺失包使用隔离的 pip --target，需要能访问相同版本的软件包。归档的主机已具备 NumPy、matplotlib 和 six。只以物理 0 为目标，使用 MLU_VISIBLE_DEVICES=0。重新执行时运行时间、噪声、搜索轨迹、停止轮次和参数可能变化。原始记录和脚本中的旧绝对路径用来复核当时的执行环境。

## 修改范围

1. 先尝试原样构建。适配补丁依次为 cnrt7.patch、bang_sync.patch。保留构建前的源码哈希和补丁回放对照。同步接口的额外修改经用户明确授权。保留全部 14 个 DRAM 等待点和 7 个 SRAM 等待点，未移动 __sync_all 或 Notifier。
2. tuners.patch 仅用于调优专用副本。配套 capture.py 通过 PYTHONPATH 载入，拆分保存子进程 stdout 和 stderr。GP 模型、EI 采集、搜索域和目标不变。初次失败尝试的记录辅助脚本另存为 *_initial.py。
3. 默认、重调、历史三套正式构建和每个 Decoder 形状的两套正式构建都使用新目录。微基准搜索专用副本根目录预先配置 build/ 并保留缓存。Decoder 搜索各用独立目录。所有实际生效参数由缓存、编译日志和原生 MD 对照。
4. 编译缓存、设备监测和选择逻辑见 builds.py、device.py、verify.py、experiment.py。实际测试参数见 formal.py 与各次命令 JSON。整包解压后可独立运行报告与校验脚本，不依赖当时的 /tmp 目录。重新执行硬件流程与离线复算是两种独立操作。
