"""Offline verification and reporting. Only the Python standard library is used."""
from audit_data import *
from figures import figures
def n(x,k=4):return '—' if x is None else f'{x:.{k}f}'
def trip(p):return '('+','.join(map(str,p))+')' if p else '—'
def label(row):return row['backend']+('_bo' if row['build']=='bo' else '')
def make_report(v,root,dest):
    env,dev,ex=v['environment'],v['device_sampling'],v['execution']
    search=v['searches']['search_adapted']
    ge=v['gemv'];dec=v['decoder'];pairs=v['ratios']
    best=search['GEMV']['best']
    lines=[]
    def add(*s):lines.extend(s)
    def table(head,body):
        def row(cols):return '| '+' | '.join(str(x) if x is not None else '—' for x in cols)+' |'
        add('',row(head),row(['---']+['---:']*(len(head)-1)))
        for vals in body:
            assert len(head)==len(vals),(head,vals)
            add(row(vals))
        add('')
    add('# MLU590 上的 GEMV 参数迁移与单层 Decoder','',
        '实验仅使用一张 MLU590-M9C。性能表来自独立正式复测。表中的 × 表示分子耗时除以分母耗时，超过 1 表示分母一侧更快。','',
        '## 主要发现','')
    if v['legacy_matches_best']:
        add('本次 BO 与历史参数 (1024,16,2) 重合。两者引用同一组复测，无法从中估计独立调优增益。','')
    elif best:
        add('**同卡参数迁移。** 本次微基准 BO 选出 '+trip(best['params'])+'，与给定的 MLU270 历史参数 (1024,16,2) 在同一张 MLU590 上比较。')
        for a in pairs[:2]:
            q=a['gmean']
            if q:
                direction='降低' if q>=1 else '增加'
                add(f"- {a['denominator'].split('/')[-1]} 的旧参数耗时 / 新参数耗时为 **{q:.4f}×**，按该比值折算耗时{direction} {abs(a['time_reduction_pct']):.2f}%。33 例中加快 {a['faster']} 例，减慢 {a['slower']} 例，持平 {a['ties']} 例。")
            else:add('- '+a['denominator']+' 缺少完整有效的 33 例同实现配对，无法比较。')
        add('')
        sampled=any((int(z['Bk']),int(z['Br']),int(z['U']))==OLD for z in rows(dest/'search_audit.csv') if z['attempt']=='search_adapted' and z['workload']=='GEMV')
        if not sampled:
            add('本次搜索未采到历史三元组。两种实现在单位步长组和非单位步长组的参数迁移方向相反。历史参数是独立指定的对照，搜索入选仅表示在本次实际采过的有效候选中目标最低。','')
    else:add('微基准没有有效候选，无法评估重调收益。','')
    figures(v,dest)
    if (dest/'migration.svg').exists():
        add('![参数迁移分组对照](migration.svg)','')
    db=ge['default/'+DB];xr=ge['default/'+XR]
    if db['vs_baseline'] and xr['vs_baseline']:
        add(f"**从微基准到原型。** 默认参数下，db 与 xreuse 相对标量 baseline 的 33 例加速比几何平均分别为 {db['vs_baseline']['gmean']:.3f}× 和 {xr['vs_baseline']['gmean']:.3f}×。默认 db / xreuse 在单位步长组为 {n(pairs[2]['unit17'])}×，在非单位步长组为 {n(pairs[2]['nonunit16'])}×。Decoder 的七次投影全用单位步长和转置路径，非单位步长收益不能直接外推。")
    for diff in v['decoder_comparisons']:
        name=diff['shape'];d=[z for z in dec if z['shape']==name and z['verify']=='PASS']
        if not d:continue
        first=min(d,key=lambda z:z['ms_per_token'])
        val=lambda x:next((n(z['speedup'],3) for z in d if label(z)=='mlu_'+x),'—')
        add(f"- {name} 下，默认 db 和 xreuse 的端到端加速比分别为 {val(DB)}× 和 {val(XR)}×。该规模最低均值为 {label(first)} 的 {first['ms_per_token']:g} ms/token。")
    add('','不同规模的 BO 分别优化 db。xreuse 沿用同一任务下 db 的参数。微基准与 Decoder 各自搜索，正式评测不等同于把微基准最优参数直接代入所有形状。三次重复仅描述本次观测，均值接近时不作显著性或稳定领先的判断。','',
        '## 实验边界与完成情况','',
        f"- Git 提交 {env['commit']}。初始工作区干净。结束时复核原始 36 个文件的 SHA-256、Git 差异和状态，源码未改动。隔离副本的逐文件对照在 00_probes/final/changed_files.txt。",
        f"- 物理卡 0，{env['name']}，PCI {env['pci']}，UUID {env['UUID']}。MLU_VISIBLE_DEVICES=0 下 CNRT 仅看到逻辑 0。驱动 5.10.35，Neuware 4.1.2，CNRT 7.1.1，cncc 5.1.2。环境详见 00_env_info.txt。",
        '- 所有项目构建指定 ARCH_CODE=592、MLU_ARCH=592。实际 cncc 使用 --bang-mlu-arch=mtp_592 -O2。CMake 选中 /usr/bin/c++ 8.5.0，主机 -O2 -std=gnu++11，库为 PIC，程序为 PIE 编译并以 -no-pie 链接。独立 g++ 命令为 11.4.0。正式构建关闭 cnBLAS。',
        '- MLU_CLUSTER_NUM=4，MLU_CORE_DIM=4，k_dim=(4,4,1)，UNION1。结论限于该逻辑网格。网格形状不能证明微架构相同、独占 16 个物理核或触及整卡峰值。',
        f"- 共核对 {v['cache_snapshots']} 份缓存快照和 {v['cncc_commands']} 条项目 cncc 编译命令，含失败尝试。微基准第 11 次沿用第 10 次的相同参数和对象，SHA-256 一致，程序重新运行。build_audit.csv 记录实际命令数，预配置与找库失败没有内核编译。",
        f"- 程序调用区间互不重叠，UTC {ex['first']} 至 {ex['last']}。有效 cnmon all 快照 {dev['samples']} 次，其中程序运行中 {dev['during']} 次，0 号卡其他计算进程 {dev['other_process']} 次。程序外有 {dev['nonzero_outside']} 次非零利用率或占用，保留轮询记录并等待空闲。采样不能排除间隔内的瞬时干扰。",
        '- 历史参数来源为任务给定的 MLU270 三元组，仓库 README 的 Autotuning 及对照脚本也列出 1024/16/2。仓库及可见 Git 历史中没有同协议的 MLU270 原始测量日志。未用 README 汇总值推算硬件代际性能比。','')
    add('### 编译、失败与补测','',
        '1. 沙箱 cnmon 返回 0 但输出无驱动。宿主环境连续空闲采样、设备绑定和最小 BANG C 核真机通过。缺失的 Python 包安装在临时目录，实际导入验证见 00_probes/imports_v2.log。首次导入缺少 decorator，已补齐。系统为 RPM 环境，dpkg-query 不可用，另存 RPM 清单。补充查找其他 SDK 时有目录无读取权限，已保留错误。首次复制在结果子目录执行，未取到源码，改从仓库根目录复制并逐文件核验后才构建。',
        '2. 原样完整构建失败，见 00_probes/original/build.stderr。逐文件检查还检出旧 CNRT 接口。cnrt7.patch 只映射设备、队列、拷贝、Notifier 及 UNION1 接口。计时仍在同一队列放置两个 Notifier，同步后 cnrtNotifierDuration 的微秒数除以 1000。适配后拷贝往返通过，主机对象可编译。仅适配 CNRT 时核内仍缺少两个 BANG C 同步接口，三种构建尝试保存在 cnrt_only/，首次搜索保存在 search/。',
        '3. 经用户另行授权，在新的隔离副本将 14 处 __sync_copy_dram_to_nram() 映射到 __sync_io()，7 处 __sync_copy_sram_to_nram() 映射到 __sync_move()。00_probes/sync/sync.s 中分别出现 ld.async.nram.gdram 后的 sync.io 与 ld.async.nram.sram 后的 sync.move。同步拷贝对照与显式等待各 16 轮，每轮 16384 个整数真机读回通过。保留原同步点、分块、拓扑、计时、测试和校验。新接口按本机等待指令类别映射，无法证明与旧 SDK 的等待范围或机器码完全一致。所有性能数据均来自这份适配版本。',
        '4. tuners.patch 限定实际构建目标、补记子进程日志并固定种子。未运行硬编码 mtp_270 的 launcher。正式复测与 search_adapted/ 的搜索数据分开。每轮的 stdout、stderr、时间与命令分别见 .log、.stderr、.json。命令索引见 commands.csv。日志中的 1e6 一律排除。',
        '5. 可选 cnBLAS 阻塞。系统路径与 NEUWARE_HOME 未找到 cnblas.h、libcnblas.so，独立 CMake 开启选项时报错，两项均 NOTFOUND。应用源码向 cnblasSgemv 传入主机向量地址，当前无法核验库的指针及传输语义，跳过 Large 库对照。','')
    add('## 搜索记录','',
        'GPyOpt 使用仓库的离散 GP 与 EI，jitter 为 0.05。两个脚本在建立优化器前各自设置 Python 和 NumPy 种子 20260613，这是本次新增约定。Bk ∈ {64,128,256,512,1024}，Br ∈ {4,8,16,32}，Decoder 去掉 32，U ∈ {1,2,4,8}。标量尾部只显式处理 2 和 4，8 与 1 走相同分支。Decoder 的归约长度和 Bk 都是 64 的倍数，按现有分块不会进入标量尾循环，不能归因为八路展开或尾部收益。','',
        '预算是初始采样之后的最大采集次数。历史条目包括命中缓存和失败。每条记录、缓存来源和排除原因见 search_audit.csv。相邻参数距离不大于 1e-8 时 GPyOpt 可以提前结束。')
    for group,section in [('search','仅 CNRT 适配的失败记录'),('search_adapted','完整适配后的搜索')]:
        add('','### '+section)
        table('任务 预算 初始 采集 历史 唯一 缓存 构建失败 惩罚 启动实测 有效实测 停止'.split(),[[name,*[s[k] for k in ['budget','initial','acquisitions','history_count','unique','cached','build_failures','penalties','benchmark_starts','valid_measurements']],'达到预算' if s['stop']=='budget' else '相邻点重合' if 'distance' in s['stop'] else s['stop']] for name,s in v['searches'][group].items()])
    add('### 本次预算内最佳已测配置','',
        '仅在独立校验有效的实测条目中取最小目标。微基准用 GEMV_SEED=20260613，每条启动 33 例，第 33 例须有效，仅 1–32 例进入时间几何平均。Decoder 均为单独形状、单层、seed 20260925、warmup 10、100 步、一次重复。搜索目标仅作选参用。')
    table(['任务','评估编号','(Bk,Br,U)','目标','单位'],[[name,s['best']['eval'],trip(s['best']['params']),n(s['best']['objective'],6) if name=='GEMV' else format(s['best']['objective'],'g'),'ms' if name=='GEMV' else 'ms/token'] if s['best'] else [name,'—','—','—','无有效实测'] for name,s in search.items()])
    add('## GEMV 正式复测','',
        f"共 {v['formal_gemv_observations']} 条逐例记录。每种配置独立启动三轮完整套件，t 为算术均值，样本标准差的分母为 2。每例三轮均通过才计入通过数。主表要求完整的 33 例，含第 33 例 1×1。按测试源码核对形状、LDA、步长、编号唯一性、逐例中文状态与汇总，计时另查有限且大于零。",
        '按 Kernel耗时 字段读取。第一例用默认数字格式，从第二例起时间固定三位小数。显示量级为 0.001 ms，1×1 等短例的比值对量化敏感。原始字符串在 gemv_observations.csv。均值、比值和标准差保留计算精度用于复算，多出的小数位不代表测量分辨率。分位数按排序后下标 (N−1)p 线性插值。','',
        'default 为 (256,16,1)，bo 为微基准 db 选出的配置，legacy 为给定的历史参数。db 指 tile_sram_db，xreuse 指 tile_sram_xreuse。')
    def dist(s):
        return [n((s or {}).get(k)) for k in ['gmean','p50','p90','min','max']]
    def keyname(k):return k.replace('tile_sram_db','db').replace('tile_sram_xreuse','xreuse')
    cols=['GMean','p50','p90','Min','Max']
    add('### 三轮平均核耗时分布，单位 ms')
    table(['配置','通过','有效',*cols],[[keyname(k),str(s['pass_3_of_3'])+'/33',s['eligible_cases'],*dist(s['time_ms'])] for k,s in ge.items()])
    add('### 逐例默认 baseline 耗时 / 配置耗时，单位 ×','',
        '单位步长含 17 例，非单位步长含 16 例。最右两列分别为组内几何平均。')
    table(['配置',*cols,'单位步长','非单位步长'],[[keyname(k),*dist(s['vs_baseline']),n(s['unit17']),n(s['nonunit16'])] for k,s in ge.items()])
    add('### 逐例默认 db 耗时 / 配置耗时，单位 ×')
    table(['配置',*cols,'单位步长','非单位步长'],[[keyname(k),*dist(s['vs_default_db']),n(s['db_unit17']),n(s['db_nonunit16'])] for k,s in ge.items()])
    add('### 参数迁移和固定参数下的实现对照','',
        '以逐例比值的几何平均 R 折算。加速增益为 (R−1)×100%，耗时降低率为 (1−1/R)×100%。负数表示退化。加快、持平、减慢按三轮原始时间之和比较。')
    table(['分子','分母','GMean ×','单位 ×','非单位 ×','加速增益 %','耗时降低 %','快/平/慢'],[[keyname(a['numerator']),keyname(a['denominator']),n(a['gmean']),n(a['unit17']),n(a['nonunit16']),n(a['gain_pct'],2),n(a['time_reduction_pct'],2),f"{a['faster']}/{a['ties']}/{a['slower']}"] for a in pairs])
    shifts=rows(dest/'paired_cases.csv')
    if not v['legacy_matches_best']:
        contrast={(z['denominator'],z['case']):z['ratio'] for z in shifts if z['numerator'].startswith('legacy/') and z['denominator'].startswith('bo/')}
        if all(contrast.get(('bo/'+DB,str(i))) for i in (9,10)):
            unit,non=[float(contrast['bo/'+DB,str(i)]) for i in (9,10)]
            add(f"第 9、10 例都是 2000×2000、非转置、LDA=2000。db 的旧/新耗时比在步长 (1,1) 下为 {unit:.4f}×，在步长 (3,2) 下为 {non:.4f}×。两例分别代表不同步长条件下的观测，不据此单独归因于 Bk、Br 或 U。",'')
    slower=[x for x in rows(dest/'gemv_cases.csv') if x['vs_baseline'] and float(x['vs_baseline'])<1]
    for z in slower:
        add(f"相对默认标量基线的减速出现在 {z['group']}/{z['impl']} 第 {z['case']} 例，均值 {float(z['mean_ms']):.3f} ms，加速比 {float(z['vs_baseline']):.4f}×。该时间差处于微秒量级。",'')
    add('逻辑有效带宽和算术吞吐明细见 throughput.csv。每个配置都列出 2000×2000 与 20×10000 的全部转置、LDA 和步长组合。非转置时 (x_len,y_len)=(n,m)，转置时为 (m,n)。按 t 的毫秒值计算 4×(m×n+x_len+2×y_len)/(t×10⁶) GB/s 和 2×m×n/(t×10⁶) GFLOP/s。有效数据量不含 LDA 空洞或额外搬运，不可用作物理带宽计数器读数。','',
        '## 单层 Decoder 正式评测','',
        '这是 CPU 与 MLU 混合的单层原型，Q、K、V、O、up、gate、down 七次矩阵向量投影在 MLU 上运行。Attention 和 KV 缓存在主机。GEMV 墙钟时间包含封装、分配、传输与同步，口径不同于微基准的 Notifier 核耗时。','',
        '各后端每轮 warmup 20 步，重置状态与缓存后从空缓存计时 1000 步，共三轮，seed 20260925。每个后端仅在第一次重复的计时前用单 token CPU 参考进行一次最大绝对误差 ≤ 1e−3 检查。PASS 仅覆盖该检查。每行使用原生 CSV 的均值与占比，三轮终端输出在 decoder_measured.csv。速度比统一用同形状默认构建 mlu_baseline 的 ms/token 除以该行 ms/token，排除校验失败行。')
    if (dest/'decoder_speedup.svg').exists():add('','![按形状对比端到端加速比](decoder_speedup.svg)','')
    for shape,(h,i) in SHAPES.items():
        add('',f'### {shape} · {h} × {i}')
        table(['后端','(Bk,Br,U)','校验','ms/token','加速比 ×','GEMV %','Attention %','其他 %'],[[label(z),trip([z['Bk'],z['Br'],z['U']]),z['verify'],f"{z['ms_per_token']:g}",n(z['speedup']),n(z['gemv_pct'],2),n(z['attention_pct'],2),n(z['other_pct'],2)] for z in dec if z['shape']==shape])
        if search[shape]['best'] and tuple(search[shape]['best']['params'])==DEFAULT:
            add('该形状的 BO 入选三元组与默认参数相同。_bo 是按要求重新构建、单独启动的复测。两次均值差反映同参数下的运行波动与调用环境差异，不能计作参数调优收益。','')
        variants=[z for z in dec if z['shape']==shape and z['build']=='bo' and z['verify']=='PASS']
        if len(variants)==2:
            gap=abs(variants[0]['ms_per_token']-variants[1]['ms_per_token'])
            spread=lambda a:max(a['run1'],a['run2'],a['run3'])-min(a['run1'],a['run2'],a['run3'])
            if max(map(spread,variants))>gap:
                widest=max(variants,key=spread)
                times='、'.join(n(widest[k],4) for k in ['run1','run2','run3'])
                add(f"该形状两项 BO 配置的均值相差 {gap:.4f} ms/token。{label(widest)} 三轮为 {times} ms/token，极差 {spread(widest):.4f} ms/token，超过均值差，排序需谨慎解读。",'')
    add('### 原型中的参数与实现对照，单位 ×' ,'',
        '前两列比较同实现的默认参数 / 分形状 BO 参数，后两列比较相同参数下 db / xreuse。小于 1 即分母方案减速。')
    table(['形状','db 默认/BO','xreuse 默认/BO','默认 db/xreuse','BO db/xreuse'],[[z['shape'],*[n(z[k]) for k in ['db_default_over_bo','xr_default_over_bo','default_db_over_xr','bo_db_over_xr']]] for z in v['decoder_comparisons']])
    if dec and len(dec)==27:
        reg=[]
        for z in v['decoder_comparisons']:
            if tuple(search[z['shape']]['best']['params'])==DEFAULT:continue
            for name,k in [('db','db_default_over_bo'),('xreuse','xr_default_over_bo')]:
                if z[k] and z[k]<1:reg.append(f"{z['shape']} {name} 增加 {(1/z[k]-1)*100:.2f}%")
        if reg:add('按正式均值，同实现使用分形状 BO 参数后出现以下耗时退化。'+'，'.join(reg)+'。','')
        tiled=[x for x in dec if x['backend']!='mlu_baseline' and x['verify']=='PASS']
        add(f"在通过校验的非标量后端中，GEMV 的墙钟占比为 {min(x['gemv_pct'] for x in tiled):.2f}% 至 {max(x['gemv_pct'] for x in tiled):.2f}%，Attention 为 {min(x['attention_pct'] for x in tiled):.2f}% 至 {max(x['attention_pct'] for x in tiled):.2f}%。原型每步都包含主机工作和投影数据传输，不能将核耗时加速比直接作为每步加速比。",'')
    if v['decoder_deltas']:
        add('### 同实现的分项变化，单位 ms/token','',
            '每项按分形状 BO 减默认参数计算，正数为耗时增加。从 CSV 的三项毫秒数各除以 1000。逐步计时与总计时的边界略有差别，加上打印舍入，各项变化之和可能与总变化有微小差异。')
        table(['规模','实现','端到端 Δ','GEMV Δ','Attention Δ','其他 Δ'],[[z['shape'],'db' if z['implementation']==DB else 'xreuse',*[f"{z[k]:+.4f}" for k in ('delta_ms_per_token','delta_gemv_ms_per_token','delta_attention_ms_per_token','delta_other_ms_per_token')]] for z in v['decoder_deltas']])
        slower_total=[]
        for z in v['decoder_deltas']:
            if z['delta_ms_per_token']>0 and z['delta_gemv_ms_per_token']<0 and z['delta_attention_ms_per_token']>abs(z['delta_gemv_ms_per_token']):
                slower_total.append(z['shape']+' 的 '+z['implementation'])
        if slower_total:add('、'.join(slower_total)+' 投影耗时降低，但主机 Attention 增量更大。该分解说明两次观测的差值来自哪些计时段，不能推出编译参数导致主机部分变慢。','')
    fails=sum(x['verify']!='PASS' for x in dec)
    add('## 复核与缺项','',
        f"- 成功完成 {sum(x['eligible_cases']==33 for x in ge.values())}/{len(ge)} 组完整微基准以及 {len(dec)}/27 行 Decoder 正式评测。Decoder 校验失败 {fails} 行，缺失 {len(v['decoder_missing'])} 行，分别列在 decoder_failed_verification.csv 和 decoder_missing.csv。独立统计与仓库 analyze_gemv_repeats.py 逐例交叉核验，均值、样本标准差、基线加速比一致到仓库输出精度。",
        '- 原样构建与仅 CNRT 适配阶段的失败保留在原始记录及搜索表中。可选 cnBLAS 因缺库阻塞。跳过缺少原始依据的跨代性能比和硬编码旧架构的 launcher。',
        '- 从包内根目录运行 python3 -B reproduce/report.py /tmp/gemv590_review 可在新目录重新生成报告、统计 JSON 与汇总 CSV。逐行核验使用 SHA256SUMS 和 reproduce/check.py。复现环境、补丁顺序及原始日志索引见 REPRODUCE.md。')
    text='\n'.join(lines)+'\n'
    for word in ['__sync_copy_dram_to_nram()', '__sync_io()', '__sync_copy_sram_to_nram()', '__sync_move()', 'python3 -B reproduce/report.py /tmp/gemv590_review']:
        text=text.replace(word,chr(96)+word+chr(96))
    (dest/'SUMMARY_REPORT.md').write_text(text)
if __name__=='__main__':
    root=pl.Path(__file__).resolve().parents[1]
    dest=pl.Path(sys.argv[1]).resolve()
    if dest!=root:dest.mkdir(parents=True,exist_ok=False)
    v=values(root,dest)
    make_report(v,root,dest)
    print(v['status'],dest)
