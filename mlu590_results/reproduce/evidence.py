from aggregate import *
def inventory(r,dest):
    commands=[]
    for f in sorted(r.rglob('*.json')):
        if not f.with_suffix('.log').is_file():continue
        m=metadata(f)
        if not isinstance(m,dict) or 'argv' not in m: continue
        stdout=f.with_suffix('.log')
        stderr=f.with_suffix('.stderr')
        assert stderr.is_file()
        assert m['end']>=m['start']
        commands.append(dict(start_utc=m['start'],end_utc=m['end'],exit_code=m['exit_code'],cwd=m['cwd'],command=m['command'],visible=m['env'].get('MLU_VISIBLE_DEVICES'),seed=m['env'].get('GEMV_SEED'),impl=m['env'].get('GEMV_IMPL'),metadata=str(f.relative_to(r)),stdout=str(stdout.relative_to(r)),stderr=str(stderr.relative_to(r))))
    dumpcsv(dest/'commands.csv',list(commands[0]),sorted(commands,key=lambda x:x['start_utc']))
    events=[]
    for c in commands:
        file=c['metadata']
        name=pl.Path(file).stem
        if name.endswith('_sandbox'):reason='CNDEV_ERROR_NO_DRIVER despite exit 0, repeated on the host'
        elif name=='sdk':reason='dpkg-query unavailable, see compiler_paths for RPM inventory'
        elif name=='additional_sdk':reason='secondary scan incomplete due to access restrictions, see stderr'
        elif name=='pmon':reason='usage output only, process checks use cnmon all'
        elif name=='copy_original':reason='wrong working directory, empty copy, repeated with copy_root and checked'
        elif name.startswith('import_') and c['exit_code']:reason='missing '+name[7:]+', installed into temporary target'
        elif name=='imports_v1':reason='missing decorator, retried after install'
        elif file.startswith('04_optional_cnblas/'):reason='CNBLAS_INCLUDE_DIR and CNBLAS_LIBRARY not found'
        elif name=='gemv_bo_launcher':reason='legacy CNRT and hardcoded mtp_270 launcher excluded'
        elif '/syntax/' in file and c['exit_code'] and name!='kernel':reason='legacy CNRT API, see cnrt7.patch'
        elif c['exit_code'] and 'undeclared identifier \'__sync_copy_' in (r/c['stderr']).read_text():reason='missing BANG C sync API, see bang_sync.patch'
        elif c['exit_code']:reason='nonzero exit, see stderr'
        else:continue
        events.append(dict(**c,reason=reason))
    if events:dumpcsv(dest/'command_issues.csv',list(events[0]),sorted(events,key=lambda x:x['start_utc']))
    return len(commands)
def compiles(r,dest):
    records=[]
    for cache in sorted(r.rglob('CMakeCache.txt')):
        d=cache.parent
        conf=dict(re.findall(r'^([A-Za-z_0-9]+):[^=]*=(.*)$',cache.read_text(),re.M))
        params=tuple(int(conf['GEMV_'+k]) for k in NAMES)
        assert conf['MLU_ARCH']=='592' and conf['CMAKE_CXX_FLAGS']=='-O2' and conf['CMAKE_C_FLAGS']=='-O2' and conf['CMAKE_CXX_COMPILER']=='/usr/bin/c++'
        blank=not (d/'build.log').exists()
        optional=d.name=='04_optional_cnblas'
        assert (conf['GEMV_ENABLE_CNBLAS']=='ON')==optional
        if optional:
            assert all(conf[k].endswith('-NOTFOUND') for k in ['CNBLAS_LIBRARY','CNBLAS_INCLUDE_DIR'])
        if blank:
            assert optional or d.name=='preconfigure'
            actual=[]
        else:actual=check_cache(d,params)
        records.append(dict(directory=str(d.relative_to(r)),arch=conf['MLU_ARCH'],Bk=params[0],Br=params[1],U=params[2],compiler=conf['CMAKE_CXX_COMPILER'],flags=conf['CMAKE_CXX_FLAGS'],cnblas=conf['GEMV_ENABLE_CNBLAS'],cncc_commands=len(actual),actual_cncc=' | '.join(actual),build_rc=metadata(d/'build.json')['exit_code'] if not blank else None,reason='cnBLAS not found' if optional else 'preconfigure' if blank else 'BANG C sync API missing' if 'undeclared identifier \'__sync_copy_' in (d/'build.stderr').read_text() else ''))
    dumpcsv(dest/'build_audit.csv',list(records[0]),records)
    return len(records),sum(x['cncc_commands'] for x in records)
def devices(r,dest):
    all_cards=[]
    for p in sorted(r.rglob('*.log')):
        if not p.with_suffix('.json').is_file(): continue
        m=metadata(p.with_suffix('.json'))
        if m['argv']!=['cnmon','all']:continue
        text=p.read_text()
        if 'CNDEV_ERROR_NO_DRIVER' in text:
            assert p.name=='all_sandbox.log'
            continue
        x=re.search(r'(?m)^\|\s*0\s+/\s+MLU590-M9C\s+\S+\s*\|\s*(\S+)\s*\|\s*(\d+)%.*\n[^\n]*\|\s*(\d+) MiB/',text)
        assert x and 'Processes:' in text
        active=[z for z in text.split('Processes:')[-1].splitlines() if re.match(r'^\|\s*0\s+',z)]
        expected=None
        if p.parent.parent.name=='monitor':
            parent=p.parent.parent.parent
            expected=metadata(parent/(p.parent.name+'.json'))['pid']
        foreign=any(str(expected) not in z.split() for z in active)
        assert x[1].lower()=='0000:0f:00.0'
        all_cards.append(dict(time=m['start'],file=str(p.relative_to(r)),pci=x[1],util_pct=x[2],used_MiB=x[3],expected_pid=expected,seen=' | '.join(active),other_process=foreign))
    dumpcsv(dest/'device_samples.csv',list(all_cards[0]),sorted(all_cards,key=lambda x:x['time']))
    return dict(samples=len(all_cards),during=sum(x['expected_pid'] is not None for x in all_cards),other_process=sum(x['other_process'] for x in all_cards),nonzero_outside=sum(x['expected_pid'] is None and (int(x['util_pct'])!=0 or int(x['used_MiB'])!=0) for x in all_cards))
def environment(r,dest):
    d=r/'00_probes'
    def get(f):return (d/(f+'.log')).read_text().strip()
    info=get('info').split('Card 1\n')[0]
    uuid=re.search(r'UUID\s*:\s*(\S+)',info)[1]
    pci=re.search(r'PCI=(\S+)',get('run01'))[1]
    assert 'PASS' in get('run01') and 'PASS' in get('cnrt7/handle_check/run')
    git=get('initial/commit')
    s=['实验主机与可行性检查 · UTC',f'Git {git}',get('initial/status'),'初始 git diff HEAD 为空。36 个受版本控制文件的 SHA-256 见 00_probes/initial/files.log。无 scripts/ 目录。','输出目录 '+str(pl.Path(metadata(d/'initial/status.json')['cwd'])/'mlu590_results'),'阶段 0 原始记录位于 00_probes/，stdout 使用 .log，stderr 使用 .stderr，UTC 时间、命令、环境与退出码使用同名 .json。','沙箱 cnmon info/all 返回 0 但输出 CNDEV_ERROR_NO_DRIVER。宿主机探测可访问驱动。','设备 0 · MLU590-M9C · UUID '+uuid+' · PCI '+pci+' · MLU_VISIBLE_DEVICES=0','ARCH_CODE=592，MLU_ARCH=592，--bang-mlu-arch=mtp_592。MLU_CLUSTER_NUM=4，MLU_CORE_DIM=4，k_dim=(4,4,1)，UNION1。','实际 CMake 主机编译器 /usr/bin/c++ (GNU 8.5.0)，C/CXXFLAGS=-O2，C++11，PIC/PIE，设备 -O2。g++ 命令行版本另见下文。仅独立 cnBLAS 配置尝试开启该库。','初始 Python 导入缺 GPyOpt、GPy、SciPy，临时目录用 pip --target 安装，补充 decorator 后成功。见 packages.log、packages_final.log、pip_*.log、imports_v2.log。','PYTHONPATH、MPLCONFIGDIR、OPENBLAS_NUM_THREADS=1 等见各 terminal.json。BO 的 Python 和 NumPy 种子 20260613 是本次新增约定。GEMV_SEED=20260613，Decoder seed=20260925。','cnBLAS 默认搜索目录与系统路径未发现头或库，04_optional_cnblas/CMakeCache.txt 两项均 NOTFOUND。','\n[cncc --help 架构选项]','\n'.join(x for x in get('cncc_help').splitlines() if 'mtp_592' in x)]
    for name in ['run01','cnrt7/handle_check/run','cncc','gcc','cmake','python','imports_v2','uname','cpu','compiler_paths','idle_0','info']:
        s.extend(['\n['+name+']',get(name)])
    s.extend(['\n[工具路径与 Neuware]','\n'.join(get('paths').splitlines()[:45]),'\n[包清单]',get('packages_final')])
    (dest/'00_env_info.txt').write_text('\n'.join(s)+'\n')
    return dict(commit=git,device=0,name='MLU590-M9C',UUID=uuid,pci=pci,logical=0,arch=592,grid=[4,4,1],type='UNION1')
