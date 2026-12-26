"""Derive all results from the recorded streams, application reports and caches."""
from evidence import *
from experiment import monitor_check
from collections import Counter
def verify_device_and_order(r):
    spans=[]
    for f in r.rglob('*.json'):
        if not f.with_suffix('.log').exists():continue
        m=metadata(f)
        if not isinstance(m,dict) or 'argv' not in m:continue
        binary=pl.Path(m['argv'][0]).name
        if binary not in ('test_gemv','decoder_decode'):continue
        assert m['env']['MLU_VISIBLE_DEVICES']=='0' and m['env']['MLU_ARCH']=='592'
        if binary=='decoder_decode':
            assert '--no-verify' not in m['argv']
            flags=dict(zip(m['argv'][1::2],m['argv'][2::2]))
            assert flags['--impl'] in ('all',DB,XR) and flags['--backend']=='mlu'
            short='search_adapted' in f.parts
            shape=next(k for k in SHAPES if k in f.parts)
            assert (int(flags['--hidden']),int(flags['--intermediate']))==SHAPES[shape]
            assert [int(flags[k]) for k in ('--layers','--seed','--tokens','--warmup','--repeat')]==([1,20260925,100,10,1] if short else [1,20260925,1000,20,3])
            for key in ('--report','--csv'):
                assert (r/'03_decoder'/flags[key].rsplit('/03_decoder/',1)[-1]).is_file()
        else:
            assert m['env']['GEMV_SEED']=='20260613' and m['env']['GEMV_IMPL'] in IMPL
            assert len(m['argv'])==1
        assert m['samples']==len(list((f.parent/'monitor'/f.stem).glob('*.json')))
        spans.append((m['start'],m['end'],str(f.relative_to(r)),binary))
    spans.sort()
    for a,b in zip(spans,spans[1:]):assert a[1]<=b[0],(a,b)
    for f in r.rglob('pci_probe.log'):
        assert 'count=1 logical=0 name=MLU590-M9C PCI=0000:0f:00.0' in f.read_text() and 'PASS' in f.read_text()
    monitor_check(r)
    return dict(programs=dict(Counter(z[-1] for z in spans)),serial=True,first=spans[0][0],last=spans[-1][1])
def read_searches(r,dest):
    all_searches={};all_rows=[];audit_cases=[];dec_evals=[]
    for kind in ['search','search_adapted']:
        details={}
        for name in ['GEMV',*SHAPES]:
            shape=None if name=='GEMV' else name
            base=(r/'03_decoder'/shape if shape else r/'02_gemv_bo_ablation')/kind
            s,a=inspect_search(base,shape)
            assert metadata(base/'terminal.json')['exit_code']==0
            pdf,=base.glob('*.pdf')
            assert pdf.read_bytes().startswith(b'%PDF') and pdf.read_bytes().strip().endswith(b'%%EOF')
            prev_hash=None
            for cmd in sorted((base/'commands').glob('eval_*')):
                rec=metadata(cmd/'audit.json')
                if not rec['actual_cncc']:
                    assert prev_hash and rec['object_sha256']==prev_hash
                prev_hash=rec['object_sha256']
            if kind=='search_adapted':
                assert s==metadata(base/'selection.json')
            else:assert s['build_attempts']==s['build_failures'] and not s['benchmark_starts']
            details[name]=s
            for v in a:
                idx=v['eval']
                key=f'eval_{idx:03d}'
                d=base/'commands'/key
                all_rows.append(dict(attempt=kind,workload=name,**v,directory=str(d.relative_to(r)) if d.exists() else None))
                if not v['benchmark_started']:continue
                if not shape:
                    log=base/'logs'/(key+'_r1.log')
                    assert log.read_bytes()==(d/'benchmark.log').read_bytes()+(d/'benchmark.stderr').read_bytes()
                    parsed,issues=parse_gemv(d/'benchmark.log')
                    for i in range(1,34):
                        audit_cases.append(dict(eval=idx,Bk=v['Bk'],Br=v['Br'],U=v['U'],in_objective=i<33,**per_case(i),**parsed[i],summary_ok=not issues))
                else:
                    report=base/'logs'/key/'shape_0_repeat_0.csv'
                    if report.exists():
                        z=rows(report)
                        assert len(z)==1 and z[0]['backend']=='mlu_tile_sram_db'
                        dec_evals.append(dict(shape=name,eval=idx,Bk=v['Bk'],Br=v['Br'],U=v['U'],**z[0],eligible=v['valid']))
            if s['early'] and s['stop']=='distance <= eps':assert all(a[-1][k]==a[-2][k] for k in ['Bk','Br','U'])
        all_searches[kind]=details
    for name,data in [('search_audit',all_rows),('search_gemv_cases',audit_cases),('search_decoder',dec_evals)]:
        if data:dumpcsv(dest/(name+'.csv'),list(data[0]),data)
    return all_searches
def values(r,dest):
    dest.mkdir(exist_ok=True,parents=True)
    env=environment(r,dest)
    check=r/'00_probes/final'
    assert (check/'tree.log').read_text()==(r/'00_probes/initial/status.log').read_text()
    assert not (check/'diff.log').read_bytes() and (check/'files.log').read_text().count(': OK')==36
    assert (check/'commit.log').read_text().strip()==env['commit']
    assert 'PASS' in (r/'00_probes/sync/run.log').read_text()
    assert (r/'00_probes/original/build.stderr').read_text().count('undeclared identifier')>0
    commands=inventory(r,dest)
    dirs,cncc=compiles(r,dest)
    dev=devices(r,dest)
    assert not dev['other_process']
    order=verify_device_and_order(r)
    searches=read_searches(r,dest)
    active=searches['search_adapted']
    best=active['GEMV']['best']
    gemv,contrasts=collect_gemv(r,dest,best and best['params'])
    # Cross-check against the repository's independent average/SD/speedup parser.
    repo=rows(r/'repo_analysis/gemv_speedup_details.csv')
    actual=rows(dest/'gemv_cases.csv')
    assert len(repo)==len(actual)
    for a,b in zip(repo,actual):
        assert a['impl']==b['group']+'/'+b['impl'] and a['case_id']==b['case']
        for u,z in [('avg_time_ms','mean_ms'),('time_stdev_ms','sd_ms'),('speedup_vs_baseline','vs_baseline')]:
            assert abs(float(a[u])-float(b[z]))<5.01e-7,(a,b)
    overlap=best and tuple(best['params'])==OLD
    dec,missing=collect_decoder(r,dest,active)
    breakdown=[]
    for shape in SHAPES:
        for impl in [DB,XR]:
            by_build={x['build']:x for x in dec if x['shape']==shape and x['backend']=='mlu_'+impl and x['verify']=='PASS'}
            if len(by_build)<2:continue
            default,tuned=by_build['default'],by_build['bo']
            row=dict(shape=shape,implementation=impl)
            for col in ['ms_per_token','gemv_ms_per_token','attention_ms_per_token','other_ms_per_token']:
                row['delta_'+col]=round(tuned[col]-default[col],9)
            breakdown.append(row)
    if breakdown:dumpcsv(dest/'decoder_deltas.csv',list(breakdown[0]),breakdown)
    obs=rows(dest/'gemv_observations.csv')
    display=Counter(len(v['raw'].split('.')[-1]) if '.' in v['raw'] else 0 for v in obs)
    assert len(obs)==33*3*len(gemv)
    diffs=[]
    def compare(shape,group1,impl1,group2,impl2):
        def time_for(k,i):return next((x['ms_per_token'] for x in dec if x['shape']==shape and x['verify']=='PASS' and x['build']==k and x['backend']=='mlu_'+i),None)
        n=time_for(group1,impl1);d=time_for(group2,impl2)
        return ratio(n,d)
    for shape in SHAPES:
        valid=[v for v in dec if v['shape']==shape and v['verify']=='PASS']
        fastest=min(valid,key=lambda x:x['ms_per_token']) if valid else None
        diffs.append(dict(shape=shape,bo_equals_default=tuple(active[shape]['best']['params'])==DEFAULT if active[shape]['best'] else None,db_default_over_bo=compare(shape,'default',DB,'bo',DB),xr_default_over_bo=compare(shape,'default',XR,'bo',XR),default_db_over_xr=compare(shape,'default',DB,'default',XR),bo_db_over_xr=compare(shape,'bo',DB,'bo',XR),fastest=fastest['backend']+('_bo' if fastest['build']=='bo' else '') if fastest else None,reason=None if len(valid)==9 else 'see decoder_missing or decoder_failed_verification'))
    dumpcsv(dest/'decoder_pairs.csv',list(diffs[0]),diffs)
    summary_rows=[]
    for name,value in gemv.items():
        flat=dict(config=name,Bk=value['params'][0],Br=value['params'][1],U=value['params'][2],pass3=value['pass_3_of_3'],eligible=value['eligible_cases'])
        for col in ['time_ms','vs_baseline','vs_default_db']:
            flat.update({col+'_'+key:(value[col] or {}).get(key) for key in ['gmean','p50','p90','min','max']})
        flat.update(unit17=value['unit17'],nonunit16=value['nonunit16'],db_unit17=value['db_unit17'],db_nonunit16=value['db_nonunit16'],reason=value['reason'])
        summary_rows.append(flat)
    dumpcsv(dest/'gemv_summary.csv',list(summary_rows[0]),summary_rows)
    clean=all(v['eligible_cases']==33 for v in gemv.values()) and len(dec)==27 and all(v['verify']=='PASS' for v in dec)
    metrics=dict(status='required measurements complete' if clean else 'partial, see coverage and verification',environment=env,device_sampling=dev,execution=order,commands=commands,cache_snapshots=dirs,cncc_commands=cncc,original_build='failed',cnrt_only='failed',bang_sync_adaptation='authorized, device probe passed',searches=searches,history_params=OLD,legacy_matches_best=overlap,gemv=gemv,formal_gemv_observations=len(obs),decimal_places=display,ratios=contrasts,decoder=dec,decoder_missing=missing,decoder_comparisons=diffs,decoder_deltas=breakdown,cnblas=dict(result=None,reason='header and library not found'),hardware_generation_ratio=dict(result=None,reason='no same-protocol MLU270 raw records'))
    status_rows=[
        dict(stage='0',item='MLU590 binding, minimum BANG C, CNRT and sync tests',status='success',evidence='00_probes/'),
        dict(stage='0',item='original project',status='failed',evidence='00_probes/original/build.stderr'),
        dict(stage='0-3',item='CNRT only, BANG C sync names unavailable',status='failed',evidence='cnrt_only/ and search/'),
        dict(stage='1',item='seven default kernels',status='success' if all(v['eligible_cases']==33 for k,v in gemv.items() if k.startswith('default/')) else 'partial',evidence='gemv_runs.csv'),
        dict(stage='2',item='adapted GEMV BO and paired tests',status='success' if best and all(v['eligible_cases']==33 for v in gemv.values()) else 'partial',evidence='search_audit.csv and paired_cases.csv'),
        dict(stage='2',item='MLU270 / MLU590 hardware ratio',status='skipped',evidence='no same-protocol MLU270 measurements'),
        dict(stage='3',item='optional cnBLAS Large',status='blocked',evidence='04_optional_cnblas/configure.stderr')]
    for name in SHAPES:
        status_rows.append(dict(stage='3',item=name+' BO and 1000-token evaluation',status='success' if len([x for x in dec if x['shape']==name and x['verify']=='PASS'])==9 else 'partial',evidence='03_decoder/'+name+'/formal/'))
    dumpcsv(dest/'run_status.csv',list(status_rows[0]),status_rows)
    metrics['status_by_stage']=status_rows
    def clean_number(v):
        if isinstance(v,dict):return {k:clean_number(x) for k,x in v.items()}
        if isinstance(v,(list,tuple)):return [clean_number(x) for x in v]
        if isinstance(v,float):return float(format(v,'.10g'))
        return v
    dumpjson(dest/'summary_metrics.json',clean_number(metrics))
    return metrics
