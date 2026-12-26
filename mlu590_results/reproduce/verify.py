"""Validate evidence before selecting configurations. No measurements are imputed."""
from builds import *
import csv,math,statistics as stats
def rows(f):
    with f.open(encoding='utf-8',newline='') as fp:return list(csv.DictReader(fp))
def metadata(p):return json.loads(p.read_text())
def positive(x):return x is not None and math.isfinite(x) and x>0
def gm(v):return math.exp(sum(math.log(x) for x in v)/len(v)) if v and all(positive(x) for x in v) else None
def ratio(a,b):return a/b if positive(a) and positive(b) else None
def metrics(v):
    def quantile(p):
        z=sorted(v)
        x=(len(z)-1)*p
        j=int(x)
        return (1-(x-j))*z[j]+(x-j)*z[math.ceil(x)]
    if not v or any(not positive(x) for x in v):return None
    return dict(gmean=gm(v),p50=quantile(.5),p90=quantile(.9),min=min(v),max=max(v))
cases=[(m,n,t,f,x,y) for m,n in [(25,25),(2000,2000),(10000,20),(20,10000)] for t in ['否','是'] for f in (1,20) for x,y in [(1,1),(3,2)]]+[(1,1,'否',1,1,1)]
def parse_gemv(path):
    s=path.read_text() if path.is_file() else ''
    pieces=re.split(r'^=== 测试 (\d+): (.+?) ===\s*$',s,flags=re.M)
    data={};order=[];issues=[]
    for k in range(1,len(pieces),3):
        idx=int(pieces[k]);order.append(idx)
        name=pieces[k+1];part=pieces[k+2].split('=== 测试总结 ===')[0]
        if idx in data:
            data[idx].update(correct=None,time_ok=False,ms=None,reason='duplicate')
            continue
        shapes=re.findall(r'矩阵规模: (\d+)×(\d+), 转置: (是|否), LDA倍数: (\d+), incx: (\d+), incy: (\d+)',part)
        shape_ok=1<=idx<=33 and shapes==[tuple(map(str,cases[idx-1]))]
        status=re.findall('测试(通过|失败)',part)
        passed=status==['通过'] and name+' 测试通过' in part
        correct=(True if passed else False if status==['失败'] else None) if shape_ok else None
        times=re.findall(r'Kernel耗时:\s*(\S+)\s+ms',part)
        raw=times[0] if len(times)==1 else None
        try:t=float(raw)
        except (TypeError,ValueError):t=None
        ok=positive(t) and shape_ok
        reason=','.join(z for c,z in [(not shape_ok,'shape'),(correct is None,'status'),(correct is False,'FAIL'),(not ok,'timing')] if c)
        data[idx]=dict(correct=correct,time_ok=ok,raw=raw,ms=t if ok else None,reason=reason)
    if order!=list(range(1,34)):issues.append('ids/order')
    for i in range(1,34):
        if i not in data:data[i]=dict(correct=None,time_ok=False,raw=None,ms=None,reason='missing')
    n=sum(x['correct'] is True for x in data.values())
    summary=re.findall(r'=== 测试总结 ===\s+总测试数: (\d+)\s+通过测试: (\d+)\s+失败测试: (\d+)\s+成功率: ([\d.]+)%',s)
    if summary!=[('33',str(n),str(33-n),f'{100*n/33:.2f}')] or any(x['correct'] is None for x in data.values()) or (n==33)!=('所有测试通过' in s):issues.append('summary')
    return data,issues
def decoder(csv_file,log,h,i,p,search=False):
    md=csv_file.with_suffix('.md').read_text()
    txt=log.read_text()
    expect={'hidden':h,'intermediate':i,'layers':1,'seed':20260925,'measured tokens per repeat':100 if search else 1000,'warmup tokens':10 if search else 20,'repeats':1 if search else 3,'configured MLU architecture':'mtp_592',**{'GEMV_'+k:v for k,v in zip(NAMES,p)}}
    for k,v in expect.items():assert md.count('- '+k+': '+chr(96)+str(v)+chr(96)+'\n')==1,k
    out=[]
    for row in rows(csv_file):
        label=row['backend']
        part=txt.split('[backend] '+label+'\n')
        assert len(part)==2,label
        repeats=re.findall(r'repeat (\d+)/(\d+): (\S+) ms/token',part[1].split('[backend]')[0])
        n=expect['repeats']
        assert [(int(x),int(y)) for x,y,_ in repeats]==[(j,n) for j in range(1,n+1)]
        ts=[float(z) for _,_,z in repeats]
        t=float(row['ms_per_token'])
        shares={k:float(row[k]) for k in ['gemv_pct','attention_pct','other_pct']}
        assert all(positive(x) for x in ts+[t]) and math.isclose(stats.mean(ts),t,rel_tol=6e-6,abs_tol=.00011)
        assert all(0<=x<=100 for x in shares.values())
        assert re.search(r'^\| '+re.escape(label)+r' \| .* \| '+row['verify']+r' \|$',md,re.M)
        out.append(dict(backend=label,verify=row['verify'],ms_per_token=t,repeats=ts,**shares))
    return out
def check_cache(d,p):
    s=(d/'CMakeCache.txt').read_text()
    conf={**{'GEMV_'+k:str(v) for k,v in zip(NAMES,p)},'MLU_ARCH':'592','HAVE_MLU':'ON','CMAKE_CXX_FLAGS':'-O2','GEMV_ENABLE_CNBLAS':'OFF'}
    for k,v in conf.items():assert re.search('^'+k+r':[^=]+='+re.escape(v)+'$',s,re.M),(k,v)
    lines=[x.strip() for x in (d/'build.log').read_text().splitlines() if '/cncc -c ' in x]
    for line in lines:
        assert '--bang-mlu-arch=mtp_592' in line.split() and 'mtp_270' not in line and '-O2' in line.split()
        for k,v in zip(NAMES,p):assert f'-D{k}={v}' in line.split()
    return lines
def inspect_search(d,shape=None):
    hist=rows(d/'history.csv')
    terminal=(d/'terminal.log').read_text()
    assert 'optimizer seeds: Python=20260613 NumPy=20260613' in terminal
    init=int(re.search(r'initial_observations (\d+)',terminal)[1])
    acq=re.search(r'acquisitions (\d+) eps (\S+) last_distance (\S+)',terminal)
    budget=20 if shape else 50
    out=[];seen={};best=None;previous=None
    for idx,row in enumerate(hist,1):
        p=tuple(int(row[k.lower()]) for k in NAMES)
        assert int(row['eval'])==idx and row['repeat']=='1'
        assert p[0] in (64,128,256,512,1024) and p[1] in ((4,8,16) if shape else (4,8,16,32)) and p[2] in (1,2,4,8)
        if shape:assert row['decoder_shapes']=='%d:%d'%SHAPES[shape]
        else:assert row['excluded_cases']=='33'
        raw=float(row['objective_gmean_ms_per_token' if shape else 'objective_gmean_time_ms'])
        cmd=d/'commands'/f'eval_{idx:03d}'
        cache=f'[eval {idx}] cached objective=' in terminal
        bench=(cmd/'benchmark.json').is_file()
        a=dict(eval=idx,Bk=p[0],Br=p[1],U=p[2],cache_of=None,build_rc=None,cncc=None,benchmark_started=bench,checked_cases=None,case33_pass=None,penalty=raw==1e6,objective=None,valid=False,reason=None)
        if cache:
            assert shape and p in seen and not cmd.exists()
            ref=seen[p]
            assert raw==float(hist[ref-1]['objective_gmean_ms_per_token'])
            a.update(cache_of=ref,reason='cache of eval '+str(ref))
        else:
            seen.setdefault(p,idx)
            assert not metadata(cmd/'configure.json')['exit_code']
            assert metadata(cmd/'requested.json')==list(p)
            lines=check_cache(cmd,p)
            rc=metadata(cmd/'build.json')['exit_code']
            a.update(build_rc=rc,cncc=len(lines))
            if not lines:assert previous==p and not rc
            previous=p
            if rc:
                err=(cmd/'build.stderr').read_text()
                a['reason']='compile: missing BANG C sync' if all("undeclared identifier '__sync_copy_"+x+"_to_nram'" in err for x in ('dram','sram')) else 'build failed'
                assert not bench and raw==1e6
            elif not bench:a['reason']='missing benchmark'
            else:
                try:
                    meta=metadata(cmd/'benchmark.json')
                    assert meta['exit_code']==0 and meta['env']['MLU_VISIBLE_DEVICES']=='0' and meta['env']['GEMV_IMPL']==DB
                    if shape:
                        dec=decoder(d/'logs'/f'eval_{idx:03d}'/'shape_0_repeat_0.csv',cmd/'benchmark.log',*SHAPES[shape],p,True)
                        assert len(dec)==1 and dec[0]['backend']=='mlu_'+DB and dec[0]['verify']=='PASS','decoder verification'
                        value=dec[0]['ms_per_token']
                        assert float(row['shape_ms_per_token'])==value
                    else:
                        assert meta['env']['GEMV_SEED']=='20260613'
                        items,issues=parse_gemv(cmd/'benchmark.log')
                        a.update(checked_cases=sum(x['correct'] is not None for x in items.values()),case33_pass=items[33]['correct'])
                        assert not issues and all(x['correct'] and x['time_ok'] for x in items.values()),'invalid case(s) or summary'
                        assert row['pass_count']==row['case_count']=='32'
                        value=gm([items[j]['ms'] for j in range(1,33)])
                    assert positive(value) and positive(raw) and raw!=1e6 and abs(raw-value)<5.1e-10,'invalid objective'
                    a.update(objective=raw,valid=True)
                    if not best or raw<best['objective']:best=dict(eval=idx,params=list(p),objective=raw)
                except (AssertionError,OSError,ValueError,KeyError) as ex:a['reason']='validation: '+(str(ex) or 'inconsistent evidence')
        out.append(a)
    assert acq and int(acq[1])+init==len(hist)
    early=int(acq[1])<budget
    return dict(budget=budget,initial=init,acquisitions=int(acq[1]),history_count=len(hist),unique=len(seen),cached=sum(x['cache_of'] is not None for x in out),build_attempts=sum(x['build_rc'] is not None for x in out),build_failures=sum(bool(x['build_rc']) for x in out),penalties=sum(x['penalty'] for x in out),benchmark_starts=sum(x['benchmark_started'] for x in out),valid_measurements=sum(x['valid'] for x in out),early=early,stop='distance <= eps' if early and float(acq[3])<=float(acq[2]) else 'budget' if not early else 'other',best=best,reason=None if best else 'no eligible measurement'),out
