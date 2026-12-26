from verify import *
from decimal import Decimal
def dumpcsv(path,fields,items):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        # Preserve raw strings and round only derived values when serializing.
        for row in items:
            w.writerow({k:(format(v,'.10g') if isinstance(v,float) else v) for k,v in row.items()})
def dumpjson(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def per_case(i):
    m,n,tr,lda,ix,iy=cases[i-1]
    return dict(case=i,m=m,n=n,trans='T' if tr=='是' else 'N',lda_factor=lda,lda=m*lda,incx=ix,incy=iy)
def collect_gemv(r,dest,best):
    bo=r/'02_gemv_bo_ablation'
    folders={'default':r/'01_gemv_default','bo':bo/'retest','legacy':bo/'mlu270_best_on_590'}
    params={'default':DEFAULT,'bo':best,'legacy':OLD}
    raw=[];allcases={};summary={};comparisons=[];contrasts=[];bw=[];audit=[]
    for kind,d in folders.items():
        if kind=='legacy' and best and tuple(best)==OLD:continue
        for impl in (IMPL if kind=='default' else [DB,XR]):
            label=kind+'/'+impl
            triple=params[kind] or (None,None,None)
            info=dict(group=kind,impl=impl,Bk=triple[0],Br=triple[1],U=triple[2])
            repeats=[];this=[]
            for k in (1,2,3):
                f=d/f'{impl}_run{k}.log'
                if not f.is_file():
                    why='no eligible BO configuration' if kind=='bo' and not best else 'test_gemv build failed'
                    audit.append(dict(**info,run=k,log=None,passed=None,time_valid=None,reason=why))
                    repeats.append(None)
                    continue
                obj=metadata(f.with_suffix('.json'))
                parsed,issues=parse_gemv(f)
                if obj['exit_code'] or obj['env']['GEMV_IMPL']!=impl or obj['env']['GEMV_SEED']!='20260613' or obj['env']['MLU_VISIBLE_DEVICES']!='0' or len(obj['argv'])!=1:issues.append('execution')
                audit.append(dict(**info,run=k,log=str(f.relative_to(r)),passed=sum(x['correct'] is True for x in parsed.values()),time_valid=sum(x['time_ok'] for x in parsed.values()),reason=','.join(issues)))
                for i in range(1,34):raw.append(dict(**info,run=k,**per_case(i),**parsed[i]))
                repeats.append((parsed,issues))
            for i in range(1,34):
                obs=[rep[0][i] if rep else None for rep in repeats]
                times=[v['ms'] if v else None for v in obs]
                complete=all(rep and not rep[1] for rep in repeats)
                passed=all(v and v['correct'] for v in obs) if all(v and v['correct'] is not None for v in obs) else None
                valid=all(positive(t) for t in times)
                t=float(sum(Decimal(v['raw']) for v in obs)/3) if valid else None
                use=t if complete and passed else None
                this.append(dict(**info,**per_case(i),run1_ms=times[0],run2_ms=times[1],run3_ms=times[2],mean_ms=t,sd_ms=stats.stdev(times) if valid else None,passed=passed,valid_timing=valid if all(obs) else None,eligible_ms=use,reason=None if use else 'no eligible BO configuration' if kind=='bo' and not best else 'build blocked' if not any(obs) else 'see run audit and raw case records'))
            allcases[label]=this
    def series(label):return [x['eligible_ms'] for x in allcases[label]]
    for label,obs in allcases.items():
        vs=[]
        for c,base,db in zip(obs,series('default/baseline'),series('default/'+DB)):
            t=c['eligible_ms']
            c.update(vs_baseline=ratio(base,t),vs_default_db=ratio(db,t))
            vs.append(c['vs_baseline'])
            m,n=c['m'],c['n']
            if (m,n) in [(2000,2000),(20,10000)]:
                x,y=(m,n) if c['trans']=='T' else (n,m)
                bw.append(dict(**c,x_len=x,y_len=y,logical_GB_s=4*(m*n+x+2*y)/(t*1e6) if t else None,GFLOP_s=2*m*n/(t*1e6) if t else None))
        full=all(x['eligible_ms'] for x in obs)
        summary[label]=dict(params=params[obs[0]['group']],pass_3_of_3=sum(x['passed'] is True for x in obs) if any(x['passed'] is not None for x in obs) else None,eligible_cases=sum(x['eligible_ms'] is not None for x in obs),time_ms=metrics(series(label)),vs_baseline=metrics(vs),vs_default_db=metrics([x['vs_default_db'] for x in obs]),unit17=gm(vs[::2]),nonunit16=gm(vs[1::2]),db_unit17=gm([x['vs_default_db'] for x in obs[::2]]),db_nonunit16=gm([x['vs_default_db'] for x in obs[1::2]]),reason=None if full else next(x['reason'] for x in obs if x['reason']))
    def pair(name,a,b):
        if a not in allcases or b not in allcases:return
        v=[]
        for idx,(n,d) in enumerate(zip(series(a),series(b)),1):
            z=ratio(n,d);v.append(z)
            comparisons.append(dict(comparison=name,numerator=a,denominator=b,**per_case(idx),ratio=z,reason='no valid pair' if z is None else None))
        g=gm(v)
        contrasts.append(dict(comparison=name,numerator=a,denominator=b,gmean=g,unit17=gm(v[::2]),nonunit16=gm(v[1::2]),faster=sum(x>1 for x in v if x),slower=sum(x<1 for x in v if x),ties=v.count(1),gain_pct=(g-1)*100 if g else None,time_reduction_pct=(1-1/g)*100 if g else None,reason=None if g else 'no complete matched 33-case measurements'))
    for impl in [DB,XR]:pair('legacy/new '+impl,'legacy/'+impl,'bo/'+impl)
    for group in folders:pair(group+' db/xreuse',group+'/'+DB,group+'/'+XR)
    details=sum(allcases.values(),[])
    dumpcsv(dest/'gemv_runs.csv',list(audit[0]),audit)
    dumpcsv(dest/'gemv_observations.csv',list(raw[0]) if raw else ['group','impl','Bk','Br','U','run',*per_case(1),'correct','time_ok','raw','ms','reason'],raw)
    for filename,items in [('gemv_cases',details),('throughput',bw),('paired_cases',comparisons),('paired_summary',contrasts)]:
        dumpcsv(dest/(filename+'.csv'),list(items[0]),items)
    return summary,contrasts
def collect_decoder(r,dest,searches):
    rows_out=[];planned=[]
    for shape,(h,i) in SHAPES.items():
        best=searches[shape]['best']
        d=r/'03_decoder'/shape/'formal'
        subset=[]
        for name,impls,p in [('default',IMPL,DEFAULT),(DB+'_bo',[DB],best and best['params']),(XR+'_bo',[XR],best and best['params'])]:
            path=d/(name+'.csv')
            common=dict(shape=shape,hidden=h,intermediate=i,build='default' if name=='default' else 'bo',Bk=p[0] if p else None,Br=p[1] if p else None,U=p[2] if p else None)
            if not path.is_file():
                for impl in impls:
                    planned.append(dict(**common,backend='mlu_'+impl,reason='decoder_decode build failed' if p else 'no eligible BO configuration'))
                continue
            assert metadata(path.with_suffix('.json'))['exit_code']==0
            dec=decoder(path,path.with_suffix('.log'),h,i,p)
            assert [x['backend'] for x in dec]==['mlu_'+v for v in impls]
            for v,original in zip(dec,rows(path)):
                times=v.pop('repeats')
                for comp in ['gemv','attention','other']:
                    v[comp+'_ms_per_token']=float(Decimal(original[comp+'_ms'])/1000)
                    assert math.isclose(float(original[comp+'_pct']),100*float(original[comp+'_ms'])/float(original['total_ms']),rel_tol=2e-5,abs_tol=.0006)
                assert math.isclose(float(original['total_ms'])/1000,v['ms_per_token'],rel_tol=1e-5)
                subset.append(dict(**common,**v,run1=times[0],run2=times[1],run3=times[2]))
        base=next((v['ms_per_token'] for v in subset if v['backend']=='mlu_baseline' and v['verify']=='PASS'),None)
        for v in subset:
            v['speedup']=ratio(base,v['ms_per_token']) if v['verify']=='PASS' else None
        rows_out+=subset
    fields=list(rows_out[0]) if rows_out else 'shape hidden intermediate build Bk Br U backend verify ms_per_token gemv_pct attention_pct other_pct run1 run2 run3 speedup'.split()
    dumpcsv(dest/'decoder_measured.csv',fields,rows_out)
    dumpcsv(dest/'decoder_failed_verification.csv',fields,[x for x in rows_out if x['verify']!='PASS'])
    dumpcsv(dest/'decoder_missing.csv','shape hidden intermediate build Bk Br U backend reason'.split(),planned)
    return rows_out,planned
