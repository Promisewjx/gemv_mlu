from builds import *
from verify import *
r,w=map(lambda x:pl.Path(x).resolve(),sys.argv[1:3])
bo=r/'02_gemv_bo_ablation'
out=r/'repo_analysis'
exe=w/'pristine/autotuner/analyze_gemv_repeats.py'
logs=[]
for group,base,impls in [('default',r/'01_gemv_default',IMPL),('bo',bo/'retest',[DB,XR]),('legacy',bo/'mlu270_best_on_590',[DB,XR])]:
    for item in impls:
        files=[base/f'{item}_run{i}.log' for i in range(1,4)]
        if not files[0].exists():continue
        for f in files:
            parsed,issues=parse_gemv(f)
            assert not issues and all(x['correct'] and x['time_ok'] for x in parsed.values())
        logs.append(group+'/'+item+'='+','.join(map(str,files)))
assert not record(out,'analyze',['python3','-B',str(exe),'--logs',*logs,'--out-dir',str(out)],w/'pristine')
