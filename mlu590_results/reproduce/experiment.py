"""Run one stage at a time on the same physical board, keeping failed attempts apart."""
from formal import *
from tuners import instrument,search
from aggregate import dumpjson
def monitor_check(d):
    issues=[]
    for parent in d.rglob('monitor'):
        for f in parent.glob('*/*.log'):
            obj=metadata(parent.parent/(f.parent.name+'.json'))
            txt=f.read_text()
            if 'Processes:' not in txt:issues.append(str(f))
            else:
                proc=[s for s in txt.split('Processes:')[-1].splitlines() if re.search(r'^\|\s*0\s+',s)]
                if any(str(obj['pid']) not in s.split() for s in proc):issues.append(str(f))
    if issues:raise RuntimeError('check potential interference: '+str(issues))
def run_stage(r,w,name):
    src=w/'adapted'
    root=w/'real'
    tune=root/'src'
    environ(root)
    if name=='GEMV':
        root.mkdir()
        for sub in ['probe01','deps','mpl']:
            (root/sub).symlink_to(w/sub)
        monitor_check(r/'01_gemv_default')
        instrument(src,tune,r/'02_gemv_bo_ablation')
        assert (r/'02_gemv_bo_ablation/tuners.patch').read_bytes()==(r/'reproduce/tuners.patch').read_bytes()
        target=r/'02_gemv_bo_ablation'
    else:
        target=r/'03_decoder'/name
    d=target/'search_adapted'
    search(tune,root,d,None if name=='GEMV' else name)
    monitor_check(d)
    summary,a=inspect_search(d,None if name=='GEMV' else name)
    print('search audit',summary,flush=True)
    dumpjson(d/'selection.json',summary)
    p=tuple(summary['best']['params']) if summary['best'] else None
    if name=='GEMV':
        for key,triple in [('retest',p),('mlu270_best_on_590',OLD if p!=OLD else None)]:
            if not triple:continue
            b=root/key
            if build(src,b,target/key/'build',triple):
                gemv(b,target/key,root,[DB,XR])
                monitor_check(target/key)
    else:
        formal_dir=target/'formal'
        for group,triple in [('default',DEFAULT),('bo',p)]:
            if not triple:continue
            b=root/(name+'_'+group)
            if build(src,b,formal_dir/('build_'+group),triple,'decoder_decode'):
                for impl in (['all'] if group=='default' else [DB,XR]):
                    stem='default' if group=='default' else impl+'_bo'
                    run_dec(b,formal_dir,root,name,impl,stem,triple)
                    monitor_check(formal_dir)
if __name__=='__main__':
    r,w=map(lambda x:pl.Path(x).resolve(),sys.argv[1:3])
    for stage in sys.argv[3:]:run_stage(r,w,stage)
