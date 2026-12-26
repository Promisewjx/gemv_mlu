from builds import *
r,w=map(lambda x:pl.Path(x).resolve(),sys.argv[1:3])
stages=sys.argv[3:]
if stages[0]=='GEMV':
    # Stage 1 writes its last idle snapshot after all seven sets of three runs.
    d=r/'01_gemv_default'
    for k in range(300):
        if len(list(d.glob('*_run*.json')))==21 and any((d/'device').glob('after_*.json')):break
        time.sleep(2)
    else:raise RuntimeError('missing preceding stage')
    time.sleep(1)
environ(w)
cmd=['python3','-B',str(pl.Path(__file__).resolve().parent/'experiment.py'),str(r),str(w),*stages]
sys.exit(record(r/'pipeline',stages[0],cmd,timeout=None))
