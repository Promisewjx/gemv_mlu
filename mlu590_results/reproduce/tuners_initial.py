from device import *
import difflib
def instrument(src,new,dst):
    shutil.copytree(src,new)
    changes=[]
    for name in ['gemv','decoder']:
        f='autotuner/tune_'+name+'.py'
        a=(src/f).read_text()
        b=a.replace('import subprocess','import subprocess\nimport random\nimport numpy as np\nfrom capture import captured').replace('subprocess.run(', 'captured(self, ')
        b=b.replace('["make", "-j4"]','["make", "-j4", "test_gemv"]').replace('f"-j{self.args.jobs}"]','f"-j{self.args.jobs}", "--target", "decoder_decode"]')
        b=b.replace('    optimizer = BayesianOptimization(','''    random.seed(20260613)
    np.random.seed(20260613)
    print("optimizer seeds: Python=20260613 NumPy=20260613")
    optimizer = BayesianOptimization(''')
        b=b.replace('    optimizer.run_optimization(max_iter=args.iterations, verbosity=True)','''    print("initial_observations", len(optimizer.X))
    optimizer.run_optimization(max_iter=args.iterations, verbosity=True)
    print("acquisitions",optimizer.num_acquisitions,"eps",optimizer.eps,"last_distance",optimizer._distance_last_evaluations())''')
        (new/f).write_text(b)
        changes.extend(difflib.unified_diff(a.splitlines(True),b.splitlines(True),'a/'+f,'b/'+f))
    (dst/'tuners.patch').write_text(''.join(changes))
def search(src,w,d,shape=None):
    if shape:
        h,i=SHAPES[shape]
        b=w/('bo_'+shape)
        cmd=['python3','autotuner/tune_decoder.py','--mlu-arch','592','--shapes',f'{h}:{i}','--rows-domain','4,8,16','--tokens','100','--warmup','10','--repeat','1','--iterations','20','--layers','1','--seed','20260925','--build-dir',str(b),'--out-dir',str(d)]
    else:
        b=src/'build'
        cmd=['python3','autotuner/tune_gemv.py','--iterations','50','--repeat','1','--exclude-cases','33','--out-dir',str(d)]
    if not configure(src,b,d/'preconfigure',pre=not shape):return False
    guard(w,d/'device')
    rc=record(d,'terminal',cmd,src,timeout=None)
    if not idle(d/'device','after'):raise RuntimeError('post-check failed')
    return rc==0
if __name__=='__main__':
    r,w=map(lambda x:pl.Path(x).resolve(),sys.argv[1:3])
    environ(w)
    src=w/'search_cnrt7'
    instrument(w/'cnrt7',src,r/'reproduce')
    search(src,w,r/'02_gemv_bo_ablation/search')
    for shape in SHAPES:
        search(src,w,r/'03_decoder'/shape/'search',shape)
