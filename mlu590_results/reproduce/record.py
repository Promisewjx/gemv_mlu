import os,sys,json,shlex,subprocess as sp,datetime as dt,pathlib as pl,shutil,time
def now():return dt.datetime.now(dt.timezone.utc).isoformat(timespec='microseconds')
def record(base,name,argv,cwd=None,extra=None,timeout=180):
    base=pl.Path(base)
    env=dict(os.environ,**(extra or {}))
    stamp=now()
    p=base/name
    p.parent.mkdir(exist_ok=True,parents=True)
    d=dict(start=stamp,cwd=str(cwd or os.getcwd()),argv=argv,command=shlex.join(argv),env={k:v for k,v in env.items() if k.startswith(('MLU','CNRT','CAMBRICON','CNCC','GEMV','NEUWARE','OMP_','OPENBLAS','MKL_','CMAKE','MPL','PYTHON','VIRTUAL_ENV')) or k in ('PATH','LD_LIBRARY_PATH','LIBRARY_PATH','CPATH','CXX','CC','LANG','LC_ALL','CXXFLAGS','TMPDIR','CFLAGS','VERBOSE')})
    for s in ('.log','.stderr','.json'):
        assert not pl.Path(str(p)+s).exists(),p
    monitored=pl.Path(argv[0]).name in ('test_gemv','decoder_decode')
    with open(str(p)+'.log','xb') as o,open(str(p)+'.stderr','xb') as e:
        try:
            with sp.Popen(argv,cwd=cwd,env=env,stdout=o,stderr=e) as child:
                d['pid']=child.pid
                if monitored:
                    count=0
                    while True:
                        try:
                            rc=child.wait(timeout=2 if count==0 else 8)
                            break
                        except sp.TimeoutExpired:
                            count+=1
                            record(p.parent/'monitor'/name,f'cnmon_{count:04d}',['cnmon','all'],timeout=30)
                    d['samples']=count
                else:
                    try:rc=child.wait(timeout=timeout)
                    except sp.TimeoutExpired:
                        child.kill()
                        raise
        except sp.TimeoutExpired as err: rc=124;d['error']=str(err)
        except OSError as err: rc=127;d['error']=str(err);e.write(str(err).encode())
    d.update(end=now(),exit_code=rc)
    pl.Path(str(p)+'.json').write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
    if not name.startswith('cnmon_'):print(name,rc,flush=True)
    return rc
if __name__=='__main__':sys.exit(record(sys.argv[1],sys.argv[2],sys.argv[3:]))
