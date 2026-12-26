"""Preserve the tuners' captured output, including failures."""
from builds import *
def captured(tuner,cmd,**kw):
    number=getattr(tuner,'eval_index',None) or tuner.eval_id
    dst=tuner.out_dir/'commands'/f'eval_{number:03d}'
    b=tuner.build_dir
    what='configure' if cmd[0]=='cmake' and '--build' not in cmd else 'build' if cmd[0] in ['cmake','make'] else 'benchmark'
    forced=kw.get('env',{})
    if what=='benchmark':
        from formal import free_card
        free_card(dst/'device','before')
    rc=record(dst,what,cmd,kw.get('cwd'),forced,timeout=1800)
    out=(dst/(what+'.log')).read_bytes()
    err=(dst/(what+'.stderr')).read_bytes()
    if what=='configure' and not rc:
        p=tuple(int(next(x.split('=')[1] for x in cmd if x.startswith('-DGEMV_'+k+'='))) for k in NAMES)
        (dst/'requested.json').write_text(json.dumps(p))
        audit(b,dst,p)
    if what=='build':
        p=json.loads((dst/'requested.json').read_text())
        audit(b,dst,p,dst/'build.log')
    proc=sp.CompletedProcess(cmd,rc,(out+err).decode('utf8',errors='replace'),None)
    if kw.get('check'):proc.check_returncode()
    return proc
