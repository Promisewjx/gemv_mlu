from device import *
r,w=map(lambda x:pl.Path(x).resolve(),sys.argv[1:3])
environ(w)
d=r/'00_probes/sync'
path=pl.Path(__file__).resolve().parent/'sync_probe.mlu'
exe=w/'sync_probe'
cmd=['cncc','--bang-mlu-arch=mtp_592','-O2',str(path)]
if sys.argv[3]=='compile':
    record(d,'asm',cmd+['-S','--bang-device-only','-o',str(d/'sync.s')],w)
    assert not record(d,'compile',cmd+['-o',str(exe),'-L'+os.environ['NEUWARE_HOME']+'/lib64','-lcnrt'],w)
else:
    guard(w,d)
    rc=record(d,'run',[str(exe)],w)
    assert idle(d,'after') and not rc and 'PASS' in (d/'run.log').read_text()
