from device import *
r,w=map(lambda x:pl.Path(x).resolve(),sys.argv[1:3])
environ(w)
src=w/'cnrt7'
d=r/'00_probes/cnrt7/handle_check'
sdk=os.environ['NEUWARE_HOME']
exe=str(w/'handle_check')
assert not record(d,'compile',['g++','-std=gnu++11','-O2','-DHAVE_MLU','-Iinclude','-I'+sdk+'/include','src/utils/handle.cpp','src/utils/memory.cpp',str(pl.Path(__file__).resolve().parent/'handle_check.cpp'),'-L'+sdk+'/lib64','-lcnrt','-o',exe],src)
if not idle(d,'before'):sys.exit(1)
rc=record(d,'run',[exe],src)
assert idle(d,'after')
assert not rc and 'PASS' in (d/'run.log').read_text()
