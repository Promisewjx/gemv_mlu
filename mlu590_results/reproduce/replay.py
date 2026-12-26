"""Run from the original clean checkout. This creates NEW data, never modifies the archive."""
import tempfile
from device import *
from formal import gemv
from experiment import run_stage
from tuners import instrument,search
from verify import metadata
from aggregate import dumpjson
here=pl.Path(__file__).resolve().parent
old=here.parent
repo=pl.Path.cwd()
assert (repo/'CMakeLists.txt').is_file()
w=pl.Path(tempfile.mkdtemp(prefix='gemv590_replay.',dir='/tmp'))
r=repo/'mlu590_results'/('run_'+w.name)
r.mkdir(parents=True,exist_ok=False)
shutil.copytree(here,r/'reproduce',ignore=shutil.ignore_patterns('__pycache__'))
d=r/'00_probes'
print('work',w,'result',r,flush=True)
def step(script,*args):
    rc=sp.run(['python3','-B',str(r/'reproduce'/(script+'.py')),str(r),str(w),*args]).returncode
    if rc:raise RuntimeError(script)
if __name__=='__main__':
    for label,cmd in [('commit',['git','rev-parse','HEAD']),('status',['git','status','--porcelain=v1','--branch','-uall','--','.',':(exclude)mlu590_results',':(exclude)mlu590_experiment_results*.tar.gz*']),('diff',['git','diff','--binary','HEAD']),('files',['bash','-c','git ls-files -z | xargs -0 sha256sum'])]:
        assert not record(d/'initial',label,cmd)
    for key in ['commit','files','diff']:
        assert (d/'initial'/(key+'.log')).read_bytes()==(old/'00_probes/initial'/(key+'.log')).read_bytes()
    src=w/'pristine'
    src.mkdir()
    for line in (d/'initial/files.log').read_text().splitlines():
        sha,f=line.split('  ',1);(src/f).parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(repo/f,src/f);assert digest(src/f)==sha
    assert not record(d,'validate_copy',['sha256sum','-c',str(d/'initial/files.log')],src)
    assert not record(d,'env',['python3','-B',str(here/'env.py'),str(r)])
    assert not record(d,'compiler_paths',metadata(old/'00_probes/compiler_paths.json')['argv'])
    assert not record(d,'all_host',['cnmon','all'])
    import re
    this_uuid=re.search(r'UUID\s*:\s*(\S+)',(d/'info.log').read_text())[1]
    assert this_uuid==metadata(old/'summary_metrics.json')['environment']['UUID']
    for idx in range(3):assert idle(d,'gate'+str(idx))
    for dep in ['pip_target','pip_decorator']:
        cmd=metadata(old/('00_probes/'+dep+'.json'))['argv']
        cmd[cmd.index('--target')+1]=str(w/'deps')
        assert not record(d,dep,cmd,timeout=None)
    environ(w)
    for dep in ['imports_v2','packages_final']:
        assert not record(d,dep,metadata(old/('00_probes/'+dep+'.json'))['argv'])
    step('probe','01')
    step('original')
    step('check_api','pristine')
    step('adapt_cnrt')
    step('check_api','cnrt7')
    step('compiler_check')
    step('handle_check')
    step('builds')
    step('tuners')
    step('sync_test','compile')
    step('sync_test','run')
    step('adapt_bang')
    step('formal')
    for stage in ['GEMV',*SHAPES]:run_stage(r,w,stage)
    step('crosscheck')
    print('New evidence',r,flush=True)
