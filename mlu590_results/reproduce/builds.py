from record import *
import re,hashlib
DEFAULT=(256,16,1)
OLD=(1024,16,2)
NAMES=('NRAM_CHUNK_FLOATS','TILE_SRAM_BLOCK_ROWS','UNROLL_FACTOR')
IMPL='baseline tile_nram tile_nram_db tile_sram tile_sram_db tile_sram_xreuse blas_style'.split()
DB,XR=IMPL[4:6]
SHAPES={'Large':(1024,4096),'Small':(256,1024),'Medium':(512,2048)}
def environ(w):
    os.environ.update(MLU_VISIBLE_DEVICES='0',MLU_ARCH='592',CXXFLAGS='-O2',CFLAGS='-O2',GEMV_SEED='20260613',PYTHONPATH=os.pathsep.join([str(w/'deps'),str(pl.Path(__file__).resolve().parent)]),OPENBLAS_NUM_THREADS='1',MPLBACKEND='Agg',MPLCONFIGDIR=str(w/'mpl'),PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',VERBOSE='1')
    os.environ.pop('GEMV_IMPL',None)
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def audit(b,d,p,buildlog=None):
    d.mkdir(exist_ok=True,parents=True)
    for f in ['CMakeCache.txt','gemv_mlu_config.stamp','CMakeFiles/GEMV.dir/build.make','CMakeFiles/GEMV.dir/flags.make']:
        if (b/f).is_file():shutil.copy(b/f,d)
    cache=(d/'CMakeCache.txt').read_text()
    vals=dict(re.findall(r'^([A-Z_0-9]+):[^=]*=(.*)$',cache,re.M))
    expect={'MLU_ARCH':'592','HAVE_MLU':'ON','CMAKE_CXX_FLAGS':'-O2','GEMV_ENABLE_CNBLAS':'OFF',**{'GEMV_'+k:str(v) for k,v in zip(NAMES,p)}}
    assert all(vals.get(k)==v for k,v in expect.items()),(vals,expect)
    flags=['--bang-mlu-arch=mtp_592','-O2']+[f'-D{k}={v}' for k,v in zip(NAMES,p)]
    rule=[x.strip() for x in (d/'build.make').read_text().splitlines() if '/cncc -c ' in x]
    assert len(rule)==1 and all(x in rule[0].split() for x in flags),rule
    checks={'cache':expect,'build_path':str(b),'cncc_rule':rule[0]}
    if buildlog:
        log=buildlog.read_text()
        cmds=[x.strip() for x in log.splitlines() if '/cncc -c ' in x]
        assert all(x==rule[0] for x in cmds),cmds
        checks['actual_cncc']=cmds
        obj=b/'src_kernels_mlu_gemv.o'
        checks['object_sha256']=digest(obj) if obj.is_file() else None
        if not cmds:
            checks['reused_within_search']=True
    (d/'audit.json').write_text(json.dumps(checks,indent=2)+'\n')
def configure(src,b,d,p=DEFAULT,pre=False):
    assert not b.exists(),b
    args=['cmake','-S','.' if pre else str(src),'-B','build' if pre else str(b),'-G','Unix Makefiles','-DHAVE_MLU=ON','-DMLU_ARCH=592','-DBUILD_TESTS=ON','-DBUILD_APPS=ON','-DGEMV_ENABLE_CNBLAS=OFF','-DCMAKE_VERBOSE_MAKEFILE=ON']
    if not pre:args+=[f'-DGEMV_{k}={v}' for k,v in zip(NAMES,p)]
    rc=record(d,'configure',args,src)
    if rc:return False
    audit(b,d,p)
    return True
def build(src,b,d,p=DEFAULT,target='test_gemv'):
    if not configure(src,b,d,p):return False
    rc=record(d,'build',['cmake','--build',str(b),'--target',target,'--verbose','-j4'],src)
    audit(b,d,p,d/'build.log')
    if rc:return False
    exe=b/('test' if target=='test_gemv' else 'bin')/target
    assert '/cncc -c ' in (d/'build.log').read_text() and exe.is_file()
    record(d,'sha256',['sha256sum',str(exe)])
    record(d,'ldd',['ldd',str(exe)])
    return True
if __name__=='__main__':
    r,w=map(lambda x:pl.Path(x).resolve(),sys.argv[1:3])
    environ(w)
    src=w/'cnrt7'
    for name,stage,target in [('default','01_gemv_default','test_gemv'),('legacy','02_gemv_bo_ablation/mlu270_best_on_590','test_gemv'),('decoder','03_decoder/Large','decoder_decode')]:
        success=build(src,w/('check_'+name),r/stage/'cnrt_only',OLD if name=='legacy' else DEFAULT,target)
        print(name,'built?',success)
