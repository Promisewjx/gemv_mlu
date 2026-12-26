from record import *
r,w=map(lambda x:pl.Path(x).resolve(),sys.argv[1:3])
os.environ.update(MLU_VISIBLE_DEVICES='0',MLU_ARCH='592',CXXFLAGS='-O2',CFLAGS='-O2')
for opt in [False,True]:
    d=r/('04_optional_cnblas' if opt else '00_probes/original')
    b=w/('cnblas' if opt else 'original')
    assert not b.exists()
    rc=record(d,'configure',['cmake','-S',str(w/'pristine'),'-B',str(b),'-G','Unix Makefiles','-DHAVE_MLU=ON','-DMLU_ARCH=592','-DBUILD_TESTS=ON','-DBUILD_APPS=ON','-DGEMV_ENABLE_CNBLAS='+('ON' if opt else 'OFF'),'-DGEMV_NRAM_CHUNK_FLOATS=256','-DGEMV_TILE_SRAM_BLOCK_ROWS=16','-DGEMV_UNROLL_FACTOR=1','-DCMAKE_VERBOSE_MAKEFILE=ON'])
    if (b/'CMakeCache.txt').exists():shutil.copy(b/'CMakeCache.txt',d)
    if not rc:record(d,'build',['cmake','--build',str(b),'-j4','--verbose','--','-k'])
