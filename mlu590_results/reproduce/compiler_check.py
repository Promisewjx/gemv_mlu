from builds import *
r,w=map(lambda x:pl.Path(x).resolve(),sys.argv[1:3])
environ(w)
for f in ['src/utils/handle.cpp','src/utils/memory.cpp','src/gemv.cpp','tests/test_gemv.cpp','src/app/decoder_decode.cpp']:
    cmd=['/usr/bin/c++','-O2','-std=gnu++11','-fPIC' if not f.startswith(('src/app','tests')) else '-fPIE','-DHAVE_MLU','-Iinclude','-I'+os.environ['NEUWARE_HOME']+'/include']
    if 'decoder' in f:cmd+=['-DGEMV_MLU_ARCH=592','-DGEMV_BUILD_NRAM_CHUNK_FLOATS=256','-DGEMV_BUILD_TILE_SRAM_BLOCK_ROWS=16','-DGEMV_BUILD_UNROLL_FACTOR=1']
    record(r/'00_probes/cnrt7/cmake_host',pl.Path(f).stem,cmd+['-c',f,'-o',str(w/(pl.Path(f).stem+'.o'))],w/'cnrt7')
