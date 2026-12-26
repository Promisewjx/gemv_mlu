from record import *
r,w=[pl.Path(x).resolve() for x in sys.argv[1:3]]
phase=sys.argv[3]
src=w/phase
dst=r/'00_probes'/phase/'syntax'
os.environ.update(MLU_ARCH='592',MLU_VISIBLE_DEVICES='0',CXXFLAGS='-O2',CFLAGS='-O2')
for f in ['src/utils/handle.cpp','src/utils/memory.cpp','src/gemv.cpp','tests/test_gemv.cpp','src/app/decoder_decode.cpp','autotuner/launcher/gemv_bo_launcher.cpp']:
    cmd=['g++','-O2','-std=gnu++11','-fsyntax-only','-DHAVE_MLU','-Iinclude','-I'+os.environ['NEUWARE_HOME']+'/include']
    if 'launcher' in f:cmd+=['-DPROJECT_SOURCE_DIR="."','-DCNCC_COMPILER_PATH="cncc"']
    record(dst,pl.Path(f).stem,cmd+[f],src)
record(dst,'kernel',['cncc','-ferror-limit=0','-fsyntax-only','src/kernels/mlu/gemv.mlu','-Iinclude','-I'+os.environ['NEUWARE_HOME']+'/include','--bang-mlu-arch=mtp_592','-DNRAM_CHUNK_FLOATS=256','-DTILE_SRAM_BLOCK_ROWS=16','-DUNROLL_FACTOR=1','-O2'],src)
