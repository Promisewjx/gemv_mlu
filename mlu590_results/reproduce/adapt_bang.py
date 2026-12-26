from builds import *
import difflib
r,w=map(lambda x:pl.Path(x).resolve(),sys.argv[1:3])
environ(w)
assert 'PASS' in (r/'00_probes/sync/run.log').read_text()
asm=(r/'00_probes/sync/sync.s').read_text()
assert all(re.search('ld.async.nram.'+mem+r'.*\n\s*sync\.'+kind+';',asm) for mem,kind in [('gdram','io'),('sram','move')])
src=w/'adapted'
shutil.copytree(w/'cnrt7',src)
f='src/kernels/mlu/gemv.mlu'
a=(src/f).read_text()
b=a.replace('__sync_copy_dram_to_nram()', '__sync_io()').replace('__sync_copy_sram_to_nram()', '__sync_move()')
assert b.count('__sync_io()')==14 and b.count('__sync_move()')==7
assert b.replace('__sync_io()','__sync_copy_dram_to_nram()').replace('__sync_move()','__sync_copy_sram_to_nram()')==a
(src/f).write_text(b)
(r/'reproduce/bang_sync.patch').write_text(''.join(difflib.unified_diff(a.splitlines(True),b.splitlines(True),'a/'+f,'b/'+f)))
if not build(src,w/'default',r/'01_gemv_default/build'):sys.exit(1)
