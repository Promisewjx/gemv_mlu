from builds import *
r,w=map(lambda x:pl.Path(x).resolve(),sys.argv[1:3])
d=r/'00_probes/final'
for name,args in [('commit',['git','rev-parse','HEAD']),('diff',['git','diff','--binary','HEAD']),('status',['git','status','--porcelain=v1','--branch']),('files',['sha256sum','-c',str(r/'00_probes/initial/files.log')]),('tree',['git','status','--porcelain=v1','--branch','-uall','--','.',':(exclude)'+r.name])]:
    assert not record(d,name,args)
for name in ['commit','diff']:
    assert (d/(name+'.log')).read_bytes()==(r/'00_probes/initial'/(name+'.log')).read_bytes()
assert (d/'tree.log').read_bytes()==(r/'00_probes/initial/status.log').read_bytes()
patched=w/'patch_check'
shutil.copytree(w/'pristine',patched)
for f in ['cnrt7','bang_sync','tuners']:
    assert not record(d,'apply_'+f,['patch','-p1','--fuzz=0','-i',str(r/('reproduce/'+f+'.patch'))],patched)
manifest=[]
for line in (r/'00_probes/initial/files.log').read_text().splitlines():
    sha,f=line.split('  ',1)
    assert digest(w/'pristine'/f)==sha
    assert digest(w/'real/src'/f)==digest(patched/f)
    manifest.append((sha,digest(patched/f),f))
(d/'changed_files.txt').write_text('original_sha256 patched_sha256 path\n'+''.join(' '.join(x)+'\n' for x in manifest if x[0]!=x[1]))
print('Matched pristine, patched and actual search trees',len(manifest))
