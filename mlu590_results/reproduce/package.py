"""Create the immutable manifest and a non-overwriting, verified archive."""
from pathlib import Path
import tarfile,hashlib,sys,tempfile,subprocess
src=Path(__file__).resolve().parents[1]
repo=src.parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
test=src/'SHA256SUMS'
if not test.exists():
    with test.open('x') as fp:
        for p in sorted(src.rglob('*')):
            if not p.is_file() or p==test:continue
            assert not p.is_symlink() and '__pycache__' not in p.parts
            fp.write(sha(p)+'  '+str(p.relative_to(src))+'\n')
i=0
while True:
    stem='mlu590_experiment_results'+('' if not i else '_'+str(i))
    archive=repo/(stem+'.tar.gz')
    checksum=repo/(archive.name+'.sha256')
    if not archive.exists() and not checksum.exists():break
    i+=1
with tarfile.open(archive,'x:gz') as out:out.add(src,arcname=src.name,recursive=True)
with tempfile.TemporaryDirectory(prefix='readback590.') as folder:
    with tarfile.open(archive,'r:gz') as f:
        assert all((x.isfile() or x.isdir()) and x.name.split('/')[0]==src.name and '..' not in Path(x.name).parts for x in f)
        f.extractall(folder)
    recovered=Path(folder)/src.name
    assert sha(recovered/'SHA256SUMS')==sha(test)
    assert sorted(str(x.relative_to(src)) for x in src.rglob('*') if x.is_file())==sorted(str(x.relative_to(recovered)) for x in recovered.rglob('*') if x.is_file())
    subprocess.run([sys.executable,'-B',str(recovered/'reproduce/check.py')],check=True)
subprocess.run(['gzip','-t',str(archive)],check=True)
with checksum.open('x') as h:h.write(sha(archive)+'  '+archive.name+'\n')
subprocess.run(['sha256sum','-c',checksum.name],cwd=repo,check=True)
print(archive,archive.stat().st_size,checksum.read_text())
