"""Offline consistency check. Run from any directory after extraction."""
from pathlib import Path
import tempfile,subprocess,hashlib,sys,xml.etree.ElementTree as etree
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
root=Path(__file__).resolve().parents[1]
def main():
    manifest=root/'SHA256SUMS'
    if manifest.is_file():
        checked=0
        for line in manifest.read_text().splitlines():
            h,name=line.split('  ',1)
            f=root/name
            if not f.is_file() or sha(f)!=h:raise ValueError('checksum mismatch '+name)
            checked+=1
        print('SHA256 verified files',checked)
    else:
        assert '--prepack' in sys.argv,'Missing manifest'
    with tempfile.TemporaryDirectory(prefix='gemv590_verify.') as folder:
        dest=Path(folder)/'out'
        subprocess.run([sys.executable,'-B',str(root/'reproduce/report.py'),str(dest)],check=True)
        derived=[f for f in dest.iterdir() if f.is_file()]
        for p in derived:
            if p.suffix=='.svg':etree.parse(p)
            if not (root/p.name).is_file() or sha(p)!=sha(root/p.name):raise ValueError('regeneration mismatch '+p.name)
        print('Byte-identical regenerated artifacts',len(derived))
        print(' '.join(sorted(x.name for x in derived)))
if __name__=='__main__':main()
