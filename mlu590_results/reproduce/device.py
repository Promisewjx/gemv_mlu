from builds import *
def idle(d,name):
    if record(d,name,['cnmon','all']):return False
    s=(d/(name+'.log')).read_text()
    return bool(re.search(r'(?m)^\|\s*0\s+/\s+MLU590-M9C\s+\S+\s*\|\s*0000:0F:00.0\s*\|\s*0%.*\n[^\n]*\|\s*0 MiB/',s,re.I)) and not re.search(r'(?m)^\|\s*0\s+',s.split('Processes:')[-1]) and 'Processes:' in s
def guard(w,d):
    for i in range(3):
        if not idle(d,'pre_'+str(i)):raise RuntimeError('idle check failed')
        time.sleep(1)
    rc=record(d,'pci_probe',[str(w/'probe01')])
    s=(d/'pci_probe.log').read_text()
    if rc or 'PASS' not in s or 'count=1 logical=0 name=MLU590-M9C PCI=0000:0f:00.0' not in s:raise RuntimeError('PCI probe failed')
