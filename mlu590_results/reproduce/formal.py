from device import *
from verify import *
def free_card(d,name):
    for j in range(12):
        if idle(d,name+f'_{j}'):return
        time.sleep(5)
    raise RuntimeError('card not idle')
def gemv(b,d,w,impls):
    guard(w,d/'device')
    for impl in impls:
        for i in [1,2,3]:
            key=f'{impl}_run{i}'
            free_card(d/'device',key)
            rc=record(d,key,[str(b/'test/test_gemv')],b,dict(GEMV_IMPL=impl))
            data,issues=parse_gemv(d/(key+'.log'))
            print(key,'rc',rc,'pass',sum(x['correct'] is True for x in data.values()),'valid timing',sum(x['time_ok'] for x in data.values()),issues,flush=True)
    free_card(d/'device','after')
def run_dec(b,d,w,shape,impl,name,p):
    h,i=SHAPES[shape]
    guard(w,d/'device'/name)
    cmd=[str(b/'bin/decoder_decode'),'--backend','mlu','--hidden',str(h),'--intermediate',str(i),'--layers','1','--tokens','1000','--warmup','20','--repeat','3','--seed','20260925','--impl',impl,'--report',str(d/(name+'.md')),'--csv',str(d/(name+'.csv'))]
    rc=record(d,name,cmd,b,timeout=None)
    free_card(d/'device'/name,'after')
    if rc==0:print(decoder(d/(name+'.csv'),d/(name+'.log'),h,i,p),flush=True)
if __name__=='__main__':
    r,w=map(lambda x:pl.Path(x).resolve(),sys.argv[1:3])
    environ(w)
    gemv(w/'default',r/'01_gemv_default',w,IMPL)
