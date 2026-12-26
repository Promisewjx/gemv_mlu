from record import *
root,work=map(lambda x:pl.Path(x).resolve(),sys.argv[1:3])
tag=sys.argv[3]
dst=root/'00_probes'
os.environ.update(MLU_VISIBLE_DEVICES='0',MLU_ARCH='592')
tool=pl.Path(__file__).resolve().parent
sdk=os.environ['NEUWARE_HOME']
exe=str(work/('probe'+tag))
record(dst,'cnrt_api'+tag,['bash','-c',"""grep -nE 'cnrt(Queue|Device|SetDevice|GetDevice|Memcpy|Notifier|PlaceNotifier|Success|FuncTypeUnion1|GetLibVersion)' "$NEUWARE_HOME/include/cnrt.h"; sed -n '4099,4176p' "$NEUWARE_HOME/include/cnrt.h" """])
if not record(dst,'compile'+tag,['cncc','--bang-mlu-arch=mtp_592','-O2',str(tool/'probe.mlu'),'-o',exe,'-L'+sdk+'/lib64','-lcnrt'],work):
    record(dst,'ldd'+tag,['ldd',exe])
    record(dst,'pre'+tag,['cnmon','all'])
    rc=record(dst,'run'+tag,[exe],work)
    record(dst,'post'+tag,['cnmon','all'])
    sys.exit(rc)
sys.exit(1)
