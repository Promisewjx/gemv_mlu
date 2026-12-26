from record import *
import difflib
r,w=[pl.Path(x).resolve() for x in sys.argv[1:3]]
old=w/'pristine'
new=w/'cnrt7'
shutil.copytree(old,new)
patch=[]
for f in ['src/utils/handle.cpp','src/utils/memory.cpp','src/gemv.cpp','src/kernels/mlu/gemv.mlu']:
    original=(old/f).read_text()
    text=original.replace("""    cnrtInit(0);
    cnrtDev_t dev;
    cnrtGetDeviceHandle(&dev, (*handle)->device_id);
    cnrtSetCurrentDevice(dev);""","""    if (cnrtSetDevice((*handle)->device_id) != cnrtSuccess) {
        free(*handle);
        return DN_ERROR_INTERNAL_ERROR;
    }""")
    replacements={'CNRT_RET_SUCCESS':'cnrtSuccess','cnrtSetCurrentDevice':'cnrtSetDevice','cnrtCreateQueue':'cnrtQueueCreate','cnrtDestroyQueue':'cnrtQueueDestroy','cnrtSyncQueue':'cnrtQueueSync','CNRT_MEM_TRANS_DIR_DEV2HOST':'cnrtMemcpyDevToHost','CNRT_MEM_TRANS_DIR_HOST2DEV':'cnrtMemcpyHostToDev','cnrtCreateNotifier':'cnrtNotifierCreate','cnrtDestroyNotifier(&':'cnrtNotifierDestroy(','CNRT_FUNC_TYPE_UNION1':'cnrtFuncTypeUnion1'}
    lines=text.splitlines(keepends=True)
    for i,line in enumerate(lines):
        if not line.lstrip().startswith('//'):
            for a,b in replacements.items():line=line.replace(a,b)
            lines[i]=line
    (new/f).write_text(''.join(lines))
    patch.extend(difflib.unified_diff(original.splitlines(keepends=True),lines,'a/'+f,'b/'+f))
(r/'reproduce/cnrt7.patch').write_text(''.join(patch))
