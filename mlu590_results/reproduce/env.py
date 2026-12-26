from record import *
root=pl.Path(sys.argv[1]).resolve()
dst=root/'00_probes'
for name,args in [('info','cnmon info'),('cnmon_help','cnmon --help'),('pmon','cnmon pmon'),('cncc','cncc --version'),('cncc_help','cncc --help'),('gcc','g++ --version'),('cmake','cmake --version'),('cpu','lscpu'),('uname','uname -a'),('python','python3 -VV'),('packages','python3 -m pip freeze --all')]:
    record(dst,name,shlex.split(args))
for dep in ['GPyOpt','GPy','numpy','scipy','matplotlib']:
    record(dst,'import_'+dep,['python3','-c',f'import {dep} as m;print(m.__version__,m.__file__)'])
for name,cmd in [('paths','which -a cnmon cncc g++ gcc cmake make python3; ls -la /dev/cambricon*; cat "$NEUWARE_HOME/version.txt"; ls -l "$NEUWARE_HOME"/lib64/*cnrt*; ldconfig -p | grep -Ei "cnrt|cnblas|cndrv"; grep -iE "(define CNRT_.*(VERSION|MAJOR|MINOR|PATCH)|cnrt(GetDevice|SetDevice|DeviceGet|Notifier|Queue|Memcpy|GetLibVersion)|UNION1)" "$NEUWARE_HOME/include/cnrt.h"'),('cnblas_find','find -L "$NEUWARE_HOME" /usr/include /usr/local/include /usr/lib /usr/lib64 /usr/local/lib /lib /opt -name cnblas.h -o -name "libcnblas.so*"'),('sdk','cat "$NEUWARE_HOME/README"; ls -la "$NEUWARE_HOME"/include; dpkg-query -l | grep -Ei "neuware|cambricon|cnrt|cnblas|cntoolkit"')]:
    record(dst,name,['bash','-c',cmd])
for i in range(3):
    record(dst,'idle_'+str(i),['cnmon','all']);time.sleep(1)
