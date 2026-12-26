#include "utils/handle.h"
#include "utils/memory.h"
#include <cnrt.h>
#include <cstdio>
#include <cstring>
#include <strings.h>
#define CHECK(call) do { int status=(int)(call); if (status!=0) { fprintf(stderr, "%s returned %d\n",#call,status); return 1; }} while(0)
int main() {
  DnHandle_t handle=nullptr;
  CHECK(dnCreate(&handle));
  int card=-1, current=-1;
  CHECK(dnGetDevice(handle,&card));
  CHECK(cnrtGetDevice(&current));
  char pci[128];
  CHECK(cnrtDeviceGetPCIBusId(pci,sizeof(pci),current));
  printf("handle=%d current=%d PCI=%s\n",card,current,pci);
  if (card!=0 || current!=0 || strcasecmp(pci,"0000:0f:00.0")) return 2;
  void *q=nullptr, *d=nullptr;
  CHECK(dnGetStream(handle,&q));
  if (!q) return 3;
  int input[64],output[64]={};
  for(int i=0;i<64;i++)input[i]=300-i;
  CHECK(device_malloc(handle,&d,sizeof(input)));
  CHECK(device_memset(handle,d,0,sizeof(input)));
  CHECK(host_to_device_memcpy(handle,d,input,sizeof(input)));
  CHECK(device_to_host_memcpy(handle,output,d,sizeof(input)));
  CHECK(dnSynchronize(handle));
  CHECK(device_free(handle,d));
  CHECK(dnDestroy(handle));
  if(memcmp(input,output,sizeof(input)))return 4;
  puts("CNRT handle + queue + async copy round trip PASS (no GEMV)");
}
