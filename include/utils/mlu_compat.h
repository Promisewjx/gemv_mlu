#pragma once

#if defined(HAVE_MLU)
#include <cnrt.h>

// Detect modern CNRT (Neuware 3.x/4.x, CNRT 6+/7+ used on MLU370/MLU590)
// vs. legacy CNRT 4.x (used on MLU270).
#if defined(cnrtQueuePerThread) || defined(cnrtGetDeviceProperties) || \
    (defined(GEMV_MLU_ARCH) && (GEMV_MLU_ARCH >= 300)) || \
    (defined(__BANG_ARCH__) && (__BANG_ARCH__ >= 300))
#define GEMV_USE_MODERN_CNRT 1
#else
#define GEMV_USE_MODERN_CNRT 0
#endif

#if GEMV_USE_MODERN_CNRT
#define GEMV_CNRT_SUCCESS cnrtSuccess
#define GEMV_MEMCPY_H2D cnrtMemcpyHostToDev
#define GEMV_MEMCPY_D2H cnrtMemcpyDevToHost
#define GEMV_FUNC_TYPE_UNION1 cnrtFuncTypeUnion1

static inline cnrtRet_t gemv_cnrt_set_device(int device_id) {
    return cnrtSetDevice(device_id);
}

static inline cnrtRet_t gemv_cnrt_queue_create(cnrtQueue_t *queue) {
    return cnrtQueueCreate(queue);
}

static inline cnrtRet_t gemv_cnrt_queue_destroy(cnrtQueue_t queue) {
    return cnrtQueueDestroy(queue);
}

static inline cnrtRet_t gemv_cnrt_queue_sync(cnrtQueue_t queue) {
    return cnrtQueueSync(queue);
}

static inline cnrtRet_t gemv_cnrt_notifier_create(cnrtNotifier_t *notifier) {
    return cnrtNotifierCreate(notifier);
}

static inline cnrtRet_t gemv_cnrt_notifier_destroy(cnrtNotifier_t *notifier) {
    return cnrtNotifierDestroy(*notifier);
}

static inline cnrtRet_t gemv_cnrt_memcpy_h2d_sync(void *dst, const void *src, size_t size) {
    return cnrtMemcpy(dst, const_cast<void *>(src), size, cnrtMemcpyHostToDev);
}
#else
#define GEMV_CNRT_SUCCESS CNRT_RET_SUCCESS
#define GEMV_MEMCPY_H2D CNRT_MEM_TRANS_DIR_HOST2DEV
#define GEMV_MEMCPY_D2H CNRT_MEM_TRANS_DIR_DEV2HOST
#define GEMV_FUNC_TYPE_UNION1 CNRT_FUNC_TYPE_UNION1

static inline cnrtRet_t gemv_cnrt_set_device(int device_id) {
    cnrtInit(0);
    cnrtDev_t dev;
    cnrtRet_t ret = cnrtGetDeviceHandle(&dev, device_id);
    if (ret != CNRT_RET_SUCCESS) {
        return ret;
    }
    return cnrtSetCurrentDevice(dev);
}

static inline cnrtRet_t gemv_cnrt_queue_create(cnrtQueue_t *queue) {
    return cnrtCreateQueue(queue);
}

static inline cnrtRet_t gemv_cnrt_queue_destroy(cnrtQueue_t queue) {
    return cnrtDestroyQueue(queue);
}

static inline cnrtRet_t gemv_cnrt_queue_sync(cnrtQueue_t queue) {
    return cnrtSyncQueue(queue);
}

static inline cnrtRet_t gemv_cnrt_notifier_create(cnrtNotifier_t *notifier) {
    return cnrtCreateNotifier(notifier);
}

static inline cnrtRet_t gemv_cnrt_notifier_destroy(cnrtNotifier_t *notifier) {
    return cnrtDestroyNotifier(notifier);
}

static inline cnrtRet_t gemv_cnrt_memcpy_h2d_sync(void *dst, const void *src, size_t size) {
    return cnrtMemcpy(dst, const_cast<void *>(src), size, CNRT_MEM_TRANS_DIR_HOST2DEV);
}
#endif

#endif // defined(HAVE_MLU)
