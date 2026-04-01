/**
 *  Copyright 2024, 2026 NXP
 *
 * SPDX-License-Identifier: BSD-3-Clause
 *
**/
#ifndef OCL_ALLOCATOR_IF_H
#define OCL_ALLOCATOR_IF_H
#include "imx_opencl_converter.h"

#if defined(ANDROID)
    #ifndef LOG_TAG
    #define LOG_TAG "==="
    #endif
    #include "android/log.h"
    #ifdef DEBUG
        #define printf(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
        #define AMSG printf
    #else
        #define AMSG(...)
    #endif
#else
    #ifdef DEBUG
        #define AMSG printf
    #else
        #define AMSG(fmt...)
    #endif
#endif

#ifdef __cplusplus
extern "C" {
#endif /* __cplusplus */

typedef struct {
    int (*open)(int);
    OCL_RESULT (*close)(int);
    OCL_MEM_BLOCK * (*alloc)(int, int);
    OCL_RESULT (*mmap)(OCL_MEM_BLOCK *);
    OCL_RESULT (*munmap)(OCL_MEM_BLOCK *);
    OCL_RESULT (*free)(OCL_MEM_BLOCK *);
} ocl_allocator_if;


#define MAX_BUFFER_SIZE (100 * 1024 * 1024)
#ifdef __cplusplus
}
#endif /* __cplusplus */
#endif//OCL_ALLOCATOR_IF_H