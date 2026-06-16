/**
 *  Copyright 2023, 2026 NXP
 *
 * SPDX-License-Identifier: BSD-3-Clause
 *
**/
#ifndef OCL_CONVERTER_UTILS_H
#define OCL_CONVERTER_UTILS_H
#include "imx_opencl_converter.h"
#include <stdbool.h>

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

int GetPlaneCount(OCL_PIXEL_FORMAT format);
int GetFormatBpp(OCL_PIXEL_FORMAT format, int plane);
int GetPlaneSize(OCL_FORMAT * fmt, int plane);
bool isRGBFormat(OCL_PIXEL_FORMAT format);
bool isYUVFormat(OCL_PIXEL_FORMAT format);

#define MAX_FILE_SIZE (100 * 1024 * 1024)
#define MAX_BUFFER_SIZE (100 * 1024 * 1024)
#define MAX_WIDTH (16 * 1024)
#define MAX_HEIGHT (16 * 1024)
#define MAX_KERNEL_NUM (1024)

#ifdef __cplusplus
}
#endif /* __cplusplus */
#endif//OCL_CONVERT_UTILS_H