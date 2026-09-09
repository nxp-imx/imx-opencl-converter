/**
 *  Copyright 2023-2026 NXP
 *
 * SPDX-License-Identifier: BSD-3-Clause
 *
**/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <stdbool.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>
#include <sys/mman.h>
#include <stdint.h>
#include "imx_opencl_converter.h"
#include "ocl_converter_utils.h"

typedef struct _test_param {
    const char * input_name;
    const char * output_name;
    OCL_PIXEL_FORMAT input_format;
    OCL_PIXEL_FORMAT output_format;
    int width;//decoder report width
    int height;//decoder report height
    int stride;//decoder report stride
    int slice_height;//assume to height
    int crop_left;//decoder report crop left
    int crop_top;//decoder report crop top
    int crop_right;//decoder report crop right
    int crop_bottom;//decoder report crop bottom
    int range;//0:limited, 1: full
    int color_space;//0:bt601, 3:bt709
    int flags;//bitmask: see FLAG_* defines below
}test_param;

/* test_param flags */
#define FLAG_DEINTERLACE  (1 << 0)//deinterlace, only tested on 8qxp now
#define FLAG_DEWARP       (1 << 1)//dewarp, ARM/Mali backend only

#define Align(ptr,align)    (((uint32_t)(ptr)+(align)-1)/(align)*(align))
#define DST_S_RGB_WIDTH (300)
#define DST_S_RGB_HEIGHT (300)
//due to buffer size alignment requirements, YUV resolution is not identical with RGB picture.
#define DST_S_YUV_WIDTH (320)
#define DST_S_YUV_HEIGHT (320)

//get 1080p_rgbx_32.raw from gstreamer videotestsrc, file after 1080p_nv12_bt601_limited.yuv was converted from 1080p_rgbx_32.raw
static const test_param test_param_table[]={
    {"2048x1152_1080p_nv12_tile.yuv",           "0.yuv", OCL_FORMAT_NV12_TILED, OCL_FORMAT_NV12, 2048, 1152, 2048, 1152, 0, 0, 1920, 1080, 0, 3, 0},
    {"2048x1536_1080p_nv12_tile_interlace.yuv", "1.yuv", OCL_FORMAT_NV12_TILED, OCL_FORMAT_NV12, 2048, 1536, 2048, 1536, 0, 0, 1920, 1080, 0, 0, FLAG_DEINTERLACE},
    {"2048x1152_1080p_nv12_tile.yuv",           "2.yuv", OCL_FORMAT_NV12_TILED, OCL_FORMAT_NV12, 2048, 1152, 2048, 1152, 0, 0, 1920, 1080, 1, 3, 0},
    {"2048x1536_1080p_nv12_tile_interlace.yuv", "3.yuv", OCL_FORMAT_NV12_TILED, OCL_FORMAT_NV12, 2048, 1536, 2048, 1536, 0, 0, 1920, 1080, 1, 0, FLAG_DEINTERLACE},
    {"1920x1152_1080p_nv12_10bit_tile.yuv",     "4.yuv", OCL_FORMAT_NV15_TILED, OCL_FORMAT_NV12, 1920, 1152, 2048, 1536, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_rgbx_32.raw",                       "5.yuv", OCL_FORMAT_RGBX8888, OCL_FORMAT_NV12, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},//bt601 limited
    {"1080p_rgbx_32.raw",                       "6.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_NV12, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 1, 0, 0},//bt601 full
    {"1080p_rgbx_32.raw",                       "7.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_NV12, 1920, 1080, 1920, 1080, 320, 180, 1600, 900, 0, 3, 0},//bt709 limited 720p
    {"1080p_rgbx_32.raw",                       "8.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_NV12, 1920, 1080, 1920, 1080, 320, 180, 1600, 900, 1, 3, 0},//bt709 full 720p
    {"4k_rgba_32.raw",                          "9.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_NV12, 3840, 2160, 3840, 2160, 0, 0, 3840, 2160, 0, 0, 0},//bt601 limited
    {"3840x2160_I420_bt709_limited.yuv",        "10.yuv", OCL_FORMAT_I420, OCL_FORMAT_NV12, 3840, 2160, 3840, 2160, 0, 0, 3840, 2160, 0, 1, 0},//bt709 limited
    {"1080p_yuyv_bt709_limited.yuv",            "11.yuv", OCL_FORMAT_YUYV, OCL_FORMAT_NV12, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 3, 0},//bt709 limited
    {"1080p_nv12_bt601_limited.yuv",            "12.yuv", OCL_FORMAT_NV12, OCL_FORMAT_RGB888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_nv12_bt601_full.yuv",               "13.yuv", OCL_FORMAT_NV12, OCL_FORMAT_RGB888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 1, 0, 0},
    {"1080p_nv12_bt709_limited.yuv",            "14.yuv", OCL_FORMAT_NV12, OCL_FORMAT_RGB888, 1920, 1080, 1920, 1080, 320, 180, 1600, 900, 0, 3, 0},//bt709 limited 720p
    {"1080p_nv12_bt709_full.yuv",               "15.yuv", OCL_FORMAT_NV12, OCL_FORMAT_RGB888, 1920, 1080, 1920, 1080, 320, 180, 1600, 900, 1, 3, 0},//bt709 full 720p
    {"1080p_yuyv_bt709_limited.yuv",            "16.yuv", OCL_FORMAT_YUYV, OCL_FORMAT_RGB888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 3, 0},//get src from gstreamer
    {"4K_nv12_bt601_limited.yuv",               "17.yuv", OCL_FORMAT_NV12, OCL_FORMAT_RGB888, 3840, 2160, 3840, 2160, 0, 0, 3840, 2160, 0, 0, 0},//bt601 limited
    {"3840x2160_I420_bt709_limited.yuv",        "18.yuv", OCL_FORMAT_I420, OCL_FORMAT_RGB888, 3840, 2160, 3840, 2160, 0, 0, 3840, 2160, 0, 1, 0},//bt709 limited
    {"1080p_rgbx_32.raw",                       "19.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_RGB888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},//bt601 limited
    {"1080p_nv12_bt601_full.yuv",               "20.yuv", OCL_FORMAT_NV12, OCL_FORMAT_NV12, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 1, 0, 0},
    {"1080p_yuyv_bt709_limited.yuv",            "21.yuv", OCL_FORMAT_YUYV, OCL_FORMAT_YUYV, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 3, 0},
    {"1080p_nv16_bt709_limited.yuv",            "22.yuv", OCL_FORMAT_NV16, OCL_FORMAT_NV16, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 3, 0},
    {"4K_nv12_bt601_limited.yuv",               "23.yuv", OCL_FORMAT_NV12, OCL_FORMAT_RGB888, 3840, 2160, 3840, 2160, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, 0},//bt601 limited
    {"4k_rgba_32.raw",                          "24.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_RGB888, 3840, 2160, 3840, 2160, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, 0},
    {"3840x2160_I420_bt709_limited.yuv",        "25.yuv", OCL_FORMAT_I420, OCL_FORMAT_RGB888, 3840, 2160, 3840, 2160, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 3, 0},//bt709 limited
    {"1080p_yuyv_bt709_limited.yuv",            "26.yuv", OCL_FORMAT_YUYV, OCL_FORMAT_RGB888, 1920, 1080, 1920, 1080, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 3, 0},//bt709 limited
    {"4K_yuyv_bt709_limited.yuv",               "27.yuv", OCL_FORMAT_YUYV, OCL_FORMAT_YUYV, 3840, 2160, 3840, 2160, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 3, 0},//bt709 limited
    {"4K_yuyv_bt709_limited.yuv",               "28.yuv", OCL_FORMAT_YUYV, OCL_FORMAT_YUYV, 3840, 2160, 3840, 2160, 0, 0, 1920, 1080, 0, 3, 0},//bt709 limited
    {"1080p_nv12_bt709_full.yuv",               "29.yuv", OCL_FORMAT_NV12, OCL_FORMAT_NV12, 1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 1, 3, 0},
    {"1080p_nv16_bt709_limited.yuv",            "30.yuv", OCL_FORMAT_NV16, OCL_FORMAT_NV16, 1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 1, 3, 0},
    {"4k_rgba_32.raw",                          "31.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_RGB888, 3840, 2160, 3840, 2160, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 3, 0},//rotate 90
    {"4k_rgba_32.raw",                          "32.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_RGB888, 3840, 2160, 3840, 2160, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 3, 0},//rotate 180
    {"4k_rgba_32.raw",                          "33.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_RGB888, 3840, 2160, 3840, 2160, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 3, 0},//rotate 270
    {"4k_rgba_32.raw",                          "34.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_RGB888, 3840, 2160, 3840, 2160, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 3, 0},//rotate HFLIP
    {"4k_rgba_32.raw",                          "35.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_RGB888, 3840, 2160, 3840, 2160, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 3, 0},//rotate VFLIP
    {"4K_yuyv_bt709_limited.yuv",               "36.yuv", OCL_FORMAT_YUYV, OCL_FORMAT_YUYV, 3840, 2160, 3840, 2160, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 3, 0},//rotate 90
    {"1080p_nv16_bt709_limited.yuv",            "37.yuv", OCL_FORMAT_NV16, OCL_FORMAT_NV16, 1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 3, 0},//rotate 180
    {"4K_nv12_bt601_limited.yuv",               "38.yuv", OCL_FORMAT_NV12, OCL_FORMAT_NV12, 3840, 2160, 3840, 2160, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 3, 0},//rotate 270
    {"4K_nv12_bt601_limited.yuv",               "39.yuv", OCL_FORMAT_NV12, OCL_FORMAT_NV12, 3840, 2160, 3840, 2160, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 3, 0},//rotate HFLIP
    {"4K_yuyv_bt709_limited.yuv",               "40.yuv", OCL_FORMAT_YUYV, OCL_FORMAT_YUYV, 3840, 2160, 3840, 2160, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 3, 0},//rotate VFLIP
    {"4K_nv12_bt601_limited.yuv",               "41.yuv", OCL_FORMAT_NV12, OCL_FORMAT_RGB888, 3840, 2160, 3840, 2160, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 3, 0},//rotate 90
    {"3840x2160_I420_bt709_limited.yuv",        "42.yuv", OCL_FORMAT_I420, OCL_FORMAT_RGB888, 3840, 2160, 3840, 2160, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 3, 0},//rotate 180
    {"4K_yuyv_bt709_limited.yuv",               "43.yuv", OCL_FORMAT_YUYV, OCL_FORMAT_RGB888, 3840, 2160, 3840, 2160, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 3, 0},//rotate 270
    {"3840x2160_I420_bt709_limited.yuv",        "44.yuv", OCL_FORMAT_I420, OCL_FORMAT_RGB888, 3840, 2160, 3840, 2160, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 3, 0},//rotate HFLIP
    {"4K_nv12_bt601_limited.yuv",               "45.yuv", OCL_FORMAT_NV12, OCL_FORMAT_RGB888, 3840, 2160, 3840, 2160, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 3, 0},//rotate VFLIP
    {"1080p_rgbx_32.raw",                       "46.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_I420, 1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 0, 0},//bt601 limited
    {"1080p_rgbx_32.raw",                       "47.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_YV12, 1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 0, 0},//bt601 limited
    {"1080p_rgbx_32.raw",                       "48.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_NV12, 1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 0, 0},//bt601 limited
    {"1080p_rgbx_32.raw",                       "49.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_NV21, 1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 0, 0},//bt601 limited
    {"1080p_rgbx_32.raw",                       "50.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_I422, 1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 0, 0},//bt601 limited
    {"1080p_rgbx_32.raw",                       "51.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_I444, 1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 0, 0},//bt601 limited
    {"1080p_rgbx_32.raw",                       "52.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_YUYV, 1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 0, 0},//bt601 limited
    {"1080p_rgbx_32.raw",                       "53.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_UYVY, 1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 0, 0},//bt601 limited
    {"1080p_rgbx_32.raw",                       "54.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_VYUY, 1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 0, 0},//bt601 limited
    {"1080p_rgbx_32.raw",                       "55.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_NV16, 1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 0, 0},//bt601 limited
    {"1080p_rgbx_32.raw",                       "56.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_NV61, 1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 0, 0},//bt601 limited
    {"1080p_nv12_bt601_limited.yuv",            "57.yuv", OCL_FORMAT_NV12, OCL_FORMAT_RGBA8888, 1920, 1080, 1920, 1080, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, 0},
    {"1080p_nv12_bt601_limited.yuv",            "58.yuv", OCL_FORMAT_NV12, OCL_FORMAT_RGBX8888, 1920, 1080, 1920, 1080, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, 0},
    {"1080p_nv12_bt601_limited.yuv",            "59.yuv", OCL_FORMAT_NV12, OCL_FORMAT_BGRA8888, 1920, 1080, 1920, 1080, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, 0},
    {"1080p_nv12_bt601_limited.yuv",            "60.yuv", OCL_FORMAT_NV12, OCL_FORMAT_BGRX8888, 1920, 1080, 1920, 1080, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, 0},
    {"1080p_nv12_bt601_limited.yuv",            "61.yuv", OCL_FORMAT_NV12, OCL_FORMAT_GBRX8888, 1920, 1080, 1920, 1080, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, 0},
    {"1080p_nv12_bt601_limited.yuv",            "62.yuv", OCL_FORMAT_NV12, OCL_FORMAT_XRGB8888, 1920, 1080, 1920, 1080, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, 0},
    {"1080p_nv12_bt601_limited.yuv",            "63.yuv", OCL_FORMAT_NV12, OCL_FORMAT_XBGR8888, 1920, 1080, 1920, 1080, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, 0},
    {"1080p_nv12_bt601_limited.yuv",            "64.yuv", OCL_FORMAT_NV12, OCL_FORMAT_ABGR8888, 1920, 1080, 1920, 1080, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, 0},
    {"1080p_nv12_bt601_limited.yuv",            "65.yuv", OCL_FORMAT_NV12, OCL_FORMAT_RGB888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_nv12_bt601_limited.yuv",            "66.yuv", OCL_FORMAT_NV12, OCL_FORMAT_BGR888, 1920, 1080, 1920, 1080, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, 0},
    {"1080p_nv12_bt601_limited.yuv",            "67.yuv", OCL_FORMAT_NV12, OCL_FORMAT_GBR888, 1920, 1080, 1920, 1080, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, 0},
    {"1080p_nv12_bt601_limited.yuv",            "68.yuv", OCL_FORMAT_NV12, OCL_FORMAT_I420, 1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 0, 0},
    {"1080p_nv12_bt601_limited.yuv",            "69.yuv", OCL_FORMAT_NV12, OCL_FORMAT_YV12, 1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 0, 0},
    {"1080p_nv12_bt601_limited.yuv",            "70.yuv", OCL_FORMAT_NV12, OCL_FORMAT_NV21, 1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 0, 0},
    {"1080p_nv12_bt601_limited.yuv",            "71.yuv", OCL_FORMAT_NV12, OCL_FORMAT_I422, 1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 0, 0},
    {"1080p_nv12_bt601_limited.yuv",            "72.yuv", OCL_FORMAT_NV12, OCL_FORMAT_I444, 1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 0, 0},
    {"1080p_nv12_bt601_limited.yuv",            "73.yuv", OCL_FORMAT_NV12, OCL_FORMAT_YUYV, 1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 0, 0},
    {"1080p_nv12_bt601_limited.yuv",            "74.yuv", OCL_FORMAT_NV12, OCL_FORMAT_UYVY, 1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 0, 0},
    {"1080p_nv12_bt601_limited.yuv",            "75.yuv", OCL_FORMAT_NV12, OCL_FORMAT_VYUY, 1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 0, 0},
    {"1080p_nv12_bt601_limited.yuv",            "76.yuv", OCL_FORMAT_NV12, OCL_FORMAT_NV16, 1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 0, 0},
    {"1080p_nv12_bt601_limited.yuv",            "77.yuv", OCL_FORMAT_NV12, OCL_FORMAT_NV61, 1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 0, 0},
    {"1080p_rgbx_32.raw",                       "78.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_RGBX8888, 1920, 1080, 1920, 1080, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, 0},//bt601 limited
    {"1080p_rgbx_32.raw",                       "79.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_BGRA8888, 1920, 1080, 1920, 1080, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, 0},//bt601 limited
    {"1080p_rgbx_32.raw",                       "80.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_BGRX8888, 1920, 1080, 1920, 1080, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, 0},//bt601 limited
    {"1080p_rgbx_32.raw",                       "81.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_GBRX8888, 1920, 1080, 1920, 1080, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, 0},//bt601 limited
    {"1080p_rgbx_32.raw",                       "82.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_XRGB8888, 1920, 1080, 1920, 1080, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, 0},//bt601 limited
    {"1080p_rgbx_32.raw",                       "83.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_XBGR8888, 1920, 1080, 1920, 1080, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, 0},//bt601 limited
    {"1080p_rgbx_32.raw",                       "84.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_ABGR8888, 1920, 1080, 1920, 1080, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, 0},//bt601 limited
    {"1080p_rgbx_32.raw",                       "85.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_RGB888, 1920, 1080, 1920, 1080, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, 0},//bt601 limited
    {"1080p_rgbx_32.raw",                       "86.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_BGR888, 1920, 1080, 1920, 1080, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, 0},//bt601 limited
    {"1080p_rgbx_32.raw",                       "87.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_GBR888, 1920, 1080, 1920, 1080, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, 0},//bt601 limited
    {"ox03c_1920_1282_bgr_24.raw",              "88.yuv", OCL_FORMAT_BGR888, OCL_FORMAT_NV12, 1920, 1282, 1920, 1282, 0, 0, 1920, 1282, 0, 0, 0},
    {"ox03c_1920_1282_bgr_24.raw",              "89.yuv", OCL_FORMAT_BGR888, OCL_FORMAT_RGB888, 1920, 1282, 1920, 1282, 0, 0, 1920, 1282, 0, 0, 0},
    {"1080p_nv16_bt709_limited.yuv",            "90.yuv", OCL_FORMAT_NV16, OCL_FORMAT_NV12, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 3, 0},
    {"bg10_1080p.yuv",                          "91.yuv", OCL_FORMAT_SBGGR10, OCL_FORMAT_RGB888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"bg10_1080p.yuv",                          "92.yuv", OCL_FORMAT_SBGGR10, OCL_FORMAT_NV12, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 3, 0},
    {"bg10_1080p.yuv",                          "93.yuv", OCL_FORMAT_SBGGR10, OCL_FORMAT_YUYV, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 3, 0},
    {"1080p_nv12_bt601_limited.yuv",            "94.yuv", OCL_FORMAT_NV12, OCL_FORMAT_RGBP888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_yuyv_bt709_limited.yuv",            "95.yuv", OCL_FORMAT_YUYV, OCL_FORMAT_RGBP888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 3, 0},//bt709 limited
    {"1080p_rgbx_32.raw",                       "96.yuv", OCL_FORMAT_RGBX8888, OCL_FORMAT_RGBP888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},//bt601 limited
    {"1080p_nv12_bt601_limited.yuv",            "97.yuv", OCL_FORMAT_NV12, OCL_FORMAT_RGBP888, 1920, 1080, 1920, 1080, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, 0},
    {"1080p_yuyv_bt709_limited.yuv",            "98.yuv", OCL_FORMAT_YUYV, OCL_FORMAT_RGBP888, 1920, 1080, 1920, 1080, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 3, 0},//bt709 limited
    {"1080p_rgbx_32.raw",                       "99.yuv", OCL_FORMAT_RGBX8888, OCL_FORMAT_RGBP888, 1920, 1080, 1920, 1080, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, 0},//bt601 limited
    {"1080p_bgra_32.raw",                       "100.yuv", OCL_FORMAT_BGRA8888, OCL_FORMAT_RGB888, 1920, 1080, 1920, 1080, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, 0},
    {"1080p_bgrx_32.raw",                       "101.yuv", OCL_FORMAT_BGRX8888, OCL_FORMAT_RGB888, 1920, 1080, 1920, 1080, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, 0},
    {"1080p_gbrx_32.raw",                       "102.yuv", OCL_FORMAT_GBRX8888, OCL_FORMAT_RGB888, 1920, 1080, 1920, 1080, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, 0},
    {"1080p_xrgb_32.raw",                       "103.yuv", OCL_FORMAT_XRGB8888, OCL_FORMAT_RGB888, 1920, 1080, 1920, 1080, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, 0},
    {"1080p_xbgr_32.raw",                       "104.yuv", OCL_FORMAT_XBGR8888, OCL_FORMAT_RGB888, 1920, 1080, 1920, 1080, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, 0},
    {"1080p_abgr_32.raw",                       "105.yuv", OCL_FORMAT_ABGR8888, OCL_FORMAT_RGB888, 1920, 1080, 1920, 1080, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, 0},
    {"1080p_gbr_24.raw",                        "106.yuv", OCL_FORMAT_GBR888,   OCL_FORMAT_RGB888, 1920, 1080, 1920, 1080, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, 0},
    {"1080p_yv12_bt601_limited.yuv",            "107.yuv", OCL_FORMAT_YV12,     OCL_FORMAT_RGB888, 1920, 1080, 1920, 1080, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, 0},
    {"1080p_nv21_bt601_limited.yuv",            "108.yuv", OCL_FORMAT_NV21,     OCL_FORMAT_RGB888, 1920, 1080, 1920, 1080, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, 0},
    {"1080p_i422_bt601_limited.yuv",            "109.yuv", OCL_FORMAT_I422,     OCL_FORMAT_RGB888, 1920, 1080, 1920, 1080, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, 0},
    {"1080p_i444_bt601_limited.yuv",            "110.yuv", OCL_FORMAT_I444,     OCL_FORMAT_RGB888, 1920, 1080, 1920, 1080, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, 0},
    {"1080p_uyvy_bt601_limited.yuv",            "111.yuv", OCL_FORMAT_UYVY,     OCL_FORMAT_RGB888, 1920, 1080, 1920, 1080, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, 0},
    {"1080p_vyuy_bt601_limited.yuv",            "112.yuv", OCL_FORMAT_VYUY,     OCL_FORMAT_RGB888, 1920, 1080, 1920, 1080, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, 0},
    {"1080p_nv61_bt601_limited.yuv",            "113.yuv", OCL_FORMAT_NV61,     OCL_FORMAT_RGB888, 1920, 1080, 1920, 1080, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, 0},
    {"1080p_bgra_32.raw",                       "114.yuv", OCL_FORMAT_BGRA8888, OCL_FORMAT_NV12,   1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 0, 0},
    {"1080p_bgrx_32.raw",                       "115.yuv", OCL_FORMAT_BGRX8888, OCL_FORMAT_NV12,   1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 0, 0},
    {"1080p_gbrx_32.raw",                       "116.yuv", OCL_FORMAT_GBRX8888, OCL_FORMAT_NV12,   1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 0, 0},
    {"1080p_xrgb_32.raw",                       "117.yuv", OCL_FORMAT_XRGB8888, OCL_FORMAT_NV12,   1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 0, 0},
    {"1080p_xbgr_32.raw",                       "118.yuv", OCL_FORMAT_XBGR8888, OCL_FORMAT_NV12,   1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 0, 0},
    {"1080p_abgr_32.raw",                       "119.yuv", OCL_FORMAT_ABGR8888, OCL_FORMAT_NV12,   1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 0, 0},
    {"1080p_rgb_24.raw",                        "120.yuv", OCL_FORMAT_RGB888,   OCL_FORMAT_NV12,   1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 0, 0},
    {"1080p_rgb_24.raw",                        "121.yuv", OCL_FORMAT_RGB888,   OCL_FORMAT_YUYV,   1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 0, 0},
    {"1080p_gbr_24.raw",                        "122.yuv", OCL_FORMAT_GBR888,   OCL_FORMAT_NV12,   1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 0, 0},
    {"1080p_yv12_bt601_limited.yuv",            "123.yuv", OCL_FORMAT_YV12,     OCL_FORMAT_NV12,   1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 0, 0},
    {"1080p_nv21_bt601_limited.yuv",            "124.yuv", OCL_FORMAT_NV21,     OCL_FORMAT_NV12,   1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 0, 0},
    {"1080p_i422_bt601_limited.yuv",            "125.yuv", OCL_FORMAT_I422,     OCL_FORMAT_NV12,   1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 0, 0},
    {"1080p_i444_bt601_limited.yuv",            "126.yuv", OCL_FORMAT_I444,     OCL_FORMAT_NV12,   1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 0, 0},
    {"1080p_uyvy_bt601_limited.yuv",            "127.yuv", OCL_FORMAT_UYVY,     OCL_FORMAT_NV12,   1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 0, 0},
    {"1080p_vyuy_bt601_limited.yuv",            "128.yuv", OCL_FORMAT_VYUY,     OCL_FORMAT_NV12,   1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 0, 0},
    {"1080p_nv61_bt601_limited.yuv",            "129.yuv", OCL_FORMAT_NV61,     OCL_FORMAT_NV12,   1920, 1080, 1920, 1080, 0, 0, DST_S_YUV_WIDTH, DST_S_YUV_HEIGHT, 0, 0, 0},
    {"1080p_nv12_bt601_limited.yuv",            "130.yuv", OCL_FORMAT_NV12, OCL_FORMAT_RGBA8888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_nv12_bt601_limited.yuv",            "131.yuv", OCL_FORMAT_NV12, OCL_FORMAT_RGBX8888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_nv12_bt601_limited.yuv",            "132.yuv", OCL_FORMAT_NV12, OCL_FORMAT_BGRA8888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_nv12_bt601_limited.yuv",            "133.yuv", OCL_FORMAT_NV12, OCL_FORMAT_BGRX8888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_nv12_bt601_limited.yuv",            "134.yuv", OCL_FORMAT_NV12, OCL_FORMAT_GBRX8888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_nv12_bt601_limited.yuv",            "135.yuv", OCL_FORMAT_NV12, OCL_FORMAT_XRGB8888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_nv12_bt601_limited.yuv",            "136.yuv", OCL_FORMAT_NV12, OCL_FORMAT_XBGR8888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_nv12_bt601_limited.yuv",            "137.yuv", OCL_FORMAT_NV12, OCL_FORMAT_ABGR8888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_nv12_bt601_limited.yuv",            "138.yuv", OCL_FORMAT_NV12, OCL_FORMAT_RGB888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_nv12_bt601_limited.yuv",            "139.yuv", OCL_FORMAT_NV12, OCL_FORMAT_BGR888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_nv12_bt601_limited.yuv",            "140.yuv", OCL_FORMAT_NV12, OCL_FORMAT_GBR888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_nv12_bt601_limited.yuv",            "141.yuv", OCL_FORMAT_NV12, OCL_FORMAT_RGBP888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_I420_bt709_limited.yuv",            "142.yuv", OCL_FORMAT_I420, OCL_FORMAT_RGBA8888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 3, 0},//bt709 limited
    {"1080p_yv12_bt601_limited.yuv",            "143.yuv", OCL_FORMAT_YV12, OCL_FORMAT_RGBA8888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_nv21_bt601_limited.yuv",            "144.yuv", OCL_FORMAT_NV21, OCL_FORMAT_RGBA8888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_i422_bt601_limited.yuv",            "145.yuv", OCL_FORMAT_I422, OCL_FORMAT_RGBA8888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_i444_bt601_limited.yuv",            "146.yuv", OCL_FORMAT_I444, OCL_FORMAT_RGBA8888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_yuyv_bt709_limited.yuv",            "147.yuv", OCL_FORMAT_YUYV, OCL_FORMAT_RGBA8888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 3, 0},//bt709 limited
    {"1080p_uyvy_bt601_limited.yuv",            "148.yuv", OCL_FORMAT_UYVY, OCL_FORMAT_RGBA8888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_vyuy_bt601_limited.yuv",            "149.yuv", OCL_FORMAT_VYUY, OCL_FORMAT_RGBA8888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_nv16_bt709_limited.yuv",            "150.yuv", OCL_FORMAT_NV16, OCL_FORMAT_RGBA8888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 3, 0},//bt709 limited
    {"1080p_nv61_bt601_limited.yuv",            "151.yuv", OCL_FORMAT_NV61, OCL_FORMAT_RGBA8888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_rgbx_32.raw",                       "152.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_NV12, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},//bt601 limited
    {"1080p_rgbx_32.raw",                       "153.yuv", OCL_FORMAT_RGBX8888, OCL_FORMAT_NV12, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},//bt601 limited
    {"1080p_bgra_32.raw",                       "154.yuv", OCL_FORMAT_BGRA8888, OCL_FORMAT_NV12, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},//bt601 limited
    {"1080p_bgrx_32.raw",                       "155.yuv", OCL_FORMAT_BGRX8888, OCL_FORMAT_NV12, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},//bt601 limited
    {"1080p_gbrx_32.raw",                       "156.yuv", OCL_FORMAT_GBRX8888, OCL_FORMAT_NV12, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},//bt601 limited
    {"1080p_xrgb_32.raw",                       "157.yuv", OCL_FORMAT_XRGB8888, OCL_FORMAT_NV12, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},//bt601 limited
    {"1080p_xbgr_32.raw",                       "158.yuv", OCL_FORMAT_XBGR8888, OCL_FORMAT_NV12, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},//bt601 limited
    {"1080p_abgr_32.raw",                       "159.yuv", OCL_FORMAT_ABGR8888, OCL_FORMAT_NV12, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},//bt601 limited
    {"1080p_rgb_24.raw",                        "160.yuv", OCL_FORMAT_RGB888, OCL_FORMAT_NV12, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},//bt601 limited
    {"1080p_bgr_24.raw",                        "161.yuv", OCL_FORMAT_BGR888, OCL_FORMAT_NV12, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},//bt601 limited
    {"1080p_gbr_24.raw",                        "162.yuv", OCL_FORMAT_GBR888, OCL_FORMAT_NV12, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},//bt601 limited
    {"1080p_rgbx_32.raw",                       "163.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_I420, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},//bt601 limited
    {"1080p_rgbx_32.raw",                       "164.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_YV12, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},//bt601 limited
    {"1080p_rgbx_32.raw",                       "165.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_I422, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},//bt601 limited
    {"1080p_rgbx_32.raw",                       "166.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_I444, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},//bt601 limited
    {"1080p_rgbx_32.raw",                       "167.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_NV16, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},//bt601 limited
    {"1080p_rgbx_32.raw",                       "168.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_NV61, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},//bt601 limited
    {"1080p_rgbx_32.raw",                       "169.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_YUYV, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},//bt601 limited
    {"1080p_rgbx_32.raw",                       "170.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_UYVY, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},//bt601 limited
    {"1080p_rgbx_32.raw",                       "171.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_VYUY, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},//bt601 limited
    {"1080p_I420_bt709_limited.yuv",            "172.yuv", OCL_FORMAT_I420, OCL_FORMAT_NV12, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 3, 0},//bt709 limited
    {"1080p_yv12_bt601_limited.yuv",            "173.yuv", OCL_FORMAT_YV12, OCL_FORMAT_NV12, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_nv21_bt601_limited.yuv",            "174.yuv", OCL_FORMAT_NV21, OCL_FORMAT_NV12, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_i422_bt601_limited.yuv",            "175.yuv", OCL_FORMAT_I422, OCL_FORMAT_NV12, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_i444_bt601_limited.yuv",            "176.yuv", OCL_FORMAT_I444, OCL_FORMAT_NV12, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_yuyv_bt709_limited.yuv",            "177.yuv", OCL_FORMAT_YUYV, OCL_FORMAT_NV12, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 3, 0},//bt709 limited
    {"1080p_uyvy_bt601_limited.yuv",            "178.yuv", OCL_FORMAT_UYVY, OCL_FORMAT_NV12, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_vyuy_bt601_limited.yuv",            "179.yuv", OCL_FORMAT_VYUY, OCL_FORMAT_NV12, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_nv16_bt709_limited.yuv",            "180.yuv", OCL_FORMAT_NV16, OCL_FORMAT_NV12, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 3, 0},//bt709 limited
    {"1080p_nv61_bt601_limited.yuv",            "181.yuv", OCL_FORMAT_NV61, OCL_FORMAT_NV12, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_nv12_bt601_limited.yuv",            "182.yuv", OCL_FORMAT_NV12, OCL_FORMAT_I420, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_nv12_bt709_full.yuv",               "183.yuv", OCL_FORMAT_NV12, OCL_FORMAT_YV12, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 1, 3, 0},
    {"1080p_nv12_bt601_limited.yuv",            "184.yuv", OCL_FORMAT_NV12, OCL_FORMAT_NV21, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_nv12_bt601_limited.yuv",            "185.yuv", OCL_FORMAT_NV12, OCL_FORMAT_I422, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_nv12_bt601_limited.yuv",            "186.yuv", OCL_FORMAT_NV12, OCL_FORMAT_I444, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_nv12_bt601_limited.yuv",            "187.yuv", OCL_FORMAT_NV12, OCL_FORMAT_YUYV, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_nv12_bt601_limited.yuv",            "188.yuv", OCL_FORMAT_NV12, OCL_FORMAT_UYVY, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_nv12_bt709_full.yuv",               "189.yuv", OCL_FORMAT_NV12, OCL_FORMAT_VYUY, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 1, 3, 0},
    {"1080p_nv12_bt709_full.yuv",               "190.yuv", OCL_FORMAT_NV12, OCL_FORMAT_NV16, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 1, 3, 0},
    {"1080p_nv12_bt601_limited.yuv",            "191.yuv", OCL_FORMAT_NV12, OCL_FORMAT_NV61, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_nv12_bt601_limited.yuv",            "192.yuv", OCL_FORMAT_NV12, OCL_FORMAT_NV12, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"bg10_1080p.yuv",                          "193.yuv", OCL_FORMAT_SBGGR10, OCL_FORMAT_SBGGR10, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},//SBGGR10 copy
    {"1080p_rgbx_32.raw",                       "194.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_RGBX8888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_rgbx_32.raw",                       "195.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_BGRA8888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_rgbx_32.raw",                       "196.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_BGRX8888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_rgbx_32.raw",                       "197.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_GBRX8888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_rgbx_32.raw",                       "198.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_XRGB8888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_rgbx_32.raw",                       "199.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_XBGR8888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_rgbx_32.raw",                       "200.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_ABGR8888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_rgbx_32.raw",                       "201.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_RGB888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_rgbx_32.raw",                       "202.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_BGR888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_rgbx_32.raw",                       "203.yuv", OCL_FORMAT_RGBX8888, OCL_FORMAT_RGBP888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_bgra_32.raw",                       "204.yuv", OCL_FORMAT_BGRA8888, OCL_FORMAT_RGB888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_bgrx_32.raw",                       "205.yuv", OCL_FORMAT_BGRX8888, OCL_FORMAT_RGB888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_gbrx_32.raw",                       "206.yuv", OCL_FORMAT_GBRX8888, OCL_FORMAT_RGB888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_xrgb_32.raw",                       "207.yuv", OCL_FORMAT_XRGB8888, OCL_FORMAT_RGB888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_xbgr_32.raw",                       "208.yuv", OCL_FORMAT_XBGR8888, OCL_FORMAT_RGB888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
    {"1080p_abgr_32.raw",                       "209.yuv", OCL_FORMAT_ABGR8888, OCL_FORMAT_RGB888, 1920, 1080, 1920, 1080, 0, 0, 1920, 1080, 0, 0, 0},
#ifdef OCL_VENDOR_ARM
    {"ox03c_1920_1282_bgrx_32.raw",             "1001.yuv", OCL_FORMAT_BGRX8888, OCL_FORMAT_BGRX8888, 1920, 1282, 1920, 1282, 0, 0, 1920, 1282, 0, 0, FLAG_DEWARP},
    {"ox03c_1920_1282_bgr_24.raw",              "1002.yuv", OCL_FORMAT_BGR888, OCL_FORMAT_BGR888, 1920, 1282, 1920, 1282, 0, 0, 1920, 1282, 0, 0, FLAG_DEWARP},
    {"ox03c_1920_1282_rgba_32.raw",             "1003.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_RGBA8888, 1920, 1282, 1920, 1282, 0, 0, 1920, 1282, 0, 0, FLAG_DEWARP},
    {"ox03c_1920_1282_rgbx_32.raw",             "1004.yuv", OCL_FORMAT_RGBX8888, OCL_FORMAT_RGBX8888, 1920, 1282, 1920, 1282, 0, 0, 1920, 1282, 0, 0, FLAG_DEWARP},
    {"ox03c_1920_1282_rgb_24.raw",              "1005.yuv", OCL_FORMAT_RGB888, OCL_FORMAT_RGB888, 1920, 1282, 1920, 1282, 0, 0, 1920, 1282, 0, 0, FLAG_DEWARP},
    {"ox03c_1920_1282_nv12.yuv",                "1006.yuv", OCL_FORMAT_NV12, OCL_FORMAT_NV12, 1920, 1282, 1920, 1282, 0, 0, 1920, 1282, 0, 0, FLAG_DEWARP},
    {"ox03c_1920_1282_yuyv.yuv",                "1007.yuv", OCL_FORMAT_YUYV, OCL_FORMAT_YUYV, 1920, 1282, 1920, 1282, 0, 0, 1920, 1282, 0, 0, FLAG_DEWARP},
    {"ox03c_1920_1282_bgrx_32.raw",             "1008.yuv", OCL_FORMAT_BGRX8888, OCL_FORMAT_RGB888, 1920, 1282, 1920, 1282, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, FLAG_DEWARP},
    {"ox03c_1920_1282_bgr_24.raw",              "1009.yuv", OCL_FORMAT_BGR888, OCL_FORMAT_RGB888, 1920, 1282, 1920, 1282, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, FLAG_DEWARP},
    {"ox03c_1920_1282_rgba_32.raw",             "1010.yuv", OCL_FORMAT_RGBA8888, OCL_FORMAT_RGB888, 1920, 1282, 1920, 1282, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, FLAG_DEWARP},
    {"ox03c_1920_1282_rgbx_32.raw",             "1011.yuv", OCL_FORMAT_RGBX8888, OCL_FORMAT_RGB888, 1920, 1282, 1920, 1282, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, FLAG_DEWARP},
    {"ox03c_1920_1282_rgb_24.raw",              "1012.yuv", OCL_FORMAT_RGB888, OCL_FORMAT_RGB888, 1920, 1282, 1920, 1282, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, FLAG_DEWARP},
    {"ox03c_1920_1282_nv12.yuv",                "1013.yuv", OCL_FORMAT_NV12, OCL_FORMAT_RGB888, 1920, 1282, 1920, 1282, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, FLAG_DEWARP},
    {"ox03c_1920_1282_yuyv.yuv",                "1014.yuv", OCL_FORMAT_YUYV, OCL_FORMAT_RGB888, 1920, 1282, 1920, 1282, 0, 0, DST_S_RGB_WIDTH, DST_S_RGB_HEIGHT, 0, 0, FLAG_DEWARP},
#endif

};
#define MAX_FILE_LEN 256
static char g_input_name[MAX_FILE_LEN];
static char g_output_name[MAX_FILE_LEN];

#if defined(ANDROID)
const char *g_input_folder = "/sdcard/opencl_test_in/";
const char *g_output_folder = "/sdcard/opencl_test_out/";
const char *g_ref_folder = "/sdcard/opencl_test_ref/";
#define DMA_HEAP_NAME "/dev/dma_heap/reserved-uncached"
#else
const char *g_input_folder = "/tmp/opencl_test_in/";
const char *g_output_folder = "/tmp/opencl_test_out/";
const char *g_ref_folder = "/tmp/opencl_test_ref/";
#define DMA_HEAP_NAME "/dev/dma_heap/linux,cma-uncached"
#endif

static char g_ref_name[MAX_FILE_LEN];


static OCL_FORMAT g_input_format;
static OCL_FORMAT g_output_format;

#ifdef OCL_VENDOR_ARM
static char g_input_warp_name[MAX_FILE_LEN];
static OCL_WARP_PARAM g_warp_param;
const char *g_warp_file_name = "ox03c_absolute_32bpp_dewarp_file.bin";
#endif

static int get_param(int index){
    size_t len = 0;
    memset(&g_input_format, 0, sizeof(OCL_FORMAT));
    memset(&g_output_format, 0, sizeof(OCL_FORMAT));
    
    memset(&g_input_name[0], 0, MAX_FILE_LEN);
    memset(&g_output_name[0], 0, MAX_FILE_LEN);
    
    if(index >= 0 && (size_t)index < sizeof(test_param_table)/sizeof(test_param)){

        len = strlen(g_input_folder);
        strcpy(g_input_name, g_input_folder);
        strcpy(&g_input_name[len], test_param_table[index].input_name);

        len = strlen(g_output_folder);
        strcpy(g_output_name, g_output_folder);
        strcpy(&g_output_name[len], test_param_table[index].output_name);

        //reference file (golden) path, used to verify output correctness
        memset(&g_ref_name[0], 0, MAX_FILE_LEN);
        len = strlen(g_ref_folder);
        strcpy(g_ref_name, g_ref_folder);
        strcpy(&g_ref_name[len], test_param_table[index].output_name);

        g_input_format.format = test_param_table[index].input_format;

        g_input_format.width = test_param_table[index].width;
        g_input_format.height = test_param_table[index].height;
        g_input_format.stride = test_param_table[index].stride;
        g_input_format.sliceheight = test_param_table[index].slice_height;

        if(index <= 16){
            g_input_format.left = test_param_table[index].crop_left;
            g_input_format.top = test_param_table[index].crop_top;
            g_input_format.right = test_param_table[index].crop_right;
            g_input_format.bottom = test_param_table[index].crop_bottom;
        }else{
            g_input_format.right = g_input_format.width;
            g_input_format.bottom = g_input_format.height;
        }

        memcpy(&g_output_format, &g_input_format, sizeof(OCL_FORMAT));

        //test downscale
        if((index >= 23 && index <= 27)
            || ((test_param_table[index].flags & FLAG_DEWARP)
                && (test_param_table[index].width != test_param_table[index].crop_right
                || test_param_table[index].height != test_param_table[index].crop_bottom))) {
            g_input_format.right = g_input_format.stride;
            g_input_format.bottom = g_input_format.sliceheight;
            g_output_format.right = test_param_table[index].crop_right;
            g_output_format.bottom = test_param_table[index].crop_bottom;
            //test output crop
            g_input_format.left = 0;
            g_input_format.top = 0;
            g_input_format.width = g_input_format.right - g_input_format.left;
            g_input_format.height = g_input_format.bottom - g_input_format.top;
            g_output_format.left = 4;
            g_output_format.top = 2;

            g_output_format.width = test_param_table[index].crop_right - g_output_format.left;
            g_output_format.height = test_param_table[index].crop_bottom - g_output_format.top;
        }else{
            g_output_format.width = test_param_table[index].crop_right - test_param_table[index].crop_left;
            g_output_format.height = test_param_table[index].crop_bottom - test_param_table[index].crop_top;
            g_output_format.top = 0;
            g_output_format.left = 0;
            g_output_format.right = g_output_format.width;
            g_output_format.bottom = g_output_format.height;
            g_output_format.stride = g_output_format.width;
            g_output_format.sliceheight = g_output_format.height;
            //printf("get_param output w=%d,h=%d,r=%d,b=%d,stride=%d,slice_height=%d\n",
            //    g_output_format.width, g_output_format.height, g_output_format.right, g_output_format.bottom,
            //    g_output_format.stride, g_output_format.sliceheight );
        }

        //test rotate
        if(index > 30 && index <= 45){
            int rot_op = index % 5;
            if(rot_op == 0)
                rot_op = 5;

            g_input_format.rotate = rot_op;
        }

        g_output_format.format = test_param_table[index].output_format;

        if(test_param_table[index].flags & FLAG_DEINTERLACE)
            g_input_format.interlace = 1;

        if(isRGBFormat(g_input_format.format) && isYUVFormat(g_output_format.format)){
            if(test_param_table[index].range & 1){
                g_output_format.range = OCL_RANGE_FULL;
            }else{
                g_output_format.range = OCL_RANGE_LIMITED;
            }

            if(test_param_table[index].color_space == 0){
                g_output_format.colorspace = OCL_COLORSPACE_DEFAULT;
                //printf("output color_space BT601 %d\n", index);
            }else if(test_param_table[index].color_space == 3){
                g_output_format.colorspace = OCL_COLORSPACE_BT709;
                //printf("output color_space BT709 %d\n", index);
            }
        }
        else if(isYUVFormat(g_input_format.format) && isRGBFormat(g_output_format.format)){
            if(test_param_table[index].range & 1){
                g_input_format.range = OCL_RANGE_FULL;
            }else{
                g_input_format.range = OCL_RANGE_LIMITED;
            }

            if(test_param_table[index].color_space == 0){
                g_input_format.colorspace = OCL_COLORSPACE_DEFAULT;
                //printf("input color_space BT601 %d\n", index);
            }else if(test_param_table[index].color_space == 3){
                g_input_format.colorspace = OCL_COLORSPACE_BT709;
                //printf("input color_space BT709 %d\n", index);
            }
        } else if(isYUVFormat(g_input_format.format) && isYUVFormat(g_output_format.format)) {
            if(test_param_table[index].range & 1){
                g_input_format.range = OCL_RANGE_FULL;
                g_output_format.range = OCL_RANGE_LIMITED;
            }

            if(test_param_table[index].color_space == 3){
                g_input_format.colorspace = OCL_COLORSPACE_BT709;
                g_output_format.colorspace = OCL_COLORSPACE_BT709;
            }
        }
#ifdef OCL_VENDOR_ARM
        if (test_param_table[index].flags & FLAG_DEWARP) {
            memset (&g_warp_param, 0, sizeof (OCL_WARP_PARAM));
            g_warp_param.enable = 1;
            len = strlen(g_input_folder);
            strcpy(g_input_warp_name, g_input_folder);
            strcpy(&g_input_warp_name[len], g_warp_file_name);
        } else {
            g_warp_param.enable = 0;
        }
#endif
        return 0;
    }

    return -1;
}
static OCL_MEMORY_TYPE g_buffer_type;
static int g_dma_heap_fd = -1;
static int dma_alloc(uint size){
    int ret;
    struct dma_heap_allocation_data heap_data;

    heap_data.len = (((size) + 4095) & ~4095);
    heap_data.fd_flags = O_RDWR | O_CLOEXEC;
    heap_data.heap_flags = 0;
    heap_data.fd = 0;

    if(g_dma_heap_fd < 0) {
        printf ("dma heap fd is invalid \n");
        return -1;
    }
    ret = ioctl(g_dma_heap_fd, DMA_HEAP_IOCTL_ALLOC, &heap_data);
    if(ret < 0){
        printf("DMA_HEAP_IOCTL_ALLOC =%lld fail ret=%d\n", (long long)heap_data.len,ret);
        return -1;
    }else
        return (int)heap_data.fd;
}
#if defined(ANDROID)
static void* cpu_malloc(size_t size){
    return malloc(Align(size, 64));
}
#else
static void* cpu_malloc(size_t size){
    return aligned_alloc(64, size);
}
#endif

static OCL_BUFFER g_inBuffer;
static OCL_BUFFER g_outBuffer;
static int prepare_buffer(OCL_HANDLE handle, OCL_PORT port, OCL_BUFFER * buf){

    int ret;
    void * ptr;
    OCL_FORMAT_PLANE_INFO plane_info;
    uint dma_buffer_size = 0;
    if(!handle || !buf)
        return -1;

    memset(buf, 0, sizeof(OCL_BUFFER));
    memset(&plane_info, 0, sizeof(OCL_FORMAT_PLANE_INFO));

    buf->mem_type = g_buffer_type;

    if(port == OCL_PORT_TYPE_INPUT)
        plane_info.ocl_format = &g_input_format;
    else
        plane_info.ocl_format = &g_output_format;

    ret = OCL_GetParam(handle, OCL_PARAM_INDEX_FORMAT_PLANE_INFO, &plane_info);
    if(ret)
        return ret;

    buf->plane_num = plane_info.plane_num;

    //uv_offset got from amphion vpu is not equal to plane size when file is interlace
    //need special handle for deinterlace
    if (port == OCL_PORT_TYPE_INPUT && g_input_format.interlace
        && g_input_format.format == OCL_FORMAT_NV12_TILED
        && g_input_format.stride == 2048 && g_input_format.height == 1536) {
        plane_info.plane_size[0] = 2621440;
        plane_info.plane_size[1] = 1572864;
    }

    if(buf->mem_type == OCL_MEM_TYPE_CPU){
        for(int i = 0; i < buf->plane_num; i++){
            buf->planes[i].size = plane_info.plane_size[i];
            ptr = cpu_malloc(buf->planes[i].size);
            buf->planes[i].vaddr = (long long)ptr;
            //printf("prepare_buffer port=%d size[%d]=%d\n", port, i, buf->planes[i].size);
        }

    }else if(buf->mem_type == OCL_MEM_TYPE_DEVICE){

        int fd = -1;
        for(int i = 0; i < buf->plane_num; i++){
            dma_buffer_size += plane_info.plane_size[i];
        }

        fd = dma_alloc(dma_buffer_size);
        if(fd < 0){
            printf("prepare_buffer dma_alloc failed g_dma_heap_fd=%d dma_buffer_size=%d \n", g_dma_heap_fd, dma_buffer_size);
            return -1;
        }

        buf->planes[0].fd = fd;
        buf->planes[0].size = plane_info.plane_size[0];

        //only mmap whole buffer
        buf->planes[0].vaddr = (long long)mmap(NULL, dma_buffer_size, 
            PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);

        if(buf->plane_num > 1){
            buf->planes[1].fd = fd;
            buf->planes[1].offset = plane_info.plane_size[0];
            buf->planes[1].size = plane_info.plane_size[1];
            buf->planes[1].vaddr = buf->planes[0].vaddr + buf->planes[1].offset;
        }

        if(buf->plane_num > 2){
            buf->planes[2].fd = fd;
            buf->planes[2].offset = buf->planes[1].offset + buf->planes[1].size;
            buf->planes[2].size = plane_info.plane_size[2];
            buf->planes[2].vaddr = buf->planes[0].vaddr + buf->planes[2].offset;
        }
        //printf("prepare_buffer port=%d plane_num=%d, dma fd=%d,size=%d,%d,%d\n",
        //    port, buf->plane_num, buf->planes[0].fd, buf->planes[0].size, buf->planes[1].size, buf->planes[2].size);

    }

    return 0;
}
static int free_buffer(OCL_BUFFER * buf){
    if(!buf)
        return -1;

    if(buf->mem_type == OCL_MEM_TYPE_CPU){

        for(int i = 0; i < buf->plane_num; i++){
            if(buf->planes[i].vaddr != 0){
                free((void *)buf->planes[i].vaddr);
            }
        }

    }else if(buf->mem_type == OCL_MEM_TYPE_DEVICE){

        munmap((void*)(uintptr_t)buf->planes[0].vaddr, buf->planes[0].size + buf->planes[1].size + buf->planes[2].size);
        if(buf->planes[0].fd > 0)
            close(buf->planes[0].fd);
        buf->planes[0].fd = -1;
    }

    return 0;
}
static int read_to_inputbuffer(FILE * pfile){

    int ret;
    if(!pfile)
        return -1;

    for(int i = 0; i < g_inBuffer.plane_num; i++){
        ret = fread((void*)g_inBuffer.planes[i].vaddr, 1, g_inBuffer.planes[i].size, pfile);
        if(ret == 0){
            return -1;
        }

        if(ret != g_inBuffer.planes[i].size){
            printf("read_to_inputbuffer err i=%d, read %d/%d \n", i, ret, g_inBuffer.planes[i].size);
            return -1;
        }
    }

    return 0;
}
static int write_from_outputbuffer(FILE * pfile){

    int ret;
    if(!pfile)
        return -1;

    for(int i = 0; i < g_outBuffer.plane_num; i++){
         if(g_outBuffer.planes[i].vaddr != 0){
            ret = fwrite((void*)g_outBuffer.planes[i].vaddr, 1, g_outBuffer.planes[i].size, pfile);
            if(ret != g_outBuffer.planes[i].size){
                printf("write_from_outputbuffer err i=%d, write %d/%d \n", i, ret, g_outBuffer.planes[i].size);
                return -1;
            }
        }
    }

    return 0;
}
typedef struct{
    unsigned char r;
    unsigned char g;
    unsigned char b;
}RGB;
static const RGB RGB_TABLE[]={
    {255,255,255},//while
    {255,255,0},//yellow
    {0,255,255},//cyan
    {0,255,0},//green
    {255,0,255},//magenta
    {255,0,0},//red
    {0,0,255},//blue
};
typedef struct{
    unsigned char y;
    unsigned char u;
    unsigned char v;
}YUV;
static const YUV YUV_TABLE[]={
    {235,128,128},//while
    {210,16,146},//yellow
    {170,166,16},//cyan
    {145,54,34},//green
    {106,202,222},//magenta
    {81,90,240},//red
    {41,240,110},//blue
};
static int check_rgb(RGB * rgb){
    int ret = 0;
    if(!rgb)
        return -1;
    for(int i = 0; i < 7; i++){
        if(!(rgb[i].r <= RGB_TABLE[i].r + 1 && rgb[i].r >= (RGB_TABLE[i].r > 0? RGB_TABLE[i].r - 1: 0))){
            ret = -1;
            printf("check_rgb fail i=%d r=%d,RGB_TABLE=%d\n", i, rgb[i].r, RGB_TABLE[i].r);
            break;
        }
        if(!(rgb[i].g <= RGB_TABLE[i].g + 1 && rgb[i].g >= (RGB_TABLE[i].g > 0? RGB_TABLE[i].g - 1: 0))){
            ret = -1;
            printf("check_rgb fail i=%d g=%d,RGB_TABLE=%d\n", i, rgb[i].g, RGB_TABLE[i].g);
            break;
        }
        if(!(rgb[i].b <= RGB_TABLE[i].b + 1 && rgb[i].b >= (RGB_TABLE[i].b > 0? RGB_TABLE[i].b - 1: 0))){
            ret = -1;
            printf("check_rgb fail i=%d b=%d,RGB_TABLE=%d\n", i, rgb[i].b, RGB_TABLE[i].b);
            break;
        }
    }
    printf("check_rgb success\n");
    return ret;
}
static int check_yuv(YUV * yuv){
    int ret = 0;
    if(!yuv)
        return -1;
    
    for(int i = 0; i < 7; i++){
        if(!(yuv[i].y <= YUV_TABLE[i].y + 1 && yuv[i].y >= YUV_TABLE[i].y - 1)){
            ret = -1;
            printf("check_yuv fail i=%d y=%d,YUV_TABLE=%d\n", i, yuv[i].y, YUV_TABLE[i].y);
            break;
        }
        if(!(yuv[i].u <= YUV_TABLE[i].u + 1 && yuv[i].u >= YUV_TABLE[i].u - 1)){
            ret = -1;
            printf("check_yuv fail i=%d u=%d,YUV_TABLE=%d\n", i, yuv[i].u, YUV_TABLE[i].u);
            break;
        }
        if(!(yuv[i].v <= YUV_TABLE[i].v + 1 && yuv[i].v >= YUV_TABLE[i].v - 1)){
            ret = -1;
            printf("check_yuv fail i=%d v=%d,YUV_TABLE=%d\n", i, yuv[i].v, YUV_TABLE[i].v);
            break;
        }
    }
    printf("check_yuv success\n");
    return ret;
}
static int verify_output_buffer(){
    int ret = 0;

    RGB rgb[7];
    YUV yuv[7];

    if(g_input_format.format == OCL_FORMAT_RGBA8888 && OCL_FORMAT_NV12 == g_output_format.format){
        char * input_ptr = (char *)g_inBuffer.planes[0].vaddr;
        char * output_ptr = (char *)g_outBuffer.planes[0].vaddr;
        char * output2_ptr = (char *)g_outBuffer.planes[1].vaddr;
        if(g_output_format.colorspace > OCL_COLORSPACE_BT709)
            return ret;

        int input_offset;
        int output_y_offset;
        int output_uv_offset;

        int tar_offset = 300;//for width 1920
        int src_offset = tar_offset*4;
        for(int i = 0; i < 7; i++){
            input_offset = i* src_offset;
            rgb[i].r = input_ptr[input_offset];
            rgb[i].g = input_ptr[input_offset+1];
            rgb[i].b = input_ptr[input_offset+2];
        }
        for(int i = 0; i < 7; i++){
            output_y_offset = i* tar_offset;
            output_uv_offset = output_y_offset;
            yuv[i].y = output_ptr[output_y_offset];
            yuv[i].u = output2_ptr[output_uv_offset];
            yuv[i].v = output2_ptr[output_uv_offset+1];
        }
        ret = check_rgb(&rgb[0]);
        if(ret)
            return ret;
        ret = check_yuv(&yuv[0]);
        if(ret)
            return ret;

    }else if(g_input_format.format == OCL_FORMAT_NV12 && g_output_format.format == OCL_FORMAT_RGB888){
        char * input_ptr = (char *)g_inBuffer.planes[0].vaddr;
        char * input_ptr2 = (char *)g_inBuffer.planes[1].vaddr;
        char * output_ptr = (char *)g_outBuffer.planes[0].vaddr;

        if(g_input_format.colorspace > OCL_COLORSPACE_BT709)
            return ret;
        int input_y_offset;
        int input_uv_offset;
        int output_offset;

        int src_offset = 300;//for width 1920
        int tar_offset = 300 * 3;

        for(int i = 0; i < 7; i++){
            input_y_offset = i* src_offset;
            input_uv_offset = i* src_offset;

            yuv[i].y = input_ptr[input_y_offset];
            yuv[i].u = input_ptr2[input_uv_offset];
            yuv[i].v = input_ptr2[input_uv_offset+1];
        }
        for(int i = 0; i < 7; i++){
            output_offset = i* tar_offset;
            rgb[i].r = output_ptr[output_offset];
            rgb[i].g = output_ptr[output_offset+1];
            rgb[i].b = output_ptr[output_offset+2];
        }
        ret = check_rgb(&rgb[0]);
        if(ret)
            return ret;
        ret = check_yuv(&yuv[0]);
        if(ret)
            return ret;
    }
    return ret;
}

void usage(char *app)
{
    printf("%s test program.\n", app);
    printf("Usage: %s [-h] [-w width] [-g height] [-i input_file] [-s input_format] [-o output_file] [-d output_format]\n", app);
    printf("\t-h\t  Print this message\n");
    printf("\t-i\t  Input file\n");
    printf("\t-s\t  input format\n");
    printf("\t\t\t  1:RGBA,12:NV12, 13:NV12_TILE, 16:NV12_TILE_10bit, 17:YUYV\n");
    printf("\t-d\t  output format\n");
    printf("\t\t\t  12:NV12,3:RGB888\n");
    printf("\t-o\t  output to output_file\n");
    printf("\t-w\t  input width\n");
    printf("\t-g\t  intput height\n");
    printf("\t-t\t  input stride\n");
    printf("\t-x\t  output width\n");
    printf("\t-y\t  output height\n");
    printf("\t-z\t  output stride\n");
    printf("\t-b\t  buffer type: 0:cpu, other:dma\n");
    printf("\t-v\t  pre build index: 0-15\n");
    printf("\t  \t  ex:  ocl_converter_test -i 1080p.rgb -s 1 -d 12 -o 1080p-out.nv12 -w 1920 -g 1080 -t 1920 -x 1920 -y 1080 -z 1920\n");
}
extern char *optarg;

int probe_warp_header (FILE *fp, uint32_t file_size, OCL_WARP_PARAM *warp_param)
{
    uint8_t *pbuf = NULL;
    uint32_t header_size = 0;
    uint8_t file_version = 0;
    uint32_t width,height;
    uint32_t data_size = 0;
    int ret = -1;

    #define WARP_HEADER_WIDTH           4
    #define WARP_FILE_VERSION_WIDTH     1
    #define WARP_ALOGITHMS_OFFSET       5
    #define WARP_WIDTH_OFFSET           8
    #define WARP_HEIGHT_OFFSET          12
    #define WARP_ARB_START_X_OFFSET     16
    #define WARP_ARB_START_Y_OFFSET     20
    #define WARP_ARB_DELTA_XX_OFFSET    24
    #define WARP_ARB_DELTA_XY_OFFSET    28
    #define WARP_ARB_DELTA_YX_OFFSET    32
    #define WARP_ARB_DELTA_YY_OFFSET    36
    #define WARP_VERSION_1_HEADER_SZIE  40

    if (!fp || !file_size || !warp_param ||
        file_size < WARP_HEADER_WIDTH) {
        goto exit;
    }

    /* Check header size */
    if (fread(&header_size, 1, WARP_HEADER_WIDTH,
        fp) != WARP_HEADER_WIDTH) {
        printf("Can't read header size");
        goto exit;
    }

    if (!header_size || file_size < header_size) {
        goto exit;
    }

    if (fread(&file_version, 1, WARP_FILE_VERSION_WIDTH,
        fp) != WARP_FILE_VERSION_WIDTH) {
        printf("Can't read file format version");
        goto exit;
    } else {
        if (file_version == 1) {
            /* The header size is fixed for file version 1 */
            if (header_size != WARP_VERSION_1_HEADER_SZIE) {
                goto exit;
            }
        } else {
            if (header_size < WARP_VERSION_1_HEADER_SZIE) {
                goto exit;
            }
        }
    }

    pbuf = (uint8_t*)cpu_malloc(header_size);
    if (fread(pbuf + WARP_ALOGITHMS_OFFSET, 1,
        header_size - WARP_ALOGITHMS_OFFSET, fp) !=
        header_size - WARP_ALOGITHMS_OFFSET) {
        printf ("Can't read header data");
        goto done;
    }

    #define WARP_PNT_32BPP 1
    if (pbuf[WARP_ALOGITHMS_OFFSET] == WARP_PNT_32BPP) {
        /* Check file integrity */
        width = *((uint32_t*)(pbuf + WARP_WIDTH_OFFSET));
        height = *((uint32_t*)(pbuf + WARP_HEIGHT_OFFSET));
        data_size = width * height * 32 / 8;
        if ((data_size + header_size) != file_size) {
            printf ("Invalid header data");
            goto done;
        }
        warp_param->enable = 1;
        warp_param->map = OCL_WARP_MAP_PNT;
        warp_param->width  = width;
        warp_param->height = height;
        warp_param->buf.mem_type = g_buffer_type;
        warp_param->buf.plane_num = 1;
        warp_param->buf.planes[0].size = file_size - header_size;
        warp_param->buf.planes[0].paddr = 0;
        warp_param->buf.planes[0].vaddr = 0;
        warp_param->buf.planes[0].fd = -1;
        warp_param->buf.planes[0].offset = 0;
        ret = 0;
    } else {
        printf ("Invalid algorithms type");
        goto done;
    }

done:
  if (pbuf)
    free(pbuf);

exit:
  if (ret == 0) {
    ;//printf("Get header data \n");
  } else {
    printf("No header size info \n");
    warp_param->buf.planes[0].size = file_size;
  }

  return ret;
}

int read_warp_cooordinates_file (const char* file_name, OCL_WARP_PARAM *warp_param)
{
    FILE *fp;
    int ret = 0;
    uint32_t size = 0;
    uint32_t aligned_size = 0;
    int fd = -1;
    bool use_dma = false;

    if (!file_name || !warp_param)
        return -1;

    do {
        fp = fopen (file_name, "rb");
        if (!fp) {
            ret = -1;
            printf("Can't open file, file name: %s", file_name);
            break;
        }

        ret = fseek(fp, 0, SEEK_END);
        if (ret) {
            break;
        }

        size = ftell(fp);
        if (size == 0) {
            ret = -1;
            break;
        }

        ret = fseek(fp, 0, SEEK_SET);
        if (ret) {
            break;
        }

        /* Probe header data*/
        if (probe_warp_header (fp, size, warp_param)) {
            ret = fseek(fp, 0, SEEK_SET);
            if (ret) {
                break;
            }
        }

        if(warp_param->buf.mem_type == OCL_MEM_TYPE_DEVICE)
            use_dma = true;

        size = warp_param->buf.planes[0].size;
        aligned_size = (size + 4095) & ~4095;

        if(!use_dma){

            void *ptr = cpu_malloc(aligned_size);
            if(!ptr){
                printf("read warp cooordinate file: aligned_alloc failed, size: %d \n", size);
                ret = -1;
                break;
            }

            warp_param->buf.planes[0].size = aligned_size;
            warp_param->buf.planes[0].vaddr = (long long)ptr;
        }else{

            fd = dma_alloc(aligned_size);
            if(fd < 0){
                printf("read warp cooordinate file: dma_alloc failed, size: %d \n", size);
                ret = -1;
                break;
            }

            warp_param->buf.planes[0].fd = fd;
            warp_param->buf.planes[0].size = aligned_size;
            warp_param->buf.planes[0].vaddr = (long long)mmap(NULL, warp_param->buf.planes[0].size,
                PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        }

        if(fread((void*)warp_param->buf.planes[0].vaddr, 1, size, fp) != size) {
            ret = -1;
            break;
        } else {
            ret = 0;
        }
    } while (0);

    if (fp)
        fclose(fp);

    if (ret) {
        if (warp_param->buf.planes[0].vaddr){
            if(use_dma)
                munmap((void*)warp_param->buf.planes[0].vaddr, warp_param->buf.planes[0].size);
            else
                free((void*)warp_param->buf.planes[0].vaddr);
        }

        if (warp_param->buf.planes[0].fd >= 0)
            close(warp_param->buf.planes[0].fd);

        printf ("read file failed: %s", file_name);
        warp_param->buf.planes[0].size = 0;
        return ret;
    }

    return ret;
}

//compare the output buffer against a reference (golden) file.
//tolerance is +-2 per byte (per pixel component).
//return: 0 = match; -1 = skip; 1 = errors.
#define REF_TOLERANCE 2
static int compare_with_ref(void){
    FILE *pref;
    int mismatch = 0;
    long total = 0;

    //if the reference folder does not exist, skip comparison silently.
    if(access(g_ref_folder, F_OK) != 0){
        return -1;
    }

    //if the specific N.yuv reference file does not exist, skip this case.
    pref = fopen(g_ref_name, "rb");
    if(!pref){
        return -1;
    }

    for(int i = 0; i < g_outBuffer.plane_num; i++){
        unsigned char *out_ptr = (unsigned char *)g_outBuffer.planes[i].vaddr;
        int size = g_outBuffer.planes[i].size;

        if(out_ptr == 0 || size <= 0)
            continue;

        for(int j = 0; j < size; j++){
            int ref_byte = fgetc(pref);
            if(ref_byte == EOF){
                printf("compare_with_ref: ref file %s shorter than output (at plane %d offset %d)\n",
                    g_ref_name, i, j);
                fclose(pref);
                return 1;
            }

            int diff = (int)out_ptr[j] - ref_byte;
            if(diff < 0)
                diff = -diff;

            if(diff > REF_TOLERANCE){
                if(mismatch < 10){
                    printf("compare_with_ref fail %s plane=%d offset=%d out=%d ref=%d diff=%d\n",
                        g_ref_name, i, j, out_ptr[j], ref_byte, diff);
                }
                mismatch++;
            }
            total++;
        }
    }

    //make sure the reference file has no extra trailing data.
    if(fgetc(pref) != EOF){
        printf("compare_with_ref: ref file %s longer than output\n", g_ref_name);
        fclose(pref);
        return 1;
    }

    fclose(pref);

    if(mismatch){
        printf("compare_with_ref %s FAIL, mismatch=%d/%ld (tolerance +-%d)\n",
            g_ref_name, mismatch, total, REF_TOLERANCE);
        return 1;
    }

    //printf("compare_with_ref %s success (tolerance +-%d, %ld bytes)\n",
    //    g_ref_name, REF_TOLERANCE, total);
    return 0;
}

static int run_test(int index)
{

    int ret = 0;
    OCL_HANDLE handle;
    OCL_RUN_TIME time;
    bool ref_matched = false;

    printf("run_test index=%d begin\n", index);

    if(index >= 0){
        ret = get_param(index);
        if(ret){
            printf("get_param fail \n");
            return ret;
        }
    }

    //enable if you want to print format
    #if 0
    printf("open library %s \n", OCL_QueryVersion());
    {
        int num;
        OCL_PIXEL_FORMAT *fmt_ptr;
        
        ret = OCL_QuerySupportFormat(OCL_PORT_TYPE_INPUT, &num, &fmt_ptr);
        if(OCL_SUCCESS == ret){
            for(int i = 0; i < num; ++i){
                printf("OCL_QuerySupportFormat input i=%d,fmt=%d \n", i, fmt_ptr[i]);
            }
        }
        
        ret = OCL_QuerySupportFormat(OCL_PORT_TYPE_OUTPUT, &num, &fmt_ptr);
        if(OCL_SUCCESS == ret){
            for(int i = 0; i < num; ++i){
                printf("OCL_QuerySupportFormat output i=%d,fmt=%d \n", i, fmt_ptr[i]);
            }
        }
    }
    #endif
    OCL_ALIGN_INFO align_info;
    ret = OCL_QueryAlignmentInfo(index < 22 ? OCL_ALIGN_FLAG_DEFAULT : OCL_ALIGN_FLAG_DOWNSCALE , &align_info);
    if(OCL_SUCCESS == ret){
        //update width & height
        g_output_format.width = Align(g_output_format.right - g_output_format.left, align_info.width_align);
        g_output_format.height = Align(g_output_format.bottom - g_output_format.top, align_info.height_align);
        g_output_format.stride = g_output_format.right;
        g_output_format.sliceheight = g_output_format.bottom;
        //printf("get align info w=%d,h=%d,size=%d output size=%d,%d\n",
        // align_info.width_align, align_info.height_align, align_info.size_align, g_output_format.stride, g_output_format.sliceheight);
    }

    do{

        //open library
        ret = OCL_Open(OCL_OPEN_FLAG_PROFILE, &handle);

        if(ret){
            printf("OCL_Open failed \n");
            break;
        }

        ret = prepare_buffer(handle, OCL_PORT_TYPE_INPUT, &g_inBuffer);

        ret |= prepare_buffer(handle, OCL_PORT_TYPE_OUTPUT, &g_outBuffer);

        if(ret){
            printf("prepare_buffer fail \n");
            break;
        }

#ifdef OCL_VENDOR_ARM
        if (g_warp_param.enable) {
            ret = read_warp_cooordinates_file (g_input_warp_name, &g_warp_param);
            if (ret) {
                printf ("failed to read warp file \n");
                break;
            } else {
                OCL_SetParam(handle, OCL_PARAM_INDEX_WARP_PARAM, &g_warp_param);
                //printf("enable warp function \n");
            }
        }
#endif
        ret = OCL_SetParam(handle, OCL_PARAM_INDEX_INPUT_FORMAT, &g_input_format);
        if(ret){
            printf("OCL_SetParam OCL_PARAM_INDEX_INPUT_FORMAT failed ret=%d\n",ret);
            break;
        }

        ret = OCL_SetParam(handle, OCL_PARAM_INDEX_OUTPUT_FORMAT, &g_output_format);
        if(ret){
            printf("OCL_SetParam OCL_PARAM_INDEX_OUTPUT_FORMAT failed ret=%d\n",ret);
            break;
        }

        /* Check whether the conversion is supported or not */
        OCL_OPCODE_TYPE opcode = OCL_OPCODE_CSC;
#ifdef OCL_VENDOR_ARM
        if (g_warp_param.enable) {
            opcode = OCL_OPCODE_WARP;
        }
#endif
        ret = OCL_CheckConversion(opcode, &g_input_format, &g_output_format);
        if (ret) {
            printf("The conversion is not supported, ret=%d\n", ret);
            break;
        }

        //read from file
        FILE * pfile = fopen(g_input_name, "rb");
        FILE * pfile2 = fopen(g_output_name, "wb");
        int num = 0;

        do{
            int ret2 = read_to_inputbuffer(pfile);
            if(ret2){
                break;
            }

            ret = OCL_Convert(handle, &g_inBuffer, &g_outBuffer);
            if(ret){
                printf("OCL_Convert failed\n");
                break;
            }

            if(num == 0){
                if(!strcmp(g_output_name, "5.yuv") || !strcmp(g_output_name, "12.yuv")){
                    ret = verify_output_buffer();
                    if(ret){
                        printf("verify_output_buffer failed\n");
                        break;
                    }
                }
            }

            ret |= write_from_outputbuffer(pfile2);
            if(ret){
                printf("write_from_outputbuffer fail ret=%d\n",ret);
                break;
            }

            //verify output against reference (golden) file on the first frame.
            //if the reference folder/file is missing, comparison is skipped.
            if(num == 0){
                ret = compare_with_ref();
                if (ret == 0) {
                    ref_matched = true;
                } else if(ret < 0){
                    ref_matched = false;
                } else {
                    printf("compare_with_ref failed\n");
                    break;
                }
            }

            num ++;
        }while(true);

        if(pfile)
            fclose(pfile);
        if(pfile2)
            fclose(pfile2);

        if(ret && num == 0)
            break;

        ret = OCL_GetParam(handle, OCL_PARAM_INDEX_RUN_TIME, &time);
        if(ret){
            printf("OCL_GetParam OCL_PARAM_INDEX_RUN_TIME fail\n");
            break;
        }

        if (ref_matched)
            printf("run_test index=%d frames=%d, average run_time=%d, kernel_time=%d us \n",index, num, time.run_time, time.kernel_time);
        else
            printf("run_test index=%d frames=%d, average run_time=%d, kernel_time=%d us, no reference\n",index, num, time.run_time, time.kernel_time);

    }while(0);
    
    free_buffer(&g_inBuffer);
    free_buffer(&g_outBuffer);
#ifdef OCL_VENDOR_ARM
    if (g_warp_param.enable) {
        free_buffer (&g_warp_param.buf);
    }
#endif
    OCL_Close(handle);

    printf("run_test index=%d ret=%d\n",index,ret);
    return ret;
}
int main(int argc, char** argv){
    int rt = 0;
    int ret = 0;
    int final_ret = 0;
    int index = -1;
    int total_case = (int)(sizeof(test_param_table)/sizeof(test_param));

    if (argc < 3) {
        usage(argv[0]);
        return 0;
    }
    g_buffer_type = OCL_MEM_TYPE_DEVICE;
    memset(&g_input_format, 0, sizeof(OCL_FORMAT));
    memset(&g_output_format, 0, sizeof(OCL_FORMAT));

    while ((rt = getopt(argc, argv, "i:s:o:d:w:g:t:m:n:x:y:z:b:v:r:c:h")) >= 0) {
        switch (rt) {
        case 'h':
            usage(argv[0]);
            return 0;
        case 'i':
            memset(g_input_name, 0, MAX_FILE_LEN);
            if (strlen(optarg) >= MAX_FILE_LEN) {
                printf("input file name too long to process: %s \n", optarg);
                return 0;
            }
            strncpy(g_input_name, (char *)optarg, MAX_FILE_LEN);
            break;
        case 's':
            g_input_format.format = (OCL_PIXEL_FORMAT)atoi(optarg);
            break;
        case 'd':
            g_output_format.format = (OCL_PIXEL_FORMAT)atoi(optarg);
            break;
        case 'w':
            g_input_format.width = atoi(optarg);
            break;
        case 'g':
            g_input_format.height = atoi(optarg);
            g_input_format.sliceheight = g_input_format.height;
            break;
        case 't':
            g_input_format.stride = atoi(optarg);
            break;
        case 'x':
             g_output_format.width = atoi(optarg);
            break;
        case 'y':
             g_output_format.height = atoi(optarg);
            break;
        case 'z':
             g_output_format.stride = atoi(optarg);
             g_output_format.sliceheight = g_output_format.height;
            break;
        case 'o':
            memset(g_output_name, 0, MAX_FILE_LEN);
            if (strlen(optarg) >= MAX_FILE_LEN) {
                printf("output file name too long to process: %s \n", optarg);
                return 0;
            }
            strncpy(g_output_name, (char *)optarg, MAX_FILE_LEN);
            break;
        case 'b':
            g_buffer_type = atoi(optarg);
            if(g_buffer_type > 0)
                g_buffer_type = 2;
            break;
        case 'v':
            index = atoi(optarg);;
            break;
        case 'r':
            g_output_format.range = atoi(optarg);
            break;
        case 'c':
            g_output_format.colorspace = atoi(optarg);
            break;
        default:
            usage(argv[0]);
            return 0;
        }
        if(index >= 0){
            break;
        }
    }

    printf("run g_buffer_type %d index=%d\n",g_buffer_type,index);

    if(g_buffer_type == OCL_MEM_TYPE_DEVICE && g_dma_heap_fd < 0){
        g_dma_heap_fd = open(DMA_HEAP_NAME, O_RDWR);
        if(g_dma_heap_fd < 0){
            printf("dma buffer not supported !\n");
            return -1;
        }
    }

    if(index < total_case){
        ret = run_test(index);
        if(ret)
            final_ret ++;
    }else{
        for(index = 0; index < total_case; index ++){
            ret = run_test(index);
            if(ret){
                final_ret ++;
            }
        }
    }

    if(final_ret == 0)
        printf("opencl test success\n");
    else
        printf("opencl test fail final_ret=%d\n", final_ret);

    if(g_dma_heap_fd >= 0)
        close(g_dma_heap_fd);
    return ret;
}
