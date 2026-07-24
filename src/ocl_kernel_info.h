/**
 *  Copyright 2025-2026 NXP
 *
 * SPDX-License-Identifier: BSD-3-Clause
 *
**/
#ifndef OCL_KERNEL_INFO_H
#define OCL_KERNEL_INFO_H

#include "imx_opencl_converter.h"
#include <stdbool.h>

/* range_color values for NeedConvertYUVRange / ConvertYUVRange */
#define YUV_RANGE_NO_CONVERT        0
#define YUV_RANGE_FULL_TO_LIMITED   1
#define YUV_RANGE_LIMITED_TO_FULL   2

enum {
    NV12TILE_TO_NV12_INDEX = 0,
    NV15TILE_TO_NV12_INDEX,
    YUV_TO_RGB_INDEX,
    RGB_TO_YUV_INDEX,
    YUV_TO_YUV_INDEX,
    RGBA_TO_RGB_INDEX,
    BGR_TO_RGB_INDEX,
    SBGGR10_TO_RGB_INDEX,
    NV12_TO_NV12_INDEX,//copy
    YUYV_COPY_INDEX,//copy
    NV16_COPY_INDEX,//copy

    YUV_TO_RGB_SCALE_INDEX,//for scale index 18
    RGB_TO_RGB_SCALE_INDEX,//for scale index 19
    YUYV_TO_YUYV_SCALE2_INDEX,
    YUV_TO_YUV_SCALE_INDEX,//for scale index 21
    RGB_TO_YUV_SCALE_INDEX,//for scale index 22
    RGB_WARP_INDEX,
    NV12_TO_NV12_WARP_INDEX,
    YUYV_TO_YUYV_WARP_INDEX,
    RGB_SCALE_WARP_INDEX,
    NV12_TO_RGB_SCALE_WARP_INDEX,
    YUYV_TO_RGB_SCALE_WARP_INDEX,
    TEST_INDEX,
    SCALE_KERNEL_BEGIN_INDEX = YUV_TO_RGB_SCALE_INDEX,
    SCALE_KERNEL_END_INDEX = RGB_TO_YUV_SCALE_INDEX,

};

#define OCL_IS_WARP_KERNEL(k)  (k >= RGB_WARP_INDEX && k <= YUYV_TO_RGB_SCALE_WARP_INDEX)

//suppose length is 128 for one line in kernel
#define MAX_STRUCT  (12*80)
#define MAX_HEADER  (256*128)
#define MAX_FUNC  (10*128)
#define MAX_BODY   (256*128)
#define MAX_ALL   (MAX_STRUCT + MAX_HEADER + MAX_FUNC + MAX_BODY)

typedef struct{
	int width;//right-left
	int height;
	int left;
	int right;
	int top;
	int bottom;
	int stride;
}BufInfo;

typedef struct{
    int state;
    int kernel_index;

    char * header_struct;//macro
    char * header;//function
    char * func;
    char * body;
    char * all;
    int read_column;//num of read source pixels
    int read_row;//num of read source rows
    int deinterlace;
    int range_color;
    int rotate;
    OCL_PIXEL_FORMAT in_fmt;
    OCL_PIXEL_FORMAT out_fmt;
    int in_bytes;//input bytes for one pixel
    int out_bytes;//output bytes for one pixel
    bool csc;
    bool yuv_to_rgb;
    bool rgb_to_yuv;
    bool scale;//scale with 4 input pixels, dst format is RGB
    bool scale2;//scale with 8 input pixels, dst format is YUV
    bool swap_in_uv;
    BufInfo src_info;
    BufInfo dst_info;
    OCL_METHOD ocl_method;
    unsigned int padding_value;
}ImxOclKernelInfo;

OCL_RESULT PrepareKernelInfo(ImxOclKernelInfo* info);
OCL_RESULT GenerateKernelInfo(int index, ImxOclKernelInfo* info);
OCL_RESULT ReleaseKernelInfo(ImxOclKernelInfo* info);

OCL_RESULT AddBufferInfoMacro(ImxOclKernelInfo* info, char * out);
OCL_RESULT AddGetSrcCoordinateFunc(ImxOclKernelInfo* info, char * out);
OCL_RESULT CallGetRotateSrcCoordinateFunc(char * out);

OCL_RESULT AddWorkgroupIndex(ImxOclKernelInfo* info, char * out);
OCL_RESULT UpdateIndexCrop(char * out);
OCL_RESULT AddInvisiblePixel(ImxOclKernelInfo* info, char * out);
OCL_RESULT AddOclMethod(ImxOclKernelInfo* info, char * out);

OCL_RESULT LoadYUV2RGBMatrix(int range_color, char * out);
OCL_RESULT LoadRGB2YUVMatrix(int range_color, char * out);
OCL_RESULT GetRotateSrcCoordinate(int rotate, char * out);

OCL_RESULT SetupGetScaleDataFunc(int range_color, bool yuv_to_rgb, bool rgb_to_yuv, char * out);
OCL_RESULT SetupKernelFunc(int in_plane_num, int out_plane_num, char * out);

OCL_RESULT GetSrcDataIndex(OCL_PIXEL_FORMAT in_fmt, int in_plane_num, int cnt, bool deinterlace, char * out);
OCL_RESULT GetDstDataIndex(OCL_PIXEL_FORMAT out_fmt, int out_plane_num, int row, int out_bytes, char * out);
OCL_RESULT GetDstDataIndexNoCrop(OCL_PIXEL_FORMAT out_fmt, int out_plane_num, int row, int out_bytes, char * out);
OCL_RESULT LoadSrcDataYUVScale(OCL_PIXEL_FORMAT in_fmt, int in_plane_num, int cnt, bool swap_uv, char * out);
OCL_RESULT LoadSrcDataRGBScale(OCL_PIXEL_FORMAT in_fmt, int in_bytes, int cnt, char * out);
OCL_RESULT LoadSrcDataRGB(OCL_PIXEL_FORMAT in_fmt, int cnt, char * out);
OCL_RESULT LoadSrcDataYUVMultiPlane(OCL_PIXEL_FORMAT in_fmt, OCL_PIXEL_FORMAT out_fmt, int len, char * out);
OCL_RESULT ConvertYUVRange(int range, int len, char * out);
OCL_RESULT StoreDstData(OCL_PIXEL_FORMAT out_fmt, int cnt, char * out);

#endif /* OCL_KERNEL_INFO_H */
