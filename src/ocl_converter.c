/**
 *  Copyright 2023-2026 NXP
 *
 * SPDX-License-Identifier: BSD-3-Clause
 *
**/

//#define LOG_NDEBUG 0
//#define DEBUG
#define LOG_TAG "ocl_convert"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "ocl_converter_internal.h"
#include "ocl_converter_utils.h"

#define SEPARATOR " "

#define BASELINE_SHORT_NAME "OpenCL_Process 1.0.0"

#if defined(__WINCE)
#define OS_NAME "_WINCE"
#elif defined(ANDROID)
#define OS_NAME " ANDROID"
#else
#define OS_NAME ""
#endif

/* user define suffix */
#define VERSION_STR_SUFFIX ""

#ifdef __ANDROID__
#define VERSION_STR \
    (BASELINE_SHORT_NAME OS_NAME \
     SEPARATOR VERSION_STR_SUFFIX)
#else
#define VERSION_STR \
    (BASELINE_SHORT_NAME OS_NAME \
     SEPARATOR VERSION_STR_SUFFIX \
     SEPARATOR "build on" \
     SEPARATOR __DATE__ SEPARATOR __TIME__)
#endif

const char * OCL_QueryVersion(){
    return VERSION_STR;
};

#if defined(ANDROID)
static const char *g_bin_name = "/data/vendor/.opencl-g2d-bin/ocl_converter.bin";
static const char *g_src_name = "/vendor/etc/ocl_converter.cl";
static const char *g_src_name_ext = "/vendor/etc/ocl_converter_ext.cl";
#else
static const char *g_bin_name = "/tmp/ocl_converter.bin";
static const char *g_src_name = "/usr/share/ocl_converter.cl";
static const char *g_src_name_ext = "/usr/share/ocl_converter_ext.cl";
#endif

static const char* g_one_kernel_name = "MAIN";
static const ImxOclKernel kernel_table[] = {
    { TEST_INDEX, "TEST" },
#ifdef OCL_VENDOR_ARM
    { RGB_WARP_INDEX, "RGB_ABSOLUTE_32BPP_WARP_8_PIXEL" },
    { NV12_TO_NV12_WARP_INDEX, "NV12_ABSOLUTE_32BPP_WARP_8_PIXEL" },
    { YUYV_TO_YUYV_WARP_INDEX, "YUYV_ABSOLUTE_32BPP_WARP_4_PIXEL" },
    { RGB_SCALE_WARP_INDEX, "RGB_SCALE_ABSOLUTE_32BPP_WARP" },
    { NV12_TO_RGB_SCALE_WARP_INDEX, "NV12_TO_RGB_SCALE_ABSOLUTE_32BPP_WARP" },
    { YUYV_TO_RGB_SCALE_WARP_INDEX, "YUYV_TO_RGB_SCALE_ABSOLUTE_32BPP_WARP" },
#endif
};

#ifdef OCL_VENDOR_ARM
#define OCL_SIZE_ALIGN 128
#else
#define OCL_SIZE_ALIGN 64
#endif
static const OCL_ALIGN_INFO g_opencl_align_info_map[]={
    {16, 2, OCL_SIZE_ALIGN},//convert kernels
    {4, 2, OCL_SIZE_ALIGN},//downscale kernels
    {128, 2, OCL_SIZE_ALIGN},//dewarp kernels
};

//color coefficients:
/****************************
coefficients                    BT.601  BT.709  BT.2020
Kr : Red channel coefficient    0.299   0.2126  0.2627
Kg : Green channel coefficient  0.587   0.7152  0.678
Kb : Blue channel coefficient   0.114   0.0722  0.0593

when (0.0 <= [Y,R,G,B] <= 1.0) ; (-1.0 <= [U,V] <= 1.0) and Kr + Kg + Kb = 1.
the foluma is:
Y = Kr*R + Kg*G + Kb*B
U = (B-Y)/(1-Kb) = - R * Kr/(1-Kb) - G * Kg/(1-Kb) + B
V = (R-Y)/(1-Kr) = R - G * Kg/(1-Kr) - B * Kb/(1-Kr)

R = Y + V*(1-Kr)
G = Y - U*(1-Kb)*Kb/Kg - V*(1-Kr)*Kr/Kg
B = Y + U*(1-Kb)

for yuv full range
y = Y * 255,  u = U * 127.5 + 128, v = V*127.5 + 128

for yuv limited range(y[16,235], u,v[16,240]
y = Y * 219 + 16, u = U *112 + 128, v = V * 112 + 128

for rgb [0,255]
r = R * 255, g = G * 255, b= B * 255

then the final mothod is:
//full range: y[0, 255], uv[0.5, 255.5],128 representing zero
y = Kr * r + Kg * g + Kb * b
u = 128 - r * Kr/(1-Kb) / 2 - g * Kg/(1-Kb) / 2 + b/2
v = 128 + r - g * Kg/(1-Kr)/ 2 - b * Kb/(1-Kr) / 2

//limited range: y[16,235], uv[16,240],128 representing zero
y = 16 + Kr * r * 219/255 + Kg * g * 219/255+ Kb * b * 219/255
u = 128 - r * Kr/(1-Kb) * 112 / 255 - g * Kg/(1-Kb) * 112 / 255 + b * 112 / 255
v = 128 + r * 112 / 255 - g * Kg/(1-Kr) * 112 / 255  - b * Kb/(1-Kr) * 112 / 255


(y - 16 )    (mxtrix[0]  mxtrix[1]   mxtrix[2])   (R)
(u - 128)  = (mxtrix[3]  mxtrix[4]   mxtrix[5]) * (G)
(v - 128)    (mxtrix[6]  mxtrix[7]   mxtrix[8])   (B)
matrix stores in .cl file
***********************/


static const OCL_PIXEL_FORMAT g_opencl_input_format[]={
    OCL_FORMAT_RGBA8888,
    OCL_FORMAT_RGBX8888,
    OCL_FORMAT_BGRA8888,
    OCL_FORMAT_BGRX8888,
    OCL_FORMAT_GBRX8888,
    OCL_FORMAT_XRGB8888,
    OCL_FORMAT_XBGR8888,
    OCL_FORMAT_ABGR8888,
    OCL_FORMAT_RGB888,
    OCL_FORMAT_BGR888,
    OCL_FORMAT_GBR888,
    OCL_FORMAT_SBGGR10,
    OCL_FORMAT_I420,//plane 3
    OCL_FORMAT_YV12,//plane 3
    OCL_FORMAT_NV12,//plane 2
    OCL_FORMAT_NV12_TILED,//plane 2
    OCL_FORMAT_NV21,//plane 2
    OCL_FORMAT_NV15_TILED,//plane 2
    OCL_FORMAT_I422,//plane 3
    OCL_FORMAT_I444,//plane 3
    OCL_FORMAT_YUYV,//plane 1
    OCL_FORMAT_UYVY,//plane 1
    OCL_FORMAT_VYUY,//plane 1
    OCL_FORMAT_NV16,//plane 2
    OCL_FORMAT_NV61,//plane 2
};
static const OCL_PIXEL_FORMAT g_opencl_output_format[]={
    OCL_FORMAT_RGBA8888,
    OCL_FORMAT_RGBX8888,
    OCL_FORMAT_BGRA8888,
    OCL_FORMAT_BGRX8888,
    OCL_FORMAT_GBRX8888,
    OCL_FORMAT_XRGB8888,
    OCL_FORMAT_XBGR8888,
    OCL_FORMAT_ABGR8888,
    OCL_FORMAT_RGB888,
    OCL_FORMAT_BGR888,
    OCL_FORMAT_GBR888,
    OCL_FORMAT_RGBP888,//plane 3
    OCL_FORMAT_I420,//plane 3
    OCL_FORMAT_YV12,//plane 3
    OCL_FORMAT_NV12,//plane 2
    OCL_FORMAT_NV21,//plane 2
    OCL_FORMAT_I422,//plane 3
    OCL_FORMAT_I444,//plane 3
    OCL_FORMAT_YUYV,//plane 1
    OCL_FORMAT_UYVY,//plane 1
    OCL_FORMAT_VYUY,//plane 1
    OCL_FORMAT_NV16,//plane 2
    OCL_FORMAT_NV61,//plane 2
};

#ifdef OCL_VENDOR_ARM
static const OCL_PIXEL_FORMAT_GROUP g_opencl_dewarp_map[]={
    {OCL_FORMAT_BGRX8888,   OCL_FORMAT_BGRX8888, OCL_MAP_WARP},
    {OCL_FORMAT_RGBA8888,   OCL_FORMAT_RGBA8888, OCL_MAP_WARP},
    {OCL_FORMAT_RGBX8888,   OCL_FORMAT_RGBX8888, OCL_MAP_WARP},
    {OCL_FORMAT_BGR888,     OCL_FORMAT_BGR888, OCL_MAP_WARP},
    {OCL_FORMAT_RGB888,     OCL_FORMAT_RGB888, OCL_MAP_WARP | OCL_MAP_WARP_DOWNSCALE},
    {OCL_FORMAT_BGRX8888,   OCL_FORMAT_RGB888, OCL_MAP_WARP_DOWNSCALE},
    {OCL_FORMAT_RGBA8888,   OCL_FORMAT_RGB888, OCL_MAP_WARP_DOWNSCALE},
    {OCL_FORMAT_RGBX8888,   OCL_FORMAT_RGB888, OCL_MAP_WARP_DOWNSCALE},
    {OCL_FORMAT_BGR888,     OCL_FORMAT_RGB888, OCL_MAP_WARP_DOWNSCALE},
    {OCL_FORMAT_NV12,       OCL_FORMAT_NV12, OCL_MAP_WARP},
    {OCL_FORMAT_YUYV,       OCL_FORMAT_YUYV, OCL_MAP_WARP},
    {OCL_FORMAT_NV12,       OCL_FORMAT_RGB888, OCL_MAP_WARP_DOWNSCALE},
    {OCL_FORMAT_YUYV,       OCL_FORMAT_RGB888, OCL_MAP_WARP_DOWNSCALE}
};
#endif

static bool isFormatSupported(bool input, OCL_PIXEL_FORMAT format){

    int src_size;
    const OCL_PIXEL_FORMAT * src_ptr;
    if(input){
        src_ptr = &g_opencl_input_format[0];
        src_size = sizeof(g_opencl_input_format)/sizeof(OCL_PIXEL_FORMAT);
    }else{
        src_ptr = &g_opencl_output_format[0];
        src_size = sizeof(g_opencl_output_format)/sizeof(OCL_PIXEL_FORMAT);
    }

    for( int i = 0; i < src_size; i++){
        if (format == src_ptr[i]) {
            return true;
        }
    }
    return false;
}
static int GetKernelIndex(OCL_FORMAT * in_fmt, OCL_FORMAT * out_fmt){

    int out_index = -1;
    int out_index2 = -1;
    if(!in_fmt || !out_fmt)
        return out_index;

    int src_w = in_fmt->right - in_fmt->left;
    int src_h = in_fmt->bottom - in_fmt->top;
    int tar_w = out_fmt->right - out_fmt->left;
    int tar_h = out_fmt->bottom - out_fmt->top;

    switch(in_fmt->format){
        case OCL_FORMAT_RGBA8888:
        case OCL_FORMAT_RGBX8888:
        {
            if(out_fmt->format == OCL_FORMAT_NV12 && out_fmt->colorspace <= OCL_COLORSPACE_BT709)
                out_index = RGBA_TO_NV12_INDEX;
            else if(out_fmt->format == OCL_FORMAT_RGB888) {
                out_index = RGBA_TO_RGB_INDEX;
            }
            break;
        }
        case OCL_FORMAT_NV12:
        {
            if(out_fmt->format == OCL_FORMAT_NV12){
                //if(in_fmt->range != out_fmt->range || in_fmt->interlace > 0)
                out_index = NV12_TO_NV12_INDEX;
            }else if(out_fmt->format == OCL_FORMAT_RGB888){
                if(in_fmt->colorspace <= OCL_COLORSPACE_BT709)
                    out_index = NV12_TO_RGB_INDEX;
            }
            break;
        }
        case OCL_FORMAT_NV12_TILED:
        {
            if(out_fmt->format == OCL_FORMAT_NV12)
                out_index = NV12TILE_TO_NV12_INDEX;
            break;
        }
        case OCL_FORMAT_NV15_TILED:
        {
            if(out_fmt->format == OCL_FORMAT_NV12)
                out_index = NV15TILE_TO_NV12_INDEX;
            break;
        }
        case OCL_FORMAT_YUYV:
        {
            if(out_fmt->format == OCL_FORMAT_RGB888){
                if(in_fmt->colorspace <= OCL_COLORSPACE_BT709)
                    out_index = YUYV_TO_RGB_INDEX;
            }else if(out_fmt->format == OCL_FORMAT_NV12){
                out_index = YUYV_TO_NV12_INDEX;
            }else if(out_fmt->format == OCL_FORMAT_YUYV){
                out_index = YUYV_COPY_INDEX;
            }
            break;
        }
        case OCL_FORMAT_I420:
        {
            if(out_fmt->format == OCL_FORMAT_NV12){
                if(in_fmt->colorspace <= OCL_COLORSPACE_BT709)
                    out_index = I420_TO_NV12_INDEX;

            }else if(out_fmt->format == OCL_FORMAT_RGB888){
                if(in_fmt->colorspace <= OCL_COLORSPACE_BT709)
                    out_index = I420_TO_RGB_INDEX;
            }
            break;
        }
        case OCL_FORMAT_NV16:
        {
            if(out_fmt->format == OCL_FORMAT_NV16){
                out_index = NV16_COPY_INDEX;
            }else if(out_fmt->format == OCL_FORMAT_NV12){
                out_index = NV16_TO_NV12_INDEX;
            }
            break;
        }
        case OCL_FORMAT_BGR888:
        {
            if(out_fmt->format == OCL_FORMAT_NV12 && out_fmt->colorspace <= OCL_COLORSPACE_BT709)
                out_index = BGR_TO_NV12_INDEX;
            else if(out_fmt->format == OCL_FORMAT_RGB888) {
                out_index = BGR_TO_RGB_INDEX;
            }
            break;
        }
        case OCL_FORMAT_SBGGR10:
        {
            if(out_fmt->format == OCL_FORMAT_RGB888){
                out_index = SBGGR10_TO_RGB_INDEX;
            }else if(out_fmt->format == OCL_FORMAT_NV12){
                out_index = SBGGR10_TO_NV12_INDEX;
            }else if(out_fmt->format == OCL_FORMAT_YUYV){
                out_index = SBGGR10_TO_YUYV_INDEX;
            }
            break;
        }
        default:
            break;
    }

    AMSG("GetKernelIndex 1 index=%d\n", out_index);
    if(out_index == NV12TILE_TO_NV12_INDEX || out_index == NV15TILE_TO_NV12_INDEX)
        return out_index;

    //default scale index
    if(isYUVFormat(in_fmt->format)){
        if(isYUVFormat(out_fmt->format))
            out_index2 = YUV_TO_YUV_SCALE_INDEX;
        else
            out_index2 = YUV_TO_RGB_SCALE_INDEX;
    }else if(isRGBFormat(in_fmt->format)){
        if(isYUVFormat(out_fmt->format))
            out_index2 = RGB_TO_YUV_SCALE_INDEX;
        else
            out_index2 = RGB_TO_RGB_SCALE_INDEX;
    }

    if(src_w != tar_w || src_h != tar_h || in_fmt->rotate > 0){
        out_index = out_index2;

        if(in_fmt->format == OCL_FORMAT_YUYV && out_fmt->format == OCL_FORMAT_YUYV &&
            tar_w * 2 == src_w && tar_h * 2 == src_h)
            out_index = YUYV_TO_YUYV_SCALE2_INDEX;
    }

    if (out_index == -1 && out_index2 > 0)
        out_index = out_index2;

    AMSG("GetKernelIndex end index=%d\n", out_index);
    return out_index;
}
static int GetKernelColorAndRangeParam(OCL_FORMAT * fmt){

    //for tar_format, bit 0x1 is range, bit 0x2 is BT709
    int tar_format = 0;

    if(fmt == NULL)
        return tar_format;

    if(fmt->range == OCL_RANGE_FULL)
        tar_format |= 0x1;

    if(fmt->colorspace == OCL_COLORSPACE_BT709)
        tar_format |= 0x2;

    return tar_format;
}
static int NeedConvertYUVRange(OCL_RANGE in_range, OCL_RANGE out_range){
    int range = 0;
    //full to limited
    if(in_range == OCL_RANGE_FULL && out_range != OCL_RANGE_FULL)
        range = 1;
    //limited to full
    else if(out_range == OCL_RANGE_FULL && in_range != OCL_RANGE_FULL)
        range = 2;

    return range;
}
static OCL_RESULT ConfigureBufInfo(OCL_FORMAT * in_fmt, OCL_FORMAT * out_fmt, ImxOclParam * out) {

    if (!in_fmt || !out_fmt || !out)
        return OCL_BAD_PARAM;

    out->src_info.left = in_fmt->left;
    out->src_info.right = in_fmt->right;
    out->src_info.top = in_fmt->top;
    out->src_info.bottom = in_fmt->bottom;

    out->src_info.stride = in_fmt->stride;
    if (out->src_info.stride == 0) {
        if(in_fmt->width > in_fmt->right){
            out->src_info.stride = in_fmt->width;
        }else{
            out->src_info.stride = in_fmt->right;
        }
    }

    if(in_fmt->right > in_fmt->left){
        out->src_info.width = in_fmt->right - in_fmt->left;
    }else{
        out->src_info.width = in_fmt->width;
        out->src_info.right = out->src_info.width;
    }

    if(in_fmt->bottom > in_fmt->top){
        out->src_info.height = in_fmt->bottom - in_fmt->top;
    }else{
        out->src_info.height = in_fmt->height;
        out->src_info.bottom = out->src_info.height;
    }

    //dst
    out->dst_info.left = out_fmt->left;
    out->dst_info.right = out_fmt->right;
    out->dst_info.top = out_fmt->top;
    out->dst_info.bottom = out_fmt->bottom;

    out->dst_info.stride = out_fmt->stride;
    if (out->dst_info.stride == 0) {
        if(out_fmt->width > out_fmt->right){
            out->dst_info.stride = out_fmt->width;
        }else{
            out->dst_info.stride = out_fmt->right;
        }
    }

    /* Apply the width and height of the output buffer
     * which is used to configure global work size to
     * support filling background color outside crop
     * region both for YUV and RGB downscale output
     */
    if (out->kernel_index >= SCALE_KERNEL_BEGIN_INDEX &&
        out->kernel_index <= SCALE_KERNEL_END_INDEX &&
        out->kernel_index != YUYV_TO_YUYV_SCALE2_INDEX) {
        out->dst_info.width = out_fmt->width;
        out->dst_info.height = out_fmt->height;

        /* Check output crop validity */
        if(out_fmt->right <= out_fmt->left){
            out->dst_info.right = out->dst_info.width;
        }

        if(out_fmt->bottom <= out_fmt->top){
            out->dst_info.bottom = out->dst_info.height;
        }
    } else {
        if(out_fmt->right > out_fmt->left){
            out->dst_info.width = out_fmt->right - out_fmt->left;
        }else{
            out->dst_info.width = out_fmt->width;
            out->dst_info.right = out->dst_info.width;
        }

        if(out_fmt->bottom > out_fmt->top){
            out->dst_info.height = out_fmt->bottom - out_fmt->top;
        }else{
            out->dst_info.height = out_fmt->height;
            out->dst_info.bottom = out->dst_info.height;
        }
    }

    return OCL_SUCCESS;
}
static OCL_RESULT PrepareKernelParam(OCL_FORMAT * in_fmt, OCL_FORMAT * out_fmt, ImxOclParam * out){

    int width;
    int height;

    if(!in_fmt || !out_fmt || !out)
        return OCL_BAD_PARAM;

    out->out_fmt = out_fmt->format;
    out->in_fmt = in_fmt->format;

    width = in_fmt->width < out_fmt->width ? in_fmt->width : out_fmt->width;
    height = in_fmt->height < out_fmt->height ? in_fmt->height : out_fmt->height;

    if(out->kernel_index >= NV12TILE_TO_NV12_INDEX && out->kernel_index <= SCALE_KERNEL_END_INDEX){
        if(OCL_SUCCESS != ConfigureBufInfo(in_fmt, out_fmt, out))
            return OCL_BAD_PARAM;

        width = out->dst_info.width;
        height = out->dst_info.height;
    }

    out->src_stride = in_fmt->stride;
    out->dst_stride = out_fmt->stride;
	out->rotate = in_fmt->rotate;
    out->padding_value = out_fmt->padding_value;
    out->in_fmt = in_fmt->format;
    out->out_fmt = out_fmt->format;

    switch(out->kernel_index){
        case NV12TILE_TO_NV12_INDEX:{
            out->width = (width+7)/8;
            out->height = (height+1)/2;
            out->interlace = in_fmt->interlace;
            out->range_color = NeedConvertYUVRange(in_fmt->range, out_fmt->range);
            break;
        }
        case NV15TILE_TO_NV12_INDEX:{
            out->width = (width+3)/4;
            out->height = (height+1)/2;
            break;
        }
        case RGBA_TO_NV12_INDEX:
        case BGR_TO_NV12_INDEX:
        case SBGGR10_TO_NV12_INDEX:
        //convert to NV12 first, then write YUYV data from NV12,
        //so work group is identical with SBGGR10_TO_NV12_INDEX
        case SBGGR10_TO_YUYV_INDEX:
        {
            //8 pixel each time, 4 in first row, 4 in second row
            out->width = (width+3)/4;
            out->height = (height+1)/2;
            out->range_color = GetKernelColorAndRangeParam(out_fmt);
            break;
        }
        case I420_TO_NV12_INDEX:{
            //read 2 lines in one workitem
            out->width = (width+15)/16;
            out->height = (height+1)/2;
            out->interlace = in_fmt->interlace;
            out->range_color = NeedConvertYUVRange(in_fmt->range, out_fmt->range);
            break;
        }
        case YUYV_TO_NV12_INDEX:{
            out->width = (width+7)/8;
            out->height = (height+1)/2;
            out->interlace = in_fmt->interlace;
            out->range_color = NeedConvertYUVRange(in_fmt->range, out_fmt->range);
            break;
        }
        case NV12_TO_RGB_INDEX:
        case I420_TO_RGB_INDEX:
        {
            //8 pixel each time, 4 in first column, 4 in second column
            out->width = (width+3)/4;
            out->height = height/2;
            out->range_color = GetKernelColorAndRangeParam(in_fmt);
            break;
        }
        case YUYV_TO_RGB_INDEX:{
            //read 2 lines in one workitem
            out->width = (width+3)/4;
            out->height = height/2;
            out->range_color = GetKernelColorAndRangeParam(in_fmt);
            break;
        }
        case RGBA_TO_RGB_INDEX:
        case BGR_TO_RGB_INDEX:
        case SBGGR10_TO_RGB_INDEX:
        {
            out->width = (width+3)/4;
            out->height = height/2;
            break;
        }
        case NV12_TO_NV12_INDEX:{
            out->width = (width+15)/16;
            out->height = (height+1)/2;
            out->interlace = in_fmt->interlace;
            out->range_color = NeedConvertYUVRange(in_fmt->range, out_fmt->range);
            break;
        }
        case YUYV_COPY_INDEX:{
            //read 2 lines in one workitem
            out->width = (width+7)/8;
            out->height = (height+1)/2;
            break;
        }
        case NV16_COPY_INDEX:
        case NV16_TO_NV12_INDEX:
        {
            //read 2 lines in one workitem
            out->width = (width+15)/16;
            out->height = (height+1)/2;
            break;
        }
        case YUV_TO_YUV_SCALE_INDEX:
        case YUV_TO_RGB_SCALE_INDEX:
        case RGB_TO_RGB_SCALE_INDEX:
        case RGB_TO_YUV_SCALE_INDEX:
        {
            out->range_color = GetKernelColorAndRangeParam(in_fmt);
            out->width = width;
            out->height = height;
            if(out->kernel_index == YUV_TO_YUV_SCALE_INDEX
                || out->kernel_index == RGB_TO_YUV_SCALE_INDEX){
                out->width = (out->width+1)/2;
            }
            break;
        }
        case YUYV_TO_YUYV_SCALE2_INDEX:{
            //for yuyv to yuyv, 8 pixels with one kernel calls
            out->width = (width+7)/8;
            out->height = height;
            break;
        }
        case RGB_WARP_INDEX:{
            out->width = width/2;
            out->height = height/4;
            out->src_width = in_fmt->width;
            out->src_height = in_fmt->height;
            out->dst_width = out_fmt->width;
            out->dst_height = out_fmt->height;
            break;
        }
        case NV12_TO_NV12_WARP_INDEX:{
            out->width = width/4;
            out->height = height/2;
            out->src_width = in_fmt->width;
            out->src_height = in_fmt->height;
            out->dst_width = out_fmt->width;
            out->dst_height = out_fmt->height;
            break;
        }
        case YUYV_TO_YUYV_WARP_INDEX: {
            out->width = width/2;
            out->height = height/2;
            out->src_width = in_fmt->width;
            out->src_height = in_fmt->height;
            out->dst_width = out_fmt->width;
            out->dst_height = out_fmt->height;
            break;
        }
        case NV12_TO_RGB_SCALE_WARP_INDEX:
        case YUYV_TO_RGB_SCALE_WARP_INDEX: {
            out->warp_info.format = GetKernelColorAndRangeParam(in_fmt);
        }
        __attribute__((fallthrough));
        case RGB_SCALE_WARP_INDEX: {
            out->src_width = in_fmt->width;
            out->src_height = in_fmt->height;
            out->dst_width = out_fmt->width;
            out->dst_height = out_fmt->height;
            ConfigureBufInfo (in_fmt, out_fmt, out);
            out->width = out->dst_info.width;
            out->height = out->dst_info.height;
            break;
        }
        case TEST_INDEX:{
            out->width = width;
            out->height = height;
            break;
        }
        default:
            AMSG("kernel index not supported \n");
            return OCL_BAD_PARAM;
    }

    AMSG("PrepareKernelParam kernel_index=%d w=%d,h=%d,src_stride=%d,tar_stride=%d,interlace=%d,range=%d, dst_info[w=%d,h=%d,l=%d,r=%d,t=%d,b=%d]\n",
        out->kernel_index,out->width, out->height, out->src_stride, out->dst_stride, out->interlace, out->range_color,
        out->dst_info.width, out->dst_info.height, out->dst_info.left, out->dst_info.right, out->dst_info.top, out->dst_info.bottom);

    if(!out->width || !out->height)
        return OCL_BAD_PARAM;

    return OCL_SUCCESS;
}


#define Align(ptr,align)    (((int)(ptr)+(align)-1)/(align)*(align))

static OCL_RESULT CheckFormat(OCL_FORMAT * fmt){
    if(!fmt)
        return OCL_BAD_PARAM;

    if(fmt->stride == 0)
        fmt->stride = fmt->right > fmt->width ? fmt->right : fmt->width;

    fmt->stride = Align(fmt->stride, 2);

    if(fmt->right == 0)
        fmt->right = fmt->stride > fmt->width ? fmt->stride : fmt->width;

    if(fmt->sliceheight == 0)
        fmt->sliceheight = fmt->height > fmt->bottom ? fmt->height : fmt->bottom;

    if(fmt->bottom == 0)
        fmt->bottom = fmt->sliceheight > fmt->height ? fmt->sliceheight : fmt->height;

    return OCL_SUCCESS;
}
static OCL_RESULT CalculateBufSize(OCLInstance * ins, bool input, OCL_FORMAT * fmt){

    int plane_num;
    int i = 0;

    if(!ins || !fmt)
        return OCL_BAD_PARAM;

    if(input){
        plane_num = GetPlaneCount(fmt->format);
        ins->in_plane_num = plane_num;
        for (i = 0; i < plane_num; i++){
            int len = GetPlaneSize(fmt, i);
            ins->in_plane_size[i] = len;
            AMSG("CalculateBufSize in_plane_size[%d]=%d \n", i, len);
        }
    }else{
        plane_num = GetPlaneCount(fmt->format);
        ins->out_plane_num = plane_num;
        for (i = 0; i < plane_num; i++){
            int len = GetPlaneSize(fmt, i);
            ins->out_plane_size[i] = len;
            AMSG("CalculateBufSize out_plane_size[%d]=%d \n", i, len);
        }
    }

    return OCL_SUCCESS;
}
static OCL_RESULT CheckBufferSize(OCLInstance * ins, bool input, OCL_BUFFER* buf){

    int i = 0;
    if(!ins || !buf){
        return OCL_BAD_PARAM;
    }

    if(input){
        if(ins->in_fmt.format == OCL_FORMAT_NV12_TILED || ins->in_fmt.format == OCL_FORMAT_NV15_TILED)
            return OCL_SUCCESS;

        if(buf->plane_num != ins->in_plane_num){
            return OCL_BAD_PARAM;
        }

        for(i = 0; i < buf->plane_num; i++){
            if(buf->planes[i].size < ins->in_plane_size[i]){
                AMSG("CheckBufferSize input error, i=%d buf->planes[i].size=%d,in=%d \n",
                    i, buf->planes[i].size, ins->in_plane_size[i]);
                return OCL_BAD_PARAM;
            }
        }
    }else{

        if(buf->plane_num != ins->out_plane_num)
            return OCL_BAD_PARAM;

        for(i = 0; i < buf->plane_num; i++){
            if(buf->planes[i].size < ins->out_plane_size[i]){
                AMSG("CheckBufferSize output error, i=%d buf->planes[i].size=%d,in=%d \n",
                    i, buf->planes[i].size, ins->out_plane_size[i]);
                return OCL_BAD_PARAM;
            }
        }
    }
    return OCL_SUCCESS;
}
OCL_RESULT OCL_QuerySupportFormat(OCL_PORT port, int * num_of_fmt, OCL_PIXEL_FORMAT ** fmt){

    if(!num_of_fmt || !fmt)
        return OCL_BAD_PARAM;

    if(port == OCL_PORT_TYPE_INPUT){
        *num_of_fmt = sizeof(g_opencl_input_format)/sizeof(OCL_PIXEL_FORMAT);
        *fmt = (OCL_PIXEL_FORMAT *)&g_opencl_input_format[0];
    }else{
        *num_of_fmt = sizeof(g_opencl_output_format)/sizeof(OCL_PIXEL_FORMAT);
        *fmt = (OCL_PIXEL_FORMAT *)&g_opencl_output_format[0];
    }

    return OCL_SUCCESS;
};

OCL_RESULT OCL_QueryAlignmentInfo(OCL_ALIGN_FLAG flag, OCL_ALIGN_INFO * out){

    if(!out)
        return OCL_BAD_PARAM;

    if(flag & OCL_ALIGN_FLAG_DOWNSCALE){
        memcpy(out, &g_opencl_align_info_map[1], sizeof(OCL_ALIGN_INFO));
    }else if(flag & OCL_ALIGN_FLAG_WARP){
        memcpy(out, &g_opencl_align_info_map[2], sizeof(OCL_ALIGN_INFO));
    }else
        memcpy(out, &g_opencl_align_info_map[0], sizeof(OCL_ALIGN_INFO));

    return OCL_SUCCESS;
};
OCL_RESULT OCL_Open(OCL_OPEN_FLAG flag, OCL_HANDLE * handle){

    OCL_RESULT ret = OCL_SUCCESS;
    OCLInstance * ins = NULL;

    ins = malloc(sizeof(OCLInstance));
    if(NULL == ins)
        return OCL_NO_MEMORY;

    memset(ins, 0, sizeof(OCLInstance));

    do{

        ret = CreateOpenCL(&ins->ocl, flag & OCL_OPEN_FLAG_PROFILE, g_bin_name, g_src_name, g_src_name_ext);
        if(ret){
            break;
        }

        ret = CreateKernel(ins->ocl, &kernel_table[0], sizeof(kernel_table)/sizeof(ImxOclKernel));

    }while(0);

    if(ret){
        if(ins->ocl)
            free(ins->ocl);
        if(ins)
            free(ins);
    }else
        *handle = (OCL_HANDLE *)ins;

    AMSG("ProcessInternalOpen ret=%d \n",ret);
    return ret;
}
OCL_RESULT OCL_Close(OCL_HANDLE handle){

    OCLInstance * ins = NULL;
    ImxOcl * ocl = NULL;

    if(!handle)
        return OCL_BAD_PARAM;

    ins = (OCLInstance *)handle;
    ocl = (ImxOcl *)ins->ocl;

    (void)ReleaseOpenCL(ocl);

    free(ins);

    AMSG("OCL_Close \n");
    return OCL_SUCCESS;
}
OCL_RESULT OCL_HandleWarpParam(OCL_WARP_PARAM *warp_param, OCL_FORMAT* src_fmt, OCL_FORMAT* dst_fmt,
    ImxOclParam *in_param, ImxOclParam *out_param, int *out_kernel_index){
    int kernel_index = -1;
    OCL_RESULT ret = OCL_SUCCESS;

    /* Check warp mode */
    if (warp_param->map != OCL_WARP_MAP_PNT) {
        AMSG("invalid warp mode: %d\n", warp_param->map);
        warp_param->enable = false;
        ret = OCL_BAD_PARAM;
        goto done;
    }

    /* Check conversion whether is supported */
    if (OCL_SUCCESS != OCL_CheckConversion (OCL_OPCODE_WARP, src_fmt, dst_fmt)) {
        AMSG("unsupported warp format map, input fmt: %d, output fmt: %d\n",
            src_fmt->format, dst_fmt->format);
        ret = OCL_INVALID_OPS;
        goto done;
    }

    /* Check the input frame parameters which should not exceed the warp map */
    if ((src_fmt->right - src_fmt->left) > warp_param->width
        || (src_fmt->bottom - src_fmt->top) > warp_param->height) {
        AMSG("warp: paramters check error, input frame (%d,%d-%d,%d), warp parameter: width:%d,heigh:%d",
            src_fmt->left, src_fmt->top,
            src_fmt->right, src_fmt->bottom,
            warp_param->width, warp_param->height);
            ret = OCL_INVALID_OPS;
    }

    /* Select kernel index */
    if ((src_fmt->right - src_fmt->left) != (dst_fmt->right - dst_fmt->left)
        || (src_fmt->bottom - src_fmt->top) != (dst_fmt->bottom - dst_fmt->top)){
        if (dst_fmt->format != OCL_FORMAT_RGB888){
            AMSG("warp downscale, unsupported output format: %d\n", dst_fmt->format);
            ret = OCL_INVALID_OPS;
            goto done;
        }

        if (src_fmt->format == OCL_FORMAT_NV12){
            kernel_index = NV12_TO_RGB_SCALE_WARP_INDEX;
        } else if (src_fmt->format == OCL_FORMAT_YUYV){
            kernel_index = YUYV_TO_RGB_SCALE_WARP_INDEX;
        } else {
            kernel_index = RGB_SCALE_WARP_INDEX;
            if (src_fmt->format == OCL_FORMAT_BGRX8888
                || src_fmt->format == OCL_FORMAT_BGR888){
                /* Need swap channel data in kernel function */
                in_param->warp_info.channel_swap = 1;
            }
        }
    } else {
        if (src_fmt->format != dst_fmt->format){
            AMSG("unsupported warp format map, input fmt: %d, output fmt: %d\n",
                src_fmt->format, dst_fmt->format);
            ret = OCL_INVALID_OPS;
            goto done;
        }
        if (src_fmt->format == OCL_FORMAT_NV12){
            kernel_index = NV12_TO_NV12_WARP_INDEX;
        } else if (src_fmt->format == OCL_FORMAT_YUYV){
            kernel_index = YUYV_TO_YUYV_WARP_INDEX;
        } else {
            kernel_index = RGB_WARP_INDEX;
        }
    }

    /* Configure warp information and frame formats */
    memcpy (&out_param->warp_info, &in_param->warp_info, sizeof(WarpInfo));
    out_param->in_fmt = src_fmt->format;
    out_param->out_fmt = dst_fmt->format;
    *out_kernel_index = kernel_index;

    AMSG ("Enable warp function, input fmt: %d, output fmt: %d, kernel_index: %d\n",
    out_param->in_fmt, out_param->out_fmt, kernel_index);

done:
    return ret;
}
OCL_RESULT OCL_SetParam(OCL_HANDLE handle, OCL_PARAM_INDEX index, void * param){

    OCLInstance * ins;
    OCL_RESULT ret = OCL_SUCCESS;

    if(!handle || !param){
        AMSG("OCL_SetParam fail handle=%p", handle);
        return OCL_BAD_PARAM;
    }

    ins = (OCLInstance *)handle;

    switch(index){
        case OCL_PARAM_INDEX_INPUT_FORMAT:{
            OCL_FORMAT* fmt = (OCL_FORMAT*)param;
            OCL_FORMAT* in_fmt = &ins->in_fmt;

            if(!isFormatSupported(true, fmt->format)){
                ret = OCL_INVALID_OPS;
                break;
            }

            memcpy(in_fmt, fmt, sizeof(OCL_FORMAT));
            ret = CheckFormat(in_fmt);
            if(ret)
                break;

            CalculateBufSize(ins, true, in_fmt);
            break;
        }
        case OCL_PARAM_INDEX_OUTPUT_FORMAT:{
            OCL_FORMAT* fmt = (OCL_FORMAT*)param;
            OCL_FORMAT* out_fmt = &ins->out_fmt;
            OCL_FORMAT* in_fmt = &ins->in_fmt;
            int kernel_index = -1;

            if(!isFormatSupported(false, fmt->format)){
                ret = OCL_INVALID_OPS;
                AMSG("OCL_SetParam isFormatSupported FALSE");
                break;
            }

            memcpy(out_fmt, fmt, sizeof(OCL_FORMAT));

            ret = CheckFormat(out_fmt);
            if(ret)
                break;
            
            if(in_fmt->format == OCL_FORMAT_NV12_TILED)
                ins->out_fmt.stride = Align(ins->out_fmt.stride, 8);

            CalculateBufSize(ins, false, out_fmt);

            if(in_fmt->format > 0  && out_fmt->format){
                ImxOclParam ocl_param = {0};
                kernel_index = GetKernelIndex(&ins->in_fmt, &ins->out_fmt);

                if (ins->warp_param.enable) {
                    ret = OCL_HandleWarpParam (&ins->warp_param, in_fmt, out_fmt,
                        &ins->ocl->param, &ocl_param, &kernel_index);
                    if (ret != OCL_SUCCESS) {
                        AMSG("OCL_HandleWarpParam ret=%d", ret);
                        break;
                    }
                }

                /* Set method which is used to check
                 * and generate kernel function
                 */
                ocl_param.ocl_method = ins->ocl_method;

                if(kernel_index < 0 || kernel_index >= TEST_INDEX){
                    ret = OCL_INVALID_OPS;
                    AMSG("OCL_SetParam kernel_index not found");
                    break;
                }

                ocl_param.kernel_index = kernel_index;
                AMSG("PrepareKernelParam BEGIN kernel_index=%d \n", kernel_index);

                ret = PrepareKernelParam(&ins->in_fmt, &ins->out_fmt, &ocl_param);
                if(ret){
                    break;
                }

                ret = SetOpenCLParam(ins->ocl, &ocl_param);
                if(ret){
                    break;
                }

                //wrap kernel are not dynamic, abort here
                if (OCL_IS_WARP_KERNEL(kernel_index) || kernel_index == TEST_INDEX){
                    ret = OCL_SUCCESS;
                    break;
                }

                ImxOclKernelInfo info_before = ins->ocl->info;

                ret = UpdateKernelInfo(ins->ocl);
                if(ret){
                    break;
                }

                ImxOclKernelInfo * info = &ins->ocl->info;

                // Detect if any kernel-generation-related field changed
                bool info_changed =
                    (info->range_color != info_before.range_color) ||
                    (info->rotate      != info_before.rotate)      ||
                    (info->deinterlace != info_before.deinterlace) ||
                    (info->in_fmt      != info_before.in_fmt)      ||
                    (info->out_fmt     != info_before.out_fmt)     ||
                    (memcmp(&info->src_info, &info_before.src_info, sizeof(BufInfo)) != 0) ||
                    (memcmp(&info->dst_info, &info_before.dst_info, sizeof(BufInfo)) != 0);

                // Reset state when compiled parameters are no longer valid
                if(info->state == 1 && info_changed){
                    AMSG("OCL_SetParam info changed, reset state to regenerate kernel\n");
                    info->state = 0;
                }

                if(0 == info->state){
                    if(!info->all){
                        ret = PrepareKernelInfo(info);
                        if(ret){
                            break;
                        }
                    }

                    // Regenerate kernel if index changed or parameters affecting kernel source changed
                    if(info->kernel_index != kernel_index || info_changed) {
                        ret = GenerateKernelInfo(kernel_index, info);
                        if(ret || info->all == NULL){
                            if(ret == OCL_SUCCESS)
                                ret = OCL_FAIL;
                            ReleaseKernelInfo(info);
                            AMSG("OCL_SetParam GenerateKernelInfo fail\n");
                            break;
                        }

                        if (ins->ocl->program != NULL) {
                            clReleaseProgram(ins->ocl->program);
                            ins->ocl->program = NULL;
                        }

                        AMSG("CreateProgramForOneKernel\n");
                        ret = CreateProgramForOneKernel(ins->ocl, info->all);
                        if(ret){
                            AMSG("OCL_SetParam CreateProgramForOneKernel fail\n");
                            break;
                        }

                        ret = CreateDynamicKernel(ins->ocl, g_one_kernel_name);
                        if(ret){
                            clReleaseProgram(ins->ocl->program);
                            ins->ocl->program = NULL;
                            AMSG("OCL_SetParam CreateDynamicKernel fail\n");
                            break;
                        }
                    }

                    info->state = 1;
                }
            }
            break;
        }
        case OCL_PARAM_INDEX_WARP_PARAM: {
            OCL_WARP_PARAM *warp_param = (OCL_WARP_PARAM*)param;

            if (warp_param->enable) {
                memcpy (&ins->warp_param, warp_param, sizeof (OCL_WARP_PARAM));
                ins->ocl->param.warp_info.stride = warp_param->width;
                ret = SetCoordinateParam(ins->ocl, &warp_param->buf);
            } else {
                ins->warp_param.enable = false;
            }

            AMSG("warp flag: %d, warp buffer: %dx%d, ret: %d\n",
                warp_param->enable, warp_param->width, warp_param->height, ret);
            break;
        }
        case OCL_PARAM_INDEX_METHOD: {
            OCL_METHOD ocl_method = *((OCL_METHOD*)param);

            if (ocl_method != OCL_METHOD_NULL &&
                ocl_method != OCL_METHOD_UINT8_TO_INT8) {
                ret = OCL_BAD_PARAM;
                break;
            }

            ins->ocl_method = ocl_method;
            ret = OCL_SUCCESS;
            AMSG("ocl method: %d\n", ins->ocl_method);
            break;
        }
        default:
            break;
    }
    AMSG("OCL_SetParam index=%d, ret=%d\n", index, ret);
    return ret;
}
OCL_RESULT OCL_GetParam(OCL_HANDLE handle, OCL_PARAM_INDEX index, void * param){
    OCLInstance * ins;
    OCL_RESULT ret = OCL_SUCCESS;

    if(!handle || !param)
        return OCL_BAD_PARAM;

    ins = (OCLInstance *)handle;

    switch(index){
        case OCL_PARAM_INDEX_INPUT_FORMAT:{
            OCL_FORMAT* format = (OCL_FORMAT*)param;
            memcpy(format, &ins->in_fmt, sizeof(OCL_FORMAT));

            int rec_width = format->right - format->left;
            int rec_height = format->bottom - format-> top;
            if(rec_width > format->width || rec_height > format->height)
                ret = OCL_BAD_PARAM;
            break;
        }
        case OCL_PARAM_INDEX_OUTPUT_FORMAT:{
            OCL_FORMAT* format = (OCL_FORMAT*)param;
            memcpy(format, &ins->out_fmt, sizeof(OCL_FORMAT));

            int rec_width = format->right - format->left;
            int rec_height = format->bottom - format-> top;
            if(rec_width > format->width || rec_height > format->height)
                ret = OCL_BAD_PARAM;
            break;
        }
        case OCL_PARAM_INDEX_RUN_TIME:{
            OCL_RUN_TIME * out = (OCL_RUN_TIME *)param;
            ret = GetRunTime(ins->ocl, &out->run_time, &out->kernel_time);
            AMSG("GetRunTime run=%d,kernel=%d \n", out->run_time, out->kernel_time);
            break;
        }
        case OCL_PARAM_INDEX_FORMAT_PLANE_INFO:{
            OCL_FORMAT_PLANE_INFO * s = (OCL_FORMAT_PLANE_INFO *)param;
            OCL_FORMAT * fmt;
            if(!s->ocl_format)
                return OCL_BAD_PARAM;

            fmt = s->ocl_format;
            s->plane_num = GetPlaneCount(fmt->format);
            if(s->plane_num > OCL_MAX_PLANE_NUM)
                s->plane_num = OCL_MAX_PLANE_NUM;

            for(int i = 0; i < s->plane_num; i++){
                s->plane_size[i] = GetPlaneSize(fmt, i);
            }

            break;
        }
        default:{
            ret = OCL_BAD_PARAM;
            break;
        }
    }

    AMSG("OCL_GetParam index=%d, ret=%d\n", index, ret);
    return ret;
}
OCL_RESULT OCL_Convert(OCL_HANDLE handle, OCL_BUFFER * in_buf, OCL_BUFFER * out_buf){
    OCL_RESULT ret = OCL_SUCCESS;

    if(!handle || !in_buf || !out_buf)
        return OCL_BAD_PARAM;

    OCLInstance * ins = (OCLInstance *)handle;

    do{
        ret = CheckBufferSize(ins, true, in_buf);
        if(ret)
            break;

        ret = CheckBufferSize(ins, false, out_buf);
        if(ret)
            break;

        ret = OpenCLConvert(ins->ocl, in_buf, out_buf);

    }while(0);

    AMSG("OCL_Convert ret=%d",ret);
    return ret;
}

OCL_RESULT OCL_QuerySupportWarpMap(int * num_of_group, OCL_PIXEL_FORMAT_GROUP ** fmt_group) {
    if(!num_of_group || !fmt_group)
        return OCL_BAD_PARAM;

#ifdef OCL_VENDOR_ARM
    *num_of_group = sizeof(g_opencl_dewarp_map)/sizeof(OCL_PIXEL_FORMAT_GROUP);
    *fmt_group = (OCL_PIXEL_FORMAT_GROUP *)&g_opencl_dewarp_map[0];
#else
    *num_of_group = 0;
    *fmt_group = NULL;
#endif

    return OCL_SUCCESS;
}

OCL_RESULT OCL_CheckConversion (OCL_OPCODE_TYPE opcode, OCL_FORMAT *src_fmt, OCL_FORMAT *dst_fmt)
{
    int i, src_w, src_h, dst_w, dst_h;
    int map_num = 0;
    unsigned int map_flag = OCL_MAP_NULL;
    OCL_RESULT ret = OCL_SUCCESS;

    if (!src_fmt || !dst_fmt) {
        return OCL_BAD_PARAM;
    }
    src_w = src_fmt->right - src_fmt->left;
    src_h = src_fmt->bottom - src_fmt->top;
    dst_w = dst_fmt->right - dst_fmt->left;
    dst_h = dst_fmt->bottom - dst_fmt->top;

    switch (opcode) {
        case OCL_OPCODE_CSC: {

            if (!isFormatSupported(true, src_fmt->format)) {
                ret = OCL_INVALID_OPS;
                break;
            }

            if (!isFormatSupported(false, dst_fmt->format)) {
                ret = OCL_INVALID_OPS;
                break;
            }
            /* support CSC, downscale and rotate when src/dst format supported */
            /* tile format only support to NV12, do not convert to other format*/
            if (src_fmt->format == OCL_FORMAT_NV12_TILED
                || src_fmt->format == OCL_FORMAT_NV15_TILED) {
                if (dst_fmt->format != OCL_FORMAT_NV12) {
                    ret = OCL_INVALID_OPS;
                    break;
                }

                /* In some cases, only the format of source and destination have been
                 * determined (e.g. during GStreamer caps negotiation) and the width/height
                 * are not yet set. Should not return invalid directly and only check if it's
                 * downscale case when the source and destination have valid information */
                if (src_w && src_h && dst_w && dst_h && (src_w != dst_w || src_h != dst_h)) {
                    ret = OCL_INVALID_OPS;
                    break;
                }

                if(src_fmt->rotate != OCL_ROTATE_0) {
                    ret = OCL_INVALID_OPS;
                    break;
                }
            }

            break;
        }
        case OCL_OPCODE_WARP: {
            OCL_PIXEL_FORMAT_GROUP *p_map = 0;

            if (!src_w || !src_h || !dst_w || !dst_h) {
                /* Select two maps if no valid width or height */
                map_flag = OCL_MAP_WARP | OCL_MAP_WARP_DOWNSCALE;
            } else if (src_w != dst_w || src_h != dst_h) {
                map_flag = OCL_MAP_WARP_DOWNSCALE;
            } else {
                map_flag = OCL_MAP_WARP;
            }
            ret = OCL_QuerySupportWarpMap (&map_num, &p_map);

            if (ret == OCL_SUCCESS) {
                AMSG ("opcode: %d, src:%dx%d, dst:%dx%d, map flag: %d\n",
                    opcode, src_w, src_h, dst_w, dst_h, map_flag);

                i = 0;
                while (p_map && i < map_num) {
                    if (p_map->input_format == src_fmt->format
                            && p_map->output_format == dst_fmt->format
                            && (p_map->map_flag & map_flag)) {
                        return ret;
                    }
                    i++;
                    p_map++;
                }
                ret = OCL_FAIL;
            }
            break;
        }
        default: {
            AMSG ("unsupported opcode: %d\n", opcode);
            ret = OCL_BAD_PARAM;
            break;
        }
    }

    return ret;
}
