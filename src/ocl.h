/**
 *  Copyright 2023-2026 NXP
 *
 * SPDX-License-Identifier: BSD-3-Clause
 *
**/
#ifndef IMX_OCL_H
#define IMX_OCL_H

#include <stdint.h>
#include <stdbool.h>
#include <pthread.h>
#include <CL/opencl.h>
#include "imx_opencl_converter.h"

enum {
    NV12TILE_TO_NV12_INDEX = 0,
    NV15TILE_TO_NV12_INDEX,
    RGBA_TO_NV12_INDEX,
    I420_TO_NV12_INDEX,
    YUYV_TO_NV12_INDEX,
    BGR_TO_NV12_INDEX,
    NV12_TO_RGB_INDEX,
    YUYV_TO_RGB_INDEX,
    I420_TO_RGB_INDEX,
    RGBA_TO_RGB_INDEX,
    BGR_TO_RGB_INDEX,
    NV12_TO_NV12_INDEX,//copy
    YUYV_COPY_INDEX,//copy
    NV16_COPY_INDEX,//copy
    NV16_TO_NV12_INDEX,

    NV12_TO_RGB_SCALE_INDEX,
    RGBA_TO_RGB_SCALE_INDEX,
    BGR_TO_RGB_SCALE_INDEX,
    I420_TO_RGB_SCALE_INDEX,
    YUYV_TO_RGB_SCALE_INDEX,
    YUYV_TO_YUYV_SCALE_INDEX,
    YUYV_TO_YUYV_SCALE2_INDEX,
    NV12_TO_NV12_SCALE_INDEX,
    NV16_TO_NV16_SCALE_INDEX,
    YUYV_TO_NV12_SCALE_INDEX,
    NV16_TO_NV12_SCALE_INDEX,

    RGB_WARP_INDEX,
    NV12_TO_NV12_WARP_INDEX,
    YUYV_TO_YUYV_WARP_INDEX,
    RGB_SCALE_WARP_INDEX,
    NV12_TO_RGB_SCALE_WARP_INDEX,
    YUYV_TO_RGB_SCALE_WARP_INDEX,

    SCALE_KERNEL_BEGIN_INDEX = NV12_TO_RGB_SCALE_INDEX,
    SCALE_KERNEL_END_INDEX = NV16_TO_NV12_SCALE_INDEX,

};

typedef struct{
	int width;//right-left
	int height;
	int left;
	int right;
	int top;
	int bottom;
	int stride;
}BufInfo;

typedef struct {
    int stride;
    int channel_swap;
    int format;
}WarpInfo;

typedef struct{
    int kernel_index;
    //parameters for kernel function
    int width;
    int height;
    int src_stride;
    int dst_stride;
    int ext[2];
    int src_width;
    int src_height;
    int dst_width;
    int dst_height;
    OCL_PIXEL_FORMAT in_fmt;
    OCL_PIXEL_FORMAT out_fmt;
    WarpInfo warp_info;
    BufInfo src_info;
    BufInfo dst_info;
}ImxOclParam;

typedef CL_API_ENTRY cl_mem
(CL_API_CALL *PFN_clImportMemoryARM)( cl_context context,
                     cl_mem_flags flags,
                     const cl_import_properties_arm *properties,
                     void *memory,
                     size_t size,
                     cl_int *errcode_ret) CL_API_SUFFIX__VERSION_1_0;

typedef struct{
    cl_context context;
    cl_platform_id platform_id;
    cl_device_id device;
    cl_command_queue commandQueue;
    cl_program program;
    cl_kernel * kernel;
    int kernel_num;

    cl_mem memObject[OCL_PORT_TYPE_TOTAL][OCL_MAX_PLANE_NUM];
    cl_mem imageObject[OCL_PORT_TYPE_TOTAL][OCL_MAX_PLANE_NUM];

    pthread_mutex_t mutex;

    ImxOclParam param;
    bool param_set;
    bool profile_event;
    OCL_MEMORY_TYPE out_buf_type;

    long long kernel_run_time;//unit: us
    long long kernel_exe_time;//unit: us
    long long total_run_time;//unit: us
    int run_cnt;

    PFN_clImportMemoryARM ImportMemoryARM;
}ImxOcl;

typedef struct {
    int index;
    const char * name;
} ImxOclKernel;

#if 0
OCL_RESULT CreateContext(ImxOcl* ocl);
OCL_RESULT CreateCommandQueue(ImxOcl* ocl);
OCL_RESULT CreateProgram(ImxOcl* ocl, const char* binName, const char* srcName);
OCL_RESULT ReleaseKernel(ImxOcl* ocl);
OCL_RESULT CreateMemObjects(ImxOcl* ocl, OCL_PORT port, OCL_BUFFER* buf);
OCL_RESULT ReleaseMemObjects(ImxOcl *ocl);
OCL_RESULT ReadMemObjects(ImxOcl *ocl, OCL_BUFFER* out_buf);
OCL_RESULT QueryInfo(ImxOcl* ocl);
OCL_RESULT Read(ImxOcl* ocl, const char* file_name, char** out, int * len);
#endif


OCL_RESULT CreateOpenCL(ImxOcl** ocl, bool profile_event, const char *bin, const char *src, const char *src2);
OCL_RESULT CreateKernel(ImxOcl* ocl, const ImxOclKernel * table, int num);
OCL_RESULT ReleaseOpenCL(ImxOcl* ocl);
OCL_RESULT SetOpenCLParam(ImxOcl* ocl, ImxOclParam * param);
OCL_RESULT OpenCLConvert(ImxOcl* ocl, OCL_BUFFER* in_buf, OCL_BUFFER* out_buf);
OCL_RESULT GetRunTime(ImxOcl* ocl, int * run_time, int * kernel_time);
OCL_RESULT SetCoordinateParam(ImxOcl* ocl, OCL_BUFFER* buf);

#endif//IMX_OCL_H
