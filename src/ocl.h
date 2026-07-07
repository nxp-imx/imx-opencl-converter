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
#include "ocl_kernel_info.h"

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
    int interlace;
    int range_color;
    int src_width;
    int src_height;
    int dst_width;
    int dst_height;
    OCL_PIXEL_FORMAT in_fmt;
    OCL_PIXEL_FORMAT out_fmt;
    WarpInfo warp_info;
    BufInfo src_info;
    BufInfo dst_info;
    int rotate;
    OCL_METHOD ocl_method;
    unsigned int padding_value;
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
    cl_kernel *kernel;
    int kernel_num;
    int kernel_alloc_num;
    cl_mem memObject[OCL_PORT_TYPE_TOTAL][OCL_MAX_PLANE_NUM];
    cl_mem imageObject[OCL_PORT_TYPE_TOTAL][OCL_MAX_PLANE_NUM];

    pthread_mutex_t mutex;

    ImxOclParam param;
    ImxOclKernelInfo info;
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
OCL_RESULT CreateDynamicKernel(ImxOcl* ocl, const char * name);//for dynamic kernel
OCL_RESULT ReleaseOpenCL(ImxOcl* ocl);
OCL_RESULT SetOpenCLParam(ImxOcl* ocl, ImxOclParam * param);
OCL_RESULT OpenCLConvert(ImxOcl* ocl, OCL_BUFFER* in_buf, OCL_BUFFER* out_buf);
OCL_RESULT GetRunTime(ImxOcl* ocl, int * run_time, int * kernel_time);
OCL_RESULT SetCoordinateParam(ImxOcl* ocl, OCL_BUFFER* buf);
OCL_RESULT UpdateKernelInfo(ImxOcl* ocl);
OCL_RESULT CreateProgramForOneKernel(ImxOcl* ocl, char * kernel);

#endif//IMX_OCL_H
