/**
 *  Copyright 2023, 2026 NXP
 *
 * SPDX-License-Identifier: BSD-3-Clause
 *
**/
#ifndef OPENCL_CONVERTER_INTERNAL_H
#define OPENCL_CONVERTER_INTERNAL_H

#include "imx_opencl_converter.h"
#include "ocl.h"

#ifdef __cplusplus
extern "C" {
#endif /* __cplusplus */

typedef struct{
    ImxOcl * ocl;

    OCL_FORMAT in_fmt;
    OCL_FORMAT out_fmt;
    int in_plane_num;
    int out_plane_num;
    int in_plane_size[OCL_MAX_PLANE_NUM];
    int out_plane_size[OCL_MAX_PLANE_NUM];
    OCL_WARP_PARAM warp_param;
    OCL_METHOD ocl_method;
}OCLInstance;

#ifdef __cplusplus
}
#endif /* __cplusplus */

#endif//OPENCL_CONVERTER_INTERNAL_H