/**
 *  Copyright 2024, 2026 NXP
 *
 * SPDX-License-Identifier: BSD-3-Clause
 *
**/
#ifndef OCL_ALLOCATOR_DMABUF_H
#define OCL_ALLOCATOR_DMABUF_H
#include "ocl_allocator_if.h"

#ifdef __cplusplus
extern "C" {
#endif /* __cplusplus */

ocl_allocator_if *ocl_dmabuf_allocator_if_get_instance(void);

#ifdef __cplusplus
}
#endif /* __cplusplus */
#endif//OCL_ALLOCATOR_DMABUF_H