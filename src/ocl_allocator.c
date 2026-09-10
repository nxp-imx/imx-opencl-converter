/**
 *  Copyright 2024, 2026 NXP
 *
 * SPDX-License-Identifier: BSD-3-Clause
 *
**/
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include "ocl_allocator_dmabuf.h"

typedef struct {
    int dev_fd;
    ocl_allocator_if *allocator_if;
    const char *mem_type;
    int reserved[4];
} OCL_ALLOCATOR;

OCL_RESULT OCL_Allocator_Open (void **handle, OCL_ALLOCATOR_TYPE type)
{
    int cacheable = 0;
    OCL_ALLOCATOR *ocl_allocator;

    if (!handle || type == OCL_ALLOCATOR_NULL) {
        return OCL_BAD_PARAM;
    }

    if (type == OCL_ALLOCATOR_CACHED_DMABUF
        || type == OCL_ALLOCATOR_UNCACHED_DMABUF) {
        if (type == OCL_ALLOCATOR_CACHED_DMABUF) {
            cacheable = 1;
        } else {
            cacheable = 0;
        }

        ocl_allocator = (OCL_ALLOCATOR *)calloc(1, sizeof(OCL_ALLOCATOR));
        if (!ocl_allocator) {
            *handle = (void *)0x0;
            AMSG ("Could not allocate OCL_ALLOCATOR\n");
            return OCL_NO_MEMORY;
        }
        ocl_allocator->allocator_if = ocl_dmabuf_allocator_if_get_instance();
        ocl_allocator->dev_fd = ocl_allocator->allocator_if->open(cacheable);
        if (ocl_allocator->dev_fd < 0) {
            free (ocl_allocator);
            *handle = (void *)0x0;
            AMSG ("Could not open dmabufheaps driver\n");
            return OCL_FAIL;
        }

        *handle = (void *)ocl_allocator;
        return OCL_SUCCESS;
    }
    //add more allocator type code here

    return OCL_BAD_PARAM;
}

OCL_MEM_BLOCK *OCL_Allocator_Alloc (void *handle, int size)
{
    OCL_ALLOCATOR *ocl_allocator = (OCL_ALLOCATOR *)handle;

    if (!ocl_allocator) {
        return 0;
    }
    return ocl_allocator->allocator_if->alloc (ocl_allocator->dev_fd, size);
}

OCL_RESULT OCL_Allocator_Mmap (void *handle, OCL_MEM_BLOCK *mem_blk)
{
    OCL_ALLOCATOR *ocl_allocator = (OCL_ALLOCATOR *)handle;

    if (!ocl_allocator) {
        return OCL_BAD_PARAM;
    }
    return ocl_allocator->allocator_if->mmap (mem_blk);
}

OCL_RESULT OCL_Allocator_Munmap (void *handle, OCL_MEM_BLOCK *mem_blk)
{
    OCL_ALLOCATOR *ocl_allocator = (OCL_ALLOCATOR *)handle;

    if (!ocl_allocator) {
        return OCL_BAD_PARAM;
    }
    return ocl_allocator->allocator_if->munmap (mem_blk);
}

OCL_RESULT OCL_Allocator_Free (void *handle, OCL_MEM_BLOCK *mem_blk)
{
    OCL_ALLOCATOR *ocl_allocator = (OCL_ALLOCATOR *)handle;

    if (!ocl_allocator) {
        return OCL_BAD_PARAM;
    }
    return ocl_allocator->allocator_if->free (mem_blk);
}

OCL_RESULT OCL_Allocator_Close (void *handle)
{
    OCL_RESULT ret = OCL_SUCCESS;
    OCL_ALLOCATOR *ocl_allocator = (OCL_ALLOCATOR *)handle;

    if (!ocl_allocator) {
        return OCL_BAD_PARAM;
    }

    ret = ocl_allocator->allocator_if->close (ocl_allocator->dev_fd);
    free (ocl_allocator);

    return ret;
}
