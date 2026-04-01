/**
 *  Copyright 2024, 2026 NXP
 *
 * SPDX-License-Identifier: BSD-3-Clause
 *
**/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>
#include <sys/mman.h>
#include "ocl_allocator_dmabuf.h"
#ifdef OCL_ENABLE_DMABUF_HEAP
#include <linux/dma-buf-imx.h>
#endif

#define DEV_PATH "/dev/dma_heap"
#ifdef OCL_ENABLE_DMABUF_HEAP
#define HEAPNAME_CACHED "reserved"
#define HEAPNAME_UNCACHED "reserved-uncached"
#else
#define HEAPNAME_CACHED "linux,cma"
#define HEAPNAME_UNCACHED "linux,cma-uncached"
#endif

int ocl_dmabuf_open (int cacheable)
{
    int fd = -1;
    char device[256];
    int ret;

    if (cacheable)
        ret = snprintf(device, 256, "%s/%s", DEV_PATH, HEAPNAME_CACHED);
    else
        ret = snprintf(device, 256, "%s/%s", DEV_PATH, HEAPNAME_UNCACHED);

    if (ret < 0) {
        AMSG("ocl dmabuf allocator: snprintf failed\n");
        return -1;
    }

    fd = open (device, O_RDWR);

    if (fd < 0) {
        AMSG ("ocl dmabuf allocator: could not open dmabufheaps driver\n");
        return -1;
    }

    return fd;
}

OCL_MEM_BLOCK *ocl_dmabuf_alloc (int dev_fd, int size) {
    struct dma_heap_allocation_data heap_data;
    OCL_MEM_BLOCK *mem_blk = 0;
    int ret;

    if(dev_fd < 0 || size <= 0 || size > MAX_BUFFER_SIZE) {
        return NULL;
    }

    heap_data.len = (unsigned long long)size;
    heap_data.fd_flags = O_RDWR | O_CLOEXEC;
    heap_data.heap_flags = 0;
    heap_data.fd = 0;
    ret = ioctl(dev_fd, DMA_HEAP_IOCTL_ALLOC, &heap_data);
    if(ret < 0) {
        AMSG ("ocl dmabuf allocator: Fail to alloc, size:%lld, ret: %d\n", (long long)heap_data.len, ret);
        return NULL;
    }

    mem_blk = (OCL_MEM_BLOCK *)calloc(1, sizeof(OCL_MEM_BLOCK));
    if(mem_blk == NULL)
        return NULL;

    mem_blk->fd = (int)heap_data.fd;
    mem_blk->size = (int)heap_data.len;
    mem_blk->vaddr = 0;
    mem_blk->paddr = 0;

    return mem_blk;
}

OCL_RESULT ocl_dmabuf_mmap (OCL_MEM_BLOCK *mem_blk)
{
    if (!mem_blk) {
        return OCL_BAD_PARAM;
    }

    if (mem_blk->fd < 0) {
        AMSG ("ocl dmabuf allocator:: invalid fd\n");
        return OCL_FAIL;
    }

    if (mem_blk->size < 0) {
        AMSG ("ocl dmabuf allocator:: invalid size\n");
        return OCL_FAIL;
    }

    mem_blk->vaddr = mmap(0, (size_t)mem_blk->size, PROT_READ | PROT_WRITE, MAP_SHARED, mem_blk->fd, 0);
    if (mem_blk->vaddr == MAP_FAILED) {
        AMSG ("ocl dmabuf allocator: could not mmap\n");
        return OCL_FAIL;
    }
    return OCL_SUCCESS;
}

OCL_RESULT ocl_dmabuf_munmap (OCL_MEM_BLOCK *mem_blk)
{
    if (!mem_blk) {
        return OCL_BAD_PARAM;
    }

    munmap(mem_blk->vaddr, (size_t)mem_blk->size);
    return OCL_SUCCESS;
}

OCL_RESULT ocl_dmabuf_free (OCL_MEM_BLOCK *mem_blk)
{
    if (!mem_blk) {
        return OCL_BAD_PARAM;
    }

    if(mem_blk->fd >= 0) {
        close(mem_blk->fd);
        mem_blk->fd = -1;
    }
    free(mem_blk);

    return OCL_SUCCESS;
}

OCL_RESULT ocl_dmabuf_close(int dev_fd)
{
    if (dev_fd < 0) {
        AMSG ("ocl dmabuf allocator: invalid argument\n");
        return OCL_BAD_PARAM;
    }

    if (close(dev_fd) < 0) {
        AMSG ("ocl dmabuf allocator: fail to close fd %d\n", dev_fd);
        return OCL_BAD_PARAM;
    }

    return OCL_SUCCESS;
}

ocl_allocator_if ocl_dmabuf_allocator_if = {
    .open           = ocl_dmabuf_open,
    .close          = ocl_dmabuf_close,
    .alloc          = ocl_dmabuf_alloc,
    .mmap           = ocl_dmabuf_mmap,
    .munmap         = ocl_dmabuf_munmap,
    .free           = ocl_dmabuf_free
};

ocl_allocator_if *ocl_dmabuf_allocator_if_get_instance(void)
{
    return &ocl_dmabuf_allocator_if;
}
