/**
 *  Copyright 2023-2026 NXP
 *
 * SPDX-License-Identifier: BSD-3-Clause
 *
**/

//#define LOG_NDEBUG 0
//#define DEBUG
#define LOG_TAG "ocl"

//for development
//#define READ_FROM_FILE

#ifdef OCL_VENDOR_VIV
#include <CL/cl_ext_viv.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/time.h>
#include <errno.h>
#include <sys/stat.h>
#include "ocl.h"
#include "ocl_converter_utils.h"

static OCL_RESULT CreateContext(ImxOcl* ocl){
    cl_int ret;
    cl_uint numPlatforms;
    cl_platform_id firstPlatformId;
    cl_context context = NULL;

    ret = clGetPlatformIDs(1, &firstPlatformId, &numPlatforms);
    if(ret != CL_SUCCESS || numPlatforms <= 0){
        AMSG("clGetPlatformIDs failed\n");
        return OCL_INVALID_OPS;
    }

    cl_context_properties contextProperties[] =
    {
        CL_CONTEXT_PLATFORM,
        (cl_context_properties)firstPlatformId,
        0
    };
    context = clCreateContextFromType(contextProperties,
            CL_DEVICE_TYPE_GPU,
            NULL, NULL, &ret);

    if (ret == CL_SUCCESS){
        ocl->platform_id = firstPlatformId;
        ocl->context = context;
        AMSG("CreateContext GPU success\n");
        return OCL_SUCCESS;
    }

    context = clCreateContextFromType(contextProperties,
            CL_DEVICE_TYPE_CPU,
            NULL, NULL, &ret);

    if(ret == CL_SUCCESS){
        ocl->platform_id = firstPlatformId;
        ocl->context = context;
        AMSG("CreateContext CPU success\n");
        return OCL_SUCCESS;
    }

    AMSG("clCreateContextFromType failed\n");
    return OCL_FAIL;
}

static OCL_RESULT CreateCommandQueue(ImxOcl* ocl){
    cl_int ret;
    cl_device_id *devices;
    cl_command_queue commandQueue = NULL;
    cl_context context;
    size_t deviceBufferSize = 0;
    cl_command_queue_properties prop = 0;

    if(!ocl || ocl->context == NULL)
        return OCL_BAD_PARAM;

    context = ocl->context;

    ret = clGetContextInfo(context, CL_CONTEXT_DEVICES, 0, NULL,
        &deviceBufferSize);

    if(ret != CL_SUCCESS){
        AMSG("clGetContextInfo failed\n");
        return OCL_INVALID_OPS;
    }

    if(deviceBufferSize == 0)
    {
        AMSG("No devices available.\n");
        return OCL_INVALID_OPS;
    }
    
    // Allocate memory for the devices buffer
    devices = (cl_device_id *)malloc(deviceBufferSize);
    if(devices == NULL)
    {
        AMSG("No devices available.\n");
        return OCL_NO_MEMORY;
    }

    ret = clGetContextInfo(context, CL_CONTEXT_DEVICES, deviceBufferSize, devices, NULL);
    if(ret != CL_SUCCESS){
        free(devices);
        AMSG("clGetContextInfo failed\n");
        return OCL_INVALID_OPS;
    }

    if(ocl->profile_event)
        prop = CL_QUEUE_PROFILING_ENABLE;

#if (CL_TARGET_OPENCL_VERSION == 300)
    //set profile enabled flag
    cl_queue_properties queue_prop[] = { CL_QUEUE_PROPERTIES, prop, 0};
    commandQueue = clCreateCommandQueueWithProperties(context, devices[0], queue_prop, NULL);
#else
    commandQueue = clCreateCommandQueue(context, devices[0], prop, NULL);
#endif
    if(commandQueue == NULL){
        free(devices);
        AMSG("clCreateCommandQueueWithProperties failed\n");
        return OCL_INVALID_OPS;
    }
    ocl->device = devices[0];
    ocl->commandQueue = commandQueue;

    free(devices);
    
    AMSG("CreateCommandQueue success\n");
    return OCL_SUCCESS;
}
static OCL_RESULT Read(ImxOcl* ocl, const char* file_name, const char* file2_name, char** out, int * len){

    FILE *file = NULL;
    FILE *file2 = NULL;
    size_t size = 0;
    size_t size2 = 0;
    int ret = 0;
    long tell_ret = 0;
    size_t read_ret = 0;
    char* src = NULL;
    if(ocl == NULL || file_name == NULL || out == NULL || len == NULL)
        return OCL_BAD_PARAM;
    
    (void)pthread_mutex_lock(&ocl->mutex);

    do{
        file = fopen(file_name, "rb");

        if(!file){
            AMSG("Read file_name %s, %s\n", file_name, strerror(errno));
            ret = OCL_INVALID_OPS;
            break;
        }

        ret = fseek(file, 0, SEEK_END);
        if(ret)
            break;

        tell_ret = ftell(file);
        if(tell_ret < 0 || tell_ret > MAX_FILE_SIZE){
            ret = OCL_INVALID_OPS;
            break;
        }
        size = (size_t)tell_ret;

        ret = fseek(file, 0, SEEK_SET);
        if(ret)
            break;

        if(file2_name){
            file2 = fopen(file2_name, "rb");
            if(!file2){
                AMSG("Read file2_name %s, %s\n", file2_name, strerror(errno));
                ret = OCL_INVALID_OPS;
                break;
            }

            ret = fseek(file2, 0, SEEK_END);
            if(ret)
                break;

            tell_ret = ftell(file2);
            if(tell_ret < 0 || tell_ret > MAX_FILE_SIZE){
                ret = OCL_INVALID_OPS;
                break;
            }
            size2 = (size_t)tell_ret;

            ret = fseek(file2, 0, SEEK_SET);
            if(ret)
                break;
        }

        src = (char*)malloc(size+size2+1);

        if(!src){
            ret = OCL_NO_MEMORY;
            break;
        }

        read_ret = fread(src, 1, size, file);
        if(read_ret != size){
            ret = OCL_INVALID_OPS;
            break;
        }else
            ret = OCL_SUCCESS;

        if(file2){
            read_ret = fread(src + size, 1, size2, file2);
            if(read_ret != size2){
                ret = OCL_INVALID_OPS;
                break;
            }else
                ret = OCL_SUCCESS;
        }

        src[size + size2] = '\0';

    }while(0);

    if(file)
        (void)fclose(file);

    if(file2)
        (void)fclose(file2);

    if(ret){
        if(src)
            free(src);
        *out = NULL;
        *len = 0;
    }else{
        *out = src;
        *len = (int)(size + size2);
    }

    (void)pthread_mutex_unlock(&ocl->mutex);
    AMSG("Read file_name=%s ret=%d\n",file_name, ret);
    return ret;
}

__attribute__ ((unused)) static OCL_RESULT CreateProgram(ImxOcl* ocl, const char* binName, const char* srcName, const char* src2Name){
    OCL_RESULT ret;
    cl_int cl_ret = CL_SUCCESS;

    int outLen = 0;
    char* out = NULL;
    cl_program program;
    cl_int binary_status;
    bool createFromSrc = false;

    if(ocl == NULL || binName == NULL || srcName == NULL)
        return OCL_BAD_PARAM;


    ret = Read(ocl, binName, NULL, &out, &outLen);
#ifdef READ_FROM_FILE
    if(ret == OCL_SUCCESS && out)
        free(out);
    ret = OCL_FAIL;
#endif

    if(ret == OCL_SUCCESS){
        createFromSrc = false;
        program = clCreateProgramWithBinary (ocl->context, 1, &ocl->device,
                            (size_t*)&outLen, (const unsigned char **)&out,
                            &binary_status, &cl_ret);
    }else{
        ret = Read(ocl, srcName, src2Name, &out, &outLen);

        AMSG("CreateProgram outLen=%d\n",outLen);
        if(ret != OCL_SUCCESS)
            return OCL_INVALID_OPS;

        createFromSrc = true;
        program = clCreateProgramWithSource(ocl->context, 1, (const char**)&out, NULL, &cl_ret);

    }

    if(out)
        free(out);

    if(cl_ret != CL_SUCCESS)
        return OCL_INVALID_OPS;

    if(program == NULL){
        AMSG("clCreateProgram failed\n");
        return OCL_INVALID_OPS;
    }

    cl_ret = clBuildProgram (program, 1, &ocl->device, "", NULL, NULL);
    if (cl_ret < 0)
    {
        size_t log_size;
        cl_ret = clGetProgramBuildInfo(program, ocl->device, CL_PROGRAM_BUILD_LOG,
            0, NULL, &log_size);

        AMSG("Load Failed error=%d log_size=%u\n  ", cl_ret, (uint)log_size);
        if(log_size == 0 || log_size > MAX_FILE_SIZE){
            return OCL_INVALID_OPS;
        }
        char * build_log = (char* )malloc((log_size+1));
        if(build_log == NULL)
            return OCL_INVALID_OPS;

        cl_ret = clGetProgramBuildInfo(program, ocl->device, CL_PROGRAM_BUILD_LOG,
            log_size, build_log, NULL);
        build_log[log_size] = '\0';

        AMSG("Load Failed error=%d\n %s\n  ", cl_ret, build_log);
        if(build_log)
            free(build_log);
        clReleaseProgram(program);
        return OCL_INVALID_OPS;
    }
#ifndef READ_FROM_FILE
    if(createFromSrc){
        char *build_binary;
        size_t build_binary_size = 0;
        size_t returned_binary_size = 0;
        int file_flags = O_CREAT | O_WRONLY | O_EXCL;
        mode_t mode = 0644;
        int fd = -1;
        mode_t mask;
        cl_ret = clGetProgramInfo(program,
                                  CL_PROGRAM_BINARY_SIZES,
                                  sizeof(size_t),
                                  &build_binary_size,
                                  NULL);
        if(cl_ret != CL_SUCCESS || build_binary_size == 0){
            clReleaseProgram(program);
            return OCL_INVALID_OPS;
        }

        build_binary = (char*)malloc(build_binary_size);
        if(!build_binary){
            clReleaseProgram(program);
            return OCL_NO_MEMORY;
        }

        // CL_PROGRAM_BINARIES expects an array of unsigned char* (one entry
        // per device). With a single device the param value is one pointer, so
        // pass sizeof(build_binary) for the array size, not the binary size.
        cl_ret = clGetProgramInfo(program,
                                  CL_PROGRAM_BINARIES,
                                  sizeof(build_binary),
                                  &build_binary,
                                  &returned_binary_size);

        if(cl_ret != CL_SUCCESS){
            free(build_binary);
            clReleaseProgram(program);
            return OCL_INVALID_OPS;
        }

        mask = umask(0);
        fd = open(binName, file_flags, mode);
        if(fd >= 0){
            ssize_t ret = write(fd, build_binary, build_binary_size);
            if(ret < 0){
                AMSG("write binary=%s failed write ret=%zd\n",binName, ret);
            }
            close(fd);
        }else
            AMSG("fwrite binary=%s failed\n",binName);
        umask(mask);
        free(build_binary);
    }
#endif
    ocl->program = program;
    AMSG("CreateProgram success\n");

    return OCL_SUCCESS;
}

OCL_RESULT CreateProgramForOneKernel(ImxOcl* ocl, char * kernel){

    cl_int cl_ret = CL_SUCCESS;

    cl_program program;

    if(ocl == NULL || kernel == NULL)
        return OCL_BAD_PARAM;
    AMSG("CreateProgramForOneKernel begin\n");
    program = clCreateProgramWithSource(ocl->context, 1, (const char**)&kernel, NULL, &cl_ret);

    if(cl_ret != CL_SUCCESS)
        return OCL_INVALID_OPS;

    if(program == NULL){
        AMSG("clCreateProgram failed\n");
        return OCL_INVALID_OPS;
    }

    cl_ret = clBuildProgram (program, 1, &ocl->device, "", NULL, NULL);
    if (cl_ret < 0)
    {
        size_t log_size;
        cl_ret = clGetProgramBuildInfo(program, ocl->device, CL_PROGRAM_BUILD_LOG,
            0, NULL, &log_size);

        AMSG("Load Failed error=%d log_size=%u\n  ", cl_ret, (uint)log_size);
        if(log_size == 0 || log_size > MAX_FILE_SIZE){
            return OCL_INVALID_OPS;
        }
        char * build_log = (char* )malloc((log_size+1));
        if(build_log == NULL)
            return OCL_INVALID_OPS;

        cl_ret = clGetProgramBuildInfo(program, ocl->device, CL_PROGRAM_BUILD_LOG,
            log_size, build_log, NULL);
        build_log[log_size] = '\0';

        AMSG("Load Failed error=%d\n %s\n  ", cl_ret, build_log);
        if(build_log)
            free(build_log);
        clReleaseProgram(program);
        return OCL_INVALID_OPS;
    }

    ocl->program = program;
    AMSG("CreateProgramForOneKernel success\n");

    return OCL_SUCCESS;
}

static OCL_RESULT ReleaseKernel(ImxOcl* ocl){

    if(!ocl)
        return OCL_BAD_PARAM;

    if(!ocl->kernel)
        return OCL_SUCCESS;

    AMSG("ReleaseKernel kernel_num=%d\n", ocl->kernel_num);
    for(int i = 0; i < ocl->kernel_num; i++) {
        if (ocl->kernel[i] != NULL)
            clReleaseKernel(ocl->kernel[i]);
        ocl->kernel[i] = NULL;
    }

    free(ocl->kernel);
    ocl->kernel = NULL;
    ocl->kernel_num = 0;
    ocl->kernel_alloc_num = 0;
    return OCL_SUCCESS;
}

OCL_RESULT CreateKernel(ImxOcl* ocl, const ImxOclKernel * table, int num){

    cl_int err = CL_SUCCESS;
    int kernel_count = num;
    cl_kernel * kernel_ptr = NULL;

    if(!ocl)
        return OCL_BAD_PARAM;
    
    if(kernel_count <= 0 || kernel_count > MAX_KERNEL_NUM)
        return OCL_BAD_PARAM;

    //create one more cl_kernel for dynamic generated kernel
    kernel_ptr = (cl_kernel *)malloc((kernel_count + 1) * sizeof(cl_kernel));
    if(!kernel_ptr)
        return OCL_NO_MEMORY;

    memset(kernel_ptr, 0, (kernel_count + 1) * sizeof(cl_kernel));

    for (int i = 0; i < kernel_count; i++) {
        if(table[i].name != NULL) {
            cl_kernel kernel = 0;
            kernel = clCreateKernel(ocl->program, table[i].name, &err);
            if (kernel == NULL)
            {
                AMSG("clCreateKernel failed err=%d\n",err);
                free(kernel_ptr);
                ReleaseKernel(ocl);
                return OCL_INVALID_OPS;
            }
            kernel_ptr[i] = kernel;
        }
    }

    ocl->kernel_num = kernel_count;
    ocl->kernel = kernel_ptr;
    ocl->kernel_alloc_num = kernel_count + 1;
    AMSG("CreateKernel success kernel_alloc_num=%d\n", ocl->kernel_alloc_num);
    return OCL_SUCCESS;
}
OCL_RESULT CreateDynamicKernel(ImxOcl* ocl, const char * name){

    cl_int err = CL_SUCCESS;

    if(!ocl || !name || !ocl->kernel || ocl->kernel_alloc_num < 1)
        return OCL_BAD_PARAM;

    if(ocl->kernel_alloc_num > MAX_KERNEL_NUM)
        return OCL_BAD_PARAM;

    int index = ocl->kernel_alloc_num - 1;

    if(ocl->kernel[index] != NULL){
        clReleaseKernel(ocl->kernel[index]);
    }

    ocl->kernel[index] = clCreateKernel(ocl->program, name, &err);
    if (ocl->kernel[index] == NULL)
    {
        AMSG("clCreateKernel failed err=%d\n",err);
        return OCL_INVALID_OPS;
    }

    if(ocl->kernel_num < ocl->kernel_alloc_num)
        ocl->kernel_num++;

    AMSG("CreateDynamicKernel success kernel_num=%d\n", ocl->kernel_num);
    return OCL_SUCCESS;
}
static cl_mem_flags GetMemFlags(OCL_PORT port, OCL_MEMORY_TYPE type){
    cl_mem_flags m_flags;
    if(port == OCL_PORT_TYPE_INPUT
        || port == OCL_PORT_TYPE_INPUT_DUP)
        m_flags = CL_MEM_READ_ONLY;
    else
        m_flags = CL_MEM_READ_WRITE;

    if(type == OCL_MEM_TYPE_CPU){
        m_flags |= CL_MEM_USE_HOST_PTR;
    }
#ifdef OCL_VENDOR_VIV
    else if(type == OCL_MEM_TYPE_GPU){
        m_flags |= CL_MEM_USE_UNCACHED_HOST_MEMORY_VIV;
        m_flags |= CL_MEM_USE_HOST_PHYSICAL_ADDR_VIV;
    }
#endif
    return m_flags;
}
static OCL_RESULT CreateMemObjects(ImxOcl* ocl, OCL_PORT port, OCL_BUFFER* buf){

    cl_mem memObject;
    cl_mem_flags d_flags;
    cl_int error = CL_SUCCESS;
    int old_fd = -1;
    bool one_fd = true;
    int one_buffer_size = 0;

    if(!ocl || !buf)
        return OCL_BAD_PARAM;

    if (port >= OCL_PORT_TYPE_TOTAL)
        return OCL_BAD_PARAM;

    if (buf->plane_num > OCL_MAX_PLANE_NUM)
        return OCL_BAD_PARAM;

    d_flags = GetMemFlags(port, buf->mem_type);

    if(port == OCL_PORT_TYPE_OUTPUT)
        ocl->out_buf_type = buf->mem_type;

    //check for one fd
    for (int i = 0; i < buf->plane_num; i++) {
        if(i == 0){
            old_fd = buf->planes[i].fd;
        }else if(old_fd != buf->planes[i].fd){
            one_fd = false;
            break;
        }
        if(buf->planes[i].size > MAX_BUFFER_SIZE)
            return OCL_BAD_PARAM;

        one_buffer_size += buf->planes[i].size;
    }

    if(ocl->param.kernel_index != NV12_TO_NV12_WARP_INDEX
        && ocl->param.kernel_index != NV12_TO_RGB_SCALE_WARP_INDEX){
        one_fd = false;
    }

    for (int i = 0; i < buf->plane_num; i++) {
        memObject = NULL;

        if(d_flags & CL_MEM_USE_HOST_PTR){
            memObject = clCreateBuffer(ocl->context, d_flags,
                (size_t)buf->planes[i].size, (unsigned char *)buf->planes[i].vaddr, &error);
        }
#ifdef OCL_VENDOR_VIV
        else if(d_flags & CL_MEM_USE_HOST_PHYSICAL_ADDR_VIV){
            memObject = clCreateBuffer(ocl->context, d_flags,
                (size_t)buf->planes[i].size, (unsigned char *)buf->planes[i].paddr, &error);
        }
#endif
#ifdef OCL_VENDOR_ARM
        else if(buf->mem_type == OCL_MEM_TYPE_DEVICE) {
            const cl_import_properties_arm import_properties[3] = {CL_IMPORT_TYPE_ARM, CL_IMPORT_TYPE_DMA_BUF_ARM, 0};

            if(!ocl->ImportMemoryARM){
                AMSG("CreateMemObjects: ImportMemoryARM unavailable\n");
                return OCL_INVALID_OPS;
            }

            if(one_fd){
                if(i == 0){
                    memObject = ocl->ImportMemoryARM(ocl->context,
                                d_flags,
                                &import_properties[0],
                                &buf->planes[i].fd,
                                one_buffer_size,
                                &error);
                }else{
                    cl_buffer_region r;
                    r.origin = buf->planes[i].offset;
                    r.size = buf->planes[i].size;
                    memObject = clCreateSubBuffer(ocl->memObject[port][0], 0, CL_BUFFER_CREATE_TYPE_REGION, (void*)&r, &error);
                }
            }else{
                memObject = ocl->ImportMemoryARM(ocl->context,
                            d_flags,
                            &import_properties[0],
                            &buf->planes[i].fd,
                            buf->planes[i].offset + buf->planes[i].size,
                            &error);
            }
        }
#else
    else if(buf->mem_type == OCL_MEM_TYPE_DEVICE) {
        cl_mem_properties extMemProperties[] =
        {
            (cl_mem_properties)CL_EXTERNAL_MEMORY_HANDLE_DMA_BUF_KHR,
            (cl_mem_properties)buf->planes[i].fd,
            (cl_mem_properties)CL_DEVICE_HANDLE_LIST_KHR,
            (cl_mem_properties)ocl->device,
            CL_DEVICE_HANDLE_LIST_END_KHR,
            0
        };
        if(one_fd){
            if(i == 0){
                memObject = clCreateBufferWithProperties(ocl->context,
                                                    extMemProperties,
                                                    0,
                                                    one_buffer_size,
                                                    NULL,
                                                    &error);
                }else{
                    cl_buffer_region r;
                    r.origin = buf->planes[i].offset;
                    r.size = buf->planes[i].size;
                    memObject = clCreateSubBuffer(ocl->memObject[port][0], 0, CL_BUFFER_CREATE_TYPE_REGION, (void*)&r, &error);
                }
        }else{
            memObject = clCreateBufferWithProperties(ocl->context,
                                                extMemProperties,
                                                0,
                                                buf->planes[i].offset + buf->planes[i].size,
                                                NULL,
                                                &error);
        }
    }
#endif

        if (memObject == NULL)
        {
            AMSG("%s: Error creating memory objects.port=%d, i=%d, error=%d\n", __func__, port, i, error);
            return OCL_NO_MEMORY;
        }

        ocl->memObject[port][i] = memObject;
        //AMSG("port %d, i=%d, obj=%llx\n",port, i, (long long)memObject);
    }

    return OCL_SUCCESS;
}
static OCL_RESULT ReleaseMemObjects(ImxOcl* ocl){

    cl_mem memObject;

    if(!ocl)
        return OCL_BAD_PARAM;
    
    for(int i = OCL_MAX_PLANE_NUM -1 ; i >= 0; i--){

        memObject = ocl->memObject[OCL_PORT_TYPE_INPUT][i];
        if(memObject != NULL){
            clReleaseMemObject(memObject);
            ocl->memObject[OCL_PORT_TYPE_INPUT][i] = NULL;
        }

        memObject = ocl->memObject[OCL_PORT_TYPE_INPUT_DUP][i];
        if(memObject != NULL){
            clReleaseMemObject(memObject);
            ocl->memObject[OCL_PORT_TYPE_INPUT_DUP][i] = NULL;
        }

        memObject = ocl->memObject[OCL_PORT_TYPE_OUTPUT][i];
        if(memObject != NULL){
            clReleaseMemObject(memObject);
            ocl->memObject[OCL_PORT_TYPE_OUTPUT][i] = NULL;
        }
    }

    return OCL_SUCCESS;
}
static OCL_RESULT ReadMemObjects(ImxOcl *ocl, OCL_BUFFER* out_buf){

    cl_int errNum = 0;
    unsigned char *buf;
    int len;

    if(!ocl || !out_buf)
        return OCL_BAD_PARAM;

    if(ocl->out_buf_type != OCL_MEM_TYPE_CPU)
        return OCL_SUCCESS;

    for(int i = 0; i < OCL_MAX_PLANE_NUM ; i++){
        buf = (unsigned char *)out_buf->planes[i].vaddr;
        len = out_buf->planes[i].size;
        AMSG("ReadMemObjects ptr=%p,size=%d\n",buf, len);

        if(buf == NULL || len == 0)
            continue;

        if(len < 0 || len > MAX_BUFFER_SIZE)
            return OCL_BAD_PARAM;

        if(ocl->memObject[OCL_PORT_TYPE_OUTPUT][i] != NULL){
            errNum |= clEnqueueReadBuffer(ocl->commandQueue, ocl->memObject[OCL_PORT_TYPE_OUTPUT][i],
                        CL_TRUE, 0, (size_t)len, buf, 0, NULL, NULL);
        }
    }

    if(errNum)
        return OCL_INVALID_OPS;

    return OCL_SUCCESS;
}

__attribute__ ((unused)) static OCL_RESULT CreateImageObjects(ImxOcl* ocl, OCL_PORT port, OCL_BUFFER* buf, int width, int height){

    cl_mem_flags mem_flags;
    cl_image_desc image_desc = { 0 };
    cl_int err = CL_SUCCESS;
    void* ptr = NULL;

    if(!ocl || !buf)
        return OCL_BAD_PARAM;

    if (port >= OCL_PORT_TYPE_TOTAL)
        return OCL_BAD_PARAM;

    if(buf->plane_num > OCL_MAX_PLANE_NUM)
        return OCL_BAD_PARAM;

    if(width <= 0 || width > MAX_WIDTH)
        return OCL_BAD_PARAM;

    if(height <= 0 || height > MAX_HEIGHT)
        return OCL_BAD_PARAM;

    mem_flags = GetMemFlags(port, buf->mem_type);

    for (int i = 0; i < buf->plane_num; i++) {
        if(mem_flags & CL_MEM_USE_HOST_PTR)
            ptr = (void*)buf->planes[i].vaddr;
#ifdef OCL_VENDOR_VIV
        if(mem_flags & CL_MEM_USE_HOST_PHYSICAL_ADDR_VIV)
            ptr = (void*)buf->planes[i].paddr;
#endif
        memset(&image_desc, 0, sizeof(image_desc));
        image_desc.image_type = CL_MEM_OBJECT_IMAGE2D;
        image_desc.image_width = width;
        image_desc.image_height = height;
#ifdef OCL_VENDOR_ARM
        if(buf->mem_type == OCL_MEM_TYPE_DEVICE) {
            if (port == OCL_PORT_TYPE_INPUT_DUP) {
                if (ocl->memObject[OCL_PORT_TYPE_INPUT][i] == NULL) {
                    AMSG("Create duplicate image object failed, plane index=%d\n", i);
                    return OCL_NO_MEMORY;
                }
                image_desc.buffer = ocl->memObject[OCL_PORT_TYPE_INPUT][i];
            } else {
                image_desc.buffer = ocl->memObject[port][i];
            }
        }
#endif
        // create image ojbect
        cl_image_format image_fmt;

        if(OCL_IS_WARP_KERNEL(ocl->param.kernel_index)) {
            OCL_PIXEL_FORMAT current_format;

            if (port == OCL_PORT_TYPE_OUTPUT) {
                current_format = ocl->param.out_fmt;
            } else {
                current_format = ocl->param.in_fmt;
            }
            AMSG("warp: create image object, port: %d, format:%d\n", port, current_format);

            image_fmt.image_channel_data_type = CL_UNORM_INT8;
            switch (current_format) {
                case OCL_FORMAT_RGB888:
                case OCL_FORMAT_BGR888:
                {
                    image_fmt.image_channel_order = CL_RGB;
                    break;
                }
                case OCL_FORMAT_NV12:
                {
                    if (i == 0) {
                        image_fmt.image_channel_order = CL_R;
                    } else {
                        image_fmt.image_channel_order = CL_RG;
                        image_desc.image_width = (size_t)width / 2;
                        image_desc.image_height = (size_t)height / 2;
                    }
                    break;
                }
                case OCL_FORMAT_YUYV:
                {
                    if(port == OCL_PORT_TYPE_INPUT) {
                        image_fmt.image_channel_order = CL_RG;
                        image_desc.image_width = (size_t)width;
                        image_desc.image_height = (size_t)height;
                    } else if (port == OCL_PORT_TYPE_INPUT_DUP) {
                        image_fmt.image_channel_order = CL_RGBA;
                        image_desc.image_width = (size_t)width / 2;
                        image_desc.image_height = (size_t)height;
                    } else {
                        image_fmt.image_channel_order = CL_RG;
                        image_desc.image_width = (size_t)width;
                        image_desc.image_height = (size_t)height;
                    }
                    break;
                }
                default:
                {
                    image_fmt.image_channel_order = CL_RGBA;
                    break;
                }
            }
        } else {
            if(port == OCL_PORT_TYPE_INPUT)
                image_fmt.image_channel_order = CL_RGBA;
            else
                image_fmt.image_channel_order = CL_RGB;

            image_fmt.image_channel_data_type = CL_UNSIGNED_INT8;
        }

#ifdef OCL_VENDOR_VIV
        if(buf->mem_type == OCL_MEM_TYPE_DEVICE){
            cl_mem_properties extMemProperties[] =
            {
                (cl_mem_properties)CL_EXTERNAL_MEMORY_HANDLE_DMA_BUF_KHR,
                (cl_mem_properties)buf->planes[i].fd,
                (cl_mem_properties)CL_DEVICE_HANDLE_LIST_KHR,
                (cl_mem_properties)ocl->device,
                CL_DEVICE_HANDLE_LIST_END_KHR,
                0
            };

            ocl->imageObject[port][i] = clCreateImageWithProperties(ocl->context,
                                                extMemProperties,
                                                mem_flags,
                                                &image_fmt,
                                                &image_desc,
                                                NULL,
                                                &err);

            if(err)
                return OCL_NO_MEMORY;

            if(ocl->imageObject[port][i] == NULL)
                return OCL_NO_MEMORY;

            return OCL_SUCCESS;
        }
#endif
#if (CL_TARGET_OPENCL_VERSION == 300)
        ocl->imageObject[port][i] = clCreateImageWithProperties(ocl->context,
                                            NULL,
                                            mem_flags,
                                            &image_fmt,
                                            &image_desc,
                                            ptr,
                                            &err);

#else
        ocl->imageObject[port][i] = clCreateImage(ocl->context, mem_flags, &image_fmt, &image_desc, ptr, &err);
#endif

        if(err){
            AMSG("CreateImageObjects  err=%d\n", err);
            return OCL_NO_MEMORY;
        }

        if(ocl->imageObject[port][i] == NULL){
            AMSG("CreateImageObjects  imageObject NULL\n");
            return OCL_NO_MEMORY;
        }
    }

    return OCL_SUCCESS;
}

static OCL_RESULT ReleaseImageObjects(ImxOcl* ocl){

    cl_mem memObject;

    if(!ocl)
        return OCL_BAD_PARAM;

    for(int i = OCL_MAX_PLANE_NUM -1 ; i >= 0; i--){

        memObject = ocl->imageObject[OCL_PORT_TYPE_INPUT][i];
        if(memObject != NULL){
            clReleaseMemObject(memObject);
            ocl->imageObject[OCL_PORT_TYPE_INPUT][i] = NULL;
        }

        memObject = ocl->imageObject[OCL_PORT_TYPE_INPUT_DUP][i];
        if(memObject != NULL){
            clReleaseMemObject(memObject);
            ocl->imageObject[OCL_PORT_TYPE_INPUT_DUP][i] = NULL;
        }

        memObject = ocl->imageObject[OCL_PORT_TYPE_OUTPUT][i];
        if(memObject != NULL){
            clReleaseMemObject(memObject);
            ocl->imageObject[OCL_PORT_TYPE_OUTPUT][i] = NULL;
        }
    }

    return OCL_SUCCESS;
}
static OCL_RESULT ReadImageObjects(ImxOcl *ocl, OCL_BUFFER* out_buf, int width, int height){

    cl_int ret = 0;
    unsigned char *buf;

    if(!ocl || !out_buf)
        return OCL_BAD_PARAM;

    if(ocl->out_buf_type != OCL_MEM_TYPE_CPU)
        return OCL_SUCCESS;

    if(width <= 0 || width > MAX_WIDTH)
        return OCL_BAD_PARAM;

    if(height <= 0 || height > MAX_HEIGHT)
        return OCL_BAD_PARAM;

    size_t origin[3] = { 0, 0, 0 };
    size_t region[3] = { (size_t)width, (size_t)height, 1 };

    for (int i=0; i<out_buf->plane_num; i++) {
        buf = (unsigned char *)out_buf->planes[i].vaddr;
        ret = clEnqueueReadImage(ocl->commandQueue, ocl->imageObject[OCL_PORT_TYPE_OUTPUT][i],
                                CL_TRUE, origin, region, 0, 0, buf, 0, NULL, NULL);
    }
    if(ret)
        return OCL_INVALID_OPS;

    return OCL_SUCCESS;
}
__attribute__ ((unused)) static OCL_RESULT QueryInfo(ImxOcl* ocl){
    cl_int ret = 0;

    char buffer[1024];
    cl_ulong i;
    size_t v[3];
    cl_bool b;

    if(!ocl)
        return OCL_BAD_PARAM;

    ret |= clGetPlatformInfo (ocl->platform_id, CL_PLATFORM_NAME, 1024, buffer, NULL);
    AMSG("Platform Name: %s\n", buffer);

    ret |= clGetPlatformInfo (ocl->platform_id, CL_PLATFORM_PROFILE, 1024, buffer, NULL);
    AMSG("Platform Profile: %s\n", buffer);
 
    ret |= clGetPlatformInfo (ocl->platform_id, CL_PLATFORM_VERSION, 1024, buffer, NULL);
    AMSG("Platform Version: %s\n", buffer);
 
    ret |= clGetPlatformInfo (ocl->platform_id, CL_PLATFORM_VENDOR, 1024, buffer, NULL);
    AMSG("Platform Vendor: %s\n", buffer);

    AMSG ("QueryInfo ret1 %d\n", ret);

    ret = clGetDeviceInfo( ocl->device, CL_DEVICE_NAME, 1024, buffer, NULL);
    AMSG ("Device Name: %s\n", buffer);

    ret |= clGetDeviceInfo( ocl->device, CL_DRIVER_VERSION, 1024, buffer, NULL);
    AMSG ("Driver Version: %s\n", buffer); 

    ret |= clGetDeviceInfo (ocl->device, CL_DEVICE_PROFILE, 1024, buffer, NULL);
    AMSG ("Device Profile: %s\n", buffer);

    ret |= clGetDeviceInfo (ocl->device, CL_DEVICE_VERSION, 1024, buffer, NULL);
    AMSG ("Device Version: %s\n", buffer);

    ret |= clGetDeviceInfo (ocl->device, CL_DEVICE_VENDOR, 1024, buffer, NULL);
    AMSG ("Device Vendor: %s\n", buffer);
   
    ret |= clGetDeviceInfo (ocl->device, CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS, sizeof (cl_uint), &i, NULL);
    AMSG ("Device Max Work Item Dimensions: %zu\n", i);

    ret |= clGetDeviceInfo (ocl->device, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof (cl_uint), &i, NULL);
    AMSG ("Device Max Work Compute Units: %lu\n", i);

    ret |= clGetDeviceInfo (ocl->device, CL_DEVICE_MAX_WORK_ITEM_SIZES, sizeof (size_t) * 3, v, NULL);
    AMSG ("Device Max Work Item Size: %zu,%zu,%zu\n", v[0], v[1], v[2]);

    ret |= clGetDeviceInfo (ocl->device, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof (cl_ulong), &i, NULL);
    AMSG ("Device Max Work Group Size: %lu\n", i);
    
    ret |= clGetDeviceInfo(ocl->device, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof (cl_ulong), &i, NULL);
    AMSG ("Device Max Memory Allocation: %lu\n", i);

    ret |= clGetDeviceInfo(ocl->device, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof (cl_ulong), &i, NULL);
    AMSG ("Device Global Memory Size: %lu\n", i);

    ret |= clGetDeviceInfo(ocl->device, CL_DEVICE_MAX_CLOCK_FREQUENCY, sizeof (cl_uint), &i, NULL);
    AMSG ("Device Max Clock Frequency: %lu\n", i);

    ret |= clGetDeviceInfo(ocl->device, CL_DEVICE_MAX_SAMPLERS, sizeof (cl_uint), &i, NULL);
    AMSG ("Device CL_DEVICE_MAX_SAMPLERS %lu ret=%d\n", i, ret);

    ret = clGetDeviceInfo(ocl->device, CL_DEVICE_IMAGE_SUPPORT, sizeof (cl_uint), &i, NULL);
    AMSG ("Device CL_DEVICE_IMAGE_SUPPORT %lu ret=%d\n", i, ret);

    ret = clGetDeviceInfo(ocl->device, CL_DEVICE_MAX_CONSTANT_ARGS, sizeof (cl_uint), &i, NULL);
    AMSG ("Device CL_DEVICE_MAX_CONSTANT_ARGS %lu ret=%d\n", i, ret);

    ret = clGetDeviceInfo(ocl->device, CL_DEVICE_IMAGE2D_MAX_WIDTH, sizeof( size_t ), &v[0], NULL );
    AMSG ("Device CL_DEVICE_IMAGE2D_MAX_WIDTH %zu ret=%d\n", v[0], ret);

    ret = clGetDeviceInfo(ocl->device, CL_DEVICE_IMAGE2D_MAX_HEIGHT, sizeof( size_t ), &v[0], NULL );
    AMSG ("Device CL_DEVICE_IMAGE2D_MAX_HEIGHT %zu ret=%d\n", v[0], ret);

    ret = clGetDeviceInfo(ocl->device, CL_DEVICE_ENDIAN_LITTLE, sizeof( cl_bool ), &b, NULL );
    AMSG ("Device CL_DEVICE_ENDIAN_LITTLE %d ret=%d\n", b, ret);

    ret = clGetDeviceInfo(ocl->device, CL_DEVICE_MAX_PARAMETER_SIZE, sizeof( size_t ), &v[0], NULL );
    AMSG ("Device CL_DEVICE_MAX_PARAMETER_SIZE %zu ret=%d\n", v[0], ret);

    ret = clGetDeviceInfo( ocl->device, CL_DEVICE_MEM_BASE_ADDR_ALIGN, sizeof(cl_uint), &i, NULL );
    AMSG ("Device CL_DEVICE_MEM_BASE_ADDR_ALIGN %lu ret=%d\n", i, ret);

    AMSG ("QueryInfo ret %d\n", ret);
    if(ret)
        return OCL_INVALID_OPS;
    return OCL_SUCCESS;
}
__attribute__ ((unused)) static OCL_RESULT QueryImageFormats(ImxOcl* ocl){
    cl_int ret = 0;
    cl_uint numFormats = 0;
    clGetSupportedImageFormats (ocl->context, CL_MEM_READ_WRITE, CL_MEM_OBJECT_IMAGE2D, 0, NULL, &numFormats);

    if(numFormats == 0)
        return OCL_INVALID_OPS;

    cl_image_format * supported_formats = (cl_image_format *) malloc(sizeof(cl_image_format) * numFormats);
    if(supported_formats == NULL)
        return OCL_NO_MEMORY;

    clGetSupportedImageFormats (ocl->context, CL_MEM_READ_WRITE, CL_MEM_OBJECT_IMAGE2D, numFormats, supported_formats, NULL);

    for(cl_uint i = 0; i < numFormats; i++)
    {
    AMSG("QueryImageFormats supported_formats[%u].image_channel_order=%x type=%x\n",i, supported_formats[i].image_channel_order, supported_formats[i].image_channel_data_type  );
    }

    cl_uint base_address_alignment_2d = 0;
    ret = clGetDeviceInfo(ocl->device, CL_DEVICE_IMAGE_BASE_ADDRESS_ALIGNMENT_KHR,
                                  sizeof(base_address_alignment_2d),
                                  &base_address_alignment_2d, NULL);
    AMSG("CL_DEVICE_IMAGE_BASE_ADDRESS_ALIGNMENT base_address_alignment_2d=%d\n",base_address_alignment_2d);

    cl_uint row_pitch_alignment_2d = 0;
    ret |= clGetDeviceInfo(ocl->device, CL_DEVICE_IMAGE_PITCH_ALIGNMENT_KHR,
                                  sizeof(row_pitch_alignment_2d),
                                  &row_pitch_alignment_2d, NULL);
    AMSG("CL_DEVICE_IMAGE_PITCH_ALIGNMENT row_pitch_alignment_2d=%d\n",row_pitch_alignment_2d);
    if(ret)
        return OCL_INVALID_OPS;
    return OCL_SUCCESS;
}
static OCL_RESULT QueryExtInterface(ImxOcl* ocl){

    if(!ocl)
        return OCL_BAD_PARAM;

#ifdef OCL_VENDOR_ARM
    ocl->ImportMemoryARM = clGetExtensionFunctionAddressForPlatform(ocl->platform_id, "clImportMemoryARM");
    AMSG("QueryExtInterface ImportMemoryARM=%p\n",ocl->ImportMemoryARM);

    if(!ocl->ImportMemoryARM)
        return OCL_INVALID_OPS;

#endif
    return OCL_SUCCESS;
}

OCL_RESULT CreateOpenCL(ImxOcl** ins, bool profile_event, const char *bin_name, const char *src_name, const char *src2_name){

    OCL_RESULT ret = OCL_SUCCESS;
    ImxOcl * ocl = NULL;

    if(!bin_name || !src_name)
        return OCL_BAD_PARAM;

    ocl = (ImxOcl *)malloc(sizeof(ImxOcl));
    if(!ocl)
        return OCL_NO_MEMORY;
    
    memset(ocl, 0, sizeof(ImxOcl));

    pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
    ocl->mutex = mutex;
    ocl->profile_event = profile_event;

    *ins = ocl;

    do{
        ret = CreateContext(ocl);

        if(ret != OCL_SUCCESS)
            break;

        ret = CreateCommandQueue(ocl);

        if(ret != OCL_SUCCESS)
            break;

        ret = CreateProgram(ocl, bin_name, src_name, src2_name);
        if(ret != OCL_SUCCESS)
            break;

        ret = QueryExtInterface(ocl);

        //QueryInfo() is just used to get device info for debug
        //no need to call it each time in release mode
        // QueryInfo(ocl);
        // QueryImageFormats(ocl);

    }while(0);

    return ret;
}

static OCL_RESULT ReleaseWarpMemObjects(ImxOcl* ocl){

    cl_mem memObject;

    if(!ocl)
        return OCL_BAD_PARAM;

    for(int i = OCL_MAX_PLANE_NUM -1 ; i >= 0; i--){

        memObject = ocl->memObject[OCL_PORT_TYPE_WARP][i];
        if(memObject != NULL){
            clReleaseMemObject(memObject);
            ocl->memObject[OCL_PORT_TYPE_WARP][i] = NULL;
            AMSG("ReleaseWarpMemObjects\n");
        }
    }
    return OCL_SUCCESS;
}

OCL_RESULT ReleaseOpenCL(ImxOcl* ocl){

    if(!ocl)
        return OCL_BAD_PARAM;

    ReleaseMemObjects(ocl);
    ReleaseWarpMemObjects(ocl);

    ReleaseKernel(ocl);

    ReleaseKernelInfo(&ocl->info);

    if (ocl->context != NULL)
        clReleaseContext(ocl->context);

    if (ocl->program != NULL)
        clReleaseProgram(ocl->program);

    if (ocl->commandQueue != NULL)
        clReleaseCommandQueue(ocl->commandQueue);

    free(ocl);

    return OCL_SUCCESS;
}
OCL_RESULT SetOpenCLParam(ImxOcl* ocl, ImxOclParam * param){

    if(!ocl || !param)
        return OCL_BAD_PARAM;

    memcpy(&ocl->param, param, sizeof(ImxOclParam));

    ocl->param_set = false;
    ocl->run_cnt = 0;
    ocl->kernel_run_time = 0;
    ocl->kernel_exe_time = 0;
    ocl->total_run_time = 0;

    return OCL_SUCCESS;
}
static bool SwapUV(OCL_PIXEL_FORMAT fmt){

    if(fmt == OCL_FORMAT_YV12 || fmt == OCL_FORMAT_NV21 || fmt == OCL_FORMAT_NV61)
        return true;

    return false;
}
OCL_RESULT UpdateKernelInfo(ImxOcl* ocl){
    if(!ocl)
        return OCL_BAD_PARAM;

    switch(ocl->param.kernel_index){
        case NV12TILE_TO_NV12_INDEX:
        case YUYV_COPY_INDEX:
            ocl->info.read_column = 8;
            ocl->info.read_row = 2;
            break;
        case NV15TILE_TO_NV12_INDEX:
            ocl->info.read_column = 4;
            ocl->info.read_row = 2;
            break;
        case RGB_TO_YUV_INDEX:
            ocl->info.read_column = 4;
            ocl->info.read_row = 2;
            ocl->info.rgb_to_yuv = true;
            break;
        case RGB_TO_RGB_INDEX:
            ocl->info.read_column = 4;
            ocl->info.read_row = 2;
            break;
        case YUV_TO_YUV_INDEX:
        case NV12_TO_NV12_INDEX:
        case NV16_COPY_INDEX:
        case SBGGR10_COPY_INDEX:
            ocl->info.read_column = 16;
            ocl->info.read_row = 2;
            break;
        case YUV_TO_RGB_INDEX:
            ocl->info.read_column = 4;
            ocl->info.read_row = 2;
            ocl->info.yuv_to_rgb = true;
            break;
        case YUV_TO_RGB_SCALE_INDEX:
            ocl->info.read_column = 1;
            ocl->info.read_row = 1;
            ocl->info.scale = true;
            ocl->info.yuv_to_rgb = true;
            break;
        case YUV_TO_YUV_SCALE_INDEX:
            ocl->info.read_column = 2;
            ocl->info.read_row = 1;
            ocl->info.scale2 = true;
            break;
        case YUYV_TO_YUYV_SCALE2_INDEX:
            ocl->info.read_column = 8;
            ocl->info.read_row = 1;
            break;
        case RGB_TO_YUV_SCALE_INDEX:
            ocl->info.read_column = 2;
            ocl->info.read_row = 1;
            ocl->info.scale2 = true;
            ocl->info.rgb_to_yuv = true;
            break;
        case RGB_TO_RGB_SCALE_INDEX:
            ocl->info.read_column = 1;
            ocl->info.read_row = 1;
            ocl->info.scale = true;
            break;
        default:
            break;
    }

    if(ocl->param.interlace)
        ocl->info.deinterlace = 1;
    else
        ocl->info.deinterlace = 0;

    ocl->info.range_color = ocl->param.range_color;
    ocl->info.rotate = ocl->param.rotate;
    ocl->info.ocl_method = ocl->param.ocl_method;
    ocl->info.padding_value = ocl->param.padding_value;

    ocl->info.in_fmt = ocl->param.in_fmt;
    ocl->info.out_fmt = ocl->param.out_fmt;
    ocl->info.in_bytes = GetFormatBpp(ocl->info.in_fmt, 0) / 8;
    ocl->info.out_bytes = GetFormatBpp(ocl->info.out_fmt, 0) / 8;
    if(ocl->info.in_fmt != ocl->info.out_fmt)
        ocl->info.csc = true;

    if(ocl->info.in_fmt == OCL_FORMAT_NV15_TILED &&
        ocl->param.src_info.stride < ocl->param.src_stride){
        ocl->param.src_info.stride = ocl->param.src_stride;
    }
    ocl->info.swap_in_uv = SwapUV(ocl->info.in_fmt);

    memcpy(&ocl->info.src_info, &ocl->param.src_info, sizeof(BufInfo));
    memcpy(&ocl->info.dst_info, &ocl->param.dst_info, sizeof(BufInfo));

    AMSG("UpdateKernelInfo: read_column=%d,row=%d rotate=%d, range_color=%d, out_fmt=%d, out_bytes=%d\n",
        ocl->info.read_column, ocl->info.read_row, ocl->info.rotate, ocl->info.range_color, ocl->info.out_fmt, ocl->info.out_bytes);

    return OCL_SUCCESS;
}
OCL_RESULT OpenCLConvert(ImxOcl* ocl, OCL_BUFFER* in_buf, OCL_BUFFER* out_buf){

    OCL_RESULT ret = OCL_SUCCESS;
    size_t globalWorkSize[2];
    size_t localWorkSize[2];
    bool set_local = false;
    cl_int errNum = 0;
    int arg_index = 0;
    cl_kernel kernel = 0;
    cl_event out_event;
    struct timeval tv, tv1;
    bool use_image_object_in = false;
    bool use_image_object_out = false;
    int dummy_offset = 0;

    if(!ocl)
        return OCL_BAD_PARAM;

    if(ocl->profile_event)
        gettimeofday (&tv, NULL);

    ret = CreateMemObjects(ocl, OCL_PORT_TYPE_INPUT, in_buf);
    if(ret)
        return ret;

    ret = CreateMemObjects(ocl, OCL_PORT_TYPE_OUTPUT, out_buf);
    if(ret)
        return ret;

    if(ocl->memObject[OCL_PORT_TYPE_INPUT][0] == NULL ||
        ocl->memObject[OCL_PORT_TYPE_OUTPUT][0] == NULL ){
        AMSG("RunOpenCL memory error\n");
        return OCL_BAD_PARAM;
    }

//performance on i.mx8 is poor so only call for i.mx95
//image objects requires 64 bytes CL_DEVICE_IMAGE_PITCH_ALIGNMENT and
// 32 bytes CL_DEVICE_IMAGE_BASE_ADDRESS_ALIGNMENT
#if 0
    if(ocl->param.kernel_index == RGBA_TO_RGB_SCALE_INDEX){
        ret = CreateImageObjects(ocl, OCL_PORT_TYPE_INPUT, in_buf, ocl->param.src_width, ocl->param.src_height);
        if(ret){
            AMSG("CreateImageObjects input fail w=%d,h=%d\n",ocl->param.width, ocl->param.height);
            return ret;
        }

        ret = CreateImageObjects(ocl, OCL_PORT_TYPE_OUTPUT, out_buf, ocl->param.width, ocl->param.height);
        if(ret){
            AMSG("CreateImageObjects output fail w=%d,h=%d\n",ocl->param.width, ocl->param.height);
            return ret;
        }
    }
#endif

    if(OCL_IS_WARP_KERNEL(ocl->param.kernel_index)){

        kernel = ocl->kernel[ocl->param.kernel_index - RGB_WARP_INDEX + 1];

        ret = CreateImageObjects(ocl, OCL_PORT_TYPE_INPUT, in_buf, ocl->param.src_width, ocl->param.src_height);
        if(ret){
            AMSG("CreateImageObjects input fail w=%d,h=%d\n",ocl->param.src_width, ocl->param.src_height);
            return ret;
        }

        if (ocl->param.kernel_index == YUYV_TO_YUYV_WARP_INDEX
            || ocl->param.kernel_index == YUYV_TO_RGB_SCALE_WARP_INDEX) {
            ret = CreateImageObjects(ocl, OCL_PORT_TYPE_INPUT_DUP, in_buf, ocl->param.src_width, ocl->param.src_height);
            if(ret){
                AMSG("CreateImageObjects duplicate fail w=%d,h=%d\n",ocl->param.src_width, ocl->param.src_height);
                return ret;
            }
        }

        if (ocl->param.kernel_index <= YUYV_TO_YUYV_WARP_INDEX) {
            ret = CreateImageObjects(ocl, OCL_PORT_TYPE_OUTPUT, out_buf, ocl->param.dst_width, ocl->param.dst_height);
            if(ret){
                AMSG("CreateImageObjects output fail w=%d,h=%d\n",ocl->param.dst_width, ocl->param.dst_height);
                return ret;
            }
        }
    }else{
        if(ocl->param.kernel_index == TEST_INDEX)
            kernel = ocl->kernel[0];
        else
            kernel = ocl->kernel[ocl->kernel_num - 1];
    }

    pthread_mutex_lock(&ocl->mutex);

    if(ocl->imageObject[OCL_PORT_TYPE_INPUT][0] != NULL){
        for(int i = 0; i < OCL_MAX_PLANE_NUM; i++){
            if (ocl->imageObject[OCL_PORT_TYPE_INPUT][i] != NULL){
                errNum |= clSetKernelArg(kernel, arg_index ++,
                    sizeof(cl_mem), &ocl->imageObject[OCL_PORT_TYPE_INPUT][i]);
            }
        }
        use_image_object_in = true;
    }

    if(ocl->imageObject[OCL_PORT_TYPE_INPUT_DUP][0] != NULL){
        for(int i = 0; i < OCL_MAX_PLANE_NUM; i++){
            if (ocl->imageObject[OCL_PORT_TYPE_INPUT_DUP][i] != NULL){
                errNum |= clSetKernelArg(kernel, arg_index ++,
                    sizeof(cl_mem), &ocl->imageObject[OCL_PORT_TYPE_INPUT_DUP][i]);
            }
        }
        use_image_object_in = true;
    }

    if(ocl->imageObject[OCL_PORT_TYPE_OUTPUT][0] != NULL){
        for(int i = 0; i < OCL_MAX_PLANE_NUM; i++){
            if (ocl->imageObject[OCL_PORT_TYPE_OUTPUT][i] != NULL){
                errNum |= clSetKernelArg(kernel, arg_index ++,
                    sizeof(cl_mem), &ocl->imageObject[OCL_PORT_TYPE_OUTPUT][i]);
            }
        }
        use_image_object_out = true;
    }

    if(!use_image_object_in){
        for(int i = 0; i < OCL_MAX_PLANE_NUM; i++){
            if (ocl->memObject[OCL_PORT_TYPE_INPUT][i] != NULL){
                errNum |= clSetKernelArg(kernel, arg_index ++,
                    sizeof(cl_mem), &ocl->memObject[OCL_PORT_TYPE_INPUT][i]);

                if( i >= 1){
                    errNum |= clSetKernelArg(kernel, arg_index ++, sizeof(cl_int),
                        (in_buf->mem_type == OCL_MEM_TYPE_DEVICE ? &(in_buf->planes[i].offset) : &dummy_offset));
                }
            }
        }
    }

    if(!use_image_object_out){
        for(int i = 0; i < OCL_MAX_PLANE_NUM; i++){
            if (ocl->memObject[OCL_PORT_TYPE_OUTPUT][i] != NULL){
                errNum |= clSetKernelArg(kernel, arg_index ++,
                    sizeof(cl_mem), &ocl->memObject[OCL_PORT_TYPE_OUTPUT][i]);

                if( i >= 1){
                    errNum |= clSetKernelArg(kernel, arg_index ++, sizeof(cl_int),
                        (out_buf->mem_type == OCL_MEM_TYPE_DEVICE ? &(out_buf->planes[i].offset) : &dummy_offset));
                }
            }
        }
    }

    if(!ocl->param_set){

        if(ocl->param.kernel_index == TEST_INDEX){
            errNum |= clSetKernelArg(kernel, arg_index++, sizeof(BufInfo), &(ocl->param.src_info));
            errNum |= clSetKernelArg(kernel, arg_index++, sizeof(BufInfo), &(ocl->param.dst_info));
        }

        if(OCL_IS_WARP_KERNEL(ocl->param.kernel_index)) {
            if (ocl->param.kernel_index >= RGB_SCALE_WARP_INDEX) {
                errNum |= clSetKernelArg(kernel, arg_index++, sizeof(BufInfo), &(ocl->param.src_info));
                errNum |= clSetKernelArg(kernel, arg_index++, sizeof(BufInfo), &(ocl->param.dst_info));
            }

            if (ocl->memObject[OCL_PORT_TYPE_WARP][0] != NULL){
                errNum |= clSetKernelArg(kernel, arg_index ++,
                    sizeof(cl_mem), &ocl->memObject[OCL_PORT_TYPE_WARP][0]);
            } else {
                pthread_mutex_unlock(&ocl->mutex);
                AMSG("No warp mem object\n");
                return OCL_INVALID_OPS;
            }

            if (ocl->param.kernel_index >= RGB_SCALE_WARP_INDEX) {
                errNum |= clSetKernelArg(kernel, arg_index++, sizeof(WarpInfo), &(ocl->param.warp_info));
            } else {
                errNum |= clSetKernelArg(kernel, arg_index++, sizeof(int), &(ocl->param.warp_info.stride));
            }
        }
        ocl->param_set = true;
    }

    if (errNum != CL_SUCCESS) {
        pthread_mutex_unlock(&ocl->mutex);
        AMSG("OpenCLProcessProcess clSetKernelArg error\n");
        return OCL_INVALID_OPS;
    }

    globalWorkSize[0] = ocl->param.width;
    globalWorkSize[1] = ocl->param.height;

    errNum = clEnqueueNDRangeKernel(ocl->commandQueue, kernel,
                                2, NULL, globalWorkSize, set_local ? localWorkSize: NULL,
                                0, NULL, &out_event);
    AMSG("OpenCLProcessProcess clEnqueueNDRangeKernel errNum %d\n", errNum);
    if (errNum != CL_SUCCESS) {
        pthread_mutex_unlock(&ocl->mutex);
        AMSG("OpenCLProcessProcess clEnqueueNDRangeKernel err %d\n", errNum);
        ReleaseMemObjects(ocl);
        return OCL_INVALID_OPS;
    }

    errNum = clWaitForEvents(1, &out_event);
    if(errNum != CL_SUCCESS){
        pthread_mutex_unlock(&ocl->mutex);
        AMSG("OpenCLProcessProcess clWaitForEvents err %d\n", errNum);
        ReleaseMemObjects(ocl);
        return OCL_INVALID_OPS;
    }

    if(ocl->profile_event){
        cl_ulong queued_ts = 0;
        cl_ulong start_ts = 0;
        cl_ulong end_ts = 0;
        size_t return_bytes;

        errNum |= clGetEventProfilingInfo(out_event, CL_PROFILING_COMMAND_QUEUED, sizeof(cl_ulong),
            &queued_ts, &return_bytes);

        errNum |= clGetEventProfilingInfo(out_event, CL_PROFILING_COMMAND_START, sizeof(cl_ulong),
            &start_ts, &return_bytes);

        errNum |= clGetEventProfilingInfo(out_event, CL_PROFILING_COMMAND_END, sizeof(cl_ulong),
            &end_ts, &return_bytes);

        if(errNum != CL_SUCCESS){
            AMSG("clGetEventProfilingInfo failed errNum=%d\n", errNum);
        } else {
            ocl->kernel_run_time += (end_ts - queued_ts)/1000;
            ocl->kernel_exe_time += (end_ts - start_ts)/1000;
        }
    }

    clReleaseEvent(out_event);

    ocl->run_cnt ++;

    //ignore return value
    if(use_image_object_out){
        if(OCL_IS_WARP_KERNEL(ocl->param.kernel_index)){
            ReadImageObjects(ocl, out_buf, ocl->param.dst_width, ocl->param.dst_height);
        } else {
            ReadImageObjects(ocl, out_buf, ocl->param.width, ocl->param.height);
        }
    }else
        ReadMemObjects(ocl, out_buf);

    if(use_image_object_in || use_image_object_out)
        ReleaseImageObjects(ocl);

    ReleaseMemObjects(ocl);
    pthread_mutex_unlock(&ocl->mutex);

    if(ocl->profile_event){
        gettimeofday (&tv1, NULL);
        ocl->total_run_time += (tv1.tv_sec-tv.tv_sec)*1000000+(tv1.tv_usec-tv.tv_usec);
    }

    return OCL_SUCCESS;
}
OCL_RESULT GetRunTime(ImxOcl* ocl, int * run_time, int * kernel_time){

    if(!ocl || !run_time || !kernel_time)
        return OCL_BAD_PARAM;

    if(ocl->run_cnt > 0){
        *run_time = (int)(ocl->total_run_time/ocl->run_cnt);
        *kernel_time = (int)(ocl->kernel_exe_time/ocl->run_cnt);
    }else{
        *run_time = 0;
        *kernel_time = 0;
    }

    return OCL_SUCCESS;
}

OCL_RESULT SetCoordinateParam(ImxOcl* ocl, OCL_BUFFER* buf)
{
    return CreateMemObjects (ocl, OCL_PORT_TYPE_WARP, buf);
}
