/**
 *  Copyright 2023-2026 NXP
 *
 * SPDX-License-Identifier: BSD-3-Clause
 *
**/
#include <stdbool.h>
#include <stdint.h>
#include "ocl_converter_utils.h"

#define Align(ptr,align)    (((int)(ptr)+(align)-1)/(align)*(align))

int GetPlaneCount(enum ocl_pixel_format format){
    if(format == OCL_FORMAT_RGBP888)
        return 3;

    if(isRGBFormat(format))
        return 1;

    switch(format){
        case OCL_FORMAT_P010:
        case OCL_FORMAT_I420:
        case OCL_FORMAT_YV12:
        case OCL_FORMAT_I422:
        case OCL_FORMAT_I444:
            return 3;
        case OCL_FORMAT_NV12:
        case OCL_FORMAT_NV12_TILED:
        case OCL_FORMAT_NV21:
        case OCL_FORMAT_NV15:
        case OCL_FORMAT_NV15_TILED:
        case OCL_FORMAT_NV16:
        case OCL_FORMAT_NV61:
            return 2;
        case OCL_FORMAT_YUYV:
        case OCL_FORMAT_UYVY:
        case OCL_FORMAT_VYUY:
            return 1;
        default:
            return 0;
    }
}
int GetFormatBpp(enum ocl_pixel_format format, int plane){

    if(plane >= GetPlaneCount(format))
        return 0;

    switch(format){
        case OCL_FORMAT_RGBA8888:
        case OCL_FORMAT_RGBX8888:
        case OCL_FORMAT_BGRX8888:
        case OCL_FORMAT_BGRA8888:
        case OCL_FORMAT_GBRX8888:
        case OCL_FORMAT_XRGB8888:
        case OCL_FORMAT_XBGR8888:
        case OCL_FORMAT_ABGR8888:
            return 32;
        case OCL_FORMAT_RGBP888:
            /* each plane is 8 bits per pixel */
            return 8;
        case OCL_FORMAT_RGB888:
        case OCL_FORMAT_BGR888:
        case OCL_FORMAT_GBR888:
            return 24;
        case OCL_FORMAT_RGB565:
        case OCL_FORMAT_SBGGR10:
            return 16;
        case OCL_FORMAT_I420:
        case OCL_FORMAT_YV12:
            if(plane == 0)
                return 8;
            else
                return 2;
        case OCL_FORMAT_I422:
        case OCL_FORMAT_NV12:
        case OCL_FORMAT_NV12_TILED:
        case OCL_FORMAT_NV21:
            if(plane == 0)
                return 8;
            else
                return 4;
        case OCL_FORMAT_NV15:
        case OCL_FORMAT_NV15_TILED:
            if(plane == 0)
                return 10;
            else
                return 5;

        case OCL_FORMAT_P010:
            if(plane == 0)
                return 16;
            else
                return 8;
        case OCL_FORMAT_YUYV:
        case OCL_FORMAT_UYVY:
        case OCL_FORMAT_VYUY:
            return 16;
        case OCL_FORMAT_NV16:
        case OCL_FORMAT_NV61:
        case OCL_FORMAT_I444:
            return 8;
        default:
            return 0;
    }
}
int GetPlaneSize(OCL_FORMAT * fmt, int plane){
    int bpp;
    int size = 0;
    int bytesperline;

    if(!fmt)
        return 0;
    
    if(plane < 0 || plane >= GetPlaneCount(fmt->format)){
        return 0;
    }

    if(fmt->right > MAX_WIDTH || fmt->width > MAX_WIDTH)
        return -1;

    if(fmt->bottom > MAX_HEIGHT || fmt->height > MAX_HEIGHT)
        return -1;

    if(fmt->width < 0 || fmt->height < 0)
        return -1;

    bpp = GetFormatBpp(fmt->format, plane);

    if(fmt->stride < fmt->right){
        if(fmt->width < fmt->right)
            fmt->stride = fmt->right;
        else
            fmt->stride = fmt->width;
    }

    if(fmt->sliceheight < fmt->bottom){
        if(fmt->height < fmt->bottom)
            fmt->sliceheight = fmt->bottom;
        else
            fmt->sliceheight = fmt->height;
    }

    {
        int64_t size64 = (int64_t)fmt->stride * fmt->sliceheight * bpp / 8;
        if (size64 <= 0 || size64 > MAX_BUFFER_SIZE)
            return -1;
        size = (int)size64;
    }

    if(fmt->format == OCL_FORMAT_NV15_TILED || fmt->format == OCL_FORMAT_NV12_TILED){
        int hs = 7;
        int height;
        int bit = (fmt->format == OCL_FORMAT_NV15_TILED)?10:8;
        if(fmt->interlace > 0){
            hs ++;
        }

        bytesperline = fmt->width * bit/8;
        bytesperline = Align(bytesperline, 1 << 3);
        bytesperline = Align(bytesperline, 256);
        height = Align(fmt->height, 1 << hs);
        fmt->stride = bytesperline;
        fmt->sliceheight = height;
        if (plane == 0){
            size = bytesperline * height;
        }else if (plane == 1){
            int aligned_height = Align(height, 1 << (hs + 1));
            if (bytesperline * aligned_height > MAX_BUFFER_SIZE * 2)
                return -1;
            size = (bytesperline * aligned_height) >> 1;
        }
    }
    if (size > MAX_BUFFER_SIZE)
        return -1;

#ifdef OCL_VENDOR_VIV
    size = Align(size, 64);
#endif
#ifdef OCL_VENDOR_ARM
    if(plane == 0)
        size = Align(size, 128);
#endif

    return size;
}
bool isRGBFormat(enum ocl_pixel_format format){
    return (format >= OCL_FORMAT_RGB_START && format < OCL_FORMAT_RGB_END) ? true : false;
}
bool isYUVFormat(enum ocl_pixel_format format){
    return (format >= OCL_FORMAT_YUV_START && format < OCL_FORMAT_YUV_END) ? true : false;
}
