/**
 *  Copyright 2025-2026 NXP
 *
 * SPDX-License-Identifier: BSD-3-Clause
 *
**/

//whole kernel printed when enable debug macro
//#define DUMP_KERNEL
//#define DEBUG
#define LOG_TAG "ocl_kernel_info"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "ocl_kernel_info.h"
#include "ocl_converter_utils.h"


static const char call_get_src_coordinate1_func[] = {
    "float2 coords = get_src_coordinate(x - DST_LEFT, y - DST_TOP);\n"
};

static const char call_get_src_coordinate2_func[] = {
    "float2 coords = get_src_coordinate(x - DST_LEFT, y - DST_TOP);\n"
    "float2 coords2 = get_src_coordinate(x + 1 - DST_LEFT, y - DST_TOP);\n"
};
static const char get_src_adjacent_coordinate_float[] = {
    "int4 coords_a;\n"
    "coords_a.x = clamp((int)floor(coords.x), SRC_LEFT, SRC_RIGHT - 1);\n"
    "coords_a.y = clamp((int)floor(coords.y), SRC_TOP, SRC_BOTTOM - 1);\n"
    "coords_a.z = clamp((int)floor(coords.x) + 1, SRC_LEFT, SRC_RIGHT - 1);\n"
    "coords_a.w = clamp((int)floor(coords.y) + 1, SRC_TOP, SRC_BOTTOM - 1);\n"
};
static const char get_src_adjacent_coordinate2_float[] = {
    "int4 coords_b;\n"
    "coords_b.x = clamp((int)floor(coords2.x), SRC_LEFT, SRC_RIGHT - 1);\n"
    "coords_b.y = coords_a.y;\n"
    "coords_b.z = clamp((int)floor(coords2.x) + 1, SRC_LEFT, SRC_RIGHT - 1);\n"
    "coords_b.w = coords_a.w;\n"
};
static const char get_src_adjacent_ab_float[] = {
    "float a = coords.x - floor(coords.x);\n"
    "float b = coords.y - floor(coords.y);\n"
};
static const char get_src_adjacent_cd_float[] = {
    "float c = coords2.x - floor(coords2.x);\n"
    "float d = b;\n"
};

static const char read_yuv_from_yuyv[] = {
"uchar3 read_yuv_from_yuyv(__global const uchar * in, int index){\n"
"	uchar3 data;\n"
"	if(index & 2){\n"
"		data.x = in[index];\n"
"		data.y = in[index - 1];\n"
"		data.z = in[index + 1];\n"
"	}else{\n"
"		data.x = in[index];\n"
"		data.y = in[index + 1];\n"
"		data.z = in[index + 3];\n"
"	}\n"
"	return data;\n"
"}\n"
};
static const char read_yuv_from_uyvy[] = {
"uchar3 read_yuv_from_uyvy(__global const uchar * in, int index){\n"
"	uchar3 data;\n"
"	if(index & 2){\n"
"		data.z = in[index];\n"
"		data.x = in[index + 1];\n"
"		data.y = in[index - 2];\n"
"	}else{\n"
"		data.y = in[index];\n"
"		data.x = in[index + 1];\n"
"		data.z = in[index + 2];\n"
"	}\n"
"	return data;\n"
"}\n"
};
static const char read_yuv_from_vyuy[] = {
"uchar3 read_yuv_from_vyuy(__global const uchar * in, int index){\n"
"	uchar3 data;\n"
"	if(index & 2){\n"
"		data.y = in[index];\n"
"		data.x = in[index + 1];\n"
"		data.z = in[index - 2];\n"
"	}else{\n"
"		data.z = in[index];\n"
"		data.x = in[index + 1];\n"
"		data.y = in[index + 2];\n"
"	}\n"
"	return data;\n"
"}\n"
};
static const char get_tile_src_idx_func[] = {
    "int get_tile_src_idx(int x, int y, int stride){\n"
	"return ((x + stride * (y >> 7)) << 7 ) + ((y & 0x7F) << 3);\n"
    "}\n"
};

static const char ten_to_eight_func[] = {
"void ten_to_eight(__global uchar *input, __global uchar *output, uchar byte_loc, int x){\n"
"	uchar byte_cnt = 8 - byte_loc;\n"
"	uchar8 input_bytes = vload8(0, input + byte_loc);\n"
"	if(byte_cnt < 5){\n"
"		uchar4 temp_bytes = vload4(0, input + 1024);\n"
"		vstore3(input_bytes.s123, 0, output);\n"
"		vstore4(temp_bytes, 0, output+7-byte_loc);\n"
"		input_bytes.s1234 = vload4(0, output);\n"
"	}\n"
"	uint4 shift = {0,10,20,30};\n"
"	unsigned int bit_pos = x * 10;\n"
"	shift = (shift + bit_pos) & 7;\n"
"	uchar4 output_bytes = input_bytes.s0123 << shift;\n"
"	uint4  temp_output = convert_uint4(input_bytes.s1234);\n"
"	output_bytes |= convert_uchar4(temp_output >> (8 - shift));\n"
"	vstore4(output_bytes, 0, output);\n"
"}\n"
};
static const char convert_nv15_tile_to_nv12_func[] = {
    "int sx = src_x/4*5;\n"
    "uchar byte_loc = sx & 7;\n"
    "sx &= ~7;\n"
    "int2 src_idx;\n"
    "src_idx.x = get_tile_src_idx(sx, src_y, SRC_STRIDE);\n"
    "src_idx.y = get_tile_src_idx(sx, src_y + 1, SRC_STRIDE);\n"
    "int src_2_idx = get_tile_src_idx(sx, y/2, SRC_STRIDE);\n"
    "ten_to_eight(in + src_idx.x, out + dst_idx.x, byte_loc, src_x);\n"
    "ten_to_eight(in + src_idx.y, out + dst_idx.y, byte_loc, src_x);\n"
    "ten_to_eight(in_2 + in_2_offset + src_2_idx, out_2 + out_2_offset + dst_2_idx, byte_loc, src_x);\n"
};
static const char rgba_to_rgb_func[] = {
	"uchar16 data_rgba = vload16(0, in + src_idx.x);\n"
	"uchar16 data_rgba_2 = vload16(0, in + src_idx.y);\n"
	"vstore8(data_rgba.s01245689, 0, out + dst_idx.x);\n"
	"vstore4(data_rgba.sacde, 0, out + dst_idx.x + 8);\n"
	"vstore8(data_rgba_2.s01245689, 0, out + dst_idx.y);\n"
	"vstore4(data_rgba_2.sacde, 0, out + dst_idx.y + 8);\n"
};
static const char bgr_to_rgb_func[] = {
    "uchar16 data_bgr;\n"
    "uchar16 data_bgr_2;\n"
    "data_bgr.lo = vload8(0, in + src_idx.x);\n"
    "data_bgr.s89ab = vload4(0, in + src_idx.x + 8);\n"
    "data_bgr_2.lo = vload8(0, in + src_idx.y);\n"
    "data_bgr_2.s89ab = vload4(0, in + src_idx.y + 8);\n"
    "vstore8(data_bgr.s21054387, 0, out + dst_idx.x);\n"
    "vstore4(data_bgr.s6ba9, 0, out + dst_idx.x + 8);\n"
    "vstore8(data_bgr_2.s21054387, 0, out + dst_idx.y);\n"
    "vstore4(data_bgr_2.s6ba9, 0, out + dst_idx.y + 8);\n"
};
static const char sbggr10_to_rgb_func[] = {
    "ushort4 data_sbggr = vload4(0, (__global const ushort *)(in + src_idx.x));\n"
    "ushort4 data_sbggr_2 = vload4(0, (__global const ushort *)(in + src_idx.y));\n"
    "ushort4 data_short = (data_sbggr & (ushort4)(0x3FFu)) >> (ushort4)(2);\n"
    "ushort4 data_short2 = (data_sbggr_2 & (ushort4)(0x3FFu)) >> (ushort4)(2);\n"
    "uchar4 data_0 = convert_uchar4(data_short);\n"
    "uchar4 data_1 = convert_uchar4(data_short2);\n"
    "uchar8 data_rgb_8 = (uchar8)(data_1.y, data_0.y, data_0.x, data_1.y, data_0.y, data_0.x, data_1.w, data_0.w );\n"
    "uchar4 data_rgb_4 = (uchar4)(data_0.z, data_1.w, data_0.w, data_0.z);\n"
    "uchar8 data_rgb_8_2 = (uchar8)(data_1.y, data_1.x, data_0.x, data_1.y, data_1.x, data_0.x, data_1.w, data_1.z );\n"
    "uchar4 data_rgb_4_2 = (uchar4)(data_0.z, data_1.w, data_1.z, data_0.z);\n"
    "vstore8(data_rgb_8, 0, out + dst_idx.x);\n"
    "vstore4(data_rgb_4, 0, out + dst_idx.x + 8);\n"
    "vstore8(data_rgb_8_2, 0, out + dst_idx.y);\n"
    "vstore4(data_rgb_4_2, 0, out + dst_idx.y + 8);\n"
};
static const char call_get_scale_data_from_4_coordinates_func[] = {
    "uchar3 dst_bytes = get_scale_data_from_4_coordinates(data_yuv_0, data_yuv_1, data_yuv_2, data_yuv_3, a, b);\n"
};
static const char call_get_scale_data_from_8_coordinates_func[] = {
    "uchar3 dst_bytes = get_scale_data_from_4_coordinates(data_yuv_0, data_yuv_1, data_yuv_2, data_yuv_3, a, b);\n"
    "uchar3 dst_bytes2 = get_scale_data_from_4_coordinates(data_yuv_4, data_yuv_5, data_yuv_6, data_yuv_7, c, d);\n"
};
static const char call_get_scale_data_from_4_coordinates_rgb_func[] = {
    "uchar3 dst_bytes = get_scale_data_from_4_coordinates(data_rgb_0, data_rgb_1, data_rgb_2, data_rgb_3, a, b);\n"
};
static const char call_get_scale_data_from_8_coordinates_rgb_func[] = {
    "uchar3 dst_bytes = get_scale_data_from_4_coordinates(data_rgb_0, data_rgb_1, data_rgb_2, data_rgb_3, a, b);\n"
    "uchar3 dst_bytes2 = get_scale_data_from_4_coordinates(data_rgb_4, data_rgb_5, data_rgb_6, data_rgb_7, c, d);\n"
};

static const char range_full_to_limited_data_y_8_2[] = {
    "data_y0 = convert_uchar8_sat_rte(convert_float8(data_y0) * 0.858824f + 16);\n"
    "data_y1 = convert_uchar8_sat_rte(convert_float8(data_y1) * 0.858824f + 16);\n"
};
static const char range_full_to_limited_data_uv_8_2[] = {
    "float8 data_uv_f = convert_float8(data_uv) - 128;\n"
    "data_uv = convert_uchar8_sat_rte(data_uv_f * 0.878431f + 128);\n"
};
static const char range_full_to_limited_data_y_16_2[] = {
    "data_y0 = convert_uchar16_sat_rte(convert_float16(data_y0) * 0.858824f + 16);\n"
    "data_y1 = convert_uchar16_sat_rte(convert_float16(data_y1) * 0.858824f + 16);\n"
};
static const char range_full_to_limited_data_u_16_2[] = {
    "float16 data_u0_f = convert_float16(data_u0) - 128;\n"
    "float16 data_u1_f = convert_float16(data_u1) - 128;\n"
    "data_u0 = convert_uchar16_sat_rte(data_u0_f * 0.878431f + 128);\n"
    "data_u1 = convert_uchar16_sat_rte(data_u1_f * 0.878431f + 128);\n"
};
static const char range_full_to_limited_data_v_16_2[] = {
    "float16 data_v0_f = convert_float16(data_v0) - 128;\n"
    "float16 data_v1_f = convert_float16(data_v1) - 128;\n"
    "data_v0 = convert_uchar16_sat_rte(data_v0_f * 0.878431f + 128);\n"
    "data_v1 = convert_uchar16_sat_rte(data_v1_f * 0.878431f + 128);\n"
};
static const char range_limited_to_full_data_y_16_2[] = {
    "data_y0 = convert_uchar16_sat_rte(convert_float16(data_y0) * 1.16438f - 18.6301f);\n"
    "data_y1 = convert_uchar16_sat_rte(convert_float16(data_y1) * 1.16438f - 18.6301f);\n"
};
static const char range_limited_to_full_data_u_16_2[] = {
    "float16 data_u0_f = convert_float16(data_u0) - 128;\n"
    "float16 data_u1_f = convert_float16(data_u1) - 128;\n"
    "data_u0 = convert_uchar16_sat_rte(data_u0_f * 1.13839f + 128);\n"
    "data_u1 = convert_uchar16_sat_rte(data_u1_f * 1.13839f + 128);\n"
};
static const char range_limited_to_full_data_v_16_2[] = {
    "float16 data_v0_f = convert_float16(data_v0) - 128;\n"
    "float16 data_v1_f = convert_float16(data_v1) - 128;\n"
    "data_v0 = convert_uchar16_sat_rte(data_v0_f * 1.13839f + 128);\n"
    "data_v1 = convert_uchar16_sat_rte(data_v1_f * 1.13839f + 128);\n"
};
static const char convert_data_y_float_4_2[] = {
    "float4 data_y0_f = convert_float4(data_y0);\n"
    "float4 data_y1_f = convert_float4(data_y1);\n"
};
static const char convert_data_uv_float_4_2[] = {
    "float4 data_uv_f = convert_float4(data_uv) - 128;\n"
    "float2 data_uv_f2_0 = data_uv_f.lo;\n"
    "float2 data_uv_f2_1 = data_uv_f.hi;\n"
};
static const char convert_data_rgba_float_8[] = {
	"float3 data_rgb_f0 = convert_float3(data_rgb_0);\n"
	"float3 data_rgb_f1 = convert_float3(data_rgb_1);\n"
	"float3 data_rgb_f2 = convert_float3(data_rgb_2);\n"
	"float3 data_rgb_f3 = convert_float3(data_rgb_3);\n"
	"float3 data_rgb_f4 = convert_float3(data_rgb_4);\n"
	"float3 data_rgb_f5 = convert_float3(data_rgb_5);\n"
	"float3 data_rgb_f6 = convert_float3(data_rgb_6);\n"
	"float3 data_rgb_f7 = convert_float3(data_rgb_7);\n"
};
static const char convert_data_yuv_to_rgb_y_range[] = {
    "data_y0_f -= 16;\n"
    "data_y1_f -= 16;\n"
};

static const char convert_data_rgb_to_yuv_y_range[] = {
    "data_y_f += 16;\n"
};

static const char get_YUV_TO_RGB_temp_UV_func[] = {
    "float3 get_YUV_TO_RGB_temp_UV(float2 uv_src_f, float2 u12_param, float2 y2v1_param){\n"
	"   float3 uv_temp;\n"
	"   uv_temp.x = uv_src_f.y * y2v1_param.x;\n"
	"   uv_temp.y = dot(uv_src_f, u12_param);\n"
	"   uv_temp.z = uv_src_f.x * y2v1_param.y;\n"
	"   return uv_temp;\n"
    "}\n"
};

static const char yuv_to_rgb_get_uv_temp_2[] = {
    "float3 uv_temp = get_YUV_TO_RGB_temp_UV(data_uv_f2_0, u12_param, y2v1_param);\n"
    "float3 uv_temp2 = get_YUV_TO_RGB_temp_UV(data_uv_f2_1, u12_param, y2v1_param);\n"
};
static const char yuv_to_rgb_convert_4_2[] = {
    "float3 rgb_0 = x_param * data_y0_f.x + uv_temp;\n"
    "float3 rgb_1 = x_param * data_y0_f.y + uv_temp;\n"
    "float3 rgb_2 = x_param * data_y0_f.z + uv_temp2;\n"
    "float3 rgb_3 = x_param * data_y0_f.w + uv_temp2;\n"
    "float3 rgb_4 = x_param * data_y1_f.x + uv_temp;\n"
    "float3 rgb_5 = x_param * data_y1_f.y + uv_temp;\n"
    "float3 rgb_6 = x_param * data_y1_f.z + uv_temp2;\n"
    "float3 rgb_7 = x_param * data_y1_f.w + uv_temp2;\n"
};
static const char convert_data_rgb_uchar3_4_2[] = {
    "uchar3 dst_bytes_0 = convert_uchar3_sat_rte(rgb_0);\n"
    "uchar3 dst_bytes_1 = convert_uchar3_sat_rte(rgb_1);\n"
    "uchar3 dst_bytes_2 = convert_uchar3_sat_rte(rgb_2);\n"
    "uchar3 dst_bytes_3 = convert_uchar3_sat_rte(rgb_3);\n"
    "uchar3 dst_bytes_4 = convert_uchar3_sat_rte(rgb_4);\n"
    "uchar3 dst_bytes_5 = convert_uchar3_sat_rte(rgb_5);\n"
    "uchar3 dst_bytes_6 = convert_uchar3_sat_rte(rgb_6);\n"
    "uchar3 dst_bytes_7 = convert_uchar3_sat_rte(rgb_7);\n"
};
static const char rgb_to_yuv_convert[] = {
    "float3 dst_bytes_f;\n"
    "dst_bytes_f.x = dot(data_tar, y_param);\n"
    "dst_bytes_f.y = dot(data_tar, u_param) + 128;\n"
    "dst_bytes_f.z = dot(data_tar, v_param) + 128;\n"
};
static const char rgb_to_yuv_limited_range[] = {
    "dst_bytes_f.x += 16;\n"
};
static const char rgb_to_yuv_convert_end[] = {
    "return convert_uchar3_sat_rte(dst_bytes_f);\n"
    "}\n"
};
static const char rgb_to_yuv_convert_4_2[] = {
	"float8 data_y_f;\n"
	"data_y_f.s0 = dot(data_rgb_f0, y_param);\n"
	"data_y_f.s1 = dot(data_rgb_f1, y_param);\n"
	"data_y_f.s2 = dot(data_rgb_f2, y_param);\n"
	"data_y_f.s3 = dot(data_rgb_f3, y_param);\n"
	"data_y_f.s4 = dot(data_rgb_f4, y_param);\n"
	"data_y_f.s5 = dot(data_rgb_f5, y_param);\n"
	"data_y_f.s6 = dot(data_rgb_f6, y_param);\n"
	"data_y_f.s7 = dot(data_rgb_f7, y_param);\n"
	"float4 data_uv_f;\n"
	"float3 rgb_uv_av0 = (float3)(data_rgb_f0 + data_rgb_f1 + data_rgb_f4 + data_rgb_f5)/4;\n"
	"float3 rgb_uv_av1 = (float3)(data_rgb_f2 + data_rgb_f3 + data_rgb_f6 + data_rgb_f7)/4;\n"
	"data_uv_f.x = dot(rgb_uv_av0, u_param);\n"
	"data_uv_f.y = dot(rgb_uv_av0, v_param);\n"
	"data_uv_f.z = dot(rgb_uv_av1, u_param);\n"
	"data_uv_f.w = dot(rgb_uv_av1, v_param);\n"
    "data_uv_f += 128;\n"
};
static const char convert_data_yuv_uchar4_4_2[] = {
    "uchar8 data_y = convert_uchar8_sat_rte(data_y_f);\n"
    "uchar4 data_uv = convert_uchar4_sat_rte(data_uv_f);\n"
    "uchar4 data_y0 = data_y.lo;\n"
    "uchar4 data_y1 = data_y.hi;\n"
};

__attribute__ ((unused)) static const char DEBUG_STR[] = {
    "if(y == 0 && (x % 300 == 0)){\n"
    "    printf(\"x=%d,y=%d, src %d,%d,%d, dst %d,%d,%d, %d,%d,%d out %d,%d, dst_idx.x=%d, %d\\n\", x, y, data_rgb_0.s0, data_rgb_0.s1, data_rgb_0.s2, dst_bytes.x, dst_bytes.y, dst_bytes.z, dst_bytes2.x, dst_bytes2.y, dst_bytes2.z, out_2[dst_2_idx], out_2[dst_2_idx+1], dst_idx, dst_2_idx);\n"
    "}\n"
};


static const char func_start[] = {
    "{\n"
};
static const char func_end[] = {
    "}"
};

OCL_RESULT PrepareKernelInfo(ImxOclKernelInfo* info){
    if(!info)
        return OCL_BAD_PARAM;

    info->header_struct = malloc(MAX_STRUCT);
    info->header = malloc(MAX_HEADER);
    info->func = malloc(MAX_FUNC);
    info->body = malloc(MAX_BODY);
    info->all = malloc(MAX_ALL);

    if(!info->header_struct || !info->header || !info->func || !info->body || !info->all){
        ReleaseKernelInfo(info);
        AMSG("PrepareKernelInfo OCL_NO_MEMORY \n");
        return OCL_NO_MEMORY;
    }
    
    info->kernel_index = -1;
    AMSG("PrepareKernelInfo SUCCESS \n");
    return OCL_SUCCESS;
}
OCL_RESULT ReleaseKernelInfo(ImxOclKernelInfo* info){
    if(!info)
        return OCL_SUCCESS;

    if(info->header_struct){
        free(info->header_struct);
        info->header_struct = NULL;
    }
    if(info->header){
        free(info->header);
        info->header = NULL;
    }
    if(info->func){
        free(info->func);
        info->func = NULL;
    }
    if(info->body){
        free(info->body);
        info->body = NULL;
    }
    if(info->all){
        free(info->all);
        info->all = NULL;
    }

    return OCL_SUCCESS;
}
static const char BufferInfoHeader[] = {
"#define SRC_WIDTH %d\n"
"#define SRC_HEIGHT %d\n"
"#define SRC_LEFT %d\n"
"#define SRC_RIGHT %d\n"
"#define SRC_TOP %d\n"
"#define SRC_BOTTOM %d\n"
"#define SRC_STRIDE %d\n"
"#define DST_WIDTH %d\n"
"#define DST_HEIGHT %d\n"
"#define DST_LEFT %d\n"
"#define DST_RIGHT %d\n"
"#define DST_TOP %d\n"
"#define DST_BOTTOM %d\n"
"#define DST_STRIDE %d\n"
"#define PADDING %u\n"
};

OCL_RESULT AddBufferInfoMacro(ImxOclKernelInfo* info, char * out){
    char tmp_struct[MAX_STRUCT];
    if(!info || !out)
        return OCL_BAD_PARAM;
    
    if(info->src_info.width == 0 || info->src_info.height == 0 ||
        info->dst_info.width == 0 || info->dst_info.height == 0)
        return OCL_BAD_PARAM;

    memset(tmp_struct, 0, MAX_STRUCT);
    snprintf(tmp_struct, MAX_STRUCT, BufferInfoHeader, info->src_info.width, info->src_info.height,
         info->src_info.left, info->src_info.right,
         info->src_info.top, info->src_info.bottom,
         info->src_info.stride, 
         info->dst_info.right - info->dst_info.left, info->dst_info.bottom - info->dst_info.top,
         info->dst_info.left, info->dst_info.right,
         info->dst_info.top, info->dst_info.bottom,
         info->dst_info.stride, info->padding_value);

    memcpy(out, tmp_struct, MAX_STRUCT);
    AMSG("AddBufferInfoMacro success");
    return OCL_SUCCESS;
}
static const char get_x[] = {
    "int x = get_global_id(0);\n"
};
static const char get_y[] = {
    "int y = get_global_id(1);\n"
};
static const char get_x_with_group[] = {
    "int x = get_global_id(0) * %d;\n"
};
static const char get_y_with_group[] = {
    "int y = get_global_id(1) * %d;\n"
};
OCL_RESULT AddWorkgroupIndex(ImxOclKernelInfo* info, char * out){

    char tmp_buf[128];
    if (!info || !out)
        return OCL_BAD_PARAM;

    if(info->read_column > 1){
        memset(tmp_buf, 0, 128);
        sprintf(tmp_buf, get_x_with_group, info->read_column);
        strcpy(out, tmp_buf);
    }else
        strcpy(out, get_x);

    if(info->read_row > 1){
        memset(tmp_buf, 0, 128);
        sprintf(tmp_buf, get_y_with_group, info->read_row);
        strcat(out, tmp_buf);
    }else{
        strcat(out, get_y);
    }
    return OCL_SUCCESS;
}

static const char src_x_update_crop[] = {
    "int src_x = x + SRC_LEFT;\n"
};
static const char src_y_update_crop[] = {
    "int src_y = y + SRC_TOP;\n"
};
static const char dst_x_update_crop[] = {
    "int dst_x = x + DST_LEFT;\n"
};
static const char dst_y_update_crop[] = {
    "int dst_y = y + DST_TOP;\n"
};
OCL_RESULT UpdateIndexCrop(char * out){
    if(!out)
        return OCL_BAD_PARAM;

    //update for crop no scale
    strcat(out, src_x_update_crop);
    strcat(out, src_y_update_crop);
    strcat(out, dst_x_update_crop);
    strcat(out, dst_y_update_crop);

    AMSG("UpdateIndexCrop success");
    return OCL_SUCCESS;
}
static const char yuyv_to_yuyv_scale2_func[] = {
"int2 src_idx;\n"
"src_idx.x = mad24(y, SRC_STRIDE, x) << 2;\n"
"src_idx.y = src_idx.x + SRC_STRIDE * 2;\n"
"uchar16 bytes_src_0 = vload16(0, in + src_idx.x);\n"
"uchar16 bytes_src_1 = vload16(0, in + src_idx.x + 16);\n"
"uchar16 bytes_src_2 = vload16(0, in + src_idx.y);\n"
"uchar16 bytes_src_3 = vload16(0, in + src_idx.y + 16);\n"
"ushort16 s_bytes_0 = convert_ushort16(bytes_src_0) + convert_ushort16(bytes_src_2);\n"
"ushort16 s_bytes_1 = convert_ushort16(bytes_src_1) + convert_ushort16(bytes_src_3);\n"
"ushort16 dst_bytes;\n"
"dst_bytes.s0 = (s_bytes_0.s0 + s_bytes_0.s2);\n"
"dst_bytes.s1 = (s_bytes_0.s1 + s_bytes_0.s5);\n"
"dst_bytes.s2 = (s_bytes_0.s4 + s_bytes_0.s6);\n"
"dst_bytes.s3 = (s_bytes_0.s3 + s_bytes_0.s7);\n"
"dst_bytes.s4 = (s_bytes_0.s8 + s_bytes_0.sa);\n"
"dst_bytes.s5 = (s_bytes_0.s9 + s_bytes_0.sd);\n"
"dst_bytes.s6 = (s_bytes_0.sc + s_bytes_0.se);\n"
"dst_bytes.s7 = (s_bytes_0.sb + s_bytes_0.sf);\n"
"dst_bytes.s8 = (s_bytes_1.s0 + s_bytes_1.s2);\n"
"dst_bytes.s9 = (s_bytes_1.s1 + s_bytes_1.s5);\n"
"dst_bytes.sa = (s_bytes_1.s4 + s_bytes_1.s6);\n"
"dst_bytes.sb = (s_bytes_1.s3 + s_bytes_1.s7);\n"
"dst_bytes.sc = (s_bytes_1.s8 + s_bytes_1.sa);\n"
"dst_bytes.sd = (s_bytes_1.s9 + s_bytes_1.sd);\n"
"dst_bytes.se = (s_bytes_1.sc + s_bytes_1.se);\n"
"dst_bytes.sf = (s_bytes_1.sb + s_bytes_1.sf);\n"
"dst_bytes = dst_bytes >> 2;\n"
"vstore16(convert_uchar16(dst_bytes), 0, out + dst_idx);\n"
};
//copy kernel, dst_idx are identical to src_idx, so read from dst_idx directly
static const char nv12_to_nv12_func[] = {
"uchar16 data_y0 = vload16(0, in + dst_idx.x);\n"
"uchar16 data_y1 = vload16(0, in + dst_idx.y);\n"
"uchar16 data_uv = vload16(0, in_2 + in_2_offset + dst_2_idx);\n"
"vstore16(data_y0, 0, out + dst_idx.x);\n"
"vstore16(data_y1, 0, out + dst_idx.y);\n"
"vstore16(data_uv, 0, out_2 + out_2_offset + dst_2_idx);\n"
};
//copy kernel, dst_idx are identical to src_idx, so read from dst_idx directly
static const char nv16_to_nv16_func[] = {
"uchar16 data_y0 = vload16(0, in + dst_idx.x);\n"
"uchar16 data_y1 = vload16(0, in + dst_idx.y);\n"
"uchar16 data_uv0 = vload16(0, in_2 + in_2_offset + dst_2_idx.x);\n"
"uchar16 data_uv1 = vload16(0, in_2 + in_2_offset + dst_2_idx.y);\n"
"vstore16(data_y0, 0, out + dst_idx.x);\n"
"vstore16(data_y1, 0, out + dst_idx.y);\n"
"vstore16(data_uv0, 0, out_2 + out_2_offset + dst_2_idx.x);\n"
"vstore16(data_uv1, 0, out_2 + out_2_offset + dst_2_idx.y);\n"
};
OCL_RESULT GenerateKernelInfo(int index, ImxOclKernelInfo* info){
    OCL_RESULT ret = OCL_SUCCESS;

    if (!info || !info->header_struct || !info->header || !info->func || !info->body || !info->all)
        return OCL_BAD_PARAM;

    memset(info->header_struct, 0, MAX_STRUCT);
    memset(info->header, 0, MAX_HEADER);
    memset(info->func, 0, MAX_FUNC);
    memset(info->body, 0, MAX_BODY);
    memset(info->all, 0, MAX_ALL);

    int in_plane_num = GetPlaneCount(info->in_fmt);
    int out_plane_num = GetPlaneCount(info->out_fmt);

    AMSG("GenerateKernelInfo index=%d \n", index);
    switch(index){
        case NV12TILE_TO_NV12_INDEX:
        case YUYV_COPY_INDEX:
        {

            if(OCL_SUCCESS != AddBufferInfoMacro(info, info->header_struct))
                return OCL_FAIL;

            if(info->in_fmt == OCL_FORMAT_NV12_TILED)
                strcpy(info->header, get_tile_src_idx_func);

            if(OCL_SUCCESS != SetupKernelFunc(in_plane_num, out_plane_num, info->func))
                return OCL_FAIL;

            //width and height for global work group
            if(OCL_SUCCESS != AddWorkgroupIndex(info, info->body))
                return OCL_FAIL;

            //update for crop no scale
            if(OCL_SUCCESS != UpdateIndexCrop(info->body))
                return OCL_FAIL;

            //get source index
            if(OCL_SUCCESS != GetSrcDataIndex(info->in_fmt, in_plane_num, 2, info->deinterlace, info->body))
                return OCL_FAIL;

            //get dst index
            if(OCL_SUCCESS != GetDstDataIndex(info->out_fmt, out_plane_num, info->read_row, info->out_bytes, info->body))
                return OCL_FAIL;

            //read data
            if(OCL_SUCCESS != LoadSrcDataYUVMultiPlane(info->in_fmt, info->out_fmt, info->read_column, info->body))
                return OCL_FAIL;

            if(info->range_color == YUV_RANGE_FULL_TO_LIMITED){
                strcat(info->body, range_full_to_limited_data_y_8_2);
                strcat(info->body, range_full_to_limited_data_uv_8_2);
            }

            if(OCL_SUCCESS != StoreDstData(info->out_fmt, 8, info->body))
                return OCL_FAIL;

            break;
        }
        case NV15TILE_TO_NV12_INDEX:
        {

            if(OCL_SUCCESS != AddBufferInfoMacro(info, info->header_struct))
                return OCL_FAIL;

            if(info->in_fmt == OCL_FORMAT_NV15_TILED){
                strcpy(info->header, get_tile_src_idx_func);
                strcat(info->header, ten_to_eight_func);
            }

            if(OCL_SUCCESS != SetupKernelFunc(in_plane_num, out_plane_num, info->func))
                return OCL_FAIL;

            //width and height for global work group
            if(OCL_SUCCESS != AddWorkgroupIndex(info, info->body))
                return OCL_FAIL;

            //update for crop no scale
            if(OCL_SUCCESS != UpdateIndexCrop(info->body))
                return OCL_FAIL;

            //get dst index
            if(OCL_SUCCESS != GetDstDataIndex(info->out_fmt, out_plane_num, info->read_row, info->out_bytes, info->body))
                return OCL_FAIL;

            strcat(info->body, convert_nv15_tile_to_nv12_func);
            break;
        }
        case YUV_TO_YUV_INDEX:
        {
            if(OCL_SUCCESS != AddBufferInfoMacro(info, info->header_struct))
                return OCL_FAIL;

            if(OCL_SUCCESS != SetupKernelFunc(in_plane_num, out_plane_num, info->func))
                return OCL_FAIL;

            //width and height for global work group
            if(OCL_SUCCESS != AddWorkgroupIndex(info, info->body))
                return OCL_FAIL;

            //update for crop no scale
            if(OCL_SUCCESS != UpdateIndexCrop(info->body))
                return OCL_FAIL;

            //get source index
            if(OCL_SUCCESS != GetSrcDataIndex(info->in_fmt, in_plane_num, 2, info->deinterlace, info->body))
                return OCL_FAIL;

            //get dst index
            if(OCL_SUCCESS != GetDstDataIndex(info->out_fmt, out_plane_num, info->read_row, info->out_bytes, info->body))
                return OCL_FAIL;

            //read data
            if(OCL_SUCCESS != LoadSrcDataYUVMultiPlane(info->in_fmt, info->out_fmt, info->read_column, info->body))
                return OCL_FAIL;

            //range
            if(info->range_color != 0){
                if(OCL_SUCCESS != ConvertYUVRange(info->range_color, info->read_column, info->body))
                    return OCL_FAIL;
            }

            if(OCL_SUCCESS != StoreDstData(info->out_fmt, 16, info->body))
                return OCL_FAIL;

            break;
        }
        case YUV_TO_RGB_INDEX:
        {

            if(OCL_SUCCESS != AddBufferInfoMacro(info, info->header_struct))
                return OCL_FAIL;

            if(info->yuv_to_rgb)
                strcpy(info->header, get_YUV_TO_RGB_temp_UV_func);

            if(OCL_SUCCESS != SetupKernelFunc(in_plane_num, out_plane_num, info->func))
                return OCL_FAIL;

            //width and height for global work group
            if(OCL_SUCCESS != AddWorkgroupIndex(info, info->body))
                return OCL_FAIL;

            //update for crop no scale
            if(OCL_SUCCESS != UpdateIndexCrop(info->body))
                return OCL_FAIL;

            //get source index
            if(OCL_SUCCESS != GetSrcDataIndex(info->in_fmt, in_plane_num, 2, false, info->body))
                return OCL_FAIL;

            //get dst index
            if(OCL_SUCCESS != GetDstDataIndex(info->out_fmt, out_plane_num, info->read_row, info->out_bytes, info->body))
                return OCL_FAIL;

            if(OCL_SUCCESS != LoadSrcDataYUVMultiPlane(info->in_fmt, info->out_fmt, info->read_column, info->body))
                return OCL_FAIL;

            //convert to float
            strcat(info->body, convert_data_y_float_4_2);
            strcat(info->body, convert_data_uv_float_4_2);

            // y - 16 for limited range
            if(!(info->range_color & 1)){
                strcat(info->body, convert_data_yuv_to_rgb_y_range);
            }

            if(OCL_SUCCESS != LoadYUV2RGBMatrix(info->range_color, info->body))
                return OCL_FAIL;

            //get temp uv
            strcat(info->body, yuv_to_rgb_get_uv_temp_2);

            //convert to rgb
            strcat(info->body, yuv_to_rgb_convert_4_2);

            //convert from float to uchar
            strcat(info->body, convert_data_rgb_uchar3_4_2);

            if(OCL_SUCCESS != StoreDstData(info->out_fmt, 8, info->body))
                return OCL_FAIL;

            break;
        }
        case RGB_TO_YUV_INDEX:
        {

            if(OCL_SUCCESS != AddBufferInfoMacro(info, info->header_struct))
                return OCL_FAIL;

            if(OCL_SUCCESS != SetupKernelFunc(in_plane_num, out_plane_num, info->func))
                return OCL_FAIL;

            //width and height for global work group
            if(OCL_SUCCESS != AddWorkgroupIndex(info, info->body))
                return OCL_FAIL;

            //update for crop no scale
            if(OCL_SUCCESS != UpdateIndexCrop(info->body))
                return OCL_FAIL;

            //get source index
            if(OCL_SUCCESS != GetSrcDataIndex(info->in_fmt, in_plane_num, 2, false, info->body))
                return OCL_FAIL;

            //get dst index
            if(OCL_SUCCESS != GetDstDataIndex(info->out_fmt, out_plane_num, info->read_row, info->out_bytes, info->body))
                return OCL_FAIL;

            if(OCL_SUCCESS != LoadSrcDataRGB(info->in_fmt, 8, info->body))
                return OCL_FAIL;

            //convert to float
            strcat(info->body, convert_data_rgba_float_8);

            if(OCL_SUCCESS != LoadRGB2YUVMatrix(info->range_color, info->body))
                return OCL_FAIL;

            //convert to yuv
            strcat(info->body, rgb_to_yuv_convert_4_2);

            //handle full mode
            if(!(info->range_color & 1)){
                strcat(info->body, convert_data_rgb_to_yuv_y_range);
            }

            //convert from float to uchar
            strcat(info->body, convert_data_yuv_uchar4_4_2);

            if(OCL_SUCCESS != StoreDstData(info->out_fmt, 4, info->body))
                return OCL_FAIL;

            break;
        }
        case RGBA_TO_RGB_INDEX:
        case BGR_TO_RGB_INDEX:
        case SBGGR10_TO_RGB_INDEX:
        {

            if(OCL_SUCCESS != AddBufferInfoMacro(info, info->header_struct))
                return OCL_FAIL;

            if(OCL_SUCCESS != SetupKernelFunc(in_plane_num, out_plane_num, info->func))
                return OCL_FAIL;

            //width and height for global work group
            if(OCL_SUCCESS != AddWorkgroupIndex(info, info->body))
                return OCL_FAIL;

            //update for crop no scale
            if(OCL_SUCCESS != UpdateIndexCrop(info->body))
                return OCL_FAIL;

            //get source index
            if(OCL_SUCCESS != GetSrcDataIndex(info->in_fmt, in_plane_num, 2, false, info->body))
                return OCL_FAIL;

            //get dst index
            if(OCL_SUCCESS != GetDstDataIndex(info->out_fmt, out_plane_num, info->read_row, info->out_bytes, info->body))
                return OCL_FAIL;

            if(index == RGBA_TO_RGB_INDEX)
                strcat(info->body, rgba_to_rgb_func);
            else if(index == BGR_TO_RGB_INDEX)
                strcat(info->body, bgr_to_rgb_func);
            else if(index == SBGGR10_TO_RGB_INDEX)
                strcat(info->body, sbggr10_to_rgb_func);

            break;
        }
        case YUV_TO_RGB_SCALE_INDEX:
        case RGB_TO_RGB_SCALE_INDEX:
        {

            //buffer info macro
            if(OCL_SUCCESS != AddBufferInfoMacro(info, info->header_struct))
                return OCL_FAIL;

            if(info->yuv_to_rgb)
                strcpy(info->header, get_YUV_TO_RGB_temp_UV_func);

            if(info->scale){
                if(OCL_SUCCESS != SetupGetScaleDataFunc(info->range_color, info->yuv_to_rgb, info->rgb_to_yuv, info->header))
                    return OCL_FAIL;
            }

            if(info->in_fmt == OCL_FORMAT_YUYV)
                strcat(info->header, read_yuv_from_yuyv);
            else if(info->in_fmt == OCL_FORMAT_UYVY)
                strcat(info->header, read_yuv_from_uyvy);
            else if(info->in_fmt == OCL_FORMAT_VYUY)
                strcat(info->header, read_yuv_from_vyuy);

            if (OCL_SUCCESS != AddGetSrcCoordinateFunc(info, info->header))
                return OCL_FAIL;

            if(OCL_SUCCESS != SetupKernelFunc(in_plane_num, out_plane_num, info->func))
                return OCL_FAIL;

            //width and height for global work group
            if(OCL_SUCCESS != AddWorkgroupIndex(info, info->body))
                return OCL_FAIL;

            if(OCL_SUCCESS != AddInvisiblePixel(info, info->body))
                return OCL_FAIL;

            strcat(info->body, call_get_src_coordinate1_func);

            //scale adjacent 4 coordinates
            strcat(info->body, get_src_adjacent_coordinate_float);
            strcat(info->body, get_src_adjacent_ab_float);

            //get source index
            if(OCL_SUCCESS != GetSrcDataIndex(info->in_fmt, in_plane_num, 4, false, info->body))
                return OCL_FAIL;

            //get dst index
            if(OCL_SUCCESS != GetDstDataIndexNoCrop(info->out_fmt, out_plane_num, info->read_row, info->out_bytes, info->body))
                return OCL_FAIL;

            if(isRGBFormat(info->in_fmt)){
                if(OCL_SUCCESS != LoadSrcDataRGBScale(info->in_fmt, info->in_bytes, 4, info->body))
                    return OCL_FAIL;
            }else{
                if(OCL_SUCCESS != LoadSrcDataYUVScale(info->in_fmt, in_plane_num, 4, info->swap_in_uv, info->body))
                    return OCL_FAIL;
            }

            //csc convert and scale
            if(info->scale){
                if(isRGBFormat(info->in_fmt)){
                    strcat(info->body, call_get_scale_data_from_4_coordinates_rgb_func);
                }else{
                    strcat(info->body, call_get_scale_data_from_4_coordinates_func);
                }
            }

            if(OCL_SUCCESS != AddOclMethod(info, info->body))
                return OCL_FAIL;

            if(OCL_SUCCESS != StoreDstData(info->out_fmt, 1, info->body))
                return OCL_FAIL;

            break;
        }
        case YUV_TO_YUV_SCALE_INDEX:
        case RGB_TO_YUV_SCALE_INDEX:
        {

            //buffer info macro
            if(OCL_SUCCESS != AddBufferInfoMacro(info, info->header_struct))
                return OCL_FAIL;

            if(info->scale2){
                ret = AddGetSrcCoordinateFunc(info, info->header);
                if (OCL_SUCCESS != ret){
                    AMSG("AddGetSrcCoordinateFunc fail ret=%d \n", ret);
                    return ret;
                }
            }

            if(info->in_fmt == OCL_FORMAT_YUYV)
                strcat(info->header, read_yuv_from_yuyv);
            else if(info->in_fmt == OCL_FORMAT_UYVY)
                strcat(info->header, read_yuv_from_uyvy);
            else if(info->in_fmt == OCL_FORMAT_VYUY)
                strcat(info->header, read_yuv_from_vyuy);

            if(info->scale2){
                ret = SetupGetScaleDataFunc(info->range_color, info->yuv_to_rgb, info->rgb_to_yuv, info->header);
                if(OCL_SUCCESS != ret){
                    AMSG("SetupGetScaleDataFunc fail ret=%d \n", ret);
                    return ret;
                }
            }

            ret = SetupKernelFunc(in_plane_num, out_plane_num, info->func);
            if(OCL_SUCCESS != ret){
                AMSG("SetupKernelFunc fail ret=%d \n", ret);
                return ret;
            }

            ret = AddWorkgroupIndex(info, info->body);
            if(OCL_SUCCESS != ret){
                AMSG("AddWorkgroupIndex fail ret=%d \n", ret);
                return ret;
            }

            ret = AddInvisiblePixel(info, info->body);
            if(OCL_SUCCESS != ret){
                AMSG("AddInvisiblePixel fail ret=%d \n", ret);
                return ret;
            }
            
            strcat(info->body, call_get_src_coordinate2_func);

            //scale adjacent 4 coordinates
            strcat(info->body, get_src_adjacent_coordinate_float);
            strcat(info->body, get_src_adjacent_coordinate2_float);
            strcat(info->body, get_src_adjacent_ab_float);
            strcat(info->body, get_src_adjacent_cd_float);

            //get source index
            if(OCL_SUCCESS != GetSrcDataIndex(info->in_fmt, in_plane_num, 8, false, info->body))
                return OCL_FAIL;

            //get dst index
            if(OCL_SUCCESS != GetDstDataIndexNoCrop(info->out_fmt, out_plane_num, info->read_row, info->out_bytes, info->body))
                return OCL_FAIL;

           if(isRGBFormat(info->in_fmt)){
                if(OCL_SUCCESS != LoadSrcDataRGBScale(info->in_fmt, info->in_bytes, 8, info->body))
                    return OCL_FAIL;
            }else{
                if(OCL_SUCCESS != LoadSrcDataYUVScale(info->in_fmt, in_plane_num, 8, info->swap_in_uv, info->body))
                    return OCL_FAIL;
            }
  
            //csc convert and scale
            if(info->scale2){
                if(isRGBFormat(info->in_fmt)){
                    strcat(info->body, call_get_scale_data_from_8_coordinates_rgb_func);
                }else{
                    strcat(info->body, call_get_scale_data_from_8_coordinates_func);
                }
            }

            if(OCL_SUCCESS != StoreDstData(info->out_fmt, 1, info->body))
                return OCL_FAIL;

            break;
        }
        case YUYV_TO_YUYV_SCALE2_INDEX:
        {
            //buffer info macro
            if(OCL_SUCCESS != AddBufferInfoMacro(info, info->header_struct))
                return OCL_FAIL;

            if(OCL_SUCCESS != SetupKernelFunc(in_plane_num, out_plane_num, info->func))
                return OCL_FAIL;

            //width and height for global work group
            if(OCL_SUCCESS != AddWorkgroupIndex(info, info->body))
                return OCL_FAIL;

            //get dst index
            if(OCL_SUCCESS != GetDstDataIndexNoCrop(info->out_fmt, out_plane_num, info->read_row, info->out_bytes, info->body))
                return OCL_FAIL;

            strcat(info->body, yuyv_to_yuyv_scale2_func);
            break;
        }
        case NV12_TO_NV12_INDEX:
        case NV16_COPY_INDEX:
        {
            //buffer info macro
            if(OCL_SUCCESS != AddBufferInfoMacro(info, info->header_struct))
                return OCL_FAIL;

            if(OCL_SUCCESS != SetupKernelFunc(in_plane_num, out_plane_num, info->func))
                return OCL_FAIL;

            //width and height for global work group
            if(OCL_SUCCESS != AddWorkgroupIndex(info, info->body))
                return OCL_FAIL;

            //update for crop no scale
            if(OCL_SUCCESS != UpdateIndexCrop(info->body))
                return OCL_FAIL;

            //get dst index
            if(OCL_SUCCESS != GetDstDataIndex(info->out_fmt, out_plane_num, info->read_row, info->out_bytes, info->body))
                return OCL_FAIL;

            if (index == NV12_TO_NV12_INDEX) {
                strcat(info->body, nv12_to_nv12_func);
            } else if (index == NV16_COPY_INDEX) {
                strcat(info->body, nv16_to_nv16_func);
            }

            break;
        }
        default:
            AMSG("GenerateKernelInfo index not found\n");
            return OCL_BAD_PARAM;
    }

    strcpy(info->all, info->header_struct);
    strcat(info->all, info->header);
    strcat(info->all, info->func);
    strcat(info->all, func_start);
    strcat(info->all, info->body);
    //strcat(info->all, DEBUG_STR);
    strcat(info->all, func_end);
    info->kernel_index = index;
    AMSG("GenerateKernelInfo SUCCESS \n");
#ifdef DUMP_KERNEL
    AMSG("%s \n", info->all);
#endif
    return OCL_SUCCESS;
}
static const char kernel_MAIN_func_name[] = {
    "__kernel void MAIN(\n"
};
static const char kernel_param_in[] = {
    "__global const uchar * in\n"
};
static const char kernel_param_in_plane2[] = {
    ", __global const uchar * in_2, int in_2_offset\n"
};
static const char kernel_param_in_plane_3[] = {
	", __global const uchar *in_3, int in_3_offset\n"
};
static const char kernel_param_out[] = {
    ", __global uchar * out\n"
};
static const char kernel_param_out_plane2[] = {
    ", __global uchar * out_2, int out_2_offset\n"
};
static const char kernel_param_out_plane3[] = {
    ", __global uchar * out_3, int out_3_offset\n"
};
static const char kernel_param_end[] = {
    ")\n"
};
OCL_RESULT SetupKernelFunc(int in_plane_num, int out_plane_num, char * out){
    if(!out)
        return OCL_BAD_PARAM;

    strcpy(out, kernel_MAIN_func_name);
    strcat(out, kernel_param_in);
    if(in_plane_num > 1)
        strcat(out, kernel_param_in_plane2);
    if(in_plane_num > 2)
        strcat(out, kernel_param_in_plane_3);

    strcat(out, kernel_param_out);
    if(out_plane_num > 1)
        strcat(out, kernel_param_out_plane2);
    if(out_plane_num > 2)
        strcat(out, kernel_param_out_plane3);

    strcat(out, kernel_param_end);
    AMSG("SetupKernelFunc success");
    return OCL_SUCCESS;
}
static const char yuv_to_rgb_matrix_0[] = {
    "float3 x_param = (float3)(1.164384f);\n"
    "float2 y2v1_param = (float2)(1.596027f, 2.017232f);\n"
    "float2 u12_param = (float2)(-0.391762f, -0.812968f);\n"
};
static const char yuv_to_rgb_matrix_1[] = {
    "float3 x_param = (float3)(1.0f);\n"
    "float2 y2v1_param = (float2)(1.402f, 1.772f);\n"
    "float2 u12_param = (float2)(-0.344136f, -0.714136f);\n"
};
static const char yuv_to_rgb_matrix_2[] = {
    "float3 x_param = (float3)(1.164384f);\n"
    "float2 y2v1_param = (float2)(1.792741f, 2.112402f);\n"
    "float2 u12_param = (float2)(-0.213249f, -0.532909f);\n"
};
static const char yuv_to_rgb_matrix_3[] = {
    "float3 x_param = (float3)(1.0f);\n"
    "float2 y2v1_param = (float2)(1.5748f, 1.8556f);\n"
    "float2 u12_param = (float2)(-0.187324f, -0.468124f);\n"
};
OCL_RESULT LoadYUV2RGBMatrix(int range_color, char * out){

    if(!out)
        return OCL_BAD_PARAM;

    //load matrix
    switch(range_color){
        case 0:
            // BT601 Limited Range
            strcat(out, yuv_to_rgb_matrix_0);
            break;
        case 1:
            // BT601 Full Range
            strcat(out, yuv_to_rgb_matrix_1);
            break;
        case 2:
            // BT709 Limited Range
            strcat(out, yuv_to_rgb_matrix_2);
            break;
        case 3:
            // BT709 Full Range
            strcat(out, yuv_to_rgb_matrix_3);
            break;
        default:
            return OCL_BAD_PARAM;
    }
    return OCL_SUCCESS;
}
static const char rgb_to_yuv_matrix_0[] = {
    "float3 y_param = (float3)(0.2568f, 0.5041f, 0.0979f);\n"
    "float3 u_param = (float3)(-0.1482f, -0.2910f, 0.4392f);\n"
    "float3 v_param = (float3)(0.4392f, -0.3678f, -0.0714f);\n"
};
static const char rgb_to_yuv_matrix_1[] = {
    "float3 y_param = (float3)(0.299f, 0.587f, 0.114f);\n"
    "float3 u_param = (float3)(-0.1687f, -0.3313f, 0.5f);\n"
    "float3 v_param = (float3)(0.5f, -0.4187f, -0.0813f);\n"
};
static const char rgb_to_yuv_matrix_2[] = {
    "float3 y_param = (float3)(0.1826f, 0.6142f, 0.0620f);\n"
    "float3 u_param = (float3)(-0.1006f, -0.3386f, 0.4392f);\n"
    "float3 v_param = (float3)(0.4392f, -0.3989f, -0.0403f);\n"
};
static const char rgb_to_yuv_matrix_3[] = {
    "float3 y_param = (float3)(0.2126f, 0.7152f, 0.0722f);\n"
    "float3 u_param = (float3)(-0.1146f, -0.3854f, 0.5f);\n"
    "float3 v_param = (float3)(0.5f, -0.4542f, -0.0458f);\n"
};
OCL_RESULT LoadRGB2YUVMatrix(int range_color, char * out){

    if(!out)
        return OCL_BAD_PARAM;

    //load matrix
    switch(range_color){
        case 0:
            // BT601 Limited Range
            strcat(out, rgb_to_yuv_matrix_0);
            break;
        case 1:
            // BT601 Full Range
            strcat(out, rgb_to_yuv_matrix_1);
            break;
        case 2:
            // BT709 Limited Range
            strcat(out, rgb_to_yuv_matrix_2);
            break;
        case 3:
            // BT709 Full Range
            strcat(out, rgb_to_yuv_matrix_3);
            break;
        default:
            return OCL_BAD_PARAM;
    }
    return OCL_SUCCESS;
}
static const char get_src_coordinate_float[] = {
    "float2 coords;\n"
};
static const char get_src_coordinate_float_rotate_0[] = {
    "coords.x = (float)SRC_WIDTH / DST_WIDTH * x;\n"
    "coords.y = (float)SRC_HEIGHT / DST_HEIGHT * y;\n"
};
static const char get_src_coordinate_float_rotate_1[] = {
    "coords.x = (float)SRC_WIDTH / DST_HEIGHT * y;\n"
    "coords.y = (float)SRC_HEIGHT - (float)SRC_HEIGHT / DST_WIDTH * x;\n"
};
static const char get_src_coordinate_float_rotate_2[] = {
    "coords.x = (float)SRC_WIDTH - (float)SRC_WIDTH / DST_WIDTH * x;\n"
    "coords.y = (float)SRC_HEIGHT - (float)SRC_HEIGHT / DST_HEIGHT * y;\n"
};
static const char get_src_coordinate_float_rotate_3[] = {
    "coords.x = (float)SRC_WIDTH - (float)SRC_WIDTH / DST_HEIGHT * y;\n"
    "coords.y = (float)SRC_HEIGHT / DST_WIDTH * x;\n"
};
static const char get_src_coordinate_float_rotate_4[] = {
    "coords.x = (float)SRC_WIDTH - (float)SRC_WIDTH * x / DST_WIDTH;\n"
    "coords.y = (float)SRC_HEIGHT / DST_HEIGHT * y;\n"
};
static const char get_src_coordinate_float_rotate_5[] = {
    "coords.x = (float)SRC_WIDTH / DST_WIDTH * x;\n"
    "coords.y = (float)SRC_HEIGHT - (float)SRC_HEIGHT / DST_HEIGHT * y;\n"
};
static const char update_src_coordinate_crop_float[] = {
    "coords.x += SRC_LEFT;\n"
    "coords.y += SRC_TOP;\n"
    "coords -= 0.5f;\n"
};
OCL_RESULT GetRotateSrcCoordinate(int rotate, char * out){
    if(!out)
        return OCL_BAD_PARAM;

    strcat(out, get_src_coordinate_float);

    switch(rotate){
        case OCL_ROTATE_0: // No rotation
            strcat(out, get_src_coordinate_float_rotate_0);
            break;
        case OCL_ROTATE_90: // 90 degree rotation
            strcat(out, get_src_coordinate_float_rotate_1);
            break;
        case OCL_ROTATE_180: // 180 degree rotation
            strcat(out, get_src_coordinate_float_rotate_2);
            break;
        case OCL_ROTATE_270: // 270 degree rotation
            strcat(out, get_src_coordinate_float_rotate_3);
            break;
        case OCL_ROTATE_HFLIP:
            strcat(out, get_src_coordinate_float_rotate_4);
            break;
        case OCL_ROTATE_VFLIP:
            strcat(out, get_src_coordinate_float_rotate_5);
            break;
        default:// no rotate
            strcat(out, get_src_coordinate_float_rotate_0);
            break;
    }
    //update for crop
    strcat(out, update_src_coordinate_crop_float);
    return OCL_SUCCESS;
}
static const char get_src_coordinate_func_begin[] = {
    "float2 get_src_coordinate(int x, int y){\n"
};
static const char get_src_coordinate_func_end[] = {
    "return coords;\n"
    "}\n"
};
OCL_RESULT AddGetSrcCoordinateFunc(ImxOclKernelInfo* info, char * out){
    if(!out || !info)
        return OCL_BAD_PARAM;

    strcat(out, get_src_coordinate_func_begin);

    if(OCL_SUCCESS != GetRotateSrcCoordinate(info->rotate, out))
        return OCL_FAIL;

    strcat(out, get_src_coordinate_func_end);

    return OCL_SUCCESS;
}
static const char get_scale_data_from_4_coordinates_func_begin[] = {
    "uchar3 get_scale_data_from_4_coordinates(uchar3 data_0, uchar3 data_1, uchar3 data_2, uchar3 data_3, float a, float b){\n"
	"   float3 f_data_0 = convert_float3(data_0);\n"
	"   float3 f_data_1 = convert_float3(data_1);\n"
	"   float3 f_data_2 = convert_float3(data_2);\n"
	"   float3 f_data_3 = convert_float3(data_3);\n"
    "   float3 data_tar = (1 - a) * (1 - b) * f_data_0 + a * (1 - b) * f_data_1 +\n"
	"		(1 - a) * b * f_data_2 + a * b * f_data_3;\n"
};
static const char get_scale_data_from_4_coordinates_func_end_no_csc[] = {
    "   return convert_uchar3_sat_rte(data_tar);\n"
    "}\n"
};
static const char get_scale_data_from_4_coordinates_func_set_y_limited[] = {
    "   data_tar.x -= 16;\n"
};
static const char get_scale_data_from_4_coordinates_func_set_uv[] = {
    "   data_tar.yz -= 128;\n"
};
static const char get_scale_data_from_4_coordinates_func_end[] = {
	"   float3 uv_temp = get_YUV_TO_RGB_temp_UV(data_tar.yz, u12_param, y2v1_param);\n"
	"   float3 f_rgb = x_param * data_tar.x + uv_temp;\n"
	"   return convert_uchar3_sat_rte(f_rgb);\n"
    "}\n"
};
OCL_RESULT SetupGetScaleDataFunc(int range_color, bool yuv_to_rgb, bool rgb_to_yuv, char * out){
    if(!out)
        return OCL_BAD_PARAM;
    
    strcat(out, get_scale_data_from_4_coordinates_func_begin);
    if(!yuv_to_rgb && !rgb_to_yuv){
        strcat(out, get_scale_data_from_4_coordinates_func_end_no_csc);
        return OCL_SUCCESS;
    }

    if(yuv_to_rgb){
        if(!(range_color & 1)){
            strcat(out, get_scale_data_from_4_coordinates_func_set_y_limited);
        }
        strcat(out, get_scale_data_from_4_coordinates_func_set_uv);

        if(OCL_SUCCESS != LoadYUV2RGBMatrix(range_color, out))
            return OCL_FAIL;

        strcat(out, get_scale_data_from_4_coordinates_func_end);
    }else if(rgb_to_yuv){
        if(OCL_SUCCESS != LoadRGB2YUVMatrix(range_color, out))
            return OCL_FAIL;
    
        //convert to yuv
        strcat(out, rgb_to_yuv_convert);

        //handle full mode
        if(!(range_color & 1)){
            strcat(out, rgb_to_yuv_limited_range);
        }

        //convert from float to uchar
        strcat(out, rgb_to_yuv_convert_end);
    }
    return OCL_SUCCESS;
}
static const char add_invisible_pixel_func_begin[] = {
    "if(x < DST_LEFT || x >= DST_RIGHT || y < DST_TOP || y >= DST_BOTTOM){\n"
};
static const char add_invisible_pixel_func_index[] = {
    "int dst_idx = mad24(y, DST_STRIDE, x);\n"
};
static const char write_invisible_pixel_yuv420_semi_planar[] = {
    "int dst_2_idx = mad24(y/2, DST_STRIDE, x);\n"
    "out[dst_idx] = 0;\n"
    "out[dst_idx + 1] = 0;\n"
    "if(!(y & 1)){\n"
    "   dst_2_idx += out_2_offset;\n"
    "   out_2[dst_2_idx] = 128;\n"
    "   out_2[dst_2_idx+1] = 128;\n"
    "}\n"
};
static const char write_invisible_pixel_yuyv[] = {
    "dst_idx *= 2;\n"
    "out[dst_idx] = 0;\n"
    "out[dst_idx + 1] = 128;\n"
    "out[dst_idx + 2] = 0;\n"
    "out[dst_idx + 3] = 128;\n"
};
static const char write_invisible_pixel_yuv422_semi_planar[] = {
    "int dst_2_idx = dst_idx + out_2_offset;\n"
    "dst_2_idx &= ~1;\n"
    "out[dst_idx] = 0;\n"
    "out[dst_idx + 1] = 0;\n"
    "out_2[dst_2_idx] = 128;\n"
    "out_2[dst_2_idx+1] = 128;\n"
};
static const char write_invisible_pixel_rgb[] = {
    "dst_idx *= 3;\n"
    "out[dst_idx] = (PADDING >> 16) & 0xFF;\n"
    "out[dst_idx + 1] = (PADDING >> 8) & 0xFF;\n"
    "out[dst_idx + 2] = PADDING & 0xFF;\n"
};
static const char write_invisible_pixel_rgbp[] = {
    "out[dst_idx] = (PADDING >> 16) & 0xFF;\n"
    "out_2[dst_idx + out_2_offset] = (PADDING >> 8) & 0xFF;\n"
    "out_3[dst_idx + out_3_offset] = PADDING & 0xFF;\n"
};
static const char write_invisible_pixel_uyvy_or_vyuy[] = {
    "dst_idx *= 2;\n"
    "out[dst_idx] = 128;\n"
    "out[dst_idx + 1] = 0;\n"
    "out[dst_idx + 2] = 128;\n"
    "out[dst_idx + 3] = 0;\n"
};
static const char write_invisible_pixel_yuv420_3_planar[] = {
    "int dst_2_idx = mad24(y/2, DST_STRIDE/2, x/2);\n"
    "int dst_3_idx = dst_2_idx;\n"
    "out[dst_idx] = 0;\n"
    "out[dst_idx + 1] = 0;\n"
    "if(!(y & 1)){\n"
    "   dst_2_idx += out_2_offset;\n"
    "   out_2[dst_2_idx] = 128;\n"
    "   dst_3_idx += out_3_offset;\n"
    "   out_3[dst_3_idx] = 128;\n"
    "}\n"
};
static const char write_invisible_pixel_yuv422_3_planar[] = {
    "int dst_2_idx = mad24(y, DST_STRIDE/2, x/2);\n"
    "int dst_3_idx = dst_2_idx;\n"
    "out[dst_idx] = 0;\n"
    "out[dst_idx + 1] = 0;\n"
    "dst_2_idx += out_2_offset;\n"
    "out_2[dst_2_idx] = 128;\n"
    "dst_3_idx += out_3_offset;\n"
    "out_3[dst_3_idx] = 128;\n"
};
static const char write_invisible_pixel_yuv444_3_planar[] = {
    "int dst_2_idx = dst_idx + out_2_offset;\n"
    "int dst_3_idx = dst_idx + out_3_offset;\n"
    "out[dst_idx] = 0;\n"
    "out[dst_idx + 1] = 0;\n"
    "out_2[dst_2_idx] = 128;\n"
    "out_2[dst_2_idx + 1] = 128;\n"
    "out_3[dst_3_idx] = 128;\n"
    "out_3[dst_3_idx + 1] = 128;\n"
};
static const char add_invisible_pixel_func_end[] = {
    "return;\n"
    "}\n"
};
OCL_RESULT AddInvisiblePixel(ImxOclKernelInfo* info, char * out){
    if(!info || !out)
        return OCL_BAD_PARAM;
    
    #if 0
    if(info->out_fmt != OCL_FORMAT_NV12 && info->out_fmt != OCL_FORMAT_NV16
        && info->out_fmt != OCL_FORMAT_YUYV)
        return OCL_INVALID_OPS;
    #endif

    strcat(out, add_invisible_pixel_func_begin);
    strcat(out, add_invisible_pixel_func_index);

    if(info->out_fmt == OCL_FORMAT_NV12 ||
        info->out_fmt == OCL_FORMAT_NV21){
        strcat(out, write_invisible_pixel_yuv420_semi_planar);
    }
    else if(info->out_fmt == OCL_FORMAT_NV16 ||
        info->out_fmt == OCL_FORMAT_NV61){
        strcat(out, write_invisible_pixel_yuv422_semi_planar);
    }else if(info->out_fmt == OCL_FORMAT_YUYV){
        strcat(out, write_invisible_pixel_yuyv);
    }else if(info->out_fmt == OCL_FORMAT_RGB888){
        strcat(out, write_invisible_pixel_rgb);
    }else if(info->out_fmt == OCL_FORMAT_RGBP888){
        strcat(out, write_invisible_pixel_rgbp);
    }else if(info->out_fmt == OCL_FORMAT_YV12 ||
        info->out_fmt == OCL_FORMAT_I420) {
        strcat(out, write_invisible_pixel_yuv420_3_planar);
    }else if(info->out_fmt == OCL_FORMAT_UYVY ||
        info->out_fmt == OCL_FORMAT_VYUY){
        strcat(out, write_invisible_pixel_uyvy_or_vyuy);
    }else if(info->out_fmt == OCL_FORMAT_I422){
        strcat(out, write_invisible_pixel_yuv422_3_planar);
    }else if(info->out_fmt == OCL_FORMAT_I444){
        strcat(out, write_invisible_pixel_yuv444_3_planar);
    }

    strcat(out, add_invisible_pixel_func_end);
    return OCL_SUCCESS;
}

static const char uint8_to_int8_method[] = {
    "dst_bytes ^= (uchar3)0x80;\n"
};

OCL_RESULT AddOclMethod(ImxOclKernelInfo* info, char * out){
    if(!info || !out)
        return OCL_BAD_PARAM;

    /* This method is applied for machine learning */
    if(info->ocl_method == OCL_METHOD_UINT8_TO_INT8) {
        if(info->out_fmt != OCL_FORMAT_RGBP888 &&
            info->out_fmt != OCL_FORMAT_RGB888) {
            AMSG("AddOclMethod: UINT8_TO_INT8 not supported for fmt %d\n", info->out_fmt);
            return OCL_BAD_PARAM;
        }

        strcat(out, uint8_to_int8_method);
    }

    //Add more method here
    return OCL_SUCCESS;
}

static const char update_src_idx_yuyv[] = {
    "src_idx *= 2;\n"
};
static const char update_src_idx_rgb[] = {
    "src_idx *= 3;\n"
};
static const char update_src_idx_rgba[] = {
    "src_idx *= 4;\n"
};
static const char adjust_src_2_idx_with_align[] = {
    "src_2_idx &= ~1;\n"
};
static const char adjust_src_3_idx_with_align[] = {
    "src_3_idx &= ~1;\n"
};

static const char declare_src_idx_int4[] = {
    "int4 src_idx;\n"
};
static const char declare_src_2_idx_int4[] = {
    "int4 src_2_idx;\n"
};
static const char declare_src_3_idx_int4[] = {
    "int4 src_3_idx;\n"
};
static const char declare_src_idx_int8[] = {
    "int8 src_idx;\n"
};
static const char declare_src_2_idx_int8[] = {
    "int8 src_2_idx;\n"
};
static const char declare_src_3_idx_int8[] = {
    "int8 src_3_idx;\n"
};

static const char get_src_idx_int4[] = {
    "src_idx.s0 = mad24(coords_a.y, SRC_STRIDE, coords_a.x);\n"
    "src_idx.s1 = mad24(coords_a.y, SRC_STRIDE, coords_a.z);\n"
    "src_idx.s2 = mad24(coords_a.w, SRC_STRIDE, coords_a.x);\n"
    "src_idx.s3 = mad24(coords_a.w, SRC_STRIDE, coords_a.z);\n"
};
static const char get_src_2_idx_int4_nv12[] = {
    "src_2_idx.s0 = mad24(coords_a.y/2, SRC_STRIDE, coords_a.x);\n"
    "src_2_idx.s1 = mad24(coords_a.y/2, SRC_STRIDE, coords_a.z);\n"
    "src_2_idx.s2 = mad24(coords_a.w/2, SRC_STRIDE, coords_a.x);\n"
    "src_2_idx.s3 = mad24(coords_a.w/2, SRC_STRIDE, coords_a.z);\n"
};
static const char get_src_2_idx_int4_nv16[] = {
    "src_2_idx = src_idx;\n"
};
static const char get_src_2_idx_int4_i420[] = {
    "src_2_idx.s0 = mad24(coords_a.y/2, SRC_STRIDE / 2, coords_a.x / 2);\n"
    "src_2_idx.s1 = mad24(coords_a.y/2, SRC_STRIDE / 2, coords_a.z / 2);\n"
    "src_2_idx.s2 = mad24(coords_a.w/2, SRC_STRIDE / 2, coords_a.x / 2);\n"
    "src_2_idx.s3 = mad24(coords_a.w/2, SRC_STRIDE / 2, coords_a.z / 2);\n"
};
static const char get_src_3_idx_int4_i420[] = {
    "src_3_idx = src_2_idx;\n"
};
static const char get_src_2_idx_int4_i422[] = {
    "src_2_idx.s0 = mad24(coords_a.y, SRC_STRIDE / 2, coords_a.x / 2);\n"
    "src_2_idx.s1 = mad24(coords_a.y, SRC_STRIDE / 2, coords_a.z / 2);\n"
    "src_2_idx.s2 = mad24(coords_a.w, SRC_STRIDE / 2, coords_a.x / 2);\n"
    "src_2_idx.s3 = mad24(coords_a.w, SRC_STRIDE / 2, coords_a.z / 2);\n"
};
static const char get_src_2_idx_int4_i444[] = {
    "src_2_idx = src_idx;\n"
};

static const char get_src_idx_int8[] = {
    "src_idx.s4 = mad24(coords_b.y, SRC_STRIDE, coords_b.x);\n"
    "src_idx.s5 = mad24(coords_b.y, SRC_STRIDE, coords_b.z);\n"
    "src_idx.s6 = mad24(coords_b.w, SRC_STRIDE, coords_b.x);\n"
    "src_idx.s7 = mad24(coords_b.w, SRC_STRIDE, coords_b.z);\n"
};
static const char get_src_2_idx_int8_nv12[] = {
    "src_2_idx.s4 = mad24(coords_b.y/2, SRC_STRIDE, coords_b.x);\n"
    "src_2_idx.s5 = mad24(coords_b.y/2, SRC_STRIDE, coords_b.z);\n"
    "src_2_idx.s6 = mad24(coords_b.w/2, SRC_STRIDE, coords_b.x);\n"
    "src_2_idx.s7 = mad24(coords_b.w/2, SRC_STRIDE, coords_b.z);\n"
};
static const char get_src_2_idx_int8_i420[] = {
    "src_2_idx.s4 = mad24(coords_b.y/2, SRC_STRIDE / 2, coords_b.x / 2);\n"
    "src_2_idx.s5 = mad24(coords_b.y/2, SRC_STRIDE / 2, coords_b.z / 2);\n"
    "src_2_idx.s6 = mad24(coords_b.w/2, SRC_STRIDE / 2, coords_b.x / 2);\n"
    "src_2_idx.s7 = mad24(coords_b.w/2, SRC_STRIDE / 2, coords_b.z / 2);\n"
};
static const char get_src_2_idx_int8_i422[] = {
    "src_2_idx.s4 = mad24(coords_b.y, SRC_STRIDE / 2, coords_b.x / 2);\n"
    "src_2_idx.s5 = mad24(coords_b.y, SRC_STRIDE / 2, coords_b.z / 2);\n"
    "src_2_idx.s6 = mad24(coords_b.w, SRC_STRIDE / 2, coords_b.x / 2);\n"
    "src_2_idx.s7 = mad24(coords_b.w, SRC_STRIDE / 2, coords_b.z / 2);\n"
};
static const char get_src_idx_nv12_line2[] = {
    "int2 src_idx;\n"
    "src_idx.x = mad24(src_y, SRC_STRIDE, src_x);\n"
    "src_idx.y = mad24(src_y+1, SRC_STRIDE, src_x);\n"
    "int src_2_idx = mad24(src_y/2, SRC_STRIDE, src_x);\n"
};
static const char get_src_idx_i420_line2[] = {
    "int2 src_idx;\n"
    "src_idx.x = mad24(src_y, SRC_STRIDE, src_x);\n"
    "src_idx.y = mad24(src_y+1, SRC_STRIDE, src_x);\n"
    "int src_2_idx = mad24(src_y/2, SRC_STRIDE/2, src_x/2);\n"
    "int src_3_idx = src_2_idx;\n"
};
static const char get_src_idx_i422_line2[] = {
    "int2 src_idx;\n"
    "int2 src_2_idx;\n"
    "src_idx.x = mad24(src_y, SRC_STRIDE, src_x);\n"
    "src_idx.y = mad24(src_y+1, SRC_STRIDE, src_x);\n"
    "src_2_idx.x = mad24(src_y, SRC_STRIDE/2, src_x/2);\n"
    "src_2_idx.y = mad24(src_y+1, SRC_STRIDE/2, src_x/2);\n"
    "int2 src_3_idx = src_2_idx;\n"
};
static const char get_src_idx_i444_line2[] = {
    "int2 src_idx;\n"
    "src_idx.x = mad24(src_y, SRC_STRIDE, src_x);\n"
    "src_idx.y = mad24(src_y+1, SRC_STRIDE, src_x);\n"
    "int2 src_2_idx = src_idx;\n"
    "int2 src_3_idx = src_2_idx;\n"
};
static const char get_src_idx_yuyv_line2[] = {
    "int2 src_idx;\n"
    "src_idx.x = mad24(src_y, SRC_STRIDE, src_x);\n"
    "src_idx.y = mad24(src_y+1, SRC_STRIDE, src_x);\n"
    "src_idx *= 2;\n"
};
static const char get_src_idx_nv12_tile[] = {
    "int2 src_idx;\n"
    "src_idx.x = get_tile_src_idx(src_x, src_y, SRC_STRIDE);\n"
	"src_idx.y = get_tile_src_idx(src_x, src_y+1, SRC_STRIDE);\n"
    "int src_2_idx = get_tile_src_idx(src_x, src_y/2, SRC_STRIDE);\n"
};
static const char get_src_idx_nv12_tile_deinterlace[] = {
    "int2 src_idx;\n"
    "src_idx.x = get_tile_src_idx(src_x, src_y/2, SRC_STRIDE);\n"
	"src_idx.y = src_idx.x;\n"
    "int src_2_idx = get_tile_src_idx(src_x, src_y/4, SRC_STRIDE);\n"
};
static const char get_src_idx_rgba_line2[] = {
    "int2 src_idx;\n"
    "src_idx.x = mad24(src_y, SRC_STRIDE, src_x);\n"
    "src_idx.y = mad24(src_y+1, SRC_STRIDE, src_x);\n"
    "src_idx *= 4;\n"
};
static const char get_src_idx_rgb_line2[] = {
    "int2 src_idx;\n"
    "src_idx.x = mad24(src_y, SRC_STRIDE, src_x);\n"
    "src_idx.y = mad24(src_y+1, SRC_STRIDE, src_x);\n"
    "src_idx *= 3;\n"
};
static const char get_src_idx_nv16_line2[] = {
    "int2 src_idx;\n"
    "src_idx.x = mad24(src_y, SRC_STRIDE, src_x);\n"
    "src_idx.y = mad24(src_y+1, SRC_STRIDE, src_x);\n"
    "int2 src_2_idx = src_idx;\n"
};
static const char get_src_idx_sbggr10_line2[] = {
    "int2 src_idx;\n"
    "src_idx.x = mad24(src_y, SRC_STRIDE, src_x);\n"
    "src_idx.y = mad24(src_y+1, SRC_STRIDE, src_x);\n"
    "src_idx *= 2;\n"
};
OCL_RESULT GetSrcDataIndex(OCL_PIXEL_FORMAT in_fmt, int in_plane_num, int cnt, bool deinterlace, char * out){
    bool extra4 = (cnt == 8)?true:false;
    if(!out)
        return OCL_BAD_PARAM;
    
    if (cnt == 4 || cnt == 8){

        if (cnt == 4) {
            //declare int4 vectors
            strcat(out, declare_src_idx_int4);
            if(in_plane_num > 1)
                strcat(out, declare_src_2_idx_int4);
            if(in_plane_num > 2)
                strcat(out, declare_src_3_idx_int4);
        }else if(cnt == 8) {
            //declare int8 vectors
            strcat(out, declare_src_idx_int8);
            if(in_plane_num > 1)
                strcat(out, declare_src_2_idx_int8);
            if(in_plane_num > 2)
                strcat(out, declare_src_3_idx_int8);
        }

        strcat(out, get_src_idx_int4);
        if(extra4)
            strcat(out, get_src_idx_int8);

        if(in_fmt == OCL_FORMAT_NV12 || in_fmt == OCL_FORMAT_NV21){
            strcat(out, get_src_2_idx_int4_nv12);
            if(extra4)
                strcat(out, get_src_2_idx_int8_nv12);
        }
        else if(in_fmt == OCL_FORMAT_NV16 || in_fmt == OCL_FORMAT_NV61){
            strcat(out, get_src_2_idx_int4_nv16);
        }
        else if(in_fmt == OCL_FORMAT_I420 || in_fmt == OCL_FORMAT_YV12){
            strcat(out, get_src_2_idx_int4_i420);
            if(extra4)
                strcat(out, get_src_2_idx_int8_i420);
            strcat(out, get_src_3_idx_int4_i420);
        }else if(in_fmt == OCL_FORMAT_I422){
            strcat(out, get_src_2_idx_int4_i422);
            if(extra4)
                strcat(out, get_src_2_idx_int8_i422);
            strcat(out, get_src_3_idx_int4_i420);
        }else if(in_fmt == OCL_FORMAT_I444){
            strcat(out, get_src_2_idx_int4_i444);
            strcat(out, get_src_3_idx_int4_i420);
        }else if(in_fmt == OCL_FORMAT_YUYV || in_fmt == OCL_FORMAT_UYVY || in_fmt == OCL_FORMAT_VYUY)
            strcat(out, update_src_idx_yuyv);
        else if(isRGBFormat(in_fmt)){
            int pixel_len = GetFormatBpp(in_fmt, 0) / 8;
            if(pixel_len == 3)
                strcat(out, update_src_idx_rgb);
            else if(pixel_len == 4)
                strcat(out, update_src_idx_rgba);
            else if(in_fmt == OCL_FORMAT_SBGGR10 && pixel_len == 2)
                strcat(out, update_src_idx_yuyv);
        }
    }
    else if(cnt == 2){

        //get source index for 2 rows
        switch (in_fmt) {
            case OCL_FORMAT_NV12:
            case OCL_FORMAT_NV21:
                strcat(out, get_src_idx_nv12_line2);
                break;
            case OCL_FORMAT_NV12_TILED:
                if(deinterlace) {
                    strcat(out, get_src_idx_nv12_tile_deinterlace);
                } else {
                    strcat(out, get_src_idx_nv12_tile);
                }
                break;
            case OCL_FORMAT_I420:
            case OCL_FORMAT_YV12:
                strcat(out, get_src_idx_i420_line2);
                break;
            case OCL_FORMAT_I422:
                strcat(out, get_src_idx_i422_line2);
                break;
            case OCL_FORMAT_I444:
                strcat(out, get_src_idx_i444_line2);
                break;
            case OCL_FORMAT_YUYV:
            case OCL_FORMAT_UYVY:
            case OCL_FORMAT_VYUY:
                strcat(out, get_src_idx_yuyv_line2);
                break;
            case OCL_FORMAT_NV16:
            case OCL_FORMAT_NV61:
                strcat(out, get_src_idx_nv16_line2);
                break;
            case OCL_FORMAT_RGBA8888:
            case OCL_FORMAT_RGBX8888:
            case OCL_FORMAT_BGRA8888:
            case OCL_FORMAT_BGRX8888:
            case OCL_FORMAT_GBRX8888:
            case OCL_FORMAT_XRGB8888:
            case OCL_FORMAT_XBGR8888:
            case OCL_FORMAT_ABGR8888:
                strcat(out, get_src_idx_rgba_line2);
                break;
            case OCL_FORMAT_RGB888:
            case OCL_FORMAT_BGR888:
            case OCL_FORMAT_GBR888:
                strcat(out, get_src_idx_rgb_line2);
                break;
            case OCL_FORMAT_SBGGR10:
                strcat(out, get_src_idx_sbggr10_line2);
                break;
            default:
                AMSG("GetSrcDataIndex in_fmt=%d not supported", in_fmt);
                return OCL_BAD_PARAM;
        }
    }

    if(in_plane_num > 1)
        strcat(out, adjust_src_2_idx_with_align);
    if(in_plane_num > 2)
        strcat(out, adjust_src_3_idx_with_align);

    AMSG("GetSrcDataIndex in_fmt=%d, cnt=%d SUCCESS\n", in_fmt, cnt);
    return OCL_SUCCESS;
}
static const char get_dst_idx_no_crop[] = {
    "int dst_idx = mad24(y, DST_STRIDE, x);\n"
};
static const char get_dst_idx[] = {
    "int dst_idx = mad24(dst_y, DST_STRIDE, dst_x);\n"
};
static const char update_dst_idx_bytes[] = {
    "dst_idx *= %d;\n"
};
static const char get_dst_2_idx[] = {
    "int dst_2_idx = dst_idx;\n"
};
static const char get_dst_2_idx_nv12[] = {
    "int dst_2_idx = mad24(dst_y/2, DST_STRIDE, dst_x);\n"
};
static const char get_dst_2_idx_nv12_no_crop[] = {
    "int dst_2_idx = mad24(y/2, DST_STRIDE, x);\n"
};
static const char get_dst_2_idx_i420_no_crop[] = {
    "int dst_2_idx = mad24(y/2, DST_STRIDE/2, x/2);\n"
};
static const char get_dst_idx_int2[] = {
    "int2 dst_idx;\n"
    "dst_idx.x = mad24(dst_y, DST_STRIDE, dst_x);\n"
    "dst_idx.y = mad24(dst_y+1, DST_STRIDE, dst_x);\n"
};
static const char get_dst_2_idx_i422_no_crop[] = {
    "int dst_2_idx = mad24(y, DST_STRIDE / 2, x/2);\n"
};
static const char get_dst_3_idx[] = {
    "int dst_3_idx = dst_2_idx;\n"
};
static const char get_dst_2_idx_int2[] = {
    "int2 dst_2_idx = dst_idx;\n"
};
static const char get_dst_3_idx_int2[] = {
    "int2 dst_3_idx = dst_2_idx;\n"
};
static const char get_dst_2_idx_i420[] = {
    "int dst_2_idx = mad24(dst_y/2, DST_STRIDE/2, dst_x/2);\n"
};
static const char get_dst_2_idx_i422_int2[] = {
    "int2 dst_2_idx;\n"
    "dst_2_idx.x = mad24(dst_y, DST_STRIDE / 2 , dst_x/2);\n"
    "dst_2_idx.y = mad24(dst_y+1, DST_STRIDE / 2, dst_x/2);\n"
};
OCL_RESULT GetDstDataIndex(OCL_PIXEL_FORMAT out_fmt, int out_plane_num, int row, int out_bytes, char * out){

    if(!out)
        return OCL_BAD_PARAM;

    if(row == 1){
        //store dst index in int for plane[0]
        strcat(out, get_dst_idx);
    }else if(row == 2){
        //store dst index in int2 for plane[0]
        strcat(out, get_dst_idx_int2);
    }

    if(out_bytes > 1){
        char tmp_buf[128];
        memset(tmp_buf, 0, 128);
        sprintf(tmp_buf, update_dst_idx_bytes, out_bytes);
        strcat(out, tmp_buf);
    }

    //plane[1] and plane[2]
    if(out_plane_num > 1){

        switch (out_fmt) {
            case OCL_FORMAT_RGBP888:
                if (row == 1) {
                    strcat(out, get_dst_2_idx);
                    strcat(out, get_dst_3_idx);
                }
                else if (row == 2) {
                    strcat(out, get_dst_2_idx_int2);
                    strcat(out, get_dst_3_idx_int2);
                }
                break;
            case OCL_FORMAT_I420:
            case OCL_FORMAT_YV12:
                strcat(out, get_dst_2_idx_i420);
                strcat(out, get_dst_3_idx);
                break;
            case OCL_FORMAT_I422:
                strcat(out, get_dst_2_idx_i422_int2);
                strcat(out, get_dst_3_idx_int2);
                break;
            case OCL_FORMAT_I444:
                strcat(out, get_dst_2_idx_int2);
                strcat(out, get_dst_3_idx_int2);
                break;
            case OCL_FORMAT_NV12:
            case OCL_FORMAT_NV21:
                strcat(out, get_dst_2_idx_nv12);
                break;
            case OCL_FORMAT_NV16:
            case OCL_FORMAT_NV61:
                if(row == 1){
                    strcat(out, get_dst_2_idx);
                } else if(row == 2) {
                    strcat(out, get_dst_2_idx_int2);
                }
                break;
            default:
                AMSG("GetDstDataIndex out_fmt %d not supported \n", out_fmt);
                return OCL_BAD_PARAM;
        }
    }

    AMSG("GetDstDataIndex SUCCESS \n");
    return OCL_SUCCESS;
}
OCL_RESULT GetDstDataIndexNoCrop(OCL_PIXEL_FORMAT out_fmt, int out_plane_num, int row, int out_bytes, char * out){

    if(!out)
        return OCL_BAD_PARAM;

    if (row == 1) {
        //get dst index
        strcat(out, get_dst_idx_no_crop);
    } else {
        AMSG("GetDstDataIndexNoCrop row %d is not supported\n", row);
        return OCL_BAD_PARAM;
    }

    if(out_bytes > 1){
        char tmp_buf[128];
        memset(tmp_buf, 0, 128);
        sprintf(tmp_buf, update_dst_idx_bytes, out_bytes);
        strcat(out, tmp_buf);
    }

    if(out_plane_num > 1){
        if(out_fmt == OCL_FORMAT_NV12 || out_fmt == OCL_FORMAT_NV21)
            strcat(out, get_dst_2_idx_nv12_no_crop);
        else if(out_fmt == OCL_FORMAT_NV16 || out_fmt == OCL_FORMAT_NV61){
            strcat(out, get_dst_2_idx);

        } else if (out_fmt == OCL_FORMAT_I420 || out_fmt == OCL_FORMAT_YV12){
            strcat(out, get_dst_2_idx_i420_no_crop);
            strcat(out, get_dst_3_idx);
        } else if (out_fmt == OCL_FORMAT_I422){
            strcat(out, get_dst_2_idx_i422_no_crop);
            strcat(out, get_dst_3_idx);
        } else if (out_fmt == OCL_FORMAT_I444){
            strcat(out, get_dst_2_idx);
            strcat(out, get_dst_3_idx);
        } else if (out_fmt == OCL_FORMAT_RGBP888){
            strcat(out, get_dst_2_idx);
            strcat(out, get_dst_3_idx);
        }
    }

    AMSG("GetDstDataIndexNoCrop SUCCESS\n");
    return OCL_SUCCESS;
}
static const char declare_src_yuv_data_4[] = {
    "uchar3 data_yuv_0;\n"
    "uchar3 data_yuv_1;\n"
    "uchar3 data_yuv_2;\n"
    "uchar3 data_yuv_3;\n"
};
static const char declare_src_yuv_data_8[] = {
    "uchar3 data_yuv_4;\n"
    "uchar3 data_yuv_5;\n"
    "uchar3 data_yuv_6;\n"
    "uchar3 data_yuv_7;\n"
};
static const char load_src_yuv_data4_y[] = {
    "data_yuv_0.x = in[src_idx.s0];\n"
    "data_yuv_1.x = in[src_idx.s1];\n"
    "data_yuv_2.x = in[src_idx.s2];\n"
    "data_yuv_3.x = in[src_idx.s3];\n"
};
static const char load_src_yuv_data8_y[] = {
    "data_yuv_4.x = in[src_idx.s4];\n"
    "data_yuv_5.x = in[src_idx.s5];\n"
    "data_yuv_6.x = in[src_idx.s6];\n"
    "data_yuv_7.x = in[src_idx.s7];\n"
};
static const char load_src_yuv_data4_plane2_uv[] = {
    "src_2_idx += in_2_offset;\n"
    "data_yuv_0.yz = vload2(0, in_2 + src_2_idx.s0);\n"
    "data_yuv_1.yz = vload2(0, in_2 + src_2_idx.s1);\n"
    "data_yuv_2.yz = vload2(0, in_2 + src_2_idx.s2);\n"
    "data_yuv_3.yz = vload2(0, in_2 + src_2_idx.s3);\n"
};
static const char load_src_yuv_data8_plane2_uv[] = {
    "data_yuv_4.yz = vload2(0, in_2 + src_2_idx.s4);\n"
    "data_yuv_5.yz = vload2(0, in_2 + src_2_idx.s5);\n"
    "data_yuv_6.yz = vload2(0, in_2 + src_2_idx.s6);\n"
    "data_yuv_7.yz = vload2(0, in_2 + src_2_idx.s7);\n"
};
static const char load_src_yuv_data4_plane2_u[] = {
    "src_2_idx += in_2_offset;\n"
    "data_yuv_0.y = in_2[src_2_idx.s0];\n"
    "data_yuv_1.y = in_2[src_2_idx.s1];\n"
    "data_yuv_2.y = in_2[src_2_idx.s2];\n"
    "data_yuv_3.y = in_2[src_2_idx.s3];\n"
};
static const char load_src_yuv_data8_plane2_u[] = {
    "data_yuv_4.y = in_2[src_2_idx.s4];\n"
    "data_yuv_5.y = in_2[src_2_idx.s5];\n"
    "data_yuv_6.y = in_2[src_2_idx.s6];\n"
    "data_yuv_7.y = in_2[src_2_idx.s7];\n"
};
static const char load_src_yuv_data4_plane3_v[] = {
    "src_3_idx += in_3_offset;\n"
    "data_yuv_0.z = in_3[src_3_idx.s0];\n"
    "data_yuv_1.z = in_3[src_3_idx.s1];\n"
    "data_yuv_2.z = in_3[src_3_idx.s2];\n"
    "data_yuv_3.z = in_3[src_3_idx.s3];\n"
};
static const char load_src_yuv_data8_plane3_v[] = {
    "data_yuv_4.z = in_3[src_3_idx.s4];\n"
    "data_yuv_5.z = in_3[src_3_idx.s5];\n"
    "data_yuv_6.z = in_3[src_3_idx.s6];\n"
    "data_yuv_7.z = in_3[src_3_idx.s7];\n"
};
static const char load_src_yuv_data4_swap_uv[] = {
    "uchar2 data_yuv_tmp;\n"
    "data_yuv_tmp = data_yuv_0.zy;\n"
    "data_yuv_0.yz = data_yuv_tmp;\n"
    "data_yuv_tmp = data_yuv_1.zy;\n"
    "data_yuv_1.yz = data_yuv_tmp;\n"
    "data_yuv_tmp = data_yuv_2.zy;\n"
    "data_yuv_2.yz = data_yuv_tmp;\n"
    "data_yuv_tmp = data_yuv_3.zy;\n"
    "data_yuv_3.yz = data_yuv_tmp;\n"
};
static const char load_src_yuv_data8_swap_uv[] = {
    "data_yuv_tmp = data_yuv_4.zy;\n"
    "data_yuv_4.yz = data_yuv_tmp;\n"
    "data_yuv_tmp = data_yuv_5.zy;\n"
    "data_yuv_5.yz = data_yuv_tmp;\n"
    "data_yuv_tmp = data_yuv_6.zy;\n"
    "data_yuv_6.yz = data_yuv_tmp;\n"
    "data_yuv_tmp = data_yuv_7.zy;\n"
    "data_yuv_7.yz = data_yuv_tmp;\n"
};
//OCL_FORMAT_YUYV
static const char load_src_yuv_data4_yuyv[] = {
    "data_yuv_0 = read_yuv_from_yuyv(in, src_idx.s0);\n"
    "data_yuv_1 = read_yuv_from_yuyv(in, src_idx.s1);\n"
    "data_yuv_2 = read_yuv_from_yuyv(in, src_idx.s2);\n"
    "data_yuv_3 = read_yuv_from_yuyv(in, src_idx.s3);\n"
};
static const char load_src_yuv_data8_yuyv[] = {
    "data_yuv_4 = read_yuv_from_yuyv(in, src_idx.s4);\n"
    "data_yuv_5 = read_yuv_from_yuyv(in, src_idx.s5);\n"
    "data_yuv_6 = read_yuv_from_yuyv(in, src_idx.s6);\n"
    "data_yuv_7 = read_yuv_from_yuyv(in, src_idx.s7);\n"
};
//OCL_FORMAT_UYVY
static const char load_src_yuv_data4_uyvy[] = {
    "data_yuv_0 = read_yuv_from_uyvy(in, src_idx.s0);\n"
    "data_yuv_1 = read_yuv_from_uyvy(in, src_idx.s1);\n"
    "data_yuv_2 = read_yuv_from_uyvy(in, src_idx.s2);\n"
    "data_yuv_3 = read_yuv_from_uyvy(in, src_idx.s3);\n"
};
static const char load_src_yuv_data8_uyvy[] = {
    "data_yuv_4 = read_yuv_from_uyvy(in, src_idx.s4);\n"
    "data_yuv_5 = read_yuv_from_uyvy(in, src_idx.s5);\n"
    "data_yuv_6 = read_yuv_from_uyvy(in, src_idx.s6);\n"
    "data_yuv_7 = read_yuv_from_uyvy(in, src_idx.s7);\n"
};
//OCL_FORMAT_VYUY
static const char load_src_yuv_data4_vyuy[] = {
    "data_yuv_0 = read_yuv_from_vyuy(in, src_idx.s0);\n"
    "data_yuv_1 = read_yuv_from_vyuy(in, src_idx.s1);\n"
    "data_yuv_2 = read_yuv_from_vyuy(in, src_idx.s2);\n"
    "data_yuv_3 = read_yuv_from_vyuy(in, src_idx.s3);\n"
};
static const char load_src_yuv_data8_vyuy[] = {
    "data_yuv_4 = read_yuv_from_vyuy(in, src_idx.s4);\n"
    "data_yuv_5 = read_yuv_from_vyuy(in, src_idx.s5);\n"
    "data_yuv_6 = read_yuv_from_vyuy(in, src_idx.s6);\n"
    "data_yuv_7 = read_yuv_from_vyuy(in, src_idx.s7);\n"
};
OCL_RESULT LoadSrcDataYUVScale(OCL_PIXEL_FORMAT in_fmt, int in_plane_num, int cnt, bool swap_uv, char * out){

    bool extra4 = (cnt == 8) ? true:false;

    if(!out)
        return OCL_BAD_PARAM;
    
    if(cnt != 4 && cnt != 8) {
        return OCL_BAD_PARAM;
    }

    strcat(out, (const char *)declare_src_yuv_data_4);
    if(extra4)
        strcat(out, (const char *)declare_src_yuv_data_8);

    //one plane
    if(in_fmt == OCL_FORMAT_YUYV){
        strcat(out, (const char *)load_src_yuv_data4_yuyv);
        if(extra4)
            strcat(out, (const char *)load_src_yuv_data8_yuyv);
    }
    else if(in_fmt == OCL_FORMAT_UYVY){
        strcat(out, (const char *)load_src_yuv_data4_uyvy);
        if(extra4)
            strcat(out, (const char *)load_src_yuv_data8_uyvy);
    }
    else if(in_fmt == OCL_FORMAT_VYUY){
        strcat(out, (const char *)load_src_yuv_data4_vyuy);
        if(extra4)
            strcat(out, (const char *)load_src_yuv_data8_vyuy);
    }

    //two or three planes, plane 1
    if(in_plane_num > 1){
        strcat(out, (const char *)load_src_yuv_data4_y);
        if(extra4)
            strcat(out, (const char *)load_src_yuv_data8_y);
    }

    //two or three planes, plane 2 and 3
    if(in_plane_num == 2){
        strcat(out, (const char *)load_src_yuv_data4_plane2_uv);
        if(extra4)
            strcat(out, (const char *)load_src_yuv_data8_plane2_uv);
    }else if(in_plane_num == 3){
        strcat(out, (const char *)load_src_yuv_data4_plane2_u);
        if(extra4)
            strcat(out, (const char *)load_src_yuv_data8_plane2_u);

        strcat(out, (const char *)load_src_yuv_data4_plane3_v);
        if(extra4)
            strcat(out, (const char *)load_src_yuv_data8_plane3_v);
    }

    if(swap_uv){
        strcat(out, (const char *)load_src_yuv_data4_swap_uv);
        if(extra4)
            strcat(out, (const char *)load_src_yuv_data8_swap_uv);
    }

    AMSG("LoadSrcDataYUVScale SUCCESS\n");
    return OCL_SUCCESS;
}
static const char declare_src_rgb_data_4[] = {
    "uchar3 data_rgb_0;\n"
    "uchar3 data_rgb_1;\n"
    "uchar3 data_rgb_2;\n"
    "uchar3 data_rgb_3;\n"
};
static const char declare_src_rgb_data_8[] = {
    "uchar3 data_rgb_4;\n"
    "uchar3 data_rgb_5;\n"
    "uchar3 data_rgb_6;\n"
    "uchar3 data_rgb_7;\n"
};
static const char load_src_rgb_data_4[] = {
    "data_rgb_0 = vload3(0, in + src_idx.s0);\n"
    "data_rgb_1 = vload3(0, in + src_idx.s1);\n"
    "data_rgb_2 = vload3(0, in + src_idx.s2);\n"
    "data_rgb_3 = vload3(0, in + src_idx.s3);\n"
};
static const char load_src_rgb_data_8[] = {
    "data_rgb_4 = vload3(0, in + src_idx.s4);\n"
    "data_rgb_5 = vload3(0, in + src_idx.s5);\n"
    "data_rgb_6 = vload3(0, in + src_idx.s6);\n"
    "data_rgb_7 = vload3(0, in + src_idx.s7);\n"
};
static const char load_src_bgr_data_4[] = {
    "uchar3 data_bgr;\n"
    "data_bgr = vload3(0, in + src_idx.s0);\n"
    "data_rgb_0 = data_bgr.s210;\n"
    "data_bgr = vload3(0, in + src_idx.s1);\n"
    "data_rgb_1 = data_bgr.s210;\n"
    "data_bgr = vload3(0, in + src_idx.s2);\n"
    "data_rgb_2 = data_bgr.s210;\n"
    "data_bgr = vload3(0, in + src_idx.s3);\n"
    "data_rgb_3 = data_bgr.s210;\n"
};
static const char load_src_bgr_data_8[] = {
    "data_bgr = vload3(0, in + src_idx.s4);\n"
    "data_rgb_4 = data_bgr.s210;\n"
    "data_bgr = vload3(0, in + src_idx.s5);\n"
    "data_rgb_5 = data_bgr.s210;\n"
    "data_bgr = vload3(0, in + src_idx.s6);\n"
    "data_rgb_6 = data_bgr.s210;\n"
    "data_bgr = vload3(0, in + src_idx.s7);\n"
    "data_rgb_7 = data_bgr.s210;\n"
};
static const char load_src_gbr_data_4[] = {
    "uchar3 data_gbr;\n"
    "data_gbr = vload3(0, in + src_idx.s0);\n"
    "data_rgb_0 = data_gbr.s201;\n"
    "data_gbr = vload3(0, in + src_idx.s1);\n"
    "data_rgb_1 = data_gbr.s201;\n"
    "data_gbr = vload3(0, in + src_idx.s2);\n"
    "data_rgb_2 = data_gbr.s201;\n"
    "data_gbr = vload3(0, in + src_idx.s3);\n"
    "data_rgb_3 = data_gbr.s201;\n"
};
static const char load_src_gbr_data_8[] = {
    "data_gbr = vload3(0, in + src_idx.s4);\n"
    "data_rgb_4 = data_gbr.s201;\n"
    "data_gbr = vload3(0, in + src_idx.s5);\n"
    "data_rgb_5 = data_gbr.s201;\n"
    "data_gbr = vload3(0, in + src_idx.s6);\n"
    "data_rgb_6 = data_gbr.s201;\n"
    "data_gbr = vload3(0, in + src_idx.s7);\n"
    "data_rgb_7 = data_gbr.s201;\n"
};
static const char update_xrgb_index[]={
    "src_idx += 1;\n"
};
static const char load_src_sbggr10_data_4[] = {
    "int4 x_off = (int4)(coords_a.x & 1, coords_a.z & 1, coords_a.x & 1, coords_a.z & 1);\n"
    "int4 y_off = (int4)(coords_a.y & 1, coords_a.y & 1, coords_a.w & 1, coords_a.w & 1);\n"
    "int4 si = (int4)(src_idx.s0, src_idx.s1, src_idx.s2, src_idx.s3);\n"
    "int4 blk_r0 = si - x_off * 2 - y_off * SRC_STRIDE * 2;\n"
    "int4 blk_r1 = blk_r0 + SRC_STRIDE * 2;\n"
    "ushort16 raw16;\n"
    "raw16.s01 = vload2(0, (__global const ushort *)(in + blk_r0.s0));\n"
    "raw16.s23 = vload2(0, (__global const ushort *)(in + blk_r1.s0));\n"
    "raw16.s45 = vload2(0, (__global const ushort *)(in + blk_r0.s1));\n"
    "raw16.s67 = vload2(0, (__global const ushort *)(in + blk_r1.s1));\n"
    "raw16.s89 = vload2(0, (__global const ushort *)(in + blk_r0.s2));\n"
    "raw16.sab = vload2(0, (__global const ushort *)(in + blk_r1.s2));\n"
    "raw16.scd = vload2(0, (__global const ushort *)(in + blk_r0.s3));\n"
    "raw16.sef = vload2(0, (__global const ushort *)(in + blk_r1.s3));\n"
    "uchar16 data_rgb = convert_uchar16((raw16 & (ushort16)(0x3FFu)) >> (ushort16)(2));\n"
    "data_rgb_0 = (uchar3)(data_rgb.s3, data_rgb.s1 / 2 + data_rgb.s2 / 2, data_rgb.s0);\n"
    "data_rgb_1 = (uchar3)(data_rgb.s7, data_rgb.s5 / 2 + data_rgb.s6 / 2, data_rgb.s4);\n"
    "data_rgb_2 = (uchar3)(data_rgb.sb, data_rgb.s9 / 2 + data_rgb.sa / 2, data_rgb.s8);\n"
    "data_rgb_3 = (uchar3)(data_rgb.sf, data_rgb.sd / 2 + data_rgb.se / 2, data_rgb.sc);\n"
};
static const char load_src_sbggr10_data_8[] = {
    "int4 x_off2 = (int4)(coords_b.x & 1, coords_b.z & 1, coords_b.x & 1, coords_b.z & 1);\n"
    "int4 y_off2 = (int4)(coords_b.y & 1, coords_b.y & 1, coords_b.w & 1, coords_b.w & 1);\n"
    "int4 si2 = (int4)(src_idx.s4, src_idx.s5, src_idx.s6, src_idx.s7);\n"
    "int4 blk2_r0 = si2 - x_off2 * 2 - y_off2 * SRC_STRIDE * 2;\n"
    "int4 blk2_r1 = blk2_r0 + SRC_STRIDE * 2;\n"
    "ushort16 raw16_2;\n"
    "raw16_2.s01 = vload2(0, (__global const ushort *)(in + blk2_r0.s0));\n"
    "raw16_2.s23 = vload2(0, (__global const ushort *)(in + blk2_r1.s0));\n"
    "raw16_2.s45 = vload2(0, (__global const ushort *)(in + blk2_r0.s1));\n"
    "raw16_2.s67 = vload2(0, (__global const ushort *)(in + blk2_r1.s1));\n"
    "raw16_2.s89 = vload2(0, (__global const ushort *)(in + blk2_r0.s2));\n"
    "raw16_2.sab = vload2(0, (__global const ushort *)(in + blk2_r1.s2));\n"
    "raw16_2.scd = vload2(0, (__global const ushort *)(in + blk2_r0.s3));\n"
    "raw16_2.sef = vload2(0, (__global const ushort *)(in + blk2_r1.s3));\n"
    "data_rgb = convert_uchar16((raw16_2 & (ushort16)(0x3FFu)) >> (ushort16)(2));\n"
    "data_rgb_4 = (uchar3)(data_rgb.s3, data_rgb.s1 / 2 + data_rgb.s2 / 2, data_rgb.s0);\n"
    "data_rgb_5 = (uchar3)(data_rgb.s7, data_rgb.s5 / 2 + data_rgb.s6 / 2, data_rgb.s4);\n"
    "data_rgb_6 = (uchar3)(data_rgb.sb, data_rgb.s9 / 2 + data_rgb.sa / 2, data_rgb.s8);\n"
    "data_rgb_7 = (uchar3)(data_rgb.sf, data_rgb.sd / 2 + data_rgb.se / 2, data_rgb.sc);\n"
};
OCL_RESULT LoadSrcDataRGBScale(OCL_PIXEL_FORMAT in_fmt, int pixel_len, int cnt, char * out){

    bool extra4 = (cnt == 8) ? true:false;

    if(!out)
        return OCL_BAD_PARAM;
    
    if (pixel_len != 2 && pixel_len != 3 && pixel_len != 4 && pixel_len != 8) {
        return OCL_BAD_PARAM;
    }

    strcat(out, (const char *)declare_src_rgb_data_4);
    if(extra4)
        strcat(out, (const char *)declare_src_rgb_data_8);

    if(in_fmt == OCL_FORMAT_RGB888 || in_fmt == OCL_FORMAT_RGBA8888 || in_fmt == OCL_FORMAT_RGBX8888){
        strcat(out, (const char *)load_src_rgb_data_4);
        if(extra4)
            strcat(out, (const char *)load_src_rgb_data_8);
    }else if(in_fmt == OCL_FORMAT_BGR888 || in_fmt == OCL_FORMAT_BGRA8888 || in_fmt == OCL_FORMAT_BGRX8888){
        strcat(out, (const char *)load_src_bgr_data_4);
        if(extra4)
            strcat(out, (const char *)load_src_bgr_data_8);
    }else if(in_fmt == OCL_FORMAT_GBR888 || in_fmt == OCL_FORMAT_GBRX8888){
        strcat(out, (const char *)load_src_gbr_data_4);
        if(extra4)
            strcat(out, (const char *)load_src_gbr_data_8);
    }else if(in_fmt == OCL_FORMAT_XRGB8888){
        strcat(out, (const char *)update_xrgb_index);
        strcat(out, (const char *)load_src_rgb_data_4);
        if(extra4)
            strcat(out, (const char *)load_src_rgb_data_8);
    }else if(in_fmt == OCL_FORMAT_XBGR8888 || in_fmt == OCL_FORMAT_ABGR8888){
        strcat(out, (const char *)update_xrgb_index);
        strcat(out, (const char *)load_src_bgr_data_4);
        if(extra4)
            strcat(out, (const char *)load_src_bgr_data_8);
    }else if(in_fmt == OCL_FORMAT_SBGGR10){
        strcat(out, (const char *)load_src_sbggr10_data_4);
        if(extra4)
            strcat(out, (const char *)load_src_sbggr10_data_8);
    }

    return OCL_SUCCESS;
}
static const char load_src_rgb_data16_line2[] = {
    "uchar16 data_0 = vload16(0, in + src_idx.x);\n"
    "uchar16 data_1 = vload16(0, in + src_idx.y);\n"
};
static const char load_src_rgb_data8_rgba[] = {
    "data_rgb_0 = data_0.s012;\n"
    "data_rgb_1 = data_0.s456;\n"
    "data_rgb_2 = data_0.s89a;\n"
    "data_rgb_3 = data_0.scde;\n"
    "data_rgb_4 = data_1.s012;\n"
    "data_rgb_5 = data_1.s456;\n"
    "data_rgb_6 = data_1.s89a;\n"
    "data_rgb_7 = data_1.scde;\n"
};
static const char load_src_rgb_data8_bgra[] = {
    "data_rgb_0 = data_0.s210;\n"
    "data_rgb_1 = data_0.s654;\n"
    "data_rgb_2 = data_0.sa98;\n"
    "data_rgb_3 = data_0.sedc;\n"
    "data_rgb_4 = data_1.s210;\n"
    "data_rgb_5 = data_1.s654;\n"
    "data_rgb_6 = data_1.sa98;\n"
    "data_rgb_7 = data_1.sedc;\n"
};
static const char load_src_rgb_data8_gbrx[] = {
    "data_rgb_0 = data_0.s201;\n"
    "data_rgb_1 = data_0.s645;\n"
    "data_rgb_2 = data_0.sa89;\n"
    "data_rgb_3 = data_0.secd;\n"
    "data_rgb_4 = data_1.s201;\n"
    "data_rgb_5 = data_1.s645;\n"
    "data_rgb_6 = data_1.sa89;\n"
    "data_rgb_7 = data_1.secd;\n"
};
static const char load_src_rgb_data8_xrgb[] = {
    "data_rgb_0 = data_0.s123;\n"
    "data_rgb_1 = data_0.s567;\n"
    "data_rgb_2 = data_0.s9ab;\n"
    "data_rgb_3 = data_0.sdef;\n"
    "data_rgb_4 = data_1.s123;\n"
    "data_rgb_5 = data_1.s567;\n"
    "data_rgb_6 = data_1.s9ab;\n"
    "data_rgb_7 = data_1.sdef;\n"
};
static const char load_src_rgb_data8_xbgr[] = {
    "data_rgb_0 = data_0.s321;\n"
    "data_rgb_1 = data_0.s765;\n"
    "data_rgb_2 = data_0.sba9;\n"
    "data_rgb_3 = data_0.sfed;\n"
    "data_rgb_4 = data_1.s321;\n"
    "data_rgb_5 = data_1.s765;\n"
    "data_rgb_6 = data_1.sba9;\n"
    "data_rgb_7 = data_1.sfed;\n"
};
static const char load_src_rgb_data12_line2[] = {
    "uchar16 data_0;\n"
    "uchar16 data_1;\n"
    "data_0.lo = vload8(0, in + src_idx.x);\n"
    "data_0.s89ab = vload4(0, in + src_idx.x + 8);\n"
    "data_1.lo = vload8(0, in + src_idx.y);\n"
    "data_1.s89ab = vload4(0, in + src_idx.y + 8);\n"
};
static const char load_src_rgb_data8_rgb[] = {
    "data_rgb_0 = data_0.s012;\n"
    "data_rgb_1 = data_0.s345;\n"
    "data_rgb_2 = data_0.s678;\n"
    "data_rgb_3 = data_0.s9ab;\n"
    "data_rgb_4 = data_1.s012;\n"
    "data_rgb_5 = data_1.s345;\n"
    "data_rgb_6 = data_1.s678;\n"
    "data_rgb_7 = data_1.s9ab;\n"
};
static const char load_src_rgb_data8_bgr[] = {
    "data_rgb_0 = data_0.s210;\n"
    "data_rgb_1 = data_0.s543;\n"
    "data_rgb_2 = data_0.s876;\n"
    "data_rgb_3 = data_0.sba9;\n"
    "data_rgb_4 = data_1.s210;\n"
    "data_rgb_5 = data_1.s543;\n"
    "data_rgb_6 = data_1.s876;\n"
    "data_rgb_7 = data_1.sba9;\n"
};
static const char load_src_rgb_data8_gbr[] = {
    "data_rgb_0 = data_0.s201;\n"
    "data_rgb_1 = data_0.s534;\n"
    "data_rgb_2 = data_0.s867;\n"
    "data_rgb_3 = data_0.sb9a;\n"
    "data_rgb_4 = data_1.s201;\n"
    "data_rgb_5 = data_1.s534;\n"
    "data_rgb_6 = data_1.s867;\n"
    "data_rgb_7 = data_1.sb9a;\n"
};
static const char load_src_rgb_data8_sbggr10[] = {
    "ushort4 data_sbggr_0 = vload4(0, (__global const ushort *)(in + src_idx.x));\n"
    "ushort4 data_sbggr_1 = vload4(0, (__global const ushort *)(in + src_idx.y));\n"
    "ushort4 data_short_0 = (data_sbggr_0 & (ushort4)(0x3FFu)) >> (ushort4)(2);\n"
    "ushort4 data_short_1 = (data_sbggr_1 & (ushort4)(0x3FFu)) >> (ushort4)(2);\n"
    "uchar4 data_0 = convert_uchar4(data_short_0);\n"
    "uchar4 data_1 = convert_uchar4(data_short_1);\n"
    "data_rgb_0 = (uchar3)(data_1.y, data_0.y, data_0.x);\n"
    "data_rgb_1 = data_rgb_0;\n"
    "data_rgb_2 = (uchar3)(data_1.w, data_0.w, data_0.z);\n"
    "data_rgb_3 = data_rgb_2;\n"
    "data_rgb_4 = (uchar3)(data_1.y, data_1.x, data_0.x);\n"
    "data_rgb_5 = data_rgb_4;\n"
    "data_rgb_6 = (uchar3)(data_1.w, data_1.z, data_0.z);\n"
    "data_rgb_7 = data_rgb_6;\n"
};
OCL_RESULT LoadSrcDataRGB(OCL_PIXEL_FORMAT in_fmt, int cnt, char * out){
    if(!out || cnt != 8)
        return OCL_BAD_PARAM;

    strcat(out, (const char *)declare_src_rgb_data_4);
    strcat(out, (const char *)declare_src_rgb_data_8);

    switch (in_fmt) {
        case OCL_FORMAT_RGBA8888:
        case OCL_FORMAT_RGBX8888:
            strcat(out, (const char *)load_src_rgb_data16_line2);
            strcat(out, (const char *)load_src_rgb_data8_rgba);
            break;
        case OCL_FORMAT_BGRA8888:
        case OCL_FORMAT_BGRX8888:
            strcat(out, (const char *)load_src_rgb_data16_line2);
            strcat(out, (const char *)load_src_rgb_data8_bgra);
            break;
        case OCL_FORMAT_GBRX8888:
            strcat(out, (const char *)load_src_rgb_data16_line2);
            strcat(out, (const char *)load_src_rgb_data8_gbrx);
            break;
        case OCL_FORMAT_XRGB8888:
            strcat(out, (const char *)load_src_rgb_data16_line2);
            strcat(out, (const char *)load_src_rgb_data8_xrgb);
            break;
        case OCL_FORMAT_XBGR8888:
        case OCL_FORMAT_ABGR8888:
            strcat(out, (const char *)load_src_rgb_data16_line2);
            strcat(out, (const char *)load_src_rgb_data8_xbgr);
            break;
        case OCL_FORMAT_RGB888:
            strcat(out, (const char *)load_src_rgb_data12_line2);
            strcat(out, (const char *)load_src_rgb_data8_rgb);
            break;
        case OCL_FORMAT_BGR888:
            strcat(out, (const char *)load_src_rgb_data12_line2);
            strcat(out, (const char *)load_src_rgb_data8_bgr);
            break;
        case OCL_FORMAT_GBR888:
            strcat(out, (const char *)load_src_rgb_data12_line2);
            strcat(out, (const char *)load_src_rgb_data8_gbr);
            break;
        case OCL_FORMAT_SBGGR10:
            strcat(out, (const char *)load_src_rgb_data8_sbggr10);
            break;
        default:
            AMSG("LoadSrcDataRGB in_fmt=%d, not supported\n", in_fmt);
            return OCL_BAD_PARAM;
    }

    AMSG("LoadSrcDataRGB in_fmt=%x, cnt=%d, SUCCESS\n", in_fmt, cnt);
    return OCL_SUCCESS;
}
static const char load_src_yuv_data_nv12_y_8_2[] = {
    "uchar8 data_y0 = vload8(0, in + src_idx.x);\n"
	"uchar8 data_y1 = vload8(0, in + src_idx.y);\n"
};
static const char load_src_yuv_data_nv12_uv_8[] = {
    "src_2_idx += in_2_offset;\n"
    "uchar8 data_uv = vload8(0, in_2 + src_2_idx);\n"
};

static const char load_src_yuv_data_nv12_y_4_2[] = {
    "uchar4 data_y0 = vload4(0, in + src_idx.x);\n"
	"uchar4 data_y1 = vload4(0, in + src_idx.y);\n"
};
static const char load_src_yuv_data_nv12_uv_4[] = {
    "src_2_idx += in_2_offset;\n"
    "uchar4 data_uv = vload4(0, in_2 + src_2_idx);\n"
};
static const char load_src_yuv_data_nv21_uv_4[] = {
    "src_2_idx += in_2_offset;\n"
    "uchar4 data_vu = vload4(0, in_2 + src_2_idx);\n"
    "uchar4 data_uv = data_vu.s1032;\n"
};
static const char load_src_yuv_data_i420_uv_4_2[] = {
    "src_2_idx += in_2_offset;\n"
    "src_3_idx += in_3_offset;\n"
    "uchar4 data_uv;\n"
    "data_uv.even = vload2(0, in_2 + src_2_idx);\n"
    "data_uv.odd = vload2(0, in_3 + src_3_idx);\n"
};
static const char load_src_yuv_data_yv12_uv_4_2[] = {
    "src_2_idx += in_2_offset;\n"
    "src_3_idx += in_3_offset;\n"
    "uchar4 data_uv;\n"
    "data_uv.odd = vload2(0, in_2 + src_2_idx);\n"
    "data_uv.even = vload2(0, in_3 + src_3_idx);\n"
};
static const char load_src_yuv_data_i422_uv_4_2[] = {
    "src_2_idx += in_2_offset;\n"
    "src_3_idx += in_3_offset;\n"
    "uchar4 data_uv;\n"
    "uchar2 data_u0 = vload2(0, in_2 + src_2_idx.x);\n"
    "uchar2 data_u1 = vload2(0, in_2 + src_2_idx.y);\n"
    "uchar2 data_v0 = vload2(0, in_3 + src_3_idx.x);\n"
    "uchar2 data_v1 = vload2(0, in_3 + src_3_idx.y);\n"
    "data_uv.even = (data_u0 >> 1) + (data_u1 >> 1);\n"
    "data_uv.odd = (data_v0 >> 1)  + (data_v1 >> 1);\n"
};
static const char load_src_yuv_data_i444_uv_4_2[] = {
    "src_2_idx += in_2_offset;\n"
    "src_3_idx += in_3_offset;\n"
    "uchar4 data_uv;\n"
    "uchar4 data_u0 = vload4(0, in_2 + src_2_idx.x);\n"
    "uchar4 data_u1 = vload4(0, in_2 + src_2_idx.y);\n"
    "uchar4 data_v0 = vload4(0, in_3 + src_3_idx.x);\n"
    "uchar4 data_v1 = vload4(0, in_3 + src_3_idx.y);\n"
    "data_uv.x = (data_u0.x >> 2) + (data_u0.y >> 2) + (data_u1.x >> 2) + (data_u1.y >> 2);\n"
    "data_uv.y = (data_v0.x >> 2) + (data_v0.y >> 2) + (data_v1.x >> 2) + (data_v1.y >> 2);\n"
    "data_uv.z = (data_u0.z >> 2) + (data_u0.w >> 2) + (data_u1.z >> 2) + (data_u1.w >> 2);\n"
    "data_uv.w = (data_v0.z >> 2) + (data_v0.w >> 2) + (data_v1.z >> 2) + (data_v1.w >> 2);\n"
};
static const char load_src_yuv_data_yuyv_8_2[] = {
    "uchar8 data_0 = vload8(0, in + src_idx.x);\n"
	"uchar8 data_1 = vload8(0, in + src_idx.y);\n"
    "uchar4 data_y0 = data_0.even;\n"
    "uchar4 data_y1 = data_1.even;\n"
    "uchar4 data_uv = (data_0.odd >> 1) + (data_1.odd >> 1);\n"
};
static const char load_src_yuv_data_uyvy_8_2[] = {
    "uchar8 data_0 = vload8(0, in + src_idx.x);\n"
	"uchar8 data_1 = vload8(0, in + src_idx.y);\n"
    "uchar4 data_y0 = data_0.odd;\n"
    "uchar4 data_y1 = data_1.odd;\n"
    "uchar4 data_uv = (data_0.even >> 1) + (data_1.even >> 1);\n"
};
static const char load_src_yuv_data_vyuy_8_2[] = {
    "uchar8 data_0 = vload8(0, in + src_idx.x);\n"
	"uchar8 data_1 = vload8(0, in + src_idx.y);\n"
    "uchar4 data_y0 = data_0.odd;\n"
    "uchar4 data_y1 = data_1.odd;\n"
    "uchar4 data_vu = (data_0.even >> 1) + (data_1.even >> 1);\n"
    "uchar4 data_uv = data_vu.yxwz;\n"
};
static const char load_src_yuv_data_nv16_uv_4[] = {
    "src_2_idx += in_2_offset;\n"
    "uchar4 data_uv_0 = vload4(0, in_2 + src_2_idx.x);\n"
    "uchar4 data_uv_1 = vload4(0, in_2 + src_2_idx.y);\n"
    "uchar4 data_uv = (data_uv_0 >> 1) + (data_uv_1 >> 1);\n"
};
static const char load_src_yuv_data_nv61_uv_4[] = {
    "src_2_idx += in_2_offset;\n"
    "uchar4 data_vu_0 = vload4(0, in_2 + src_2_idx.x);\n"
    "uchar4 data_vu_1 = vload4(0, in_2 + src_2_idx.y);\n"
    "uchar4 data_vu = (data_vu_0 >> 1) + (data_vu_1 >> 1);\n"
    "uchar4 data_uv = data_vu.yxwz;\n"
};
static const char load_src_yuv_data_yuyv_16_2_no_csc[] = {
    "uchar16 data_y0 = vload16(0, in + src_idx.x);\n"
    "uchar16 data_y1 = vload16(0, in + src_idx.y);\n"
};
static const char load_src_yuv_data_yuyv_16_2[] = {
    "uchar16 data_0 = vload16(0, in + src_idx.x);\n"
    "uchar16 data_1 = vload16(0, in + src_idx.y);\n"
    "uchar8 data_y0 = data_0.even;\n"
    "uchar8 data_y1 = data_1.even;\n"
    "uchar8 data_uv = (data_0.odd >> 1) + (data_1.odd >> 1);\n"
};
static const char load_src_yuv_data_i420_y_16_2[] = {
    "uchar16 data_y0 = vload16(0, in + src_idx.x);\n"
	"uchar16 data_y1 = vload16(0, in + src_idx.y);\n"
};
static const char load_src_yuv_data_i420_u_8[] = {
    "src_2_idx += in_2_offset;\n"
	"uchar8 data_u = vload8(0, in_2 + src_2_idx);\n"
};
static const char load_src_yuv_data_i420_v_8[] = {
    "src_3_idx += in_3_offset;\n"
	"uchar8 data_v = vload8(0, in_3 + src_3_idx);\n"
};
static const char load_src_yuv_data_yv12_v_8[] = {
    "src_2_idx += in_2_offset;\n"
	"uchar8 data_v = vload8(0, in_2 + src_2_idx);\n"
};
static const char load_src_yuv_data_yv12_u_8[] = {
    "src_3_idx += in_3_offset;\n"
	"uchar8 data_u = vload8(0, in_3 + src_3_idx);\n"
};
static const char load_src_yuv_data_i422_u_8_2[] = {
    "src_2_idx += in_2_offset;\n"
    "uchar8 tmp_data_u8_0 = vload8(0, in_2 + src_2_idx.x);\n"
    "uchar8 tmp_data_u8_1 = vload8(0, in_2 + src_2_idx.y);\n"
};
static const char load_src_yuv_data_i422_v_8_2[] = {
    "src_3_idx += in_3_offset;\n"
    "uchar8 tmp_data_v8_0 = vload8(0, in_3 + src_3_idx.x);\n"
    "uchar8 tmp_data_v8_1 = vload8(0, in_3 + src_3_idx.y);\n"
};
static const char load_src_yuv_data_i444_u_16_2[] = {
    "src_2_idx += in_2_offset;\n"
    "uchar16 data_u0 = vload16(0, in_2 + src_2_idx.x);\n"
    "uchar16 data_u1 = vload16(0, in_2 + src_2_idx.y);\n"
};
static const char load_src_yuv_data_i444_v_16_2[] = {
    "src_3_idx += in_3_offset;\n"
    "uchar16 data_v0 = vload16(0, in_3 + src_3_idx.x);\n"
    "uchar16 data_v1 = vload16(0, in_3 + src_3_idx.y);\n"
};
static const char load_src_yuv_data_nv12_uv_16[] = {
    "src_2_idx += in_2_offset;\n"
    "uchar16 data_uv = vload16(0, in_2 + src_2_idx);\n"
    "uchar8 data_u = data_uv.even;\n"
    "uchar8 data_v = data_uv.odd;\n"
};
static const char load_src_yuv_data_nv21_uv_16[] = {
    "src_2_idx += in_2_offset;\n"
    "uchar16 data_vu = vload16(0, in_2 + src_2_idx);\n"
    "uchar8 data_u = data_vu.odd;\n"
    "uchar8 data_v = data_vu.even;\n"
};
static const char load_src_yuv_data_nv16_uv_16_2[] = {
    "src_2_idx += in_2_offset;\n"
    "uchar16 data_uv0 = vload16(0, in_2 + src_2_idx.x);\n"
    "uchar16 data_uv1 = vload16(0, in_2 + src_2_idx.y);\n"
    "uchar8 tmp_data_u8_0 = data_uv0.even;\n"
    "uchar8 tmp_data_v8_0 = data_uv0.odd;\n"
    "uchar8 tmp_data_u8_1 = data_uv1.even;\n"
    "uchar8 tmp_data_v8_1 = data_uv1.odd;\n"
};
static const char load_src_yuv_data_nv61_uv_16_2[] = {
    "src_2_idx += in_2_offset;\n"
    "uchar16 data_vu0 = vload16(0, in_2 + src_2_idx.x);\n"
    "uchar16 data_vu1 = vload16(0, in_2 + src_2_idx.y);\n"
    "uchar8 tmp_data_u8_0 = data_vu0.odd;\n"
    "uchar8 tmp_data_v8_0 = data_vu0.even;\n"
    "uchar8 tmp_data_u8_1 = data_vu1.odd;\n"
    "uchar8 tmp_data_v8_1 = data_vu1.even;\n"
};
static const char load_src_yuv_data_yuyv_32_2_read[] = {
    "uchar16 data_0_0 = vload16(0, in + src_idx.x);\n"
    "uchar16 data_0_1 = vload16(0, in + src_idx.x + 16);\n"
    "uchar16 data_1_0 = vload16(0, in + src_idx.y);\n"
    "uchar16 data_1_1 = vload16(0, in + src_idx.y + 16);\n"
    "uchar16 data_y0;\n"
    "uchar16 data_y1;\n"
    "uchar8 tmp_data_u8_0;\n"
    "uchar8 tmp_data_u8_1;\n"
    "uchar8 tmp_data_v8_0;\n"
    "uchar8 tmp_data_v8_1;\n"
};
static const char load_src_yuv_data_yuyv_32_2[] = {
    "data_y0.lo = data_0_0.even;\n"
    "data_y0.hi = data_0_1.even;\n"
    "data_y1.lo = data_1_0.even;\n"
    "data_y1.hi = data_1_1.even;\n"
    "tmp_data_u8_0.lo = data_0_0.s159d;\n"
    "tmp_data_u8_0.hi = data_0_1.s159d;\n"
    "tmp_data_u8_1.lo = data_1_0.s159d;\n"
    "tmp_data_u8_1.hi = data_1_1.s159d;\n"
    "tmp_data_v8_0.lo = data_0_0.s37bf;\n"
    "tmp_data_v8_0.hi = data_0_1.s37bf;\n"
    "tmp_data_v8_1.lo = data_1_0.s37bf;\n"
    "tmp_data_v8_1.hi = data_1_1.s37bf;\n"
};
static const char load_src_yuv_data_uyvy_32_2[] = {
    "data_y0.lo = data_0_0.odd;\n"
    "data_y0.hi = data_0_1.odd;\n"
    "data_y1.lo = data_1_0.odd;\n"
    "data_y1.hi = data_1_1.odd;\n"
    "tmp_data_u8_0.lo = data_0_0.s048c;\n"
    "tmp_data_u8_0.hi = data_0_1.s048c;\n"
    "tmp_data_u8_1.lo = data_1_0.s048c;\n"
    "tmp_data_u8_1.hi = data_1_1.s048c;\n"
    "tmp_data_v8_0.lo = data_0_0.s26ae;\n"
    "tmp_data_v8_0.hi = data_0_1.s26ae;\n"
    "tmp_data_v8_1.lo = data_1_0.s26ae;\n"
    "tmp_data_v8_1.hi = data_1_1.s26ae;\n"
};
static const char load_src_yuv_data_vyuy_32_2[] = {
    "data_y0.lo = data_0_0.odd;\n"
    "data_y0.hi = data_0_1.odd;\n"
    "data_y1.lo = data_1_0.odd;\n"
    "data_y1.hi = data_1_1.odd;\n"
    "tmp_data_u8_0.lo = data_0_0.s26ae;\n"
    "tmp_data_u8_0.hi = data_0_1.s26ae;\n"
    "tmp_data_u8_1.lo = data_1_0.s26ae;\n"
    "tmp_data_u8_1.hi = data_1_1.s26ae;\n"
    "tmp_data_v8_0.lo = data_0_0.s048c;\n"
    "tmp_data_v8_0.hi = data_0_1.s048c;\n"
    "tmp_data_v8_1.lo = data_1_0.s048c;\n"
    "tmp_data_v8_1.hi = data_1_1.s048c;\n"
};
static const char convert_u8_v8_to_u_v_16_2[] = {
    "uchar16 data_u0;\n"
    "uchar16 data_u1;\n"
    "data_u0.even = data_u;\n"
    "data_u0.odd = data_u;\n"
    "data_u1.even = data_u;\n"
    "data_u1.odd = data_u;\n"
    "uchar16 data_v0;\n"
    "uchar16 data_v1;\n"
    "data_v0.even = data_v;\n"
    "data_v0.odd = data_v;\n"
    "data_v1.even = data_v;\n"
    "data_v1.odd = data_v;\n"
};
static const char convert_u8_2_v8_2_to_u_v_16_2[] = {
    "uchar16 data_u0;\n"
    "uchar16 data_u1;\n"
    "data_u0.even = tmp_data_u8_0;\n"
    "data_u0.odd = tmp_data_u8_0;\n"
    "data_u1.even = tmp_data_u8_1;\n"
    "data_u1.odd = tmp_data_u8_1;\n"
    "uchar16 data_v0;\n"
    "uchar16 data_v1;\n"
    "data_v0.even = tmp_data_v8_0;\n"
    "data_v0.odd = tmp_data_v8_0;\n"
    "data_v1.even = tmp_data_v8_1;\n"
    "data_v1.odd = tmp_data_v8_1;\n"
};
OCL_RESULT LoadSrcDataYUVMultiPlane(OCL_PIXEL_FORMAT in_fmt, OCL_PIXEL_FORMAT out_fmt, int len, char * out){

    if(!out)
        return OCL_BAD_PARAM;
    
    if(len == 8){
        if(in_fmt == OCL_FORMAT_NV12 || in_fmt == OCL_FORMAT_NV12_TILED){
            strcat(out, load_src_yuv_data_nv12_y_8_2);
            strcat(out, load_src_yuv_data_nv12_uv_8);
        }else if(in_fmt == OCL_FORMAT_YUYV){
            if(out_fmt == OCL_FORMAT_YUYV)
                strcat(out, load_src_yuv_data_yuyv_16_2_no_csc);
            else
                strcat(out, load_src_yuv_data_yuyv_16_2);
        }
    }else if(len == 4){
        //4 pixels, line 2

        switch (in_fmt) {
            case OCL_FORMAT_NV12:
                strcat(out, load_src_yuv_data_nv12_y_4_2);
                strcat(out, load_src_yuv_data_nv12_uv_4);
                break;
            case OCL_FORMAT_NV21:
                strcat(out, load_src_yuv_data_nv12_y_4_2);
                strcat(out, load_src_yuv_data_nv21_uv_4);
                break;
            case OCL_FORMAT_I420:
                strcat(out, load_src_yuv_data_nv12_y_4_2);
                strcat(out, load_src_yuv_data_i420_uv_4_2);
                break;
            case OCL_FORMAT_YV12:
                strcat(out, load_src_yuv_data_nv12_y_4_2);
                strcat(out, load_src_yuv_data_yv12_uv_4_2);
                break;
            case OCL_FORMAT_I422:
                strcat(out, load_src_yuv_data_nv12_y_4_2);
                strcat(out, load_src_yuv_data_i422_uv_4_2);
                break;
            case OCL_FORMAT_I444:
                strcat(out, load_src_yuv_data_nv12_y_4_2);
                strcat(out, load_src_yuv_data_i444_uv_4_2);
                break;
            case OCL_FORMAT_YUYV:
                strcat(out, load_src_yuv_data_yuyv_8_2);
                break;
            case OCL_FORMAT_UYVY:
                strcat(out, load_src_yuv_data_uyvy_8_2);
                break;
            case OCL_FORMAT_VYUY:
                strcat(out, load_src_yuv_data_vyuy_8_2);
                break;
            case OCL_FORMAT_NV16:
                strcat(out, load_src_yuv_data_nv12_y_4_2);
                strcat(out, load_src_yuv_data_nv16_uv_4);
                break;
            case OCL_FORMAT_NV61:
                strcat(out, load_src_yuv_data_nv12_y_4_2);
                strcat(out, load_src_yuv_data_nv61_uv_4);
                break;
            default:
                AMSG("LoadSrcDataYUVMultiPlane fmt=%d not supported, len=%d \n", in_fmt, len);
                return OCL_BAD_PARAM;
        }
    }else if(len == 16){

        //convert to I444
        switch (in_fmt) {
            case OCL_FORMAT_I420:
                strcat(out, load_src_yuv_data_i420_y_16_2);
                strcat(out, load_src_yuv_data_i420_u_8);
                strcat(out, load_src_yuv_data_i420_v_8);
                strcat(out, convert_u8_v8_to_u_v_16_2);
                break;
            case OCL_FORMAT_YV12:
                strcat(out, load_src_yuv_data_i420_y_16_2);
                strcat(out, load_src_yuv_data_yv12_u_8);
                strcat(out, load_src_yuv_data_yv12_v_8);
                strcat(out, convert_u8_v8_to_u_v_16_2);
                break;
            case OCL_FORMAT_NV12:
                strcat(out, load_src_yuv_data_i420_y_16_2);
                strcat(out, load_src_yuv_data_nv12_uv_16);
                strcat(out, convert_u8_v8_to_u_v_16_2);
                break;
            case OCL_FORMAT_NV21:
                strcat(out, load_src_yuv_data_i420_y_16_2);
                strcat(out, load_src_yuv_data_nv21_uv_16);
                strcat(out, convert_u8_v8_to_u_v_16_2);
                break;
            case OCL_FORMAT_I422:
                strcat(out, load_src_yuv_data_i420_y_16_2);
                strcat(out, load_src_yuv_data_i422_u_8_2);
                strcat(out, load_src_yuv_data_i422_v_8_2);
                strcat(out, convert_u8_2_v8_2_to_u_v_16_2);
                break;
            case OCL_FORMAT_I444:
                strcat(out, load_src_yuv_data_i420_y_16_2);
                strcat(out, load_src_yuv_data_i444_u_16_2);
                strcat(out, load_src_yuv_data_i444_v_16_2);
                break;
            case OCL_FORMAT_NV16:
                strcat(out, load_src_yuv_data_i420_y_16_2);
                strcat(out, load_src_yuv_data_nv16_uv_16_2);
                strcat(out, convert_u8_2_v8_2_to_u_v_16_2);
                break;
            case OCL_FORMAT_NV61:
                strcat(out, load_src_yuv_data_i420_y_16_2);
                strcat(out, load_src_yuv_data_nv61_uv_16_2);
                strcat(out, convert_u8_2_v8_2_to_u_v_16_2);
                break;
            case OCL_FORMAT_YUYV:
                strcat(out, load_src_yuv_data_yuyv_32_2_read);
                strcat(out, load_src_yuv_data_yuyv_32_2);
                strcat(out, convert_u8_2_v8_2_to_u_v_16_2);
                break;
            case OCL_FORMAT_UYVY:
                strcat(out, load_src_yuv_data_yuyv_32_2_read);
                strcat(out, load_src_yuv_data_uyvy_32_2);
                strcat(out, convert_u8_2_v8_2_to_u_v_16_2);
                break;
            case OCL_FORMAT_VYUY:
                strcat(out, load_src_yuv_data_yuyv_32_2_read);
                strcat(out, load_src_yuv_data_vyuy_32_2);
                strcat(out, convert_u8_2_v8_2_to_u_v_16_2);
                break;
            default:
                AMSG("LoadSrcDataYUVMultiPlane fmt=%d not supported, len=%d \n", in_fmt, len);
                return OCL_BAD_PARAM;
        }
    }

    AMSG("LoadSrcDataYUVMultiPlane fmt=%x, len=%d, SUCCESS\n", in_fmt, len);
    return OCL_SUCCESS;
}
static const char store_rgb_data[] = {
    "vstore3(dst_bytes, 0, out + dst_idx);\n"
};
static const char store_bgr_data[] = {
    "uchar3 dst_bytes_r = dst_bytes.s210;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx);\n"
};
static const char store_gbr_data[] = {
    "uchar3 dst_bytes_r = dst_bytes.s120;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx);\n"
};
static const char store_rgbp_data[] = {
    "out[dst_idx] = dst_bytes.x;\n"
    "out_2[dst_idx + out_2_offset] = dst_bytes.y;\n"
    "out_3[dst_idx + out_3_offset] = dst_bytes.z;\n"
};

static const char store_xrgb_data[] = {
    "vstore3(dst_bytes, 0, out + dst_idx + 1);\n"
};
static const char store_xbgr_data[] = {
    "uchar3 dst_bytes_r = dst_bytes.s210;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx + 1);\n"
};
static const char store_i420_data[] = {
	"out[dst_idx] = dst_bytes.x;\n"
	"out[dst_idx + 1] = dst_bytes2.x;\n"
	"if(!(y & 1)){\n"
    "   dst_2_idx += out_2_offset;\n"
	"   out_2[dst_2_idx] = dst_bytes.y / 2 + dst_bytes2.y / 2;\n"
	"   dst_3_idx += out_3_offset;\n"
    "   out_3[dst_3_idx] = dst_bytes.z / 2 + dst_bytes2.z / 2;\n"
	"}\n"
};
static const char store_yv12_data[] = {
	"out[dst_idx] = dst_bytes.x;\n"
	"out[dst_idx + 1] = dst_bytes2.x;\n"
	"if(!(y & 1)){\n"
    "   dst_2_idx += out_2_offset;\n"
	"   out_2[dst_2_idx] = dst_bytes.z / 2 + dst_bytes2.z / 2;\n"
	"   dst_3_idx += out_3_offset;\n"
    "   out_3[dst_3_idx] = dst_bytes.y / 2 + dst_bytes2.y / 2;\n"
	"}\n"
};
static const char store_nv12_data[] = {
	"out[dst_idx] = dst_bytes.x;\n"
	"out[dst_idx + 1] = dst_bytes2.x;\n"
	"if(!(y & 1)){\n"
    "   dst_2_idx += out_2_offset;\n"
	"   out_2[dst_2_idx] = dst_bytes.y / 2 + dst_bytes2.y / 2;\n"
	"   out_2[dst_2_idx + 1] = dst_bytes.z / 2 + dst_bytes2.z / 2;\n"
	"}\n"
};
static const char store_nv21_data[] = {
	"out[dst_idx] = dst_bytes.x;\n"
	"out[dst_idx + 1] = dst_bytes2.x;\n"
	"if(!(y & 1)){\n"
    "   dst_2_idx += out_2_offset;\n"
	"   out_2[dst_2_idx] = dst_bytes.z / 2 + dst_bytes2.z / 2;\n"
	"   out_2[dst_2_idx + 1] = dst_bytes.y / 2 + dst_bytes2.y / 2;\n"
	"}\n"
};
static const char store_i422_data[] = {
    "out[dst_idx] = dst_bytes.x;\n"
    "out[dst_idx + 1] = dst_bytes2.x;\n"
    "dst_2_idx += out_2_offset;\n"
    "out_2[dst_2_idx] = dst_bytes.y / 2 + dst_bytes2.y / 2;\n"
    "dst_3_idx += out_3_offset;\n"
    "out_3[dst_3_idx] = dst_bytes.z / 2 + dst_bytes2.z / 2;\n"
};
static const char store_i444_data[] = {
    "out[dst_idx] = dst_bytes.x;\n"
    "out[dst_idx + 1] = dst_bytes2.x;\n"
    "dst_2_idx += out_2_offset;\n"
    "out_2[dst_2_idx] = dst_bytes.y;\n"
    "out_2[dst_2_idx + 1] = dst_bytes2.y;\n"
    "dst_3_idx += out_3_offset;\n"
    "out_3[dst_3_idx] = dst_bytes.z;\n"
    "out_3[dst_3_idx + 1] = dst_bytes2.z;\n"
};
static const char store_yuyv_data[] = {
    "out[dst_idx] = dst_bytes.x;\n"
    "out[dst_idx + 1] = dst_bytes.y / 2 + dst_bytes2.y / 2;\n"
    "out[dst_idx + 2] = dst_bytes2.x;\n"
    "out[dst_idx + 3] = dst_bytes.z / 2 + dst_bytes2.z / 2;\n"
};
static const char store_uyvy_data[] = {
    "out[dst_idx] = dst_bytes.y / 2 + dst_bytes2.y / 2;\n"
    "out[dst_idx + 1] = dst_bytes.x;\n"
    "out[dst_idx + 2] = dst_bytes.z / 2 + dst_bytes2.z / 2;\n"
    "out[dst_idx + 3] = dst_bytes2.x;\n"
};
static const char store_vyuy_data[] = {
    "out[dst_idx] = dst_bytes.z / 2 + dst_bytes2.z / 2;\n"
    "out[dst_idx + 1] = dst_bytes.x;\n"
    "out[dst_idx + 2] = dst_bytes.y / 2 + dst_bytes2.y / 2;\n"
    "out[dst_idx + 3] = dst_bytes2.x;\n"
};
static const char store_nv16_data[] = {
    "out[dst_idx] = dst_bytes.x;\n"
    "out[dst_idx + 1] = dst_bytes2.x;\n"
    "dst_2_idx += out_2_offset;\n"
    "out_2[dst_2_idx] = dst_bytes.y / 2 + dst_bytes2.y / 2;\n"
    "out_2[dst_2_idx + 1] = dst_bytes.z / 2 + dst_bytes2.z / 2;\n"
};
static const char store_nv61_data[] = {
    "out[dst_idx] = dst_bytes.x;\n"
    "out[dst_idx + 1] = dst_bytes2.x;\n"
    "dst_2_idx += out_2_offset;\n"
    "out_2[dst_2_idx] = dst_bytes.z / 2 + dst_bytes2.z / 2;\n"
    "out_2[dst_2_idx + 1] = dst_bytes.y / 2 + dst_bytes2.y / 2;\n"
};
static const char store_rgb_data_4_2[] = {
    "vstore3(dst_bytes_0, 0, out + dst_idx.x);\n"
    "vstore3(dst_bytes_1, 0, out + dst_idx.x + 3);\n"
    "vstore3(dst_bytes_2, 0, out + dst_idx.x + 6);\n"
    "vstore3(dst_bytes_3, 0, out + dst_idx.x + 9);\n"
    "vstore3(dst_bytes_4, 0, out + dst_idx.y);\n"
    "vstore3(dst_bytes_5, 0, out + dst_idx.y + 3);\n"
    "vstore3(dst_bytes_6, 0, out + dst_idx.y + 6);\n"
    "vstore3(dst_bytes_7, 0, out + dst_idx.y + 9);\n"
};
static const char store_rgba_data_4_2[] = {
    "vstore3(dst_bytes_0, 0, out + dst_idx.x);\n"
    "vstore3(dst_bytes_1, 0, out + dst_idx.x + 4);\n"
    "vstore3(dst_bytes_2, 0, out + dst_idx.x + 8);\n"
    "vstore3(dst_bytes_3, 0, out + dst_idx.x + 12);\n"
    "vstore3(dst_bytes_4, 0, out + dst_idx.y);\n"
    "vstore3(dst_bytes_5, 0, out + dst_idx.y + 4);\n"
    "vstore3(dst_bytes_6, 0, out + dst_idx.y + 8);\n"
    "vstore3(dst_bytes_7, 0, out + dst_idx.y + 12);\n"
};
static const char store_bgra_data_4_2[] = {
    "uchar3 dst_bytes_r = dst_bytes_0.s210;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.x);\n"
    "dst_bytes_r = dst_bytes_1.s210;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.x + 4);\n"
    "dst_bytes_r = dst_bytes_2.s210;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.x + 8);\n"
    "dst_bytes_r = dst_bytes_3.s210;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.x + 12);\n"
    "dst_bytes_r = dst_bytes_4.s210;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.y);\n"
    "dst_bytes_r = dst_bytes_5.s210;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.y + 4);\n"
    "dst_bytes_r = dst_bytes_6.s210;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.y + 8);\n"
    "dst_bytes_r = dst_bytes_7.s210;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.y + 12);\n"
};
static const char store_gbrx_data_4_2[] = {
    "uchar3 dst_bytes_r = dst_bytes_0.s120;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.x);\n"
    "dst_bytes_r = dst_bytes_1.s120;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.x + 4);\n"
    "dst_bytes_r = dst_bytes_2.s120;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.x + 8);\n"
    "dst_bytes_r = dst_bytes_3.s120;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.x + 12);\n"
    "dst_bytes_r = dst_bytes_4.s120;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.y);\n"
    "dst_bytes_r = dst_bytes_5.s120;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.y + 4);\n"
    "dst_bytes_r = dst_bytes_6.s120;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.y + 8);\n"
    "dst_bytes_r = dst_bytes_7.s120;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.y + 12);\n"
};
static const char store_xrgb_data_4_2[] = {
    "dst_idx += 1;\n"
    "vstore3(dst_bytes_0, 0, out + dst_idx.x);\n"
    "vstore3(dst_bytes_1, 0, out + dst_idx.x + 4);\n"
    "vstore3(dst_bytes_2, 0, out + dst_idx.x + 8);\n"
    "vstore3(dst_bytes_3, 0, out + dst_idx.x + 12);\n"
    "vstore3(dst_bytes_4, 0, out + dst_idx.y);\n"
    "vstore3(dst_bytes_5, 0, out + dst_idx.y + 4);\n"
    "vstore3(dst_bytes_6, 0, out + dst_idx.y + 8);\n"
    "vstore3(dst_bytes_7, 0, out + dst_idx.y + 12);\n"
};
static const char store_xbgr_data_4_2[] = {
    "dst_idx += 1;\n"
    "uchar3 dst_bytes_r = dst_bytes_0.s210;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.x);\n"
    "dst_bytes_r = dst_bytes_1.s210;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.x + 4);\n"
    "dst_bytes_r = dst_bytes_2.s210;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.x + 8);\n"
    "dst_bytes_r = dst_bytes_3.s210;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.x + 12);\n"
    "dst_bytes_r = dst_bytes_4.s210;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.y);\n"
    "dst_bytes_r = dst_bytes_5.s210;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.y + 4);\n"
    "dst_bytes_r = dst_bytes_6.s210;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.y + 8);\n"
    "dst_bytes_r = dst_bytes_7.s210;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.y + 12);\n"
};
static const char store_bgr_data_4_2[] = {
    "uchar3 dst_bytes_r = dst_bytes_0.s210;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.x);\n"
    "dst_bytes_r = dst_bytes_1.s210;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.x + 3);\n"
    "dst_bytes_r = dst_bytes_2.s210;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.x + 6);\n"
    "dst_bytes_r = dst_bytes_3.s210;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.x + 9);\n"
    "dst_bytes_r = dst_bytes_4.s210;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.y);\n"
    "dst_bytes_r = dst_bytes_5.s210;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.y + 3);\n"
    "dst_bytes_r = dst_bytes_6.s210;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.y + 6);\n"
    "dst_bytes_r = dst_bytes_7.s210;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.y + 9);\n"
};
static const char store_gbr_data_4_2[] = {
    "uchar3 dst_bytes_r = dst_bytes_0.s120;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.x);\n"
    "dst_bytes_r = dst_bytes_1.s120;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.x + 3);\n"
    "dst_bytes_r = dst_bytes_2.s120;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.x + 6);\n"
    "dst_bytes_r = dst_bytes_3.s120;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.x + 9);\n"
    "dst_bytes_r = dst_bytes_4.s120;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.y);\n"
    "dst_bytes_r = dst_bytes_5.s120;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.y + 3);\n"
    "dst_bytes_r = dst_bytes_6.s120;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.y + 6);\n"
    "dst_bytes_r = dst_bytes_7.s120;\n"
    "vstore3(dst_bytes_r, 0, out + dst_idx.y + 9);\n"
};
static const char store_rgbp_data_4_2[] = {
    "dst_2_idx += out_2_offset;\n"
    "dst_3_idx += out_3_offset;\n"
    "uchar4 dst_bytes_r = (uchar4)(dst_bytes_0.x, dst_bytes_1.x, dst_bytes_2.x, dst_bytes_3.x);\n"
    "vstore4(dst_bytes_r, 0, out + dst_idx.x);\n"
    "dst_bytes_r = (uchar4)(dst_bytes_0.y, dst_bytes_1.y, dst_bytes_2.y, dst_bytes_3.y);\n"
    "vstore4(dst_bytes_r, 0, out_2 + dst_2_idx.x);\n"
    "dst_bytes_r = (uchar4)(dst_bytes_0.z, dst_bytes_1.z, dst_bytes_2.z, dst_bytes_3.z);\n"
    "vstore4(dst_bytes_r, 0, out_3 + dst_3_idx.x);\n"
    "dst_bytes_r = (uchar4)(dst_bytes_4.x, dst_bytes_5.x, dst_bytes_6.x, dst_bytes_7.x);\n"
    "vstore4(dst_bytes_r, 0, out + dst_idx.y);\n"
    "dst_bytes_r = (uchar4)(dst_bytes_4.y, dst_bytes_5.y, dst_bytes_6.y, dst_bytes_7.y);\n"
    "vstore4(dst_bytes_r, 0, out_2 + dst_2_idx.y);\n"
    "dst_bytes_r = (uchar4)(dst_bytes_4.z, dst_bytes_5.z, dst_bytes_6.z, dst_bytes_7.z);\n"
    "vstore4(dst_bytes_r, 0, out_3 + dst_3_idx.y);\n"
};

static const char store_y_data_8_2[] = {
    "vstore8(data_y0, 0, out + dst_idx.x);\n"
    "vstore8(data_y1, 0, out + dst_idx.y);\n"
};
static const char store_uv_data_8_2[] = {
    "dst_2_idx += out_2_offset;\n"
    "vstore8(data_uv, 0, out_2 + dst_2_idx);\n"
};
static const char store_y_data_4_2[] = {
    "vstore4(data_y0, 0, out + dst_idx.x);\n"
    "vstore4(data_y1, 0, out + dst_idx.y);\n"
};
static const char store_uv_data_4_2[] = {
    "dst_2_idx += out_2_offset;\n"
    "vstore4(data_uv, 0, out_2 + dst_2_idx);\n"
};
static const char store_vu_data_4_2[] = {
    "uchar4 data_vu = data_uv.yxwz;\n"
    "dst_2_idx += out_2_offset;\n"
    "vstore4(data_vu, 0, out_2 + dst_2_idx);\n"
};
static const char store_u_i420_data_4_2[] = {
    "uchar2 data_u = data_uv.even;\n"
    "dst_2_idx += out_2_offset;\n"
    "vstore2(data_u, 0, out_2 + dst_2_idx);\n"
};
static const char store_v_i420_data_4_2[] = {
    "uchar2 data_v = data_uv.odd;\n"
    "dst_3_idx += out_3_offset;\n"
    "vstore2(data_v, 0, out_3 + dst_3_idx);\n"
};
static const char store_v_yv12_data_4_2[] = {
    "uchar2 data_v = data_uv.odd;\n"
    "dst_2_idx += out_2_offset;\n"
    "vstore2(data_v, 0, out_2 + dst_2_idx);\n"
};
static const char store_u_yv12_data_4_2[] = {
    "uchar2 data_u = data_uv.even;\n"
    "dst_3_idx += out_3_offset;\n"
    "vstore2(data_u, 0, out_3 + dst_3_idx);\n"
};
static const char store_u_i422_data_4_2[] = {
    "uchar2 data_u = data_uv.even;\n"
    "dst_2_idx += out_2_offset;\n"
    "vstore2(data_u, 0, out_2 + dst_2_idx.x);\n"
    "vstore2(data_u, 0, out_2 + dst_2_idx.y);\n"
};
static const char store_v_i422_data_4_2[] = {
    "uchar2 data_v = data_uv.odd;\n"
    "dst_3_idx += out_3_offset;\n"
    "vstore2(data_v, 0, out_3 + dst_3_idx.x);\n"
    "vstore2(data_v, 0, out_3 + dst_3_idx.y);\n"
};
static const char store_u_i444_data_4_2[] = {
    "uchar4 data_u = (uchar4){data_uv.x, data_uv.x, data_uv.z, data_uv.z};\n"
    "dst_2_idx += out_2_offset;\n"
    "vstore4(data_u, 0, out_2 + dst_2_idx.x);\n"
    "vstore4(data_u, 0, out_2 + dst_2_idx.y);\n"
};
static const char store_v_i444_data_4_2[] = {
    "uchar4 data_v = (uchar4){data_uv.y, data_uv.y, data_uv.w, data_uv.w};\n"
    "dst_3_idx += out_3_offset;\n"
    "vstore4(data_v, 0, out_3 + dst_3_idx.x);\n"
    "vstore4(data_v, 0, out_3 + dst_3_idx.y);\n"
};
static const char store_uv_nv16_data_4_2[] = {
    "dst_2_idx += out_2_offset;\n"
    "vstore4(data_uv, 0, out_2 + dst_2_idx.x);\n"
    "vstore4(data_uv, 0, out_2 + dst_2_idx.y);\n"
};
static const char store_uv_nv61_data_4_2[] = {
    "uchar4 data_vu = data_uv.yxwz;\n"
    "dst_2_idx += out_2_offset;\n"
    "vstore4(data_vu, 0, out_2 + dst_2_idx.x);\n"
    "vstore4(data_vu, 0, out_2 + dst_2_idx.y);\n"
};
static const char store_y_data_16_2[] = {
    "vstore16(data_y0, 0, out + dst_idx.x);\n"
    "vstore16(data_y1, 0, out + dst_idx.y);\n"
};
static const char get_data_u8[] = {
    "uchar16 data_u16 = (data_u0 >> 1) + (data_u1 >> 1);\n"
    "uchar8 data_u8 = (data_u16.even >> 1) + (data_u16.odd >> 1);\n"
};
static const char get_data_v8[] = {
    "uchar16 data_v16 = (data_v0 >> 1) + (data_v1 >> 1);\n"
    "uchar8 data_v8 = (data_v16.even >> 1) + (data_v16.odd >> 1);\n"
};
static const char store_u_i420_data_8[] = {
    "dst_2_idx += out_2_offset;\n"
    "vstore8(data_u8, 0, out_2 + dst_2_idx);\n"
};
static const char store_v_i420_data_8[] = {
    "dst_3_idx += out_3_offset;\n"
    "vstore8(data_v8, 0, out_3 + dst_3_idx);\n"
};
static const char store_v_yv12_data_8[] = {
    "dst_2_idx += out_2_offset;\n"
    "vstore8(data_v8, 0, out_2 + dst_2_idx);\n"
};
static const char store_u_yv12_data_8[] = {
    "dst_3_idx += out_3_offset;\n"
    "vstore8(data_u8, 0, out_3 + dst_3_idx);\n"
};
static const char store_uv_nv12_data_16[] = {
    "uchar16 data_uv16;\n"
    "data_uv16.even = data_u8;\n"
    "data_uv16.odd = data_v8;\n"
    "dst_2_idx += out_2_offset;\n"
    "vstore16(data_uv16, 0, out_2 + dst_2_idx);\n"
};
static const char store_uv_nv21_data_16[] = {
    "uchar16 data_uv16;\n"
    "data_uv16.even = data_v8;\n"
    "data_uv16.odd = data_u8;\n"
    "dst_2_idx += out_2_offset;\n"
    "vstore16(data_uv16, 0, out_2 + dst_2_idx);\n"
};
static const char get_data_u8_2[] = {
    "uchar8 data_u8_0 = (data_u0.even >> 1) + (data_u0.odd >> 1);\n"
    "uchar8 data_u8_1 = (data_u1.even >> 1) + (data_u1.odd >> 1);\n"
};
static const char get_data_v8_2[] = {
    "uchar8 data_v8_0 = (data_v0.even >> 1) + (data_v0.odd >> 1);\n"
    "uchar8 data_v8_1 = (data_v1.even >> 1) + (data_v1.odd >> 1);\n"
};
static const char store_u_i422_data_8_2[] = {
    "dst_2_idx += out_2_offset;\n"
    "vstore8(data_u8_0, 0, out_2 + dst_2_idx.x);\n"
    "vstore8(data_u8_1, 0, out_2 + dst_2_idx.y);\n"
};
static const char store_v_i422_data_8_2[] = {
    "dst_3_idx += out_3_offset;\n"
    "vstore8(data_v8_0, 0, out_3 + dst_3_idx.x);\n"
    "vstore8(data_v8_1, 0, out_3 + dst_3_idx.y);\n"
};
static const char store_u_i444_data_16_2[] = {
    "dst_2_idx += out_2_offset;\n"
    "vstore16(data_u0, 0, out_2 + dst_2_idx.x);\n"
    "vstore16(data_u1, 0, out_2 + dst_2_idx.y);\n"
};
static const char store_v_i444_data_16_2[] = {
    "dst_3_idx += out_3_offset;\n"
    "vstore16(data_v0, 0, out_3 + dst_3_idx.x);\n"
    "vstore16(data_v1, 0, out_3 + dst_3_idx.y);\n"
};
static const char store_yuyv_data_16_2[] = {
    "uchar16 data_yuyv_0_0;\n"
    "uchar16 data_yuyv_0_1;\n"
    "uchar16 data_yuyv_1_0;\n"
    "uchar16 data_yuyv_1_1;\n"
    "data_yuyv_0_0.even = data_y0.lo;\n"
    "data_yuyv_0_1.even = data_y0.hi;\n"
    "data_yuyv_0_0.s159d = data_u8_0.lo;\n"
    "data_yuyv_0_1.s159d = data_u8_0.hi;\n"
    "data_yuyv_0_0.s37bf = data_v8_0.lo;\n"
    "data_yuyv_0_1.s37bf = data_v8_0.hi;\n"
    "data_yuyv_1_0.even = data_y1.lo;\n"
    "data_yuyv_1_1.even = data_y1.hi;\n"
    "data_yuyv_1_0.s159d = data_u8_1.lo;\n"
    "data_yuyv_1_1.s159d = data_u8_1.hi;\n"
    "data_yuyv_1_0.s37bf = data_v8_1.lo;\n"
    "data_yuyv_1_1.s37bf = data_v8_1.hi;\n"
    "vstore16(data_yuyv_0_0, 0, out + dst_idx.x);\n"
    "vstore16(data_yuyv_0_1, 0, out + dst_idx.x + 16);\n"
    "vstore16(data_yuyv_1_0, 0, out + dst_idx.y);\n"
    "vstore16(data_yuyv_1_1, 0, out + dst_idx.y + 16);\n"
};
static const char store_uyvy_data_16_2[] = {
    "uchar16 data_uyvy_0_0;\n"
    "uchar16 data_uyvy_0_1;\n"
    "uchar16 data_uyvy_1_0;\n"
    "uchar16 data_uyvy_1_1;\n"
    "data_uyvy_0_0.odd = data_y0.lo;\n"
    "data_uyvy_0_1.odd = data_y0.hi;\n"
    "data_uyvy_0_0.s048c = data_u8_0.lo;\n"
    "data_uyvy_0_1.s048c = data_u8_0.hi;\n"
    "data_uyvy_0_0.s26ae = data_v8_0.lo;\n"
    "data_uyvy_0_1.s26ae = data_v8_0.hi;\n"
    "data_uyvy_1_0.odd = data_y1.lo;\n"
    "data_uyvy_1_1.odd = data_y1.hi;\n"
    "data_uyvy_1_0.s048c = data_u8_1.lo;\n"
    "data_uyvy_1_1.s048c = data_u8_1.hi;\n"
    "data_uyvy_1_0.s26ae = data_v8_1.lo;\n"
    "data_uyvy_1_1.s26ae = data_v8_1.hi;\n"
    "vstore16(data_uyvy_0_0, 0, out + dst_idx.x);\n"
    "vstore16(data_uyvy_0_1, 0, out + dst_idx.x + 16);\n"
    "vstore16(data_uyvy_1_0, 0, out + dst_idx.y);\n"
    "vstore16(data_uyvy_1_1, 0, out + dst_idx.y + 16);\n"
};
static const char store_vyuy_data_16_2[] = {
    "uchar16 data_vyuy_0_0;\n"
    "uchar16 data_vyuy_0_1;\n"
    "uchar16 data_vyuy_1_0;\n"
    "uchar16 data_vyuy_1_1;\n"
    "data_vyuy_0_0.odd = data_y0.lo;\n"
    "data_vyuy_0_1.odd = data_y0.hi;\n"
    "data_vyuy_0_0.s048c = data_v8_0.lo;\n"
    "data_vyuy_0_1.s048c = data_v8_0.hi;\n"
    "data_vyuy_0_0.s26ae = data_u8_0.lo;\n"
    "data_vyuy_0_1.s26ae = data_u8_0.hi;\n"
    "data_vyuy_1_0.odd = data_y1.lo;\n"
    "data_vyuy_1_1.odd = data_y1.hi;\n"
    "data_vyuy_1_0.s048c = data_v8_1.lo;\n"
    "data_vyuy_1_1.s048c = data_v8_1.hi;\n"
    "data_vyuy_1_0.s26ae = data_u8_1.lo;\n"
    "data_vyuy_1_1.s26ae = data_u8_1.hi;\n"
    "vstore16(data_vyuy_0_0, 0, out + dst_idx.x);\n"
    "vstore16(data_vyuy_0_1, 0, out + dst_idx.x + 16);\n"
    "vstore16(data_vyuy_1_0, 0, out + dst_idx.y);\n"
    "vstore16(data_vyuy_1_1, 0, out + dst_idx.y + 16);\n"
};
static const char store_uv_nv16_data_16_2[] = {
    "uchar16 data_uv16_0;\n"
    "uchar16 data_uv16_1;\n"
    "data_uv16_0.even = data_u8_0;\n"
    "data_uv16_0.odd = data_v8_0;\n"
    "data_uv16_1.even = data_u8_1;\n"
    "data_uv16_1.odd = data_v8_1;\n"
    "dst_2_idx += out_2_offset;\n"
    "vstore16(data_uv16_0, 0, out_2 + dst_2_idx.x);\n"
    "vstore16(data_uv16_1, 0, out_2 + dst_2_idx.y);\n"
};
static const char store_uv_nv61_data_16_2[] = {
    "uchar16 data_uv16_0;\n"
    "uchar16 data_uv16_1;\n"
    "data_uv16_0.even = data_v8_0;\n"
    "data_uv16_0.odd = data_u8_0;\n"
    "data_uv16_1.even = data_v8_1;\n"
    "data_uv16_1.odd = data_u8_1;\n"
    "dst_2_idx += out_2_offset;\n"
    "vstore16(data_uv16_0, 0, out_2 + dst_2_idx.x);\n"
    "vstore16(data_uv16_1, 0, out_2 + dst_2_idx.y);\n"
};
//convert nv12 to yuyv and store
//data_uv is u/v interleaved and used both rows of yuyv data.
static const char store_yuyv_data_8_2[] = {
    "uchar8 data_yuyv0;\n"
    "data_yuyv0.even = data_y0;\n"
    "data_yuyv0.odd = data_uv;\n"
    "uchar8 data_yuyv1;\n"
    "data_yuyv1.even = data_y1;\n"
    "data_yuyv1.odd = data_uv;\n"
    "vstore8(data_yuyv0, 0, out + dst_idx.x);\n"
    "vstore8(data_yuyv1, 0, out + dst_idx.y);\n"
};
//convert nv12 to uyvy and store
//data_uv is u/v interleaved and used both rows of uyvy data.
static const char store_uyvy_data_8_2[] = {
    "uchar8 data_uyvy0;\n"
    "data_uyvy0.odd = data_y0;\n"
    "data_uyvy0.even = data_uv;\n"
    "uchar8 data_uyvy1;\n"
    "data_uyvy1.odd = data_y1;\n"
    "data_uyvy1.even = data_uv;\n"
    "vstore8(data_uyvy0, 0, out + dst_idx.x);\n"
    "vstore8(data_uyvy1, 0, out + dst_idx.y);\n"
};
//convert nv12 to vyuy and store
//data_uv is u/v interleaved and used both rows of vyuy data.
static const char store_vyuy_data_8_2[] = {
    "uchar8 data_vyuy0;\n"
    "data_vyuy0.odd = data_y0;\n"
    "data_vyuy0.even = data_uv.yxwz;\n"
    "uchar8 data_vyuy1;\n"
    "data_vyuy1.odd = data_y1;\n"
    "data_vyuy1.even = data_uv.yxwz;\n"
    "vstore8(data_vyuy0, 0, out + dst_idx.x);\n"
    "vstore8(data_vyuy1, 0, out + dst_idx.y);\n"
};
OCL_RESULT StoreDstData(OCL_PIXEL_FORMAT out_fmt, int cnt, char * out){
    if(!out)
        return OCL_BAD_PARAM;

    if(cnt == 1){
        //store rgb data
        switch(out_fmt) {
            case OCL_FORMAT_I420:
                strcat(out, store_i420_data);
                break;
            case OCL_FORMAT_YV12:
                strcat(out, store_yv12_data);
                break;
            case OCL_FORMAT_I422:
                strcat(out, store_i422_data);
                break;
            case OCL_FORMAT_I444:
                strcat(out, store_i444_data);
                break;
            case OCL_FORMAT_NV12:
                strcat(out, store_nv12_data);
                break;
            case OCL_FORMAT_NV21:
                strcat(out, store_nv21_data);
                break;
            case OCL_FORMAT_NV16:
                strcat(out, store_nv16_data);
                break;
            case OCL_FORMAT_NV61:
                strcat(out, store_nv61_data);
                break;
            case OCL_FORMAT_YUYV:
                strcat(out, store_yuyv_data);
                break;
            case OCL_FORMAT_UYVY:
                strcat(out, store_uyvy_data);
                break;
            case OCL_FORMAT_VYUY:
                strcat(out, store_vyuy_data);
                break;
            case OCL_FORMAT_RGB888:
            case OCL_FORMAT_RGBA8888:
            case OCL_FORMAT_RGBX8888:
                strcat(out, store_rgb_data);
                break;
            case OCL_FORMAT_BGR888:
            case OCL_FORMAT_BGRA8888:
            case OCL_FORMAT_BGRX8888:
                strcat(out, store_bgr_data);
                break;
            case OCL_FORMAT_GBR888:
            case OCL_FORMAT_GBRX8888:
                strcat(out, store_gbr_data);
                break;
            case OCL_FORMAT_XRGB8888:
                strcat(out, store_xrgb_data);
                break;
            case OCL_FORMAT_XBGR8888:
            case OCL_FORMAT_ABGR8888:
                strcat(out, store_xbgr_data);
                break;
            case OCL_FORMAT_RGBP888:
                strcat(out, store_rgbp_data);
                break;
            default:
                AMSG("StoreDstData 1 unknown out_format=%d\n", out_fmt);
                return OCL_BAD_PARAM;
        }

    }else if(cnt == 8){

        //column 4, row 2
        switch (out_fmt) {
            case OCL_FORMAT_RGB888:
                strcat(out, store_rgb_data_4_2);
                break;
            case OCL_FORMAT_RGBA8888:
            case OCL_FORMAT_RGBX8888:
                strcat(out, store_rgba_data_4_2);
                break;
            case OCL_FORMAT_BGRA8888:
            case OCL_FORMAT_BGRX8888:
                strcat(out, store_bgra_data_4_2);
                break;
            case OCL_FORMAT_GBRX8888:
                strcat(out, store_gbrx_data_4_2);
                break;
            case OCL_FORMAT_XRGB8888:
                strcat(out, store_xrgb_data_4_2);
                break;
            case OCL_FORMAT_XBGR8888:
            case OCL_FORMAT_ABGR8888:
                strcat(out, store_xbgr_data_4_2);
                break;
            case OCL_FORMAT_BGR888:
                strcat(out, store_bgr_data_4_2);
                break;
            case OCL_FORMAT_GBR888:
                strcat(out, store_gbr_data_4_2);
                break;
            case OCL_FORMAT_RGBP888:
                strcat(out, store_rgbp_data_4_2);
                break;
            case OCL_FORMAT_NV12:
                strcat(out, store_y_data_8_2);
                strcat(out, store_uv_data_8_2);
                break;
            case OCL_FORMAT_YUYV:
                strcat(out, store_y_data_16_2);
                break;
            default:
                AMSG("StoreDstData 8 unknown out_format=%d\n", out_fmt);
                return OCL_BAD_PARAM;
        }

    }else if(cnt == 4){

        switch (out_fmt) {
            case OCL_FORMAT_NV12:
                strcat(out, store_y_data_4_2);
                strcat(out, store_uv_data_4_2);
                break;
            case OCL_FORMAT_NV21:
                strcat(out, store_y_data_4_2);
                strcat(out, store_vu_data_4_2);
                break;
            case OCL_FORMAT_I420:
                strcat(out, store_y_data_4_2);
                strcat(out, store_u_i420_data_4_2);
                strcat(out, store_v_i420_data_4_2);
                break;
            case OCL_FORMAT_YV12:
                strcat(out, store_y_data_4_2);
                strcat(out, store_v_yv12_data_4_2);
                strcat(out, store_u_yv12_data_4_2);
                break;
            case OCL_FORMAT_I422:
                strcat(out, store_y_data_4_2);
                strcat(out, store_u_i422_data_4_2);
                strcat(out, store_v_i422_data_4_2);
                break;
            case OCL_FORMAT_I444:
                strcat(out, store_y_data_4_2);
                strcat(out, store_u_i444_data_4_2);
                strcat(out, store_v_i444_data_4_2);
                break;
            case OCL_FORMAT_YUYV:
                //one plane for yuyv data, write 2 rows in the function
                strcat(out, store_yuyv_data_8_2);
                break;
            case OCL_FORMAT_UYVY:
                //one plane for uyvy data, write 2 rows in the function
                strcat(out, store_uyvy_data_8_2);
                break;
            case OCL_FORMAT_VYUY:
                //one plane for vyuy data, write 2 rows in the function
                strcat(out, store_vyuy_data_8_2);
                break;
            case OCL_FORMAT_NV16:
                strcat(out, store_y_data_4_2);
                strcat(out, store_uv_nv16_data_4_2);
                break;
            case OCL_FORMAT_NV61:
                strcat(out, store_y_data_4_2);
                strcat(out, store_uv_nv61_data_4_2);
                break;
            default:
               AMSG("StoreDstData 4 unknown out_format=%d\n", out_fmt);
               return OCL_BAD_PARAM;
        }

    }else if(cnt == 16){

        //column 16, 2 lines
        switch (out_fmt) {
            case OCL_FORMAT_I420:
                strcat(out, store_y_data_16_2);
                strcat(out, get_data_u8);
                strcat(out, store_u_i420_data_8);
                strcat(out, get_data_v8);
                strcat(out, store_v_i420_data_8);
                break;
            case OCL_FORMAT_YV12:
                strcat(out, store_y_data_16_2);
                strcat(out, get_data_v8);
                strcat(out, store_v_yv12_data_8);
                strcat(out, get_data_u8);
                strcat(out, store_u_yv12_data_8);
                break;
            case OCL_FORMAT_NV12:
                strcat(out, store_y_data_16_2);
                strcat(out, get_data_u8);
                strcat(out, get_data_v8);
                strcat(out, store_uv_nv12_data_16);
                break;
            case OCL_FORMAT_NV21:
                strcat(out, store_y_data_16_2);
                strcat(out, get_data_u8);
                strcat(out, get_data_v8);
                strcat(out, store_uv_nv21_data_16);
                break;
            case OCL_FORMAT_I422:
                strcat(out, store_y_data_16_2);
                strcat(out, get_data_u8_2);
                strcat(out, store_u_i422_data_8_2);
                strcat(out, get_data_v8_2);
                strcat(out, store_v_i422_data_8_2);
                break;
            case OCL_FORMAT_I444:
                strcat(out, store_y_data_16_2);
                strcat(out, store_u_i444_data_16_2);
                strcat(out, store_v_i444_data_16_2);
                break;
            case OCL_FORMAT_YUYV:
                strcat(out, get_data_u8_2);
                strcat(out, get_data_v8_2);
                strcat(out, store_yuyv_data_16_2);
                break;
            case OCL_FORMAT_UYVY:
                strcat(out, get_data_u8_2);
                strcat(out, get_data_v8_2);
                strcat(out, store_uyvy_data_16_2);
                break;
            case OCL_FORMAT_VYUY:
                strcat(out, get_data_u8_2);
                strcat(out, get_data_v8_2);
                strcat(out, store_vyuy_data_16_2);
                break;
            case OCL_FORMAT_NV16:
                strcat(out, store_y_data_16_2);
                strcat(out, get_data_u8_2);
                strcat(out, get_data_v8_2);
                strcat(out, store_uv_nv16_data_16_2);
                break;
            case OCL_FORMAT_NV61:
                strcat(out, store_y_data_16_2);
                strcat(out, get_data_u8_2);
                strcat(out, get_data_v8_2);
                strcat(out, store_uv_nv61_data_16_2);
                break;
            default:
               AMSG("StoreDstData 16 unknown out_format=%d\n", out_fmt);
               return OCL_BAD_PARAM;
        }
    }

    AMSG("StoreDstData fmt=%d, cnt=%d SUCCESS\n", out_fmt, cnt);
    return OCL_SUCCESS;
}
OCL_RESULT ConvertYUVRange(int range, int len, char * out){

    if(!out || len != 16)
        return OCL_BAD_PARAM;

    if (range == YUV_RANGE_FULL_TO_LIMITED) {
        strcat(out, range_full_to_limited_data_y_16_2);
        strcat(out, range_full_to_limited_data_u_16_2);
        strcat(out, range_full_to_limited_data_v_16_2);
    } else if (range == YUV_RANGE_LIMITED_TO_FULL) {
        strcat(out, range_limited_to_full_data_y_16_2);
        strcat(out, range_limited_to_full_data_u_16_2);
        strcat(out, range_limited_to_full_data_v_16_2);
    } else {
        return OCL_BAD_PARAM;
    }

    return OCL_SUCCESS;
}
