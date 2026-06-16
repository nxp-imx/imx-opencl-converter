/**
 *  Copyright 2024, 2026 NXP
 * SPDX-License-Identifier: BSD-3-Clause
**/
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
__constant float rgb_to_yuv_bt601_limited_matrix[] = {
		0.2568f, 0.5041f, 0.0979f,
		-0.1482f, -0.2910f, 0.4392f,
		0.4392f, -0.3678f, -0.0714f
};
__constant float rgb_to_yuv_bt601_full_matrix[] = {
		0.299f, 0.587f, 0.114f,
		-0.1687f, -0.3313f, 0.5f,
		0.5f, -0.4187f, -0.0813f
};
__constant float rgb_to_yuv_bt709_limited_matrix[] = {
		0.1826f, 0.6142f, 0.0620f,
		-0.1006f, -0.3386f, 0.4392f,
		0.4392f, -0.3989f, -0.0403f
};
__constant float rgb_to_yuv_bt709_full_matrix[] = {
		0.2126f, 0.7152f, 0.0722f,
		-0.1146f, -0.3854f, 0.5f,
		0.5f, -0.4542f, -0.0458f
};
__constant float yuv_to_rgb_bt601_limited_matrix[] = {
		1.164384f,//y0,u0,v0
		1.596027f, 2.017232f, //y2,v1
		-0.391762f, -0.812968f //u1,u2
};
__constant float yuv_to_rgb_bt601_full_matrix[] = {
		1.0f,
		1.402f, 1.772f,
		-0.344136f, -0.714136f
};
__constant float yuv_to_rgb_bt709_limited_matrix[] = {
		1.164384f,
		1.792741f, 2.112402f,
		-0.213249f, -0.532909f
};
__constant float yuv_to_rgb_bt709_full_matrix[] = {
		1.0f,
		1.5748f, 1.8556f,
		-0.187324f, -0.468124f
};
half3 get_YUV_TO_RGB_temp_UV(half2 uv_src_f, half2 u12_param, half2 y2v1_param){
	half3 uv_temp;
	uv_temp.x = uv_src_f.y * y2v1_param.x;
	uv_temp.y = dot(uv_src_f, u12_param);
	uv_temp.z = uv_src_f.x * y2v1_param.y;
	return uv_temp;
}
uchar3 get_scale_data_from_4_coordinates(uchar3 data_0, uchar3 data_1, uchar3 data_2, uchar3 data_3, int format, float a, float b )
{
	float3 f_data = convert_float3(data_0);
	float3 f_data_1 = convert_float3(data_1);
	float3 f_data_2 = convert_float3(data_2);
	float3 f_data_3 = convert_float3(data_3);

	float3 data_tar = (1 - a) * (1 - b) * f_data + a * (1 - b) * f_data_1 +
			(1 - a) * b * f_data_2 + a * b * f_data_3;

	half3 h_data = convert_half3(data_tar);
	if(!(format & 1)){
		h_data.x -= 16;
	}
	h_data.yz -= 128;

	half3 x_param;
	half2 u12_param;
	half2 y2v1_param;

	if(format == 0){
		x_param = (half3)(yuv_to_rgb_bt601_limited_matrix[0]);//y0,u0,v0
		y2v1_param = (half2)(yuv_to_rgb_bt601_limited_matrix[1], yuv_to_rgb_bt601_limited_matrix[2]);//y2,v1
		u12_param = (half2)(yuv_to_rgb_bt601_limited_matrix[3], yuv_to_rgb_bt601_limited_matrix[4]);//u1,u2
	}else if(format == 1){
		x_param = (half3)(yuv_to_rgb_bt601_full_matrix[0]);
		y2v1_param = (half2)(yuv_to_rgb_bt601_full_matrix[1], yuv_to_rgb_bt601_full_matrix[2]);
		u12_param = (half2)(yuv_to_rgb_bt601_full_matrix[3], yuv_to_rgb_bt601_full_matrix[4]);
	}else if(format == 2){
		x_param = (half3)(yuv_to_rgb_bt709_limited_matrix[0]);
		y2v1_param = (half2)(yuv_to_rgb_bt709_limited_matrix[1], yuv_to_rgb_bt709_limited_matrix[2]);
		u12_param = (half2)(yuv_to_rgb_bt709_limited_matrix[3], yuv_to_rgb_bt709_limited_matrix[4]);
	}else if(format == 3){
		x_param = (half3)(yuv_to_rgb_bt709_full_matrix[0]);
		y2v1_param = (half2)(yuv_to_rgb_bt709_full_matrix[1], yuv_to_rgb_bt709_full_matrix[2]);
		u12_param = (half2)(yuv_to_rgb_bt709_full_matrix[3], yuv_to_rgb_bt709_full_matrix[4]);
	}

	half3 uv_temp = get_YUV_TO_RGB_temp_UV(h_data.yz, u12_param, y2v1_param);
	half3 h_rgb = x_param * h_data.x + uv_temp;
	return convert_uchar3_sat_rte(h_rgb);
}
__kernel void RGB_ABSOLUTE_32BPP_WARP_8_PIXEL(__read_only image2d_t srcImage,
	__write_only image2d_t tarImage,
	__global const uchar *coordinate_table,
    int src_stride)
{
    // 2*4
    int x = get_global_id(0) << 1;
    int y = get_global_id(1) << 2;
	int out_width = get_image_width (tarImage);
    int out_height = get_image_height (tarImage);
	int i;
	const sampler_t sampler = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;

#pragma unroll
	for (i=0; i<4; i++) {
		int src_idx = mad24(y + i, src_stride, x) << 2;
		uchar8 byte = vload8(0, coordinate_table + src_idx);
		byte.odd = byte.odd & (uchar4) 0x7F;

		int8 data = convert_int8 (byte);
		int4 tmp = (data.even >> (int4)4) + (data.odd << (int4)4);
		float4 pos_integer = convert_float4(tmp);
		float4 pos_fraction = convert_float4(byte.even & (uchar4)0x0F) / (float4)16;
		float2 warp_x = (pos_integer.odd + pos_fraction.odd) / (float2)out_width;
		float2 warp_y = (pos_integer.even + pos_fraction.even) / (float2)out_height;
		float4 pixel_1 = read_imagef(srcImage, sampler, (float2)(warp_x.s0, warp_y.s0));
		float4 pixel_2 = read_imagef(srcImage, sampler, (float2)(warp_x.s1, warp_y.s1));
		write_imagef(tarImage, (int2)(x, y + i), pixel_1);
		write_imagef(tarImage, (int2)(x + 1, y + i), pixel_2);
	}
}
__kernel void NV12_ABSOLUTE_32BPP_WARP_8_PIXEL(__read_only image2d_t srcImage_y,
	__read_only image2d_t srcImage_uv,
	__write_only image2d_t tarImage_y,
	__write_only image2d_t tarImage_uv,
	__global const uchar *coordinate_table,
    int src_stride)
{
	// 4*2
	int x = get_global_id(0) << 2;
	int y = get_global_id(1) << 1;
	int out_width = get_image_width (tarImage_y);
	int out_height = get_image_height (tarImage_y);
	int i;
	const sampler_t sampler = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;

#pragma unroll
	for (i=0; i<2; i++) {
		int src_idx = mad24(y + i, src_stride, x) << 2;
		uchar16 byte = vload16(0, coordinate_table + src_idx);
		byte.odd = byte.odd & (uchar8) 0x7F;

		int16 data = convert_int16 (byte);
		int8 tmp = (data.even >> (int8)4) + (data.odd << (int8)4);
		float8 pos_integer = convert_float8(tmp);
		float8 pos_fraction = convert_float8(byte.even & (uchar8)0x0F) / (float8)16;
		float4 warp_x = (pos_integer.odd + pos_fraction.odd) / (float4)out_width;
		float4 warp_y = (pos_integer.even + pos_fraction.even) / (float4)out_height;

		float4 pixel_y = read_imagef(srcImage_y, sampler, (float2)(warp_x.s0, warp_y.s0));
		write_imagef(tarImage_y, (int2)(x, y + i), pixel_y);
		pixel_y = read_imagef(srcImage_y, sampler, (float2)(warp_x.s1, warp_y.s1));
		write_imagef(tarImage_y, (int2)(x + 1, y + i), pixel_y);
		pixel_y = read_imagef(srcImage_y, sampler, (float2)(warp_x.s2, warp_y.s2));
		write_imagef(tarImage_y, (int2)(x + 2, y + i), pixel_y);
		pixel_y = read_imagef(srcImage_y, sampler, (float2)(warp_x.s3, warp_y.s3));
		write_imagef(tarImage_y, (int2)(x + 3, y + i), pixel_y);

		if (i == 0) {
			float4 pixel_uv = read_imagef(srcImage_uv, sampler, (float2)(warp_x.s0 ,warp_y.s0));
			write_imagef(tarImage_uv, (int2)(x/2, y/2), pixel_uv);

			pixel_uv = read_imagef(srcImage_uv, sampler, (float2)(warp_x.s2 ,warp_y.s2));
			write_imagef(tarImage_uv, (int2)(x/2 + 1, y/2), pixel_uv);
		}
	}
}
__kernel void YUYV_ABSOLUTE_32BPP_WARP_4_PIXEL(__read_only image2d_t srcImage,
	__read_only image2d_t srcDuplicateImage,
	__write_only image2d_t tarImage,
	__global const uchar *coordinate_table,
    int src_stride)
{
    // 2*2
    int x = get_global_id(0) << 1;
    int y = get_global_id(1) << 1;
	int out_width = get_image_width (tarImage);
    int out_height = get_image_height (tarImage);
	int i;
	const sampler_t sampler = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;

	float4 output_pixel;
	float4 pixel_uv;
#pragma unroll
	for (i=0; i<2; i++) {
		int src_idx = mad24(y + i, src_stride, x) << 2;
		uchar8 byte = vload8(0, coordinate_table + src_idx);
		byte.odd = byte.odd & (uchar4) 0x7F;

		int8 data = convert_int8 (byte);
		int4 tmp = (data.even >> (int4)4) + (data.odd << (int4)4);
		float4 pos_integer = convert_float4(tmp);
		float4 pos_fraction = convert_float4(byte.even & (uchar4)0x0F) / (float4)16;
		float2 warp_x = (pos_integer.odd + pos_fraction.odd) / (float2)out_width;
		float2 warp_y = (pos_integer.even + pos_fraction.even) / (float2)out_height;

		pixel_uv = read_imagef(srcDuplicateImage, sampler, (float2)(warp_x.s0, warp_y.s0));
		output_pixel = read_imagef(srcImage, sampler, (float2)(warp_x.s0, warp_y.s0));
		output_pixel.s1 = pixel_uv.s1;
		write_imagef(tarImage, (int2)(x, y + i), output_pixel);

		output_pixel = read_imagef(srcImage, sampler, (float2)(warp_x.s1, warp_y.s1));
		output_pixel.s1 = pixel_uv.s3;
		write_imagef(tarImage, (int2)(x + 1, y + i), output_pixel);
	}
}
typedef struct {
	int stride;
	int channel_swap;
	int format;
}WarpInfo;
__kernel void RGB_SCALE_ABSOLUTE_32BPP_WARP(__read_only image2d_t srcImage,
	__global const uchar *dst,
	const BufInfo src_info, const BufInfo dst_info,
	__global const uchar *coordinate_table,
	WarpInfo warp_info)
{
	int i;
	int x = get_global_id(0);
	int y = get_global_id(1);
	int src_width = get_image_width (srcImage);
	int src_height = get_image_height (srcImage);
	int dst_width = dst_info.width;
	int dst_height = dst_info.height;
	const sampler_t sampler = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;

	float2 coordinate = {(float)src_info.width / dst_info.width * x + src_info.left, (float)src_info.height / dst_info.height * y + src_info.top};
	coordinate -= 0.5f;

	int i0 = clamp((int)floor(coordinate.x), src_info.left, src_info.right - 1);
	int j0 = clamp((int)floor(coordinate.y), src_info.top, src_info.bottom - 1);
	int i1 = clamp((int)floor(coordinate.x) + 1, src_info.left, src_info.right - 1);
	int j1 = clamp((int)floor(coordinate.y) + 1, src_info.top, src_info.bottom - 1);
	float a = coordinate.x - floor(coordinate.x);
	float b = coordinate.y - floor(coordinate.y); //x - floor(x)

	int4 src_idx = 0;
	int* src_idx_array = (int*)(&src_idx);
	src_idx_array[0] = mad24(j0, warp_info.stride, i0) * 4;
	src_idx_array[1] = mad24(j0, warp_info.stride, i1) * 4;
	src_idx_array[2] = mad24(j1, warp_info.stride, i0) * 4;
	src_idx_array[3] = mad24(j1, warp_info.stride, i1) * 4;

	uchar16 byte;
	uchar4* p_byte = (uchar4*)(&byte);
	for (i = 0; i < 4; i++) {
		*(uchar4*)(p_byte + i) = vload4(0, coordinate_table + src_idx_array[i]);
	}

	byte.odd = byte.odd & (uchar8) 0x7F;
	int16 data = convert_int16 (byte);
	int8 tmp = (data.even >> (int8)4) + (data.odd << (int8)4);
	float8 pos_integer = convert_float8(tmp);
	float8 pos_fraction = convert_float8(byte.even & (uchar8)0x0F) / (float8)16;
	float4 warp_x = (pos_integer.odd + pos_fraction.odd) / (float4)src_width;
	float4 warp_y = (pos_integer.even + pos_fraction.even) / (float4)src_height;

	float4 pixel_0 = read_imagef(srcImage, sampler, (float2)(warp_x.s0, warp_y.s0));
	float4 pixel_1 = read_imagef(srcImage, sampler, (float2)(warp_x.s1, warp_y.s1));
	float4 pixel_2 = read_imagef(srcImage, sampler, (float2)(warp_x.s2, warp_y.s2));
	float4 pixel_3 = read_imagef(srcImage, sampler, (float2)(warp_x.s3, warp_y.s3));
	float4 output_pixel = (1 - a) * (1 - b) * pixel_0 + a * (1 - b) * pixel_1 +
			(1 - a) * b * pixel_2 + a * b * pixel_3;

	if (warp_info.channel_swap) {
		float *p_ch = (float*)(&output_pixel);
		float tmp = *p_ch;
		*p_ch = *(p_ch + 2);
		*(p_ch + 2) = tmp;
	}

	int dst_idx = mad24(y + dst_info.top, dst_info.stride, x + dst_info.left) * 3;
	vstore3(convert_uchar3_sat_rte(output_pixel.xyz * 255.0f), 0, dst + dst_idx);
}
__kernel void NV12_TO_RGB_SCALE_ABSOLUTE_32BPP_WARP(__read_only image2d_t srcImage_y,
	__read_only image2d_t srcImage_uv,
	__global const uchar *dst,
	const BufInfo src_info, const BufInfo dst_info,
	__global const uchar *coordinate_table,
	WarpInfo warp_info)
{
	int i;
	int x = get_global_id(0);
	int y = get_global_id(1);
	int src_width = get_image_width (srcImage_y);
	int src_height = get_image_height (srcImage_y);
	int dst_width = dst_info.width;
	int dst_height = dst_info.height;
	const sampler_t sampler = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;

	float2 coordinate = {(float)src_info.width / dst_info.width * x + src_info.left, (float)src_info.height / dst_info.height * y + src_info.top};
	coordinate -= 0.5f;

	int i0 = clamp((int)floor(coordinate.x), src_info.left, src_info.right - 1);
	int j0 = clamp((int)floor(coordinate.y), src_info.top, src_info.bottom - 1);
	int i1 = clamp((int)floor(coordinate.x) + 1, src_info.left, src_info.right - 1);
	int j1 = clamp((int)floor(coordinate.y) + 1, src_info.top, src_info.bottom - 1);
	float a = coordinate.x - floor(coordinate.x);
	float b = coordinate.y - floor(coordinate.y); //x - floor(x)

	int4 src_idx = 0;
	int* src_idx_array = (int*)(&src_idx);
	src_idx_array[0] = mad24(j0, warp_info.stride, i0) * 4;
	src_idx_array[1] = mad24(j0, warp_info.stride, i1) * 4;
	src_idx_array[2] = mad24(j1, warp_info.stride, i0) * 4;
	src_idx_array[3] = mad24(j1, warp_info.stride, i1) * 4;

	uchar16 byte;
	uchar4* p_byte = (uchar4*)(&byte);
	for (i = 0; i < 4; i++) {
		*(uchar4*)(p_byte + i) = vload4(0, coordinate_table + src_idx_array[i]);
	}

	byte.odd = byte.odd & (uchar8) 0x7F;
	int16 data = convert_int16 (byte);
	int8 tmp = (data.even >> (int8)4) + (data.odd << (int8)4);
	float8 pos_integer = convert_float8(tmp);
	float8 pos_fraction = convert_float8(byte.even & (uchar8)0x0F) / (float8)16;
	float4 warp_x = (pos_integer.odd + pos_fraction.odd) / (float4)src_width;
	float4 warp_y = (pos_integer.even + pos_fraction.even) / (float4)src_height;
	float4 pixel_0_y = read_imagef(srcImage_y, sampler, (float2)(warp_x.s0, warp_y.s0));
	float4 pixel_1_y = read_imagef(srcImage_y, sampler, (float2)(warp_x.s1, warp_y.s1));
	float4 pixel_2_y = read_imagef(srcImage_y, sampler, (float2)(warp_x.s2, warp_y.s2));
	float4 pixel_3_y = read_imagef(srcImage_y, sampler, (float2)(warp_x.s3, warp_y.s3));

	float4 pixel_0_uv = read_imagef(srcImage_uv, sampler, (float2)(warp_x.s0, warp_y.s0));
	float4 pixel_1_uv = read_imagef(srcImage_uv, sampler, (float2)(warp_x.s1, warp_y.s1));
	float4 pixel_2_uv = read_imagef(srcImage_uv, sampler, (float2)(warp_x.s2, warp_y.s2));
	float4 pixel_3_uv = read_imagef(srcImage_uv, sampler, (float2)(warp_x.s3, warp_y.s3));

	uchar3 data_0;
	uchar3 data_1;
	uchar3 data_2;
	uchar3 data_3;

	data_0.x = convert_uchar(pixel_0_y.x * 255.0f);
	data_1.x = convert_uchar(pixel_1_y.x * 255.0f);
	data_2.x = convert_uchar(pixel_2_y.x * 255.0f);
	data_3.x = convert_uchar(pixel_3_y.x * 255.0f);

	data_0.yz = convert_uchar2(pixel_0_uv.xy * 255.0f);
	data_1.yz = convert_uchar2(pixel_1_uv.xy * 255.0f);
	data_2.yz = convert_uchar2(pixel_2_uv.xy * 255.0f);
	data_3.yz = convert_uchar2(pixel_3_uv.xy * 255.0f);

	uchar3 dst_bytes = get_scale_data_from_4_coordinates(data_0, data_1, data_2, data_3, warp_info.format, a, b);
	int dst_idx = mad24(y + dst_info.top, dst_info.stride, x + dst_info.left) * 3;
	vstore3(dst_bytes, 0, dst + dst_idx);
}
__kernel void YUYV_TO_RGB_SCALE_ABSOLUTE_32BPP_WARP(__read_only image2d_t srcImage,
	__read_only image2d_t srcDuplicateImage,
	__global const uchar *dst,
	const BufInfo src_info, const BufInfo dst_info,
	__global const uchar *coordinate_table,
	WarpInfo warp_info)
{
	int i;
	int x = get_global_id(0);
	int y = get_global_id(1);
	int src_width = get_image_width (srcImage);
	int src_height = get_image_height (srcImage);
	int dst_width = dst_info.width;
	int dst_height = dst_info.height;
	const sampler_t sampler = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;

	float2 coordinate = {(float)src_info.width / dst_info.width * x + src_info.left, (float)src_info.height / dst_info.height * y + src_info.top};
	coordinate -= 0.5f;

	int i0 = clamp((int)floor(coordinate.x), src_info.left, src_info.right - 1);
	int j0 = clamp((int)floor(coordinate.y), src_info.top, src_info.bottom - 1);
	int i1 = clamp((int)floor(coordinate.x) + 1, src_info.left, src_info.right - 1);
	int j1 = clamp((int)floor(coordinate.y) + 1, src_info.top, src_info.bottom - 1);
	float a = coordinate.x - floor(coordinate.x);
	float b = coordinate.y - floor(coordinate.y); //x - floor(x)

	int4 src_idx = 0;
	int* src_idx_array = (int*)(&src_idx);
	src_idx_array[0] = mad24(j0, warp_info.stride, i0) * 4;
	src_idx_array[1] = mad24(j0, warp_info.stride, i1) * 4;
	src_idx_array[2] = mad24(j1, warp_info.stride, i0) * 4;
	src_idx_array[3] = mad24(j1, warp_info.stride, i1) * 4;

	uchar16 byte;
	uchar4* p_byte = (uchar4*)(&byte);
	for (i = 0; i < 4; i++) {
		*(uchar4*)(p_byte + i) = vload4(0, coordinate_table + src_idx_array[i]);
	}

	byte.odd = byte.odd & (uchar8) 0x7F;
	int16 data = convert_int16 (byte);
	int8 tmp = (data.even >> (int8)4) + (data.odd << (int8)4);
	float8 pos_integer = convert_float8(tmp);
	float8 pos_fraction = convert_float8(byte.even & (uchar8)0x0F) / (float8)16;
	float4 warp_x = (pos_integer.odd + pos_fraction.odd) / (float4)src_width;
	float4 warp_y = (pos_integer.even + pos_fraction.even) / (float4)src_height;
	float4 pixel_0_y = read_imagef(srcImage, sampler, (float2)(warp_x.s0, warp_y.s0));
	float4 pixel_1_y = read_imagef(srcImage, sampler, (float2)(warp_x.s1, warp_y.s1));
	float4 pixel_2_y = read_imagef(srcImage, sampler, (float2)(warp_x.s2, warp_y.s2));
	float4 pixel_3_y = read_imagef(srcImage, sampler, (float2)(warp_x.s3, warp_y.s3));

	float4 pixel_0_uv = read_imagef(srcDuplicateImage, sampler, (float2)(warp_x.s0, warp_y.s0));
	float4 pixel_1_uv = read_imagef(srcDuplicateImage, sampler, (float2)(warp_x.s1, warp_y.s1));
	float4 pixel_2_uv = read_imagef(srcDuplicateImage, sampler, (float2)(warp_x.s2, warp_y.s2));
	float4 pixel_3_uv = read_imagef(srcDuplicateImage, sampler, (float2)(warp_x.s3, warp_y.s3));

	uchar3 data_0;
	uchar3 data_1;
	uchar3 data_2;
	uchar3 data_3;

	data_0.x = convert_uchar(pixel_0_y.x * 255.0f);
	data_1.x = convert_uchar(pixel_1_y.x * 255.0f);
	data_2.x = convert_uchar(pixel_2_y.x * 255.0f);
	data_3.x = convert_uchar(pixel_3_y.x * 255.0f);

	data_0.yz = convert_uchar2(pixel_0_uv.s13 * 255.0f);
	data_1.yz = convert_uchar2(pixel_1_uv.s13 * 255.0f);
	data_2.yz = convert_uchar2(pixel_2_uv.s13 * 255.0f);
	data_3.yz = convert_uchar2(pixel_3_uv.s13 * 255.0f);

	uchar3 dst_bytes = get_scale_data_from_4_coordinates(data_0, data_1, data_2, data_3, warp_info.format, a, b);
	int dst_idx = mad24(y + dst_info.top, dst_info.stride, x + dst_info.left) * 3;
	vstore3(dst_bytes, 0, dst + dst_idx);
}
