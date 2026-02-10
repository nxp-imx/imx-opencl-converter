/**
 *  Copyright 2023-2026 NXP
 *
 * SPDX-License-Identifier: BSD-3-Clause
 *
**/
int get_tile_src_idx(int x, int y, int stride){
	return x * 128 + (y&127) * 8 + (y / 128) * stride * 128;
}
__kernel void NV12TILE_TO_NV12(__global const uchar *in_y,
	__global const uchar *in_uv, int in_uv_offset,
	__global uchar *out_y, __global uchar *out_uv, int out_uv_offset,
	int src_stride, int dst_stride, int deinterlace, int fullrange)
{
	int x = get_global_id(0) * 8;
	int y = get_global_id(1) * 2;
	float y_range = 0.858824f;//219/255
	float uv_range = 0.878431f;//112/127.5

	int src_y_idx;
	int src_y1_idx;
	int src_uv_idx;

	int dst_y_idx = mad24(y, dst_stride, x);
	int dst_y1_idx = mad24(y+1, dst_stride, x);
	int dst_uv_idx = mad24(y/2, dst_stride, x);

	if(deinterlace){
		src_y_idx = get_tile_src_idx(x, y/2, src_stride);
		src_y1_idx = src_y_idx;
		src_uv_idx = get_tile_src_idx(x, y/4, src_stride);
	}else{
		src_y_idx = get_tile_src_idx(x, y, src_stride);
		src_y1_idx = get_tile_src_idx(x, y + 1, src_stride);
		src_uv_idx = get_tile_src_idx(x, y/2, src_stride);
	}

	uchar8 bytes = vload8(0, in_y + src_y_idx);
	uchar8 bytes2 = vload8(0, in_y + src_y1_idx);
	if(fullrange){
		bytes = convert_uchar8_sat_rte(convert_float8(bytes) * y_range + 16);
		bytes2 = convert_uchar8_sat_rte(convert_float8(bytes2) * y_range + 16);
	}
	vstore8(bytes, 0, out_y + dst_y_idx);
	vstore8(bytes2, 0, out_y + dst_y1_idx);

	uchar8 bytes_uv = vload8(0, in_uv + in_uv_offset + src_uv_idx);
	if(fullrange){
		float8 bytes_uv_f = convert_float8(bytes_uv) - 128;
		bytes_uv = convert_uchar8_sat_rte(bytes_uv_f * uv_range + 128);
	}
	vstore8(bytes_uv, 0, out_uv + out_uv_offset + dst_uv_idx);
}
void ten_to_eight(__global uchar *input, __global uchar *output, uchar byte_loc, int x){
	uchar byte_cnt = 8 - byte_loc;
	uchar8 input_bytes = vload8(0, input + byte_loc);
	if(byte_cnt < 5){
		uchar4 temp_bytes = vload4(0, input + 1024);
		vstore3(input_bytes.s123, 0, output);
		vstore4(temp_bytes, 0, output+7-byte_loc);
		input_bytes.s1234 = vload4(0, output);
	}
	uint4 shift = {0,10,20,30};
	unsigned int bit_pos = x * 10;
	shift = (shift + bit_pos) & 7;

	uchar4 output_bytes = input_bytes.s0123 << shift;
	uint4  temp_output = convert_uint4(input_bytes.s1234);
	output_bytes |= convert_uchar4(temp_output >> (8 - shift));
	vstore4(output_bytes, 0, output);
}
__kernel void NV15TILE_TO_NV12(__global const uchar *in_y,
	__global const uchar *in_uv, int in_uv_offset,
	__global uchar *out_y,
	__global uchar *out_uv, int out_uv_offset,
	int src_stride, int dst_stride)
{
	int x = get_global_id(0) * 4;
	int y = get_global_id(1) * 2;
	int sx = x/4*5;
	uchar byte_loc = sx & 7;
	uchar byte_cnt = 8 - byte_loc;

	int dst_y_idx = mad24(y, dst_stride, x);
	int dst_y1_idx = mad24(y+1, dst_stride, x);
	int dst_uv_idx = mad24(y/2, dst_stride, x);

	sx = sx >> 3 << 3;
	int src_y_idx = get_tile_src_idx(sx, y, src_stride);
	int src_y1_idx = get_tile_src_idx(sx, y + 1, src_stride);
	int src_uv_idx = get_tile_src_idx(sx, y/2, src_stride);

	ten_to_eight(in_y + src_y_idx, out_y + dst_y_idx, byte_loc, x);
	ten_to_eight(in_y + src_y1_idx, out_y + dst_y1_idx, byte_loc, x);
	ten_to_eight(in_uv + in_uv_offset + src_uv_idx, out_uv + out_uv_offset + dst_uv_idx, byte_loc, x);
}

typedef struct{
	int width;//right-left
	int height;
	int left;
	int right;
	int top;
	int bottom;
	int stride;
}BufInfo;
__kernel void I420_TO_NV12(__global const uchar * in_y,
	__global uchar *in_u, int in_u_offset,
	__global uchar *in_v, int in_v_offset,
	__global uchar *out_y, __global uchar *out_uv, int out_uv_offset,
	const BufInfo src_info, const BufInfo dst_info,
	int deinterlace, int range)
{
	float y_range = 0.858824f;//219/255
	float uv_range = 0.878431f;//112/127.5
	int x = get_global_id(0) << 4;
	int y = get_global_id(1) << 1;

	int src_x = x + src_info.left;
	int src_y = y + src_info.top;

	int dst_x = x + dst_info.left;
	int dst_y = y + dst_info.top;

	int dst_y0_idx = mad24(dst_y, dst_info.stride, dst_x);
	int dst_y1_idx = mad24(dst_y+1, dst_info.stride, dst_x);
	int dst_uv_idx = mad24(dst_y >> 1, dst_info.stride, dst_x);

	int src_y0_idx = mad24(src_y, src_info.stride, src_x);
	int src_y1_idx = mad24(src_y+1, src_info.stride, src_x);
	int src_uv_idx = mad24(src_y >> 1, src_info.stride >> 1, src_x >> 1);

	uchar16 bytes_y0 = vload16(0, in_y + src_y0_idx);
	uchar16 bytes_y1 = vload16(0, in_y + src_y1_idx);

	uchar8 u_src = vload8(0, in_u + in_u_offset + src_uv_idx);
	uchar8 v_src = vload8(0, in_v + in_v_offset + src_uv_idx);
	uchar16 bytes_uv;
	bytes_uv.even = u_src;
	bytes_uv.odd = v_src;

	if(range){
		float16 bytes_y0_f = convert_float16(bytes_y0) * y_range + 16;
		float16 bytes_y1_f = convert_float16(bytes_y1) * y_range + 16;
		bytes_y0 = convert_uchar16_sat_rte(bytes_y0_f);
		bytes_y1 = convert_uchar16_sat_rte(bytes_y1_f);

		float16 bytes_uv_f = convert_float16(bytes_uv) - 128;
		bytes_uv = convert_uchar16_sat_rte(bytes_uv_f * uv_range + 128);
	}

	vstore16(bytes_y0, 0, out_y + dst_y0_idx);
	vstore16(bytes_y1, 0, out_y + dst_y1_idx);
	vstore16(bytes_uv, 0, out_uv + out_uv_offset + dst_uv_idx);
}
__kernel void YUYV_TO_NV12(__global const uchar * in_y,
	__global uchar *out_y,
	__global uchar *out_uv, int out_uv_offset,
	const BufInfo src_info, const BufInfo dst_info,
	int deinterlace, int range)
{
	float y_range = 0.858824f;//219/255
	float uv_range = 0.878431f;//112/127.5
	int x = get_global_id(0) << 3;
	int y = get_global_id(1) << 1;

	int src_x = x + src_info.left;
	int src_y = y + src_info.top;
	src_x &= ~1;

	int dst_x = x + dst_info.left;
	int dst_y = y + dst_info.top;

	int dst_y0_idx = mad24(dst_y, dst_info.stride, dst_x);
	int dst_y1_idx = mad24(dst_y+1, dst_info.stride, dst_x);
	int dst_uv_idx = mad24(dst_y >> 1, dst_info.stride, dst_x);

	int src_y0_idx = mad24(src_y, src_info.stride, src_x) << 1;
	int src_y1_idx = mad24(src_y+1, src_info.stride, src_x) << 1;

	uchar16 bytes_y0 = vload16(0, in_y + src_y0_idx);
	uchar16 bytes_y1 = vload16(0, in_y + src_y1_idx);

	uchar16 bytes_y;
	bytes_y.lo = bytes_y0.even;
	bytes_y.hi = bytes_y1.even;

	uchar8 bytes_uv;
	bytes_uv = (bytes_y0.odd >> 1) + (bytes_y1.odd >> 1);

	if(range){
		float16 bytes_y_f = convert_float16(bytes_y) * y_range + 16;
		bytes_y = convert_uchar16_sat_rte(bytes_y_f);

		float8 bytes_uv_f = convert_float8(bytes_uv) - 128;
		bytes_uv = convert_uchar8_sat_rte(bytes_uv_f * uv_range + 128);
	}

	vstore8(bytes_y.lo, 0, out_y + dst_y0_idx);
	vstore8(bytes_y.hi, 0, out_y + dst_y1_idx);
	vstore8(bytes_uv, 0, out_uv + out_uv_offset + dst_uv_idx);
}
__kernel void RGBA_TO_RGB(__global const uchar * input, __global uchar *output,
    const BufInfo src_info, const BufInfo dst_info)
{
	int x = get_global_id(0) << 2;
	int y = get_global_id(1) << 1;

	int src_x = x + src_info.left;
	int src_y = y + src_info.top;

	int dst_x = x + dst_info.left;
	int dst_y = y + dst_info.top;

	int dst_idx = mad24(dst_y, dst_info.stride, dst_x) * 3;
	int dst_idx2 = mad24(dst_y+1, dst_info.stride, dst_x) * 3;

	int src_idx = mad24(src_y, src_info.stride, src_x) << 2;
	int src_idx2 = mad24(src_y+1, src_info.stride, src_x) << 2;

	uchar16 bytes = vload16(0, input + src_idx);
	uchar16 bytes_2 = vload16(0, input + src_idx2);

	vstore8(bytes.s01245689, 0, output + dst_idx);
	vstore4(bytes.sacde, 0, output + dst_idx + 8);

	vstore8(bytes_2.s01245689, 0, output + dst_idx2);
	vstore4(bytes_2.sacde, 0, output + dst_idx2 + 8);
}

__kernel void RGBA_TO_RGB_SCALE(__global const uchar * src,
	__global uchar *dst,
	const BufInfo src_info, const BufInfo dst_info)
{
	int x = get_global_id(0);
	int y = get_global_id(1);

	float2 coordinate = {(float)src_info.width / dst_info.width * x + src_info.left, (float)src_info.height / dst_info.height * y + src_info.top};
	coordinate -= 0.5f;

	int i0 = clamp((int)floor(coordinate.x), src_info.left, src_info.right - 1);
	int j0 = clamp((int)floor(coordinate.y), src_info.top, src_info.bottom - 1);
	int i1 = clamp((int)floor(coordinate.x) + 1, src_info.left, src_info.right - 1);
	int j1 = clamp((int)floor(coordinate.y) + 1, src_info.top, src_info.bottom - 1);

	float a = coordinate.x - floor(coordinate.x);
	float b = coordinate.y - floor(coordinate.y); //x - floor(x)

	int src_idx_0 = mad24(j0, src_info.stride, i0) * 4;
	int src_idx_1 = mad24(j0, src_info.stride, i1) * 4;
	int src_idx_2 = mad24(j1, src_info.stride, i0) * 4;
	int src_idx_3 = mad24(j1, src_info.stride, i1) * 4;

	uchar4 data_0 = vload4(0, src + src_idx_0);
	uchar4 data_1 = vload4(0, src + src_idx_1);
	uchar4 data_2 = vload4(0, src + src_idx_2);
	uchar4 data_3 = vload4(0, src + src_idx_3);

	float3 f_data_0 = convert_float3(data_0.xyz);
	float3 f_data_1 = convert_float3(data_1.xyz);
	float3 f_data_2 = convert_float3(data_2.xyz);
	float3 f_data_3 = convert_float3(data_3.xyz);

	float3 f_rgb = (1 - a) * (1 - b) * f_data_0 + a * (1 - b) * f_data_1 +
			(1 - a) * b * f_data_2 + a * b * f_data_3;

	uchar3 dst_bytes = convert_uchar3_sat_rte(f_rgb);
	int dst_idx = mad24(y + dst_info.top, dst_info.stride, x + dst_info.left) * 3;
	vstore3(dst_bytes, 0, dst + dst_idx);
}
__kernel void BGR_TO_RGB(__global const uchar * input, __global uchar *output,
    const BufInfo src_info, const BufInfo dst_info)
{
	int x = get_global_id(0) << 2;
	int y = get_global_id(1) << 1;

	int src_x = x + src_info.left;
	int src_y = y + src_info.top;

	int dst_x = x + dst_info.left;
	int dst_y = y + dst_info.top;

	int dst_idx = mad24(dst_y, dst_info.stride, dst_x) * 3;
	int dst_idx2 = mad24(dst_y+1, dst_info.stride, dst_x) * 3;

	int src_idx = mad24(src_y, src_info.stride, src_x) * 3;
	int src_idx2 = mad24(src_y+1, src_info.stride, src_x) * 3;

	uchar16 bytes;
	bytes.s01234567 = vload8(0, input + src_idx);
	bytes.s89ab = vload4(0, input + src_idx + 8);

	uchar16 bytes_2;
	bytes_2.s01234567 = vload8(0, input + src_idx2);
	bytes_2.s89ab = vload4(0, input + src_idx2 + 8);

	vstore8(bytes.s21054387, 0, output + dst_idx);
	vstore4(bytes.s6ba9, 0, output + dst_idx + 8);

	vstore8(bytes_2.s21054387, 0, output + dst_idx2);
	vstore4(bytes_2.s6ba9, 0, output + dst_idx2 + 8);
}
__kernel void BGR_TO_RGB_SCALE(__global const uchar * src,
	__global uchar *dst,
	const BufInfo src_info, const BufInfo dst_info)
{
	int x = get_global_id(0);
	int y = get_global_id(1);

	float2 coordinate = {(float)src_info.width / dst_info.width * x + src_info.left, (float)src_info.height / dst_info.height * y + src_info.top};
	coordinate -= 0.5f;

	int i0 = clamp((int)floor(coordinate.x), src_info.left, src_info.right - 1);
	int j0 = clamp((int)floor(coordinate.y), src_info.top, src_info.bottom - 1);
	int i1 = clamp((int)floor(coordinate.x) + 1, src_info.left, src_info.right - 1);
	int j1 = clamp((int)floor(coordinate.y) + 1, src_info.top, src_info.bottom - 1);

	float a = coordinate.x - floor(coordinate.x);
	float b = coordinate.y - floor(coordinate.y); //x - floor(x)

	int src_idx_0 = mad24(j0, src_info.stride, i0) * 3;
	int src_idx_1 = mad24(j0, src_info.stride, i1) * 3;
	int src_idx_2 = mad24(j1, src_info.stride, i0) * 3;
	int src_idx_3 = mad24(j1, src_info.stride, i1) * 3;

	uchar3 data_0 = vload3(0, src + src_idx_0);
	uchar3 data_1 = vload3(0, src + src_idx_1);
	uchar3 data_2 = vload3(0, src + src_idx_2);
	uchar3 data_3 = vload3(0, src + src_idx_3);

	float3 f_data_0 = convert_float3(data_0);
	float3 f_data_1 = convert_float3(data_1);
	float3 f_data_2 = convert_float3(data_2);
	float3 f_data_3 = convert_float3(data_3);

	float3 f_bgr = (1 - a) * (1 - b) * f_data_0 + a * (1 - b) * f_data_1 +
			(1 - a) * b * f_data_2 + a * b * f_data_3;

	uchar3 dst_bytes = convert_uchar3_sat_rte(f_bgr);
	dst_bytes.s012 = dst_bytes.s210;
	int dst_idx = mad24(y + dst_info.top, dst_info.stride, x + dst_info.left) * 3;
	vstore3(dst_bytes, 0, dst + dst_idx);
}
uchar3 read_yuv_from_yuyv(__global const uchar * src, int index){
	uchar3 data;
	if(index & 2){
		data.x = src[index];
		data.y = src[index - 1];
		data.z = src[index + 1];
	}else{
		data.x = src[index];
		data.y = src[index + 1];
		data.z = src[index + 3];
	}
	return data;
}
__kernel void YUYV_TO_YUYV_SCALE(__global const uchar * src,
	__global uchar *dst_y,
	const BufInfo src_info, const BufInfo dst_info)
{
	int x = get_global_id(0) << 1;
	int x1 = x + 1;
	int y = get_global_id(1);

	if (x < dst_info.left || x >= dst_info.right || y < dst_info.top || y >= dst_info.bottom) {
		int dst_idx = mad24(y, dst_info.stride, x) << 1;
		dst_y[dst_idx] = 0;
		dst_y[dst_idx+1] = 128;
		dst_y[dst_idx+2] = 0;
		dst_y[dst_idx+3] = 128;
		return;
	}

	int dst_width = dst_info.right - dst_info.left;
	int dst_height= dst_info.bottom - dst_info.top;
	int x_pos = x - dst_info.left;
	int x1_pos = x1 - dst_info.left;
	int y_pos = y - dst_info.top;

	float2 coordinate = {(float)src_info.width / dst_width * x_pos + src_info.left, (float)src_info.height / dst_height * y_pos + src_info.top};
	coordinate -= 0.5f;

	float2 coordinate2 = {(float)src_info.width / dst_width * x1_pos + src_info.left, (float)coordinate.y};
	coordinate2 -= 0.5f;

	int i0 = clamp((int)floor(coordinate.x), src_info.left, src_info.right - 1);
	int j0 = clamp((int)floor(coordinate.y), src_info.top, src_info.bottom - 1);
	int i1 = clamp((int)floor(coordinate.x) + 1, src_info.left, src_info.right - 1);
	int j1 = clamp((int)floor(coordinate.y) + 1, src_info.top, src_info.bottom - 1);

	int i2 = clamp((int)floor(coordinate2.x), src_info.left, src_info.right - 1);
	int j2 = j0;
	int i3 = clamp((int)floor(coordinate2.x) + 1, src_info.left, src_info.right - 1);
	int j3 = j1;

	float a = coordinate.x - floor(coordinate.x);
	float b = coordinate.y - floor(coordinate.y); //x - floor(x)

	float c = coordinate2.x - floor(coordinate2.x);
	float d = b;

	int src_idx_0_y = mad24(j0, src_info.stride, i0) << 1;
	int src_idx_1_y = mad24(j0, src_info.stride, i1) << 1;
	int src_idx_2_y = mad24(j1, src_info.stride, i0) << 1;
	int src_idx_3_y = mad24(j1, src_info.stride, i1) << 1;

	int src_idx_4_y = mad24(j2, src_info.stride, i2) << 1;
	int src_idx_5_y = mad24(j2, src_info.stride, i3) << 1;
	int src_idx_6_y = mad24(j3, src_info.stride, i2) << 1;
	int src_idx_7_y = mad24(j3, src_info.stride, i3) << 1;

	uchar3 data_0 = read_yuv_from_yuyv(src, src_idx_0_y);
	uchar3 data_1 = read_yuv_from_yuyv(src, src_idx_1_y);
	uchar3 data_2 = read_yuv_from_yuyv(src, src_idx_2_y);
	uchar3 data_3 = read_yuv_from_yuyv(src, src_idx_3_y);
	uchar3 data_4 = read_yuv_from_yuyv(src, src_idx_4_y);
	uchar3 data_5 = read_yuv_from_yuyv(src, src_idx_5_y);
	uchar3 data_6 = read_yuv_from_yuyv(src, src_idx_6_y);
	uchar3 data_7 = read_yuv_from_yuyv(src, src_idx_7_y);

	float3 f_data = convert_float3(data_0);
	float3 f_data_1 = convert_float3(data_1);
	float3 f_data_2 = convert_float3(data_2);
	float3 f_data_3 = convert_float3(data_3);

	float3 f_data_4 = convert_float3(data_4);
	float3 f_data_5 = convert_float3(data_5);
	float3 f_data_6 = convert_float3(data_6);
	float3 f_data_7 = convert_float3(data_7);

	float3 data_tar_f = (1 - a) * (1 - b) * f_data + a * (1 - b) * f_data_1 +
			(1 - a) * b * f_data_2 + a * b * f_data_3;

	float3 data_tar_f2 = (1 - c) * (1 - d) * f_data_4 + c * (1 - d) * f_data_5 +
			(1 - c) * d * f_data_6 + c * d * f_data_7;

	uchar3 tar_data = convert_uchar3_sat_rte(data_tar_f);
	uchar3 tar_data2 = convert_uchar3_sat_rte(data_tar_f2);

	float tar_u_f = (data_tar_f.y + data_tar_f2.y) / 2;
	float tar_v_f = (data_tar_f.z + data_tar_f2.z) / 2;

	int dst_idx = mad24(y, dst_info.stride, x) << 1;
	dst_y[dst_idx] = tar_data.x;
	dst_y[dst_idx+1] = convert_uchar_sat_rte(tar_u_f);
	dst_y[dst_idx+2] = tar_data2.x;
	dst_y[dst_idx+3] = convert_uchar_sat_rte(tar_v_f);
}
__kernel void YUYV_TO_YUYV_SCALE2(__global const uchar * src,
	__global uchar *dst,
	const BufInfo src_info, const BufInfo dst_info)
{
	int x = get_global_id(0) << 3;
	int y = get_global_id(1);
	int dst_idx = mad24(y, dst_info.stride, x) << 1;
	int src_idx = mad24(y, src_info.stride, x) << 2;
	int src_idx_2 = src_idx + src_info.stride * 2;

	uchar16 bytes_src_0 = vload16(0, src + src_idx);
	uchar16 bytes_src_1 = vload16(0, src + src_idx + 16);
	uchar16 bytes_src_2 = vload16(0, src + src_idx_2);
	uchar16 bytes_src_3 = vload16(0, src + src_idx_2 + 16);

	ushort16 s_bytes_0 = convert_ushort16(bytes_src_0) + convert_ushort16(bytes_src_2);
	ushort16 s_bytes_1 = convert_ushort16(bytes_src_1) + convert_ushort16(bytes_src_3);

	ushort16 tar_byte;
	tar_byte.s0 = (s_bytes_0.s0 + s_bytes_0.s2);
	tar_byte.s1 = (s_bytes_0.s1 + s_bytes_0.s5);
	tar_byte.s2 = (s_bytes_0.s4 + s_bytes_0.s6);
	tar_byte.s3 = (s_bytes_0.s3 + s_bytes_0.s7);
	tar_byte.s4 = (s_bytes_0.s8 + s_bytes_0.sa);
	tar_byte.s5 = (s_bytes_0.s9 + s_bytes_0.sd);
	tar_byte.s6 = (s_bytes_0.sc + s_bytes_0.se);
	tar_byte.s7 = (s_bytes_0.sb + s_bytes_0.sf);

	tar_byte.s8 = (s_bytes_1.s0 + s_bytes_1.s2);
	tar_byte.s9 = (s_bytes_1.s1 + s_bytes_1.s5);
	tar_byte.sa = (s_bytes_1.s4 + s_bytes_1.s6);
	tar_byte.sb = (s_bytes_1.s3 + s_bytes_1.s7);
	tar_byte.sc = (s_bytes_1.s8 + s_bytes_1.sa);
	tar_byte.sd = (s_bytes_1.s9 + s_bytes_1.sd);
	tar_byte.se = (s_bytes_1.sc + s_bytes_1.se);
	tar_byte.sf = (s_bytes_1.sb + s_bytes_1.sf);

	tar_byte = tar_byte >> 2;

	vstore16(convert_uchar16(tar_byte), 0, dst + dst_idx);
}
__kernel void NV12_TO_NV12_SCALE(__global const uchar * in_y, __global uchar *in_uv, int in_uv_offset,
	 __global uchar *out_y, __global uchar *out_uv, int out_uv_offset,
	 const BufInfo src_info, const BufInfo dst_info)
{
	int x = get_global_id(0) << 1;
	int y = get_global_id(1);
	int x1 = x + 1;

	if (x < dst_info.left || x >= dst_info.right || y < dst_info.top || y >= dst_info.bottom) {
		int dst_idx_y = mad24(y, dst_info.stride, x);
		int dst_idx_uv = mad24((y) / 2, dst_info.stride, x);

		out_y[dst_idx_y] = 0;
		out_y[dst_idx_y + 1] = 0;
		if(!(y & 1)){
			out_uv[out_uv_offset + dst_idx_uv] = 128;
			out_uv[out_uv_offset + dst_idx_uv + 1] = 128;
		}
		return;
	}

	int dst_width = dst_info.right - dst_info.left;
	int dst_height= dst_info.bottom - dst_info.top;
	int x_pos = x - dst_info.left;
	int x1_pos = x1 - dst_info.left;
	int y_pos = y - dst_info.top;

	float2 coordinate = {(float)src_info.width / dst_width * x_pos + src_info.left, (float)src_info.height / dst_height * y_pos + src_info.top};
	float2 coordinate2 = {(float)src_info.width / dst_width * x1_pos + src_info.left, coordinate.y};

	coordinate -= 0.5f;
	coordinate2 -= 0.5f;

	int i0 = clamp((int)floor(coordinate.x), src_info.left, src_info.right - 1);
	int j0 = clamp((int)floor(coordinate.y), src_info.top, src_info.bottom - 1);
	int i1 = clamp((int)floor(coordinate.x) + 1, src_info.left, src_info.right - 1);
	int j1 = clamp((int)floor(coordinate.y) + 1, src_info.top, src_info.bottom - 1);
	int i2 = clamp((int)floor(coordinate2.x), src_info.left, src_info.right - 1);
	int j2 = j0;
	int i3 = clamp((int)floor(coordinate2.x) + 1, src_info.left, src_info.right - 1);
	int j3 = j1;

	float a = coordinate.x - floor(coordinate.x);
	float b = coordinate.y - floor(coordinate.y); //x - floor(x)
	float c = coordinate2.x - floor(coordinate2.x);
	float d = b;

	int8 src_idx_y;
	int8 src_idx_uv;

	src_idx_y.s0 = mad24(j0, src_info.stride, i0);
	src_idx_y.s1 = mad24(j0, src_info.stride, i1);
	src_idx_y.s2 = mad24(j1, src_info.stride, i0);
	src_idx_y.s3 = mad24(j1, src_info.stride, i1);

	src_idx_y.s4 = mad24(j2, src_info.stride, i2);
	src_idx_y.s5 = mad24(j2, src_info.stride, i3);
	src_idx_y.s6 = mad24(j3, src_info.stride, i2);
	src_idx_y.s7 = mad24(j3, src_info.stride, i3);

	src_idx_uv.s0 = mad24(j0 / 2, src_info.stride, i0);
	src_idx_uv.s1 = mad24(j0 / 2, src_info.stride, i1);
	src_idx_uv.s2 = mad24(j1 / 2, src_info.stride, i0);
	src_idx_uv.s3 = mad24(j1 / 2, src_info.stride, i1);

	src_idx_uv.s4 = mad24(j2 / 2, src_info.stride, i2);
	src_idx_uv.s5 = mad24(j2 / 2, src_info.stride, i3);
	src_idx_uv.s6 = mad24(j3 / 2, src_info.stride, i2);
	src_idx_uv.s7 = mad24(j3 / 2, src_info.stride, i3);

	int dst_idx_y = mad24(y, dst_info.stride, x);
	int dst_idx_uv = mad24(y / 2, dst_info.stride, x);
	dst_idx_uv &= ~1;

	uchar3 data_0;
	uchar3 data_1;
	uchar3 data_2;
	uchar3 data_3;
	uchar3 data_4;
	uchar3 data_5;
	uchar3 data_6;
	uchar3 data_7;

	data_0.x = in_y[src_idx_y.s0];
	data_1.x = in_y[src_idx_y.s1];
	data_2.x = in_y[src_idx_y.s2];
	data_3.x = in_y[src_idx_y.s3];
	data_4.x = in_y[src_idx_y.s4];
	data_5.x = in_y[src_idx_y.s5];
	data_6.x = in_y[src_idx_y.s6];
	data_7.x = in_y[src_idx_y.s7];

	src_idx_uv &= ~1;
	src_idx_uv += in_uv_offset;

	data_0.y = in_uv[src_idx_uv.s0];
	data_0.z = in_uv[src_idx_uv.s0 + 1];
	data_1.y = in_uv[src_idx_uv.s1];
	data_1.z = in_uv[src_idx_uv.s1 + 1];
	data_2.y = in_uv[src_idx_uv.s2];
	data_2.z = in_uv[src_idx_uv.s2 + 1];
	data_3.y = in_uv[src_idx_uv.s3];
	data_3.z = in_uv[src_idx_uv.s3 + 1];

	data_4.y = in_uv[src_idx_uv.s4];
	data_4.z = in_uv[src_idx_uv.s4 + 1];
	data_5.y = in_uv[src_idx_uv.s5];
	data_5.z = in_uv[src_idx_uv.s5 + 1];
	data_6.y = in_uv[src_idx_uv.s6];
	data_6.z = in_uv[src_idx_uv.s6 + 1];
	data_7.y = in_uv[src_idx_uv.s7];
	data_7.z = in_uv[src_idx_uv.s7 + 1];

	float3 f_data_0 = convert_float3(data_0);
	float3 f_data_1 = convert_float3(data_1);
	float3 f_data_2 = convert_float3(data_2);
	float3 f_data_3 = convert_float3(data_3);

	float3 f_data_4 = convert_float3(data_4);
	float3 f_data_5 = convert_float3(data_5);
	float3 f_data_6 = convert_float3(data_6);
	float3 f_data_7 = convert_float3(data_7);

	float3 data_tar_f = (1 - a) * (1 - b) * f_data_0 + a * (1 - b) * f_data_1 +
			(1 - a) * b * f_data_2 + a * b * f_data_3;
	float3 data_tar_f2 = (1 - c) * (1 - d) * f_data_4 + c * (1 - d) * f_data_5 +
			(1 - c) * d * f_data_6 + c * d * f_data_7;

	out_y[dst_idx_y] = convert_uchar_sat_rte(data_tar_f.x);
	out_y[dst_idx_y + 1] = convert_uchar_sat_rte(data_tar_f2.x);

	if(!(y & 1)){
		float2 tar_uv = {data_tar_f.y + data_tar_f2.y, data_tar_f.z + data_tar_f2.z};
		tar_uv = tar_uv / 2;
		out_uv[out_uv_offset + dst_idx_uv] = convert_uchar_sat_rte(tar_uv.x);
		out_uv[out_uv_offset + dst_idx_uv + 1] = convert_uchar_sat_rte(tar_uv.y);
	}
}
__kernel void NV16_TO_NV16_SCALE(__global const uchar * in_y, __global uchar *in_uv, int in_uv_offset,
	__global uchar *out_y, __global uchar *out_uv, int out_uv_offset,
	const BufInfo src_info, const BufInfo dst_info)
{
	int x = get_global_id(0) << 1;
	int y = get_global_id(1);
	int x1 = x + 1;

	if (x < dst_info.left || x >= dst_info.right || y < dst_info.top || y >= dst_info.bottom) {
		int dst_idx_y = mad24(y, dst_info.stride, x);
		int dst_idx_uv = dst_idx_y + out_uv_offset;
		dst_idx_uv &= ~1;
		out_y[dst_idx_y] = 0;
		out_y[dst_idx_y + 1] = 0;
		out_uv[dst_idx_uv] = 128;
		out_uv[dst_idx_uv + 1] = 128;
		return;
	}

	int dst_width = dst_info.right - dst_info.left;
	int dst_height= dst_info.bottom - dst_info.top;
	int x_pos = x - dst_info.left;
	int x1_pos = x1 - dst_info.left;
	int y_pos = y - dst_info.top;

	float2 coordinate = {(float)src_info.width / dst_width * x_pos + src_info.left, (float)src_info.height / dst_height * y_pos + src_info.top};
	float2 coordinate2 = {(float)src_info.width / dst_width * x1_pos + src_info.left, coordinate.y};

	coordinate -= 0.5f;
	coordinate2 -= 0.5f;

	int i0 = clamp((int)floor(coordinate.x), src_info.left, src_info.right - 1);
	int j0 = clamp((int)floor(coordinate.y), src_info.top, src_info.bottom - 1);
	int i1 = clamp((int)floor(coordinate.x) + 1, src_info.left, src_info.right - 1);
	int j1 = clamp((int)floor(coordinate.y) + 1, src_info.top, src_info.bottom - 1);
	int i2 = clamp((int)floor(coordinate2.x), src_info.left, src_info.right - 1);
	int j2 = j0;
	int i3 = clamp((int)floor(coordinate2.x) + 1, src_info.left, src_info.right - 1);
	int j3 = j1;

	float a = coordinate.x - floor(coordinate.x);
	float b = coordinate.y - floor(coordinate.y); //x - floor(x)
	float c = coordinate2.x - floor(coordinate2.x);
	float d = b;

	int8 src_idx_y;
	int8 src_idx_uv;

	src_idx_y.s0 = mad24(j0, src_info.stride, i0);
	src_idx_y.s1 = mad24(j0, src_info.stride, i1);
	src_idx_y.s2 = mad24(j1, src_info.stride, i0);
	src_idx_y.s3 = mad24(j1, src_info.stride, i1);

	src_idx_y.s4 = mad24(j2, src_info.stride, i2);
	src_idx_y.s5 = mad24(j2, src_info.stride, i3);
	src_idx_y.s6 = mad24(j3, src_info.stride, i2);
	src_idx_y.s7 = mad24(j3, src_info.stride, i3);

	int dst_idx_y = mad24(y, dst_info.stride, x);
	int dst_idx_uv = dst_idx_y + out_uv_offset;
	dst_idx_uv &= ~1;

	src_idx_uv = src_idx_y;
	src_idx_uv &= ~1;
	src_idx_uv += in_uv_offset;

	uchar3 data_0;
	uchar3 data_1;
	uchar3 data_2;
	uchar3 data_3;
	uchar3 data_4;
	uchar3 data_5;
	uchar3 data_6;
	uchar3 data_7;

	data_0.x = in_y[src_idx_y.s0];
	data_1.x = in_y[src_idx_y.s1];
	data_2.x = in_y[src_idx_y.s2];
	data_3.x = in_y[src_idx_y.s3];
	data_4.x = in_y[src_idx_y.s4];
	data_5.x = in_y[src_idx_y.s5];
	data_6.x = in_y[src_idx_y.s6];
	data_7.x = in_y[src_idx_y.s7];

	data_0.y = in_uv[src_idx_uv.s0];
	data_0.z = in_uv[src_idx_uv.s0 + 1];
	data_1.y = in_uv[src_idx_uv.s1];
	data_1.z = in_uv[src_idx_uv.s1 + 1];
	data_2.y = in_uv[src_idx_uv.s2];
	data_2.z = in_uv[src_idx_uv.s2 + 1];
	data_3.y = in_uv[src_idx_uv.s3];
	data_3.z = in_uv[src_idx_uv.s3 + 1];

	data_4.y = in_uv[src_idx_uv.s4];
	data_4.z = in_uv[src_idx_uv.s4 + 1];
	data_5.y = in_uv[src_idx_uv.s5];
	data_5.z = in_uv[src_idx_uv.s5 + 1];
	data_6.y = in_uv[src_idx_uv.s6];
	data_6.z = in_uv[src_idx_uv.s6 + 1];
	data_7.y = in_uv[src_idx_uv.s7];
	data_7.z = in_uv[src_idx_uv.s7 + 1];

	float3 f_data_0 = convert_float3(data_0);
	float3 f_data_1 = convert_float3(data_1);
	float3 f_data_2 = convert_float3(data_2);
	float3 f_data_3 = convert_float3(data_3);

	float3 data_tar_f = (1 - a) * (1 - b) * f_data_0 + a * (1 - b) * f_data_1 +
			(1 - a) * b * f_data_2 + a * b * f_data_3;

	f_data_0 = convert_float3(data_4);
	f_data_1 = convert_float3(data_5);
	f_data_2 = convert_float3(data_6);
	f_data_3 = convert_float3(data_7);

	float3 data_tar_f2 = (1 - c) * (1 - d) * f_data_0 + c * (1 - d) * f_data_1 +
			(1 - c) * d * f_data_2 + c * d * f_data_3;

	uchar tar_y = convert_uchar_sat_rte(data_tar_f.x);
	uchar tar_y1 = convert_uchar_sat_rte(data_tar_f2.x);

	float3 tar_uv_f = (data_tar_f + data_tar_f2) / 2;
	uchar2 tar_uv = convert_uchar2_sat_rte(tar_uv_f.yz);

	out_y[dst_idx_y] = tar_y;
	out_y[dst_idx_y + 1] = tar_y1;
	out_uv[dst_idx_uv] = tar_uv.x;
	out_uv[dst_idx_uv + 1] = tar_uv.y;
}
__kernel void NV12_TO_NV12(__global const uchar * in_y, __global const uchar *in_uv, int in_uv_offset,
	__global uchar *out_y, __global uchar *out_uv, int out_uv_offset,
	const BufInfo src_info, const BufInfo dst_info,
	int deinterlace, int range){
	float y_range = 0.858824f;//219/255
	float uv_range = 0.878431f;//112/127.5

	int x = get_global_id(0) << 4;
	int y = get_global_id(1) << 1;

	int src_x = x + src_info.left;
	int src_y = y + src_info.top;
	src_x &= ~1;
	src_y &= ~1;

	int dst_x = x + dst_info.left;
	int dst_y = y + dst_info.top;

	int dst_y0_idx = mad24(dst_y, dst_info.stride, dst_x);
	int dst_y1_idx = mad24(dst_y+1, dst_info.stride, dst_x);
	int dst_uv_idx = mad24(dst_y >> 1, dst_info.stride, dst_x);

	int src_y0_idx;
	int src_y1_idx;
	int src_uv_idx;

	if(deinterlace){
		src_y0_idx = mad24(src_y/2, src_info.stride, src_x);
		src_y1_idx = src_y0_idx;
		src_uv_idx = mad24(src_y/4, src_info.stride, src_x);
	}else{
		src_y0_idx = mad24(src_y, src_info.stride, src_x);
		src_y1_idx = mad24(src_y+1, src_info.stride, src_x);
		src_uv_idx = mad24(src_y/2, src_info.stride, src_x);
	}

	uchar16 bytes_y0 = vload16(0, in_y + src_y0_idx);
	uchar16 bytes_y1 = vload16(0, in_y + src_y1_idx);
	uchar16 bytes_uv = vload16(0, in_uv + in_uv_offset + src_uv_idx);
	if(range){
		float16 bytes_y0_f = convert_float16(bytes_y0) * y_range + 16;
		float16 bytes_y1_f = convert_float16(bytes_y1) * y_range + 16;
		bytes_y0 = convert_uchar16_sat_rte(bytes_y0_f);
		bytes_y1 = convert_uchar16_sat_rte(bytes_y1_f);

		float16 bytes_uv_f = convert_float16(bytes_uv) - 128;
		bytes_uv = convert_uchar16_sat_rte(bytes_uv_f * uv_range + 128);
	}
	vstore16(bytes_y0, 0, out_y + dst_y0_idx);
	vstore16(bytes_y1, 0, out_y + dst_y1_idx);
	vstore16(bytes_uv, 0, out_uv + out_uv_offset + dst_uv_idx);
}
__kernel void YUYV_COPY(__global const uchar * src, __global uchar *dst,
	const BufInfo src_info, const BufInfo dst_info){
	int x = get_global_id(0) << 3;
	int y = get_global_id(1) << 1;

	int src_x = x + src_info.left;
	int src_y = y + src_info.top;
	src_x &= ~1;

	int dst_x = x + dst_info.left;
	int dst_y = y + dst_info.top;

	int dst_idx = mad24(dst_y, dst_info.stride, dst_x) << 1;
	int dst_idx2 = mad24(dst_y+1, dst_info.stride, dst_x) << 1;

	int src_idx = mad24(src_y, src_info.stride, src_x) << 1;
	int src_idx2 = mad24(src_y+1, src_info.stride, src_x) << 1;

	uchar16 bytes_y0 = vload16(0, src + src_idx);
	uchar16 bytes_y1 = vload16(0, src + src_idx2);
	vstore16(bytes_y0, 0, dst + dst_idx);
	vstore16(bytes_y1, 0, dst + dst_idx2);
}
__kernel void NV16_COPY(__global const uchar * in_y, __global uchar *in_uv, int in_uv_offset,
	__global uchar *out_y, __global uchar *out_uv, int out_uv_offset,
	const BufInfo src_info, const BufInfo dst_info)
{
	int x = get_global_id(0) << 4;
	int y = get_global_id(1) << 1;

	int src_x = x + src_info.left;
	int src_y = y + src_info.top;

	int dst_x = x + dst_info.left;
	int dst_y = y + dst_info.top;

	int dst_0_idx = mad24(dst_y, dst_info.stride, dst_x);
	int dst_1_idx = mad24(dst_y+1, dst_info.stride, dst_x);
	int src_0_idx = mad24(src_y, src_info.stride, src_x);
	int src_1_idx = mad24(src_y+1, src_info.stride, src_x);

	uchar16 bytes_y0 = vload16(0, in_y + src_0_idx);
	uchar16 bytes_y1 = vload16(0, in_y + src_1_idx);

	uchar16 bytes_uv0 = vload16(0, in_uv + in_uv_offset + src_0_idx);
	uchar16 bytes_uv1 = vload16(0, in_uv + in_uv_offset + src_1_idx);

	vstore16(bytes_y0, 0, out_y + dst_0_idx);
	vstore16(bytes_y1, 0, out_y + dst_1_idx);
	vstore16(bytes_uv0, 0, out_uv + out_uv_offset + dst_0_idx);
	vstore16(bytes_uv1, 0, out_uv + out_uv_offset + dst_1_idx);
}
__kernel void NV16_TO_NV12(__global const uchar * in_y, __global uchar *in_uv, int in_uv_offset,
	__global uchar *out_y, __global uchar *out_uv, int out_uv_offset,
	const BufInfo src_info, const BufInfo dst_info)
{
	int x = get_global_id(0) << 4;
	int y = get_global_id(1) << 1;

	int src_x = x + src_info.left;
	int src_y = y + src_info.top;

	int dst_x = x + dst_info.left;
	int dst_y = y + dst_info.top;

	int dst_0_idx = mad24(dst_y, dst_info.stride, dst_x);
	int dst_1_idx = mad24(dst_y+1, dst_info.stride, dst_x);
	int dst_uv_idx = mad24(dst_y >> 1, dst_info.stride, dst_x);

	int src_0_idx = mad24(src_y, src_info.stride, src_x);
	int src_1_idx = mad24(src_y+1, src_info.stride, src_x);

	uchar16 bytes_y0 = vload16(0, in_y + src_0_idx);
	uchar16 bytes_y1 = vload16(0, in_y + src_1_idx);

	uchar16 bytes_uv0 = vload16(0, in_uv + in_uv_offset + src_0_idx);
	uchar16 bytes_uv1 = vload16(0, in_uv + in_uv_offset + src_1_idx);
	uchar16 bytes_uv = (bytes_uv0 >> 1) + (bytes_uv1 >> 1);

	vstore16(bytes_y0, 0, out_y + dst_0_idx);
	vstore16(bytes_y1, 0, out_y + dst_1_idx);
	vstore16(bytes_uv, 0, out_uv + out_uv_offset + dst_uv_idx);
}
__kernel void YUYV_TO_NV12_SCALE(__global const uchar * in,
	__global uchar *out_y, __global uchar *out_uv, int out_uv_offset,
	const BufInfo src_info, const BufInfo dst_info)
{
	int x = get_global_id(0) << 1;
	int x1 = x + 1;
	int y = get_global_id(1);

	if (x < dst_info.left || x >= dst_info.right || y < dst_info.top || y >= dst_info.bottom) {
		int dst_idx_y = mad24(y, dst_info.stride, x);
		int dst_idx_uv = mad24((y) / 2, dst_info.stride, x);

		out_y[dst_idx_y] = 0;
		out_y[dst_idx_y + 1] = 0;
		if(!(y & 1)){
			out_uv[out_uv_offset + dst_idx_uv] = 128;
			out_uv[out_uv_offset + dst_idx_uv + 1] = 128;
		}
		return;
	}

	int dst_width = dst_info.right - dst_info.left;
	int dst_height= dst_info.bottom - dst_info.top;
	int x_pos = x - dst_info.left;
	int x1_pos = x1 - dst_info.left;
	int y_pos = y - dst_info.top;

	float2 coordinate = {(float)src_info.width / dst_width * x_pos + src_info.left, (float)src_info.height / dst_height * y_pos + src_info.top};
	float2 coordinate2 = {(float)src_info.width / dst_width * x1_pos + src_info.left, coordinate.y};

	coordinate -= 0.5f;
	coordinate2 -= 0.5f;

	int i0 = clamp((int)floor(coordinate.x), src_info.left, src_info.right - 1);
	int j0 = clamp((int)floor(coordinate.y), src_info.top, src_info.bottom - 1);
	int i1 = clamp((int)floor(coordinate.x) + 1, src_info.left, src_info.right - 1);
	int j1 = clamp((int)floor(coordinate.y) + 1, src_info.top, src_info.bottom - 1);
	int i2 = clamp((int)floor(coordinate2.x), src_info.left, src_info.right - 1);
	int j2 = j0;
	int i3 = clamp((int)floor(coordinate2.x) + 1, src_info.left, src_info.right - 1);
	int j3 = j1;

	float a = coordinate.x - floor(coordinate.x);
	float b = coordinate.y - floor(coordinate.y); //x - floor(x)
	float c = coordinate2.x - floor(coordinate2.x);
	float d = b;

	int dst_idx_y = mad24(y, dst_info.stride, x);
	int dst_idx_uv = mad24(y / 2, dst_info.stride, x);
	dst_idx_uv &= ~1;

	int src_idx_0_y = mad24(j0, src_info.stride, i0) << 1;
	int src_idx_1_y = mad24(j0, src_info.stride, i1) << 1;
	int src_idx_2_y = mad24(j1, src_info.stride, i0) << 1;
	int src_idx_3_y = mad24(j1, src_info.stride, i1) << 1;

	int src_idx_4_y = mad24(j2, src_info.stride, i2) << 1;
	int src_idx_5_y = mad24(j2, src_info.stride, i3) << 1;
	int src_idx_6_y = mad24(j3, src_info.stride, i2) << 1;
	int src_idx_7_y = mad24(j3, src_info.stride, i3) << 1;

	uchar3 data_0 = read_yuv_from_yuyv(in, src_idx_0_y);
	uchar3 data_1 = read_yuv_from_yuyv(in, src_idx_1_y);
	uchar3 data_2 = read_yuv_from_yuyv(in, src_idx_2_y);
	uchar3 data_3 = read_yuv_from_yuyv(in, src_idx_3_y);
	uchar3 data_4 = read_yuv_from_yuyv(in, src_idx_4_y);
	uchar3 data_5 = read_yuv_from_yuyv(in, src_idx_5_y);
	uchar3 data_6 = read_yuv_from_yuyv(in, src_idx_6_y);
	uchar3 data_7 = read_yuv_from_yuyv(in, src_idx_7_y);

	float3 f_data_0 = convert_float3(data_0);
	float3 f_data_1 = convert_float3(data_1);
	float3 f_data_2 = convert_float3(data_2);
	float3 f_data_3 = convert_float3(data_3);

	float3 data_tar_f = (1 - a) * (1 - b) * f_data_0 + a * (1 - b) * f_data_1 +
			(1 - a) * b * f_data_2 + a * b * f_data_3;

	f_data_0 = convert_float3(data_4);
	f_data_1 = convert_float3(data_5);
	f_data_2 = convert_float3(data_6);
	f_data_3 = convert_float3(data_7);

	float3 data_tar_f2 = (1 - c) * (1 - d) * f_data_0 + c * (1 - d) * f_data_1 +
			(1 - c) * d * f_data_2 + c * d * f_data_3;

	out_y[dst_idx_y] = convert_uchar_sat_rte(data_tar_f.x);
	out_y[dst_idx_y + 1] = convert_uchar_sat_rte(data_tar_f2.x);

	if(!(y & 1)){
		float2 tar_uv = {data_tar_f.y + data_tar_f2.y, data_tar_f.z + data_tar_f2.z};
		tar_uv = tar_uv / 2;
		out_uv[out_uv_offset + dst_idx_uv] = convert_uchar_sat_rte(tar_uv.x);
		out_uv[out_uv_offset + dst_idx_uv + 1] = convert_uchar_sat_rte(tar_uv.y);
	}
}
__kernel void NV16_TO_NV12_SCALE(__global const uchar * in_y, __global uchar *in_uv, int in_uv_offset,
	__global uchar *out_y, __global uchar *out_uv, int out_uv_offset,
	const BufInfo src_info, const BufInfo dst_info)
{
	int x = get_global_id(0) << 1;
	int y = get_global_id(1);
	int x1 = x + 1;

	if (x < dst_info.left || x >= dst_info.right || y < dst_info.top || y >= dst_info.bottom) {
		int dst_idx_y = mad24(y, dst_info.stride, x);
		int dst_idx_uv = mad24((y) / 2, dst_info.stride, x);

		out_y[dst_idx_y] = 0;
		out_y[dst_idx_y + 1] = 0;
		if(!(y & 1)){
			out_uv[out_uv_offset + dst_idx_uv] = 128;
			out_uv[out_uv_offset + dst_idx_uv + 1] = 128;
		}
		return;
	}

	int dst_width = dst_info.right - dst_info.left;
	int dst_height= dst_info.bottom - dst_info.top;
	int x_pos = x - dst_info.left;
	int x1_pos = x1 - dst_info.left;
	int y_pos = y - dst_info.top;

	float2 coordinate = {(float)src_info.width / dst_width * x_pos + src_info.left, (float)src_info.height / dst_height * y_pos + src_info.top};
	float2 coordinate2 = {(float)src_info.width / dst_width * x1_pos + src_info.left, coordinate.y};

	coordinate -= 0.5f;
	coordinate2 -= 0.5f;

	int i0 = clamp((int)floor(coordinate.x), src_info.left, src_info.right - 1);
	int j0 = clamp((int)floor(coordinate.y), src_info.top, src_info.bottom - 1);
	int i1 = clamp((int)floor(coordinate.x) + 1, src_info.left, src_info.right - 1);
	int j1 = clamp((int)floor(coordinate.y) + 1, src_info.top, src_info.bottom - 1);
	int i2 = clamp((int)floor(coordinate2.x), src_info.left, src_info.right - 1);
	int j2 = j0;
	int i3 = clamp((int)floor(coordinate2.x) + 1, src_info.left, src_info.right - 1);
	int j3 = j1;

	float a = coordinate.x - floor(coordinate.x);
	float b = coordinate.y - floor(coordinate.y); //x - floor(x)
	float c = coordinate2.x - floor(coordinate2.x);
	float d = b;

	int8 src_idx_y;
	int8 src_idx_uv;

	src_idx_y.s0 = mad24(j0, src_info.stride, i0);
	src_idx_y.s1 = mad24(j0, src_info.stride, i1);
	src_idx_y.s2 = mad24(j1, src_info.stride, i0);
	src_idx_y.s3 = mad24(j1, src_info.stride, i1);

	src_idx_y.s4 = mad24(j2, src_info.stride, i2);
	src_idx_y.s5 = mad24(j2, src_info.stride, i3);
	src_idx_y.s6 = mad24(j3, src_info.stride, i2);
	src_idx_y.s7 = mad24(j3, src_info.stride, i3);

	int dst_idx_y = mad24(y, dst_info.stride, x);
	int dst_idx_uv = mad24(y / 2, dst_info.stride, x);
	dst_idx_uv &= ~1;

	src_idx_uv = src_idx_y;
	src_idx_uv &= ~1;
	src_idx_uv += in_uv_offset;

	uchar3 data_0;
	uchar3 data_1;
	uchar3 data_2;
	uchar3 data_3;
	uchar3 data_4;
	uchar3 data_5;
	uchar3 data_6;
	uchar3 data_7;

	data_0.x = in_y[src_idx_y.s0];
	data_1.x = in_y[src_idx_y.s1];
	data_2.x = in_y[src_idx_y.s2];
	data_3.x = in_y[src_idx_y.s3];
	data_4.x = in_y[src_idx_y.s4];
	data_5.x = in_y[src_idx_y.s5];
	data_6.x = in_y[src_idx_y.s6];
	data_7.x = in_y[src_idx_y.s7];

	data_0.y = in_uv[src_idx_uv.s0];
	data_0.z = in_uv[src_idx_uv.s0 + 1];
	data_1.y = in_uv[src_idx_uv.s1];
	data_1.z = in_uv[src_idx_uv.s1 + 1];
	data_2.y = in_uv[src_idx_uv.s2];
	data_2.z = in_uv[src_idx_uv.s2 + 1];
	data_3.y = in_uv[src_idx_uv.s3];
	data_3.z = in_uv[src_idx_uv.s3 + 1];

	data_4.y = in_uv[src_idx_uv.s4];
	data_4.z = in_uv[src_idx_uv.s4 + 1];
	data_5.y = in_uv[src_idx_uv.s5];
	data_5.z = in_uv[src_idx_uv.s5 + 1];
	data_6.y = in_uv[src_idx_uv.s6];
	data_6.z = in_uv[src_idx_uv.s6 + 1];
	data_7.y = in_uv[src_idx_uv.s7];
	data_7.z = in_uv[src_idx_uv.s7 + 1];

	float3 f_data_0 = convert_float3(data_0);
	float3 f_data_1 = convert_float3(data_1);
	float3 f_data_2 = convert_float3(data_2);
	float3 f_data_3 = convert_float3(data_3);

	float3 data_tar_f = (1 - a) * (1 - b) * f_data_0 + a * (1 - b) * f_data_1 +
			(1 - a) * b * f_data_2 + a * b * f_data_3;

	f_data_0 = convert_float3(data_4);
	f_data_1 = convert_float3(data_5);
	f_data_2 = convert_float3(data_6);
	f_data_3 = convert_float3(data_7);

	float3 data_tar_f2 = (1 - c) * (1 - d) * f_data_0 + c * (1 - d) * f_data_1 +
			(1 - c) * d * f_data_2 + c * d * f_data_3;

	out_y[dst_idx_y] = convert_uchar_sat_rte(data_tar_f.x);
	out_y[dst_idx_y + 1] = convert_uchar_sat_rte(data_tar_f2.x);

	if(!(y & 1)){
		float2 tar_uv = {data_tar_f.y + data_tar_f2.y, data_tar_f.z + data_tar_f2.z};
		tar_uv = tar_uv / 2;
		out_uv[out_uv_offset + dst_idx_uv] = convert_uchar_sat_rte(tar_uv.x);
		out_uv[out_uv_offset + dst_idx_uv + 1] = convert_uchar_sat_rte(tar_uv.y);
	}
}