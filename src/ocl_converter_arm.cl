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
__kernel void RGBA_TO_NV12(__global const uchar * src,
	__global uchar *output_y, 
	__global uchar *output_uv, int out_uv_offset,
	const BufInfo src_info, const BufInfo dst_info, int format)
{
	int x = get_global_id(0) << 2;
	int y = get_global_id(1) << 1;
	int src_x = x + src_info.left;
	int src_y = y + src_info.top;

	int dst_x = x + dst_info.left;
	int dst_y = y + dst_info.top;
	int src_idx = mad24(src_y, src_info.stride, src_x) << 2;
	int src_idx2 = mad24(src_y+1, src_info.stride, src_x) << 2;

	int dst_idx = mad24(dst_y, dst_info.stride, dst_x);
	int dst_idx2 = mad24(dst_y+1, dst_info.stride, dst_x);
	int uv_idx = mad24(dst_y/2, dst_info.stride, dst_x);

	uchar16 src_0 = vload16(0, src + src_idx);
	uchar16 src_1 = vload16(0, src + src_idx2);

	half4 rgb_src_0 = convert_half4(src_0.s0123);
	half4 rgb_src_1 = convert_half4(src_0.s4567);
	half4 rgb_src_2 = convert_half4(src_0.s89ab);
	half4 rgb_src_3 = convert_half4(src_0.scdef);

	half4 rgb_src_4 = convert_half4(src_1.s0123);
	half4 rgb_src_5 = convert_half4(src_1.s4567);
	half4 rgb_src_6 = convert_half4(src_1.s89ab);
	half4 rgb_src_7 = convert_half4(src_1.scdef);

	half4 y_param;
	half4 u_param;
	half4 v_param;
	//TODO: use more kernel function
	if(format == 0){
		y_param = (half4)(rgb_to_yuv_bt601_limited_matrix[0], rgb_to_yuv_bt601_limited_matrix[1], rgb_to_yuv_bt601_limited_matrix[2], 0.0f);
		u_param = (half4)(rgb_to_yuv_bt601_limited_matrix[3], rgb_to_yuv_bt601_limited_matrix[4], rgb_to_yuv_bt601_limited_matrix[5], 0.0f);
		v_param = (half4)(rgb_to_yuv_bt601_limited_matrix[6], rgb_to_yuv_bt601_limited_matrix[7], rgb_to_yuv_bt601_limited_matrix[8], 0.0f);
	}else if(format == 1){
		y_param = (half4)(rgb_to_yuv_bt601_full_matrix[0], rgb_to_yuv_bt601_full_matrix[1], rgb_to_yuv_bt601_full_matrix[2], 0.0f);
		u_param = (half4)(rgb_to_yuv_bt601_full_matrix[3], rgb_to_yuv_bt601_full_matrix[4], rgb_to_yuv_bt601_full_matrix[5], 0.0f);
		v_param = (half4)(rgb_to_yuv_bt601_full_matrix[6], rgb_to_yuv_bt601_full_matrix[7], rgb_to_yuv_bt601_full_matrix[8], 0.0f);
	}else if(format == 2){
		y_param = (half4)(rgb_to_yuv_bt709_limited_matrix[0], rgb_to_yuv_bt709_limited_matrix[1], rgb_to_yuv_bt709_limited_matrix[2], 0.0f);
		u_param = (half4)(rgb_to_yuv_bt709_limited_matrix[3], rgb_to_yuv_bt709_limited_matrix[4], rgb_to_yuv_bt709_limited_matrix[5], 0.0f);
		v_param = (half4)(rgb_to_yuv_bt709_limited_matrix[6], rgb_to_yuv_bt709_limited_matrix[7], rgb_to_yuv_bt709_limited_matrix[8], 0.0f);
	}else if(format == 3){
		y_param = (half4)(rgb_to_yuv_bt709_full_matrix[0], rgb_to_yuv_bt709_full_matrix[1], rgb_to_yuv_bt709_full_matrix[2], 0.0f);
		u_param = (half4)(rgb_to_yuv_bt709_full_matrix[3], rgb_to_yuv_bt709_full_matrix[4], rgb_to_yuv_bt709_full_matrix[5], 0.0f);
		v_param = (half4)(rgb_to_yuv_bt709_full_matrix[6], rgb_to_yuv_bt709_full_matrix[7], rgb_to_yuv_bt709_full_matrix[8], 0.0f);
	}

	half8 out_y;
	out_y.s0 = dot(rgb_src_0, y_param);
	out_y.s1 = dot(rgb_src_1, y_param);
	out_y.s2 = dot(rgb_src_2, y_param);
	out_y.s3 = dot(rgb_src_3, y_param);
	out_y.s4 = dot(rgb_src_4, y_param);
	out_y.s5 = dot(rgb_src_5, y_param);
	out_y.s6 = dot(rgb_src_6, y_param);
	out_y.s7 = dot(rgb_src_7, y_param);

	half4 out_uv;
	half4 rgb_uv_av0 = (half4)(rgb_src_0 + rgb_src_1 + rgb_src_4 + rgb_src_5)/4;
	half4 rgb_uv_av1 = (half4)(rgb_src_2 + rgb_src_3 + rgb_src_6 + rgb_src_7)/4;
	out_uv.x = dot(rgb_uv_av0, u_param);
	out_uv.y = dot(rgb_uv_av0, v_param);
	out_uv.z = dot(rgb_uv_av1, u_param);
	out_uv.w = dot(rgb_uv_av1, v_param);

	out_uv += 128;

	if(!(format & 1))
		out_y += 16;

	uchar8 y_data = convert_uchar8_sat_rte(out_y);
	uchar4 uv_data = convert_uchar4_sat_rte(out_uv);

	vstore4(y_data.lo, 0, output_y + dst_idx);
	vstore4(y_data.hi, 0, output_y + dst_idx2);
	vstore4(uv_data, 0, output_uv + out_uv_offset + uv_idx);
}
__kernel void NV12_TO_RGB(__global const uchar * in_y,
	__global const uchar *in_uv, int in_uv_offset,
	__global uchar *output,
	const BufInfo src_info, const BufInfo dst_info,
	int format)
{
	int x = get_global_id(0) << 4;
	int y = get_global_id(1) << 1;
	int src_x = x + src_info.left;
	int src_y = y + src_info.top;

	int dst_x = x + dst_info.left;
	int dst_y = y + dst_info.top;
	int src_y_idx = mad24(src_y, src_info.stride, src_x);
	int src_y_idx2 = mad24(src_y+1, src_info.stride, src_x);
	int src_uv_idx = mad24(src_y/2, src_info.stride, src_x);

	int dst_idx = mad24(dst_y, dst_info.stride, dst_x) * 3;
	int dst_idx2 = mad24(dst_y+1, dst_info.stride, dst_x) * 3;

	uchar16 y_src = vload16(0, in_y + src_y_idx);
	uchar16 y_src2 = vload16(0, in_y + src_y_idx2);
	uchar16 uv_src = vload16(0, in_uv + in_uv_offset + src_uv_idx);
	half16 uv_src_f = convert_half16(uv_src) - 128;

	half16 y_src_f = convert_half16(y_src);
	half16 y_src_f2 = convert_half16(y_src2);

	if(!(format & 1)){
		y_src_f -= 16;
		y_src_f2 -= 16;
	}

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

	half3 uv_temp = get_YUV_TO_RGB_temp_UV(uv_src_f.s01, u12_param, y2v1_param);
	half3 uv_temp2 = get_YUV_TO_RGB_temp_UV(uv_src_f.s23, u12_param, y2v1_param);
	half3 uv_temp3 = get_YUV_TO_RGB_temp_UV(uv_src_f.s45, u12_param, y2v1_param);
	half3 uv_temp4 = get_YUV_TO_RGB_temp_UV(uv_src_f.s67, u12_param, y2v1_param);
	half3 uv_temp5 = get_YUV_TO_RGB_temp_UV(uv_src_f.s89, u12_param, y2v1_param);
	half3 uv_temp6 = get_YUV_TO_RGB_temp_UV(uv_src_f.sab, u12_param, y2v1_param);
	half3 uv_temp7 = get_YUV_TO_RGB_temp_UV(uv_src_f.scd, u12_param, y2v1_param);
	half3 uv_temp8 = get_YUV_TO_RGB_temp_UV(uv_src_f.sef, u12_param, y2v1_param);

	half3 f_rgb_0_0 = x_param * y_src_f.s0 + uv_temp;
	half3 f_rgb_0_1 = x_param * y_src_f.s1 + uv_temp;
	half3 f_rgb_0_2 = x_param * y_src_f.s2 + uv_temp2;
	half3 f_rgb_0_3 = x_param * y_src_f.s3 + uv_temp2;
	half3 f_rgb_0_4 = x_param * y_src_f.s4 + uv_temp3;
	half3 f_rgb_0_5 = x_param * y_src_f.s5 + uv_temp3;
	half3 f_rgb_0_6 = x_param * y_src_f.s6 + uv_temp4;
	half3 f_rgb_0_7 = x_param * y_src_f.s7 + uv_temp4;

	half3 f_rgb_0_8 = x_param * y_src_f.s8 + uv_temp5;
	half3 f_rgb_0_9 = x_param * y_src_f.s9 + uv_temp5;
	half3 f_rgb_0_a = x_param * y_src_f.sa + uv_temp6;
	half3 f_rgb_0_b = x_param * y_src_f.sb + uv_temp6;
	half3 f_rgb_0_c = x_param * y_src_f.sc + uv_temp7;
	half3 f_rgb_0_d = x_param * y_src_f.sd + uv_temp7;
	half3 f_rgb_0_e = x_param * y_src_f.se + uv_temp8;
	half3 f_rgb_0_f = x_param * y_src_f.sf + uv_temp8;

	half3 f_rgb_1_0 = x_param * y_src_f2.s0 + uv_temp;
	half3 f_rgb_1_1 = x_param * y_src_f2.s1 + uv_temp;
	half3 f_rgb_1_2 = x_param * y_src_f2.s2 + uv_temp2;
	half3 f_rgb_1_3 = x_param * y_src_f2.s3 + uv_temp2;
	half3 f_rgb_1_4 = x_param * y_src_f2.s4 + uv_temp3;
	half3 f_rgb_1_5 = x_param * y_src_f2.s5 + uv_temp3;
	half3 f_rgb_1_6 = x_param * y_src_f2.s6 + uv_temp4;
	half3 f_rgb_1_7 = x_param * y_src_f2.s7 + uv_temp4;

	half3 f_rgb_1_8 = x_param * y_src_f2.s8 + uv_temp5;
	half3 f_rgb_1_9 = x_param * y_src_f2.s9 + uv_temp5;
	half3 f_rgb_1_a = x_param * y_src_f2.sa + uv_temp6;
	half3 f_rgb_1_b = x_param * y_src_f2.sb + uv_temp6;
	half3 f_rgb_1_c = x_param * y_src_f2.sc + uv_temp7;
	half3 f_rgb_1_d = x_param * y_src_f2.sd + uv_temp7;
	half3 f_rgb_1_e = x_param * y_src_f2.se + uv_temp8;
	half3 f_rgb_1_f = x_param * y_src_f2.sf + uv_temp8;

	uchar16 dst_0;
	uchar16 dst_1;
	uchar16 dst_2;

	uchar16 dst_3;
	uchar16 dst_4;
	uchar16 dst_5;
	uchar3 tmp_5_0;
	uchar3 tmp_a_0;
	uchar3 tmp_5_1;
	uchar3 tmp_a_1;

	dst_0.s012 = convert_uchar3_sat_rte(f_rgb_0_0);
	dst_0.s345 = convert_uchar3_sat_rte(f_rgb_0_1);
	dst_0.s678 = convert_uchar3_sat_rte(f_rgb_0_2);
	dst_0.s9ab = convert_uchar3_sat_rte(f_rgb_0_3);
	dst_0.scde = convert_uchar3_sat_rte(f_rgb_0_4);
	tmp_5_0 = convert_uchar3_sat_rte(f_rgb_0_5);
	dst_0.sf = tmp_5_0.x;
	dst_1.s01 = tmp_5_0.yz;
	dst_1.s234 = convert_uchar3_sat_rte(f_rgb_0_6);
	dst_1.s567 = convert_uchar3_sat_rte(f_rgb_0_7);
	dst_1.s89a = convert_uchar3_sat_rte(f_rgb_0_8);
	dst_1.sbcd = convert_uchar3_sat_rte(f_rgb_0_9);

	tmp_a_0 = convert_uchar3_sat_rte(f_rgb_0_a);
	dst_1.sef = tmp_a_0.xy;
	dst_2.s0 = tmp_a_0.z;

	dst_2.s123 = convert_uchar3_sat_rte(f_rgb_0_b);
	dst_2.s456 = convert_uchar3_sat_rte(f_rgb_0_c);
	dst_2.s789 = convert_uchar3_sat_rte(f_rgb_0_d);
	dst_2.sabc = convert_uchar3_sat_rte(f_rgb_0_e);
	dst_2.sdef = convert_uchar3_sat_rte(f_rgb_0_f);

	dst_3.s012 = convert_uchar3_sat_rte(f_rgb_1_0);
	dst_3.s345 = convert_uchar3_sat_rte(f_rgb_1_1);
	dst_3.s678 = convert_uchar3_sat_rte(f_rgb_1_2);
	dst_3.s9ab = convert_uchar3_sat_rte(f_rgb_1_3);
	dst_3.scde = convert_uchar3_sat_rte(f_rgb_1_4);
	tmp_5_1 = convert_uchar3_sat_rte(f_rgb_1_5);
	dst_3.sf = tmp_5_1.x;
	dst_4.s01 = tmp_5_1.yz;
	dst_4.s234 = convert_uchar3_sat_rte(f_rgb_1_6);
	dst_4.s567 = convert_uchar3_sat_rte(f_rgb_1_7);
	dst_4.s89a = convert_uchar3_sat_rte(f_rgb_1_8);
	dst_4.sbcd = convert_uchar3_sat_rte(f_rgb_1_9);

	tmp_a_1 = convert_uchar3_sat_rte(f_rgb_1_a);
	dst_4.sef = tmp_a_1.xy;
	dst_5.s0 = tmp_a_1.z;

	dst_5.s123 = convert_uchar3_sat_rte(f_rgb_1_b);
	dst_5.s456 = convert_uchar3_sat_rte(f_rgb_1_c);
	dst_5.s789 = convert_uchar3_sat_rte(f_rgb_1_d);
	dst_5.sabc = convert_uchar3_sat_rte(f_rgb_1_e);
	dst_5.sdef = convert_uchar3_sat_rte(f_rgb_1_f);

	vstore16(dst_0, 0,output + dst_idx);
	vstore16(dst_1, 0,output + dst_idx + 16);
	vstore16(dst_2, 0,output + dst_idx + 32);
	vstore16(dst_3, 0,output + dst_idx2);
	vstore16(dst_4, 0,output + dst_idx2 + 16);
	vstore16(dst_5, 0,output + dst_idx2 + 32);
}
__kernel void I420_TO_RGB(__global const uchar * in_y,
	__global const uchar *in_u, int in_u_offset,
	__global const uchar *in_v, int in_v_offset,
	__global uchar *output,
	const BufInfo src_info, const BufInfo dst_info, int format)
{
	int x = get_global_id(0) << 4;
	int y = get_global_id(1) << 1;
	int src_x = x + src_info.left;
	int src_y = y + src_info.top;

	int dst_x = x + dst_info.left;
	int dst_y = y + dst_info.top;
	int dst_idx = mad24(dst_y, dst_info.stride, dst_x) * 3;
	int dst_idx2 = mad24(dst_y+1, dst_info.stride, dst_x) * 3;

	int src_y_idx = mad24(src_y, src_info.stride, src_x);
	int src_y_idx2 = mad24(src_y+1, src_info.stride, src_x);
	int src_uv_idx = mad24(src_y >> 1, src_info.stride >> 1, src_x >> 1);

	uchar16 y_src;
	uchar16 y_src2;
	y_src = vload16(0, in_y + src_y_idx);
	y_src2 = vload16(0, in_y + src_y_idx2);
	uchar8 u_src = vload8(0, in_u + in_u_offset + src_uv_idx);
	uchar8 v_src = vload8(0, in_v + in_v_offset + src_uv_idx);

	uchar16 uv_src;
	uv_src.even = u_src;
	uv_src.odd = v_src;
	half16 uv_src_f = convert_half16(uv_src) - 128;

	half16 y_src_f = convert_half16(y_src);
	half16 y_src_f2 = convert_half16(y_src2);

	if(!(format & 1)){
		y_src_f -= 16;
		y_src_f2 -= 16;
	}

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

	half3 uv_temp = get_YUV_TO_RGB_temp_UV(uv_src_f.s01, u12_param, y2v1_param);
	half3 uv_temp2 = get_YUV_TO_RGB_temp_UV(uv_src_f.s23, u12_param, y2v1_param);
	half3 uv_temp3 = get_YUV_TO_RGB_temp_UV(uv_src_f.s45, u12_param, y2v1_param);
	half3 uv_temp4 = get_YUV_TO_RGB_temp_UV(uv_src_f.s67, u12_param, y2v1_param);
	half3 uv_temp5 = get_YUV_TO_RGB_temp_UV(uv_src_f.s89, u12_param, y2v1_param);
	half3 uv_temp6 = get_YUV_TO_RGB_temp_UV(uv_src_f.sab, u12_param, y2v1_param);
	half3 uv_temp7 = get_YUV_TO_RGB_temp_UV(uv_src_f.scd, u12_param, y2v1_param);
	half3 uv_temp8 = get_YUV_TO_RGB_temp_UV(uv_src_f.sef, u12_param, y2v1_param);

	half3 f_rgb_0_0 = x_param * y_src_f.s0 + uv_temp;
	half3 f_rgb_0_1 = x_param * y_src_f.s1 + uv_temp;
	half3 f_rgb_0_2 = x_param * y_src_f.s2 + uv_temp2;
	half3 f_rgb_0_3 = x_param * y_src_f.s3 + uv_temp2;
	half3 f_rgb_0_4 = x_param * y_src_f.s4 + uv_temp3;
	half3 f_rgb_0_5 = x_param * y_src_f.s5 + uv_temp3;
	half3 f_rgb_0_6 = x_param * y_src_f.s6 + uv_temp4;
	half3 f_rgb_0_7 = x_param * y_src_f.s7 + uv_temp4;
	half3 f_rgb_0_8 = x_param * y_src_f.s8 + uv_temp5;
	half3 f_rgb_0_9 = x_param * y_src_f.s9 + uv_temp5;
	half3 f_rgb_0_a = x_param * y_src_f.sa + uv_temp6;
	half3 f_rgb_0_b = x_param * y_src_f.sb + uv_temp6;
	half3 f_rgb_0_c = x_param * y_src_f.sc + uv_temp7;
	half3 f_rgb_0_d = x_param * y_src_f.sd + uv_temp7;
	half3 f_rgb_0_e = x_param * y_src_f.se + uv_temp8;
	half3 f_rgb_0_f = x_param * y_src_f.sf + uv_temp8;

	half3 f_rgb_1_0 = x_param * y_src_f2.s0 + uv_temp;
	half3 f_rgb_1_1 = x_param * y_src_f2.s1 + uv_temp;
	half3 f_rgb_1_2 = x_param * y_src_f2.s2 + uv_temp2;
	half3 f_rgb_1_3 = x_param * y_src_f2.s3 + uv_temp2;
	half3 f_rgb_1_4 = x_param * y_src_f2.s4 + uv_temp3;
	half3 f_rgb_1_5 = x_param * y_src_f2.s5 + uv_temp3;
	half3 f_rgb_1_6 = x_param * y_src_f2.s6 + uv_temp4;
	half3 f_rgb_1_7 = x_param * y_src_f2.s7 + uv_temp4;
	half3 f_rgb_1_8 = x_param * y_src_f2.s8 + uv_temp5;
	half3 f_rgb_1_9 = x_param * y_src_f2.s9 + uv_temp5;
	half3 f_rgb_1_a = x_param * y_src_f2.sa + uv_temp6;
	half3 f_rgb_1_b = x_param * y_src_f2.sb + uv_temp6;
	half3 f_rgb_1_c = x_param * y_src_f2.sc + uv_temp7;
	half3 f_rgb_1_d = x_param * y_src_f2.sd + uv_temp7;
	half3 f_rgb_1_e = x_param * y_src_f2.se + uv_temp8;
	half3 f_rgb_1_f = x_param * y_src_f2.sf + uv_temp8;

	uchar16 dst_0;
	uchar16 dst_1;
	uchar16 dst_2;
	uchar16 dst_3;
	uchar16 dst_4;
	uchar16 dst_5;
	uchar3 tmp_5_0;
	uchar3 tmp_a_0;
	uchar3 tmp_5_1;
	uchar3 tmp_a_1;

	dst_0.s012 = convert_uchar3_sat_rte(f_rgb_0_0);
	dst_0.s345 = convert_uchar3_sat_rte(f_rgb_0_1);
	dst_0.s678 = convert_uchar3_sat_rte(f_rgb_0_2);
	dst_0.s9ab = convert_uchar3_sat_rte(f_rgb_0_3);
	dst_0.scde = convert_uchar3_sat_rte(f_rgb_0_4);
	tmp_5_0 = convert_uchar3_sat_rte(f_rgb_0_5);
	dst_0.sf = tmp_5_0.x;
	dst_1.s01 = tmp_5_0.yz;
	dst_1.s234 = convert_uchar3_sat_rte(f_rgb_0_6);
	dst_1.s567 = convert_uchar3_sat_rte(f_rgb_0_7);
	dst_1.s89a = convert_uchar3_sat_rte(f_rgb_0_8);
	dst_1.sbcd = convert_uchar3_sat_rte(f_rgb_0_9);
	tmp_a_0 = convert_uchar3_sat_rte(f_rgb_0_a);
	dst_1.sef = tmp_a_0.xy;
	dst_2.s0 = tmp_a_0.z;
	dst_2.s123 = convert_uchar3_sat_rte(f_rgb_0_b);
	dst_2.s456 = convert_uchar3_sat_rte(f_rgb_0_c);
	dst_2.s789 = convert_uchar3_sat_rte(f_rgb_0_d);
	dst_2.sabc = convert_uchar3_sat_rte(f_rgb_0_e);
	dst_2.sdef = convert_uchar3_sat_rte(f_rgb_0_f);

	dst_3.s012 = convert_uchar3_sat_rte(f_rgb_1_0);
	dst_3.s345 = convert_uchar3_sat_rte(f_rgb_1_1);
	dst_3.s678 = convert_uchar3_sat_rte(f_rgb_1_2);
	dst_3.s9ab = convert_uchar3_sat_rte(f_rgb_1_3);
	dst_3.scde = convert_uchar3_sat_rte(f_rgb_1_4);
	tmp_5_1 = convert_uchar3_sat_rte(f_rgb_1_5);
	dst_3.sf = tmp_5_1.x;
	dst_4.s01 = tmp_5_1.yz;
	dst_4.s234 = convert_uchar3_sat_rte(f_rgb_1_6);
	dst_4.s567 = convert_uchar3_sat_rte(f_rgb_1_7);
	dst_4.s89a = convert_uchar3_sat_rte(f_rgb_1_8);
	dst_4.sbcd = convert_uchar3_sat_rte(f_rgb_1_9);
	tmp_a_1 = convert_uchar3_sat_rte(f_rgb_1_a);
	dst_4.sef = tmp_a_1.xy;
	dst_5.s0 = tmp_a_1.z;
	dst_5.s123 = convert_uchar3_sat_rte(f_rgb_1_b);
	dst_5.s456 = convert_uchar3_sat_rte(f_rgb_1_c);
	dst_5.s789 = convert_uchar3_sat_rte(f_rgb_1_d);
	dst_5.sabc = convert_uchar3_sat_rte(f_rgb_1_e);
	dst_5.sdef = convert_uchar3_sat_rte(f_rgb_1_f);

	vstore16(dst_0, 0,output + dst_idx);
	vstore16(dst_1, 0,output + dst_idx + 16);
	vstore16(dst_2, 0,output + dst_idx + 32);
	vstore16(dst_3, 0,output + dst_idx2);
	vstore16(dst_4, 0,output + dst_idx2 + 16);
	vstore16(dst_5, 0,output + dst_idx2 + 32);
}
__kernel void YUYV_TO_RGB(__global const uchar * in_y,
	 __global uchar *output,
	const BufInfo src_info, const BufInfo dst_info, int format)
{
	int x = get_global_id(0) << 3;
	int y = get_global_id(1) << 1;
	int src_x = x + src_info.left;
	int src_y = y + src_info.top;

	int dst_x = x + dst_info.left;
	int dst_y = y + dst_info.top;
	int dst_idx = mad24(dst_y, dst_info.stride, dst_x) * 3;
	int dst_idx2 = mad24(dst_y+1, dst_info.stride, dst_x) * 3;

	int src_idx = mad24(src_y, src_info.stride, src_x) << 1;
	int src_idx2 = mad24(src_y+1, src_info.stride, src_x) << 1;

	uchar16 src = vload16(0, in_y + src_idx);
	uchar16 src2 = vload16(0, in_y + src_idx2);

	half8 f_uv_src_0 = convert_half8(src.odd) - 128;
	half8 f_uv_src_1 = convert_half8(src2.odd) - 128;

	half8 f_y_src_0 = convert_half8(src.even);
	half8 f_y_src_1 = convert_half8(src2.even);

	if(!(format & 1)){
		f_y_src_0 -= 16;
		f_y_src_1 -= 16;
	}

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

	half3 uv_temp = get_YUV_TO_RGB_temp_UV(f_uv_src_0.s01, u12_param, y2v1_param);
	half3 uv_temp2 = get_YUV_TO_RGB_temp_UV(f_uv_src_0.s23, u12_param, y2v1_param);
	half3 uv_temp3 = get_YUV_TO_RGB_temp_UV(f_uv_src_0.s45, u12_param, y2v1_param);
	half3 uv_temp4 = get_YUV_TO_RGB_temp_UV(f_uv_src_0.s67, u12_param, y2v1_param);

	half3 uv_temp5 = get_YUV_TO_RGB_temp_UV(f_uv_src_1.s01, u12_param, y2v1_param);
	half3 uv_temp6 = get_YUV_TO_RGB_temp_UV(f_uv_src_1.s23, u12_param, y2v1_param);
	half3 uv_temp7 = get_YUV_TO_RGB_temp_UV(f_uv_src_1.s45, u12_param, y2v1_param);
	half3 uv_temp8 = get_YUV_TO_RGB_temp_UV(f_uv_src_1.s67, u12_param, y2v1_param);

	half3 f_rgb_0_0 = x_param * f_y_src_0.s0 + uv_temp;
	half3 f_rgb_0_1 = x_param * f_y_src_0.s1 + uv_temp;
	half3 f_rgb_0_2 = x_param * f_y_src_0.s2 + uv_temp2;
	half3 f_rgb_0_3 = x_param * f_y_src_0.s3 + uv_temp2;
	half3 f_rgb_0_4 = x_param * f_y_src_0.s4 + uv_temp3;
	half3 f_rgb_0_5 = x_param * f_y_src_0.s5 + uv_temp3;
	half3 f_rgb_0_6 = x_param * f_y_src_0.s6 + uv_temp4;
	half3 f_rgb_0_7 = x_param * f_y_src_0.s7 + uv_temp4;

	half3 f_rgb_1_0 = x_param * f_y_src_1.s0 + uv_temp5;
	half3 f_rgb_1_1 = x_param * f_y_src_1.s1 + uv_temp5;
	half3 f_rgb_1_2 = x_param * f_y_src_1.s2 + uv_temp6;
	half3 f_rgb_1_3 = x_param * f_y_src_1.s3 + uv_temp6;
	half3 f_rgb_1_4 = x_param * f_y_src_1.s4 + uv_temp7;
	half3 f_rgb_1_5 = x_param * f_y_src_1.s5 + uv_temp7;
	half3 f_rgb_1_6 = x_param * f_y_src_1.s6 + uv_temp8;
	half3 f_rgb_1_7 = x_param * f_y_src_1.s7 + uv_temp8;

	uchar16 dst0_0;
	uchar8 dst0_1;

	uchar16 dst1_0;
	uchar8 dst1_1;

	dst0_0.s012 = convert_uchar3_sat_rte(f_rgb_0_0);
	dst0_0.s345 = convert_uchar3_sat_rte(f_rgb_0_1);
	dst0_0.s678 = convert_uchar3_sat_rte(f_rgb_0_2);
	dst0_0.s9ab = convert_uchar3_sat_rte(f_rgb_0_3);
	dst0_0.scde = convert_uchar3_sat_rte(f_rgb_0_4);
	uchar3 dst_0_tmp_5 = convert_uchar3_sat_rte(f_rgb_0_5);
	dst0_0.sf = dst_0_tmp_5.x;
	dst0_1.s01 = dst_0_tmp_5.yz;
	dst0_1.s234 = convert_uchar3_sat_rte(f_rgb_0_6);
	dst0_1.s567 = convert_uchar3_sat_rte(f_rgb_0_7);

	dst1_0.s012 = convert_uchar3_sat_rte(f_rgb_1_0);
	dst1_0.s345 = convert_uchar3_sat_rte(f_rgb_1_1);
	dst1_0.s678 = convert_uchar3_sat_rte(f_rgb_1_2);
	dst1_0.s9ab = convert_uchar3_sat_rte(f_rgb_1_3);
	dst1_0.scde = convert_uchar3_sat_rte(f_rgb_1_4);
	uchar3 dst_1_tmp_5 = convert_uchar3_sat_rte(f_rgb_1_5);
	dst1_0.sf = dst_1_tmp_5.x;
	dst1_1.s01 = dst_1_tmp_5.yz;
	dst1_1.s234 = convert_uchar3_sat_rte(f_rgb_1_6);
	dst1_1.s567 = convert_uchar3_sat_rte(f_rgb_1_7);

	vstore16(dst0_0, 0, output + dst_idx);
	vstore8(dst0_1, 0, output + dst_idx + 16);

	vstore16(dst1_0, 0, output + dst_idx2);
	vstore8(dst1_1, 0, output + dst_idx2 + 16);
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
__kernel void BGR_TO_NV12(__global const uchar * src,
	__global uchar *output_y, 
	__global uchar *output_uv, int out_uv_offset,
	const BufInfo src_info, const BufInfo dst_info, int format)
{
	int x = get_global_id(0) << 2;
	int y = get_global_id(1) << 1;
	int src_x = x + src_info.left;
	int src_y = y + src_info.top;

	int dst_x = x + dst_info.left;
	int dst_y = y + dst_info.top;
	int src_idx = mad24(src_y, src_info.stride, src_x) * 3;
	int src_idx2 = mad24(src_y+1, src_info.stride, src_x) * 3;

	int dst_idx = mad24(dst_y, dst_info.stride, dst_x);
	int dst_idx2 = mad24(dst_y+1, dst_info.stride, dst_x);
	int uv_idx = mad24(dst_y/2, dst_info.stride, dst_x);

	uchar16 src_0;
	src_0.s01234567 = vload8(0, src + src_idx);
	src_0.s89ab = vload4(0, src + src_idx + 8);

	uchar16 src_1;
	src_1.s01234567 = vload8(0, src + src_idx2);
	src_1.s89ab = vload4(0, src + src_idx2 + 8);

	half4 rgb_src_0 = convert_half4(src_0.s0123);
	half4 rgb_src_1 = convert_half4(src_0.s3456);
	half4 rgb_src_2 = convert_half4(src_0.s6789);
	half4 rgb_src_3 = convert_half4(src_0.s9abc);

	half4 rgb_src_4 = convert_half4(src_1.s0123);
	half4 rgb_src_5 = convert_half4(src_1.s3456);
	half4 rgb_src_6 = convert_half4(src_1.s6789);
	half4 rgb_src_7 = convert_half4(src_1.s9abc);

	half4 y_param;
	half4 u_param;
	half4 v_param;
	//TODO: use more kernel function
	if(format == 0){
		y_param = (half4)(rgb_to_yuv_bt601_limited_matrix[2], rgb_to_yuv_bt601_limited_matrix[1], rgb_to_yuv_bt601_limited_matrix[0], 0.0f);
		u_param = (half4)(rgb_to_yuv_bt601_limited_matrix[5], rgb_to_yuv_bt601_limited_matrix[4], rgb_to_yuv_bt601_limited_matrix[3], 0.0f);
		v_param = (half4)(rgb_to_yuv_bt601_limited_matrix[8], rgb_to_yuv_bt601_limited_matrix[7], rgb_to_yuv_bt601_limited_matrix[6], 0.0f);
	}else if(format == 1){
		y_param = (half4)(rgb_to_yuv_bt601_full_matrix[2], rgb_to_yuv_bt601_full_matrix[1], rgb_to_yuv_bt601_full_matrix[0], 0.0f);
		u_param = (half4)(rgb_to_yuv_bt601_full_matrix[5], rgb_to_yuv_bt601_full_matrix[4], rgb_to_yuv_bt601_full_matrix[3], 0.0f);
		v_param = (half4)(rgb_to_yuv_bt601_full_matrix[8], rgb_to_yuv_bt601_full_matrix[7], rgb_to_yuv_bt601_full_matrix[6], 0.0f);
	}else if(format == 2){
		y_param = (half4)(rgb_to_yuv_bt709_limited_matrix[2], rgb_to_yuv_bt709_limited_matrix[1], rgb_to_yuv_bt709_limited_matrix[0], 0.0f);
		u_param = (half4)(rgb_to_yuv_bt709_limited_matrix[5], rgb_to_yuv_bt709_limited_matrix[4], rgb_to_yuv_bt709_limited_matrix[3], 0.0f);
		v_param = (half4)(rgb_to_yuv_bt709_limited_matrix[8], rgb_to_yuv_bt709_limited_matrix[7], rgb_to_yuv_bt709_limited_matrix[6], 0.0f);
	}else if(format == 3){
		y_param = (half4)(rgb_to_yuv_bt709_full_matrix[2], rgb_to_yuv_bt709_full_matrix[1], rgb_to_yuv_bt709_full_matrix[0], 0.0f);
		u_param = (half4)(rgb_to_yuv_bt709_full_matrix[5], rgb_to_yuv_bt709_full_matrix[4], rgb_to_yuv_bt709_full_matrix[3], 0.0f);
		v_param = (half4)(rgb_to_yuv_bt709_full_matrix[8], rgb_to_yuv_bt709_full_matrix[7], rgb_to_yuv_bt709_full_matrix[6], 0.0f);
	}

	half8 out_y;
	out_y.s0 = dot(rgb_src_0, y_param);
	out_y.s1 = dot(rgb_src_1, y_param);
	out_y.s2 = dot(rgb_src_2, y_param);
	out_y.s3 = dot(rgb_src_3, y_param);
	out_y.s4 = dot(rgb_src_4, y_param);
	out_y.s5 = dot(rgb_src_5, y_param);
	out_y.s6 = dot(rgb_src_6, y_param);
	out_y.s7 = dot(rgb_src_7, y_param);

	half4 out_uv;
	half4 rgb_uv_av0 = (half4)(rgb_src_0 + rgb_src_1 + rgb_src_4 + rgb_src_5)/4;
	half4 rgb_uv_av1 = (half4)(rgb_src_2 + rgb_src_3 + rgb_src_6 + rgb_src_7)/4;
	out_uv.x = dot(rgb_uv_av0, u_param);
	out_uv.y = dot(rgb_uv_av0, v_param);
	out_uv.z = dot(rgb_uv_av1, u_param);
	out_uv.w = dot(rgb_uv_av1, v_param);

	out_uv += 128;

	if(!(format & 1))
		out_y += 16;

	uchar8 y_data = convert_uchar8_sat_rte(out_y);
	uchar4 uv_data = convert_uchar4_sat_rte(out_uv);

	vstore4(y_data.lo, 0, output_y + dst_idx);
	vstore4(y_data.hi, 0, output_y + dst_idx2);
	vstore4(uv_data, 0, output_uv + out_uv_offset + uv_idx);
}
__kernel void NV12_TO_RGB_SCALE(__global const uchar * src_y,
	__global const uchar * src_uv, int src_uv_offset,
	__global uchar *dst_y,
	const BufInfo src_info, const BufInfo dst_info, int format)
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

	int src_idx_0_y = mad24(j0, src_info.stride, i0);
	int src_idx_0_uv = mad24(j0/2, src_info.stride, i0);
	int src_idx_1_y = mad24(j0, src_info.stride, i1);
	int src_idx_1_uv = mad24(j0/2, src_info.stride, i1);
	int src_idx_2_y = mad24(j1, src_info.stride, i0);
	int src_idx_2_uv = mad24(j1/2, src_info.stride, i0);
	int src_idx_3_y = mad24(j1, src_info.stride, i1);
	int src_idx_3_uv = mad24(j1/2, src_info.stride, i1);

	if(src_idx_0_uv & 1)
		src_idx_0_uv --;
	if(src_idx_1_uv & 1)
		src_idx_1_uv --;
	if(src_idx_2_uv & 1)
		src_idx_2_uv --;
	if(src_idx_3_uv & 1)
		src_idx_3_uv --;

	uchar3 data_0;
	uchar3 data_1;
	uchar3 data_2;
	uchar3 data_3;

	data_0.x = src_y[src_idx_0_y];
	data_1.x = src_y[src_idx_1_y];
	data_2.x = src_y[src_idx_2_y];
	data_3.x = src_y[src_idx_3_y];

	data_0.yz = vload2(0, src_uv + src_uv_offset + src_idx_0_uv);
	data_1.yz = vload2(0, src_uv + src_uv_offset + src_idx_1_uv);
	data_2.yz = vload2(0, src_uv + src_uv_offset + src_idx_2_uv);
	data_3.yz = vload2(0, src_uv + src_uv_offset + src_idx_3_uv);

	uchar3 dst_bytes = get_scale_data_from_4_coordinates(data_0, data_1, data_2, data_3, format, a, b);
	int dst_idx = mad24(y + dst_info.top, dst_info.stride, x + dst_info.left) * 3;
	vstore3(dst_bytes, 0, dst_y + dst_idx);
}
__kernel void I420_TO_RGB_SCALE(__global const uchar * src_y,
	__global const uchar *src_u, int in_u_offset,
	__global const uchar *src_v, int in_v_offset,
	__global uchar *dst,
	const BufInfo src_info, const BufInfo dst_info, int format)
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

	int src_idx_0_y = mad24(j0, src_info.stride, i0);
	int src_idx_0_uv = mad24(j0/2, src_info.stride/2, i0/2);
	int src_idx_1_y = mad24(j0, src_info.stride, i1);
	int src_idx_1_uv = mad24(j0/2, src_info.stride/2, i1/2);
	int src_idx_2_y = mad24(j1, src_info.stride, i0);
	int src_idx_2_uv = mad24(j1/2, src_info.stride/2, i0/2);
	int src_idx_3_y = mad24(j1, src_info.stride, i1);
	int src_idx_3_uv = mad24(j1/2, src_info.stride/2, i1/2);

	uchar3 data_0;
	data_0.x = src_y[src_idx_0_y];
	data_0.y = src_u[in_u_offset + src_idx_0_uv];
	data_0.z = src_v[in_v_offset + src_idx_0_uv];

	uchar3 data_1;
	data_1.x = src_y[src_idx_1_y];
	data_1.y = src_u[in_u_offset + src_idx_1_uv];
	data_1.z = src_v[in_v_offset + src_idx_1_uv];

	uchar3 data_2;
	data_2.x = src_y[src_idx_2_y];
	data_2.y = src_u[in_u_offset + src_idx_2_uv];
	data_2.z = src_v[in_v_offset + src_idx_2_uv];

	uchar3 data_3;
	data_3.x = src_y[src_idx_3_y];
	data_3.y = src_u[in_u_offset + src_idx_3_uv];
	data_3.z = src_v[in_v_offset + src_idx_3_uv];

	uchar3 dst_bytes = get_scale_data_from_4_coordinates(data_0, data_1, data_2, data_3, format, a, b);
	int dst_idx = mad24(y + dst_info.top, dst_info.stride, x + dst_info.left) * 3;
	vstore3(dst_bytes, 0, dst + dst_idx);
}
__kernel void YUYV_TO_RGB_SCALE(__global const uchar * src,
	__global uchar *dst_y,
	const BufInfo src_info, const BufInfo dst_info, int format)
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

	int src_idx_0_y = mad24(j0, src_info.stride, i0) << 1;
	int src_idx_1_y = mad24(j0, src_info.stride, i1) << 1;
	int src_idx_2_y = mad24(j1, src_info.stride, i0) << 1;
	int src_idx_3_y = mad24(j1, src_info.stride, i1) << 1;

	uchar3 data_0 = read_yuv_from_yuyv(src, src_idx_0_y);
	uchar3 data_1 = read_yuv_from_yuyv(src, src_idx_1_y);
	uchar3 data_2 = read_yuv_from_yuyv(src, src_idx_2_y);
	uchar3 data_3 = read_yuv_from_yuyv(src, src_idx_3_y);

	uchar3 dst_bytes = get_scale_data_from_4_coordinates(data_0, data_1, data_2, data_3, format, a, b);
	int dst_idx = mad24(y + dst_info.top, dst_info.stride, x + dst_info.left) * 3;
	vstore3(dst_bytes, 0, dst_y + dst_idx);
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
