/**
 *  Copyright 2023-2026 NXP
 *
 * SPDX-License-Identifier: BSD-3-Clause
 *
**/
typedef struct{
	int width;//right-left
	int height;
	int left;
	int right;
	int top;
	int bottom;
	int stride;
}BufInfo;
__kernel void TEST(
	const BufInfo src_info, const BufInfo dst_info){
	;
}