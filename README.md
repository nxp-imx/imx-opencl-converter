# libimxoclconvert

`libimxoclconvert` is an NXP i.MX video buffer format conversion library that
uses OpenCL to run pixel-format conversions on i.MX GPUs. It converts video
buffers between RGB and YUV formats with color space conversion (CSC),
downscaling, rotation/flip, and warp/dewarp support. Both CPU virtual buffers
and physical/DMA buffers are supported as input and output.

The public API is defined in [`ghdr/imx_opencl_converter.h`](ghdr/imx_opencl_converter.h).

## Features

- **Color space conversion (CSC):** all generic 8-bit RGB/YUV input formats to
  all output formats, with configurable color space (BT.601 525-line /
  BT.601 625-line / BT.709 / BT.2020) and range (limited / full) on both input
  and output.
- **Downscale:** conversion combined with cropping and downscaling.
- **Rotation and flip:** 0/90/180/270 degree rotation plus horizontal/vertical
  flip, applied before CSC and scaling.
- **Tiled formats (CSC only):** `NV12_TILED` to `NV12` (including deinterlace and
  full-to-limited range), and `NV15_TILED` to `NV12`.
- **Warp / dewarp:** ARM (Mali) backend only.
- **DMA buffer allocator:** helper API for allocating cached/uncached DMA-buf
  memory.

> Note: width and height should be aligned to 4 bytes when converting from
> RGBA32 to NV12, or from NV12/YUYV to RGB24.

## Supported formats

Query the exact list at runtime with `OCL_QuerySupportFormat()`. The format
enum (`OCL_PIXEL_FORMAT`) includes:

- **RGB:** RGBA8888, RGBX8888, BGRA8888, BGRX8888, XRGB8888,
  XBGR8888, ABGR8888, RGB888, BGR888, RGB565, SBGGR10, RGBP888.
- **YUV:** I420, YV12, NV12, NV12_TILED, NV21, NV15, NV15_TILED, I422, I444,
  YUYV, UYVY, VYUY, NV16, NV61, P010.

## GPU backends

Two GPU backends are selected at compile time by header probing / build flags:

- **VIV (Vivante, i.MX8):** `-DOCL_VENDOR_VIV -DCL_TARGET_OPENCL_VERSION=300`,
  chosen when `CL/cl_ext_viv.h` exists.
- **ARM (Mali):** `-DOCL_VENDOR_ARM -DCL_TARGET_OPENCL_VERSION=120`, the
  fallback. Warp/dewarp paths are ARM-only.

## API overview

| Function | Purpose |
| -------- | ------- |
| `OCL_QueryVersion()` | Get the library version string. |
| `OCL_QuerySupportFormat()` | Query supported input/output pixel formats for a port. |
| `OCL_QuerySupportWarpMap()` | Query supported input/output format groups for warp. |
| `OCL_CheckConversion()` | Check whether a specific conversion (CSC / warp) is supported. |
| `OCL_QueryAlignmentInfo()` | Query width/height/size alignment requirements. |
| `OCL_Open()` / `OCL_Close()` | Create / destroy a conversion instance (OpenCL context, queue, program). |
| `OCL_SetParam()` / `OCL_GetParam()` | Set / get conversion parameters (input/output format, warp param, run time, etc.). |
| `OCL_Convert()` | Perform the conversion from a source buffer to a destination buffer. |
| `OCL_Allocator_Open()` / `Alloc` / `Mmap` / `Munmap` / `Free` / `Close` | DMA-buf memory allocator helpers. |

### Typical usage flow

1. `OCL_Open(flag, &handle)` — create a conversion instance.
2. `OCL_SetParam(handle, OCL_PARAM_INDEX_INPUT_FORMAT, &in_fmt)` and
   `OCL_SetParam(handle, OCL_PARAM_INDEX_OUTPUT_FORMAT, &out_fmt)` — configure
   the input/output `OCL_FORMAT` (must be set before converting).
3. `OCL_Convert(handle, &in_buf, &out_buf)` — run the conversion. It may be
   called repeatedly while the formats stay the same; call `OCL_SetParam()`
   again whenever any `OCL_FORMAT` field changes.
4. `OCL_Close(handle)` — release the instance.

Buffers are described by `OCL_BUFFER` (memory type + up to `OCL_MAX_PLANE_NUM`
planes). Memory types are CPU virtual (`OCL_MEM_TYPE_CPU`), physical
(`OCL_MEM_TYPE_GPU`), or DMA-buf fd (`OCL_MEM_TYPE_DEVICE`).

## Build

Two independent build systems are maintained:

- **Meson (Yocto/Linux):** requires Meson >= 0.48. Run
  `meson setup build && ninja -C build` from the repo root.
- **Android (`src/Android.mk`):** built in-tree under AOSP, not standalone.

## Implementation note

The OpenCL kernels are generated as C strings at runtime (assembled in
`src/ocl_kernel_info.c`) based on the input/output format pair, then compiled
with `clCreateProgramWithSource` and cached to disk as a built binary for later
reuse. The static `.cl` files in the tree are largely stubs.

## Testing

The internal test utility `ocl_converter_test` and its usage (options `-v`,
`-b`, folder layout, etc.) are documented in [TESTING.md](TESTING.md). It is for
NXP internal validation only and runs on target hardware.

## License

Copyright NXP. SPDX-License-Identifier: BSD-3-Clause. See [COPYING](COPYING).
