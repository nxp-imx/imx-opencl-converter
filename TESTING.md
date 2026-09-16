# ocl_converter_test

> **Internal use only.** `src/ocl_converter_test.c` is an internal test utility
> for the `libimxoclconvert` library. It is not part of the shipping product and
> is intended for NXP internal validation. It requires a real GPU, a DMA heap,
> and reference `.yuv` files, so it can only run on target hardware, not on a
> normal development host.

## Test folder variables

`ocl_converter_test.c` defines three global path variables. For each test case
in `test_param_table`, the test builds a full file path by concatenating the
case's file name onto these folders. The values are platform-specific: Android
builds (`__ANDROID__`) use `/sdcard/...`, other Linux builds use `/tmp/...`.

| Variable | Purpose | Android default | Linux default |
| -------- | ------- | --------------- | ------------- |
| `g_input_folder` | Directory of input source files (the YUV/RGB images to convert) | `/sdcard/opencl_test_in/` | `/tmp/opencl_test_in/` |
| `g_output_folder` | Directory where converted output files are written | `/sdcard/opencl_test_out/` | `/tmp/opencl_test_out/` |
| `g_ref_folder` | Directory of reference (golden) files used to verify output | `/sdcard/opencl_test_ref/` | `/root/nfs/opencl_test_ref/` |

### `g_input_folder`
- Directory holding the test input images.
- At runtime the input path is `g_input_folder + test_param_table[index].input_name`.
- When a warp case is enabled, the warp input file (`g_warp_file_name`) is also
  read from this folder.

### `g_output_folder`
- Directory where conversion results are written.
- The output path is `g_output_folder + output_name`.
- Make sure this directory exists and is writable before running.

### `g_ref_folder`
- Directory of reference (golden) files, used to compare the actual output
  against the expected result byte-by-byte (tolerance is +-2 per byte).
- The reference file shares the same name as the output file, i.e. the compared
  file is `g_ref_folder + output_name`.
- The verification is fault-tolerant:
  - If `g_ref_folder` does not exist, the comparison is silently skipped.
  - If the specific reference file is missing, that case's comparison is skipped.
- On Linux the default points to `/root/nfs/opencl_test_ref/` because reference
  files can be large and consume too much space under `/tmp`; they are placed on
  an NFS mount that the user must mount manually.

## Running the test

```
ocl_converter_test [options]
```

Command-line options are parsed with `getopt` (`i:s:o:d:w:g:t:m:n:x:y:z:b:v:r:c:h`).
The program requires at least 2 options (`argc >= 3`); otherwise it prints the
usage message and exits. The two most commonly used options are `-v` and `-b`.

### `-v <index>` : pre-built test case index

> **Note:** `test_param_table` is for NXP internal use only. Its cases, file
> names, and expected reference data are internal validation assets and are not
> part of the shipping product.

- Selects a single pre-built case from `test_param_table` by its index.
- Valid range is `0` to `total_case - 1` (currently 200+ built-in cases,
  computed dynamically via `sizeof(test_param_table)/sizeof(test_param)`).
- If the given index is within `total_case`, only that one case runs via
  `run_test(index)`.
- If `-v` is omitted, `index` stays at its initial value `-1` and `run_test(-1)`
  is called, which is an invalid index (likely an error or no-op). To run **all**
  cases sequentially, pass an index >= `total_case` (e.g. `-v 1000`).
- Each pre-built case already defines its input/output file names, formats, and
  dimensions, so `-v` is the quickest way to run a known scenario. Input, output,
  and reference files are resolved from `g_input_folder`, `g_output_folder`, and
  `g_ref_folder` respectively.

Examples:
```
# Run only pre-built case 5
ocl_converter_test -v 5 -b 1

# Run all pre-built cases with DMA buffer (note: -b must come before -v)
ocl_converter_test -b 1 -v 1000
```

### `-b <buffer type>` : buffer memory type

- Selects the buffer allocation type used for input/output buffers.
- `0` : CPU buffer (`OCL_MEM_TYPE_CPU`).
- Any value greater than `0` : DMA buffer. Internally the value is normalized to
  `2` (`OCL_MEM_TYPE_DEVICE`), i.e. any non-zero value means "use DMA".
- When DMA is selected, the test opens the platform DMA heap
  (`DMA_HEAP_NAME`) to allocate device memory. The heap path differs per
  platform (e.g. `/dev/dma_heap/reserved-uncached` on Android,
  `/dev/dma_heap/linux,cma-uncached` on Linux).
- Default when not specified: `OCL_MEM_TYPE_DEVICE` (DMA).

### Other options (reference)

These are used for custom (non pre-built) conversions:

| Option | Meaning |
| ------ | ------- |
| `-h` | Print the usage message |
| `-i <file>` | Input file name |
| `-o <file>` | Output file name |
| `-s <fmt>` | Input format, using the `OCL_PIXEL_FORMAT` enum value (e.g. `OCL_FORMAT_RGBA8888`, `OCL_FORMAT_NV12`, `OCL_FORMAT_NV12_TILED`, `OCL_FORMAT_NV15_TILED`, `OCL_FORMAT_YUYV`) |
| `-d <fmt>` | Output format, using the `OCL_PIXEL_FORMAT` enum value (e.g. `OCL_FORMAT_NV12`, `OCL_FORMAT_RGB888`) |
| `-w <n>` | Input width |
| `-g <n>` | Input height |
| `-t <n>` | Input stride |
| `-x <n>` | Output width |
| `-y <n>` | Output height |
| `-z <n>` | Output stride |
| `-r <n>` | Output range |
| `-c <n>` | Output colorspace |
| `-m`, `-n` | Reserved/unused (present in the `getopt` string but not currently handled) |

Custom conversion example:
```
ocl_converter_test -i 1080p.rgb -s 1 -d 18 -o 1080p-out.nv12 \
    -w 1920 -g 1080 -t 1920 -x 1920 -y 1080 -z 1920
```

## Notes
- The folder paths are compile-time defaults hard-coded in
  `src/ocl_converter_test.c`; edit the string literals there to change them.
- The test depends on a real GPU, a DMA heap, and `.yuv` files in the folders
  above, so it only runs on target hardware.
