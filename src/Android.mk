ifeq ($(findstring imx, $(TARGET_BOARD_PLATFORM)), imx)
ifeq ($(HAVE_FSL_IMX_GPU3D),true)

LOCAL_PATH := $(call my-dir)

#opencl library
include $(CLEAR_VARS)
LOCAL_PRELINK_MODULE := false

LOCAL_SRC_FILES := ocl_converter.c \
	ocl.c \
	ocl_converter_utils.c \
	ocl_allocator_dmabuf.c \
	ocl_kernel_info.c \
	ocl_allocator.c

LOCAL_C_INCLUDES += \
                    vendor/nxp-opensource/imx_opencl_converter/ghdr \
					vendor/nxp/fsl-proprietary/include

LOCAL_SHARED_LIBRARIES := liblog \
                          libcutils \
                          libOpenCL

LOCAL_MODULE_TAGS := optional
LOCAL_VENDOR_MODULE := true
LOCAL_MODULE := lib_imx_opencl_converter
LOCAL_CFLAGS += -Wno-error=date-time

ifeq ($(shell expr $(PLATFORM_SDK_VERSION) ">=" 31),1)
ifdef ENABLE_DMABUF_HEAP
LOCAL_CFLAGS += -DENABLE_DMABUF_HEAP
endif
endif

ifeq ($(BOARD_GPU_DRIVERS),mali)
LOCAL_CFLAGS += -DOCL_VENDOR_ARM -DCL_TARGET_OPENCL_VERSION=120
else
LOCAL_CFLAGS += -DOCL_VENDOR_VIV -DCL_TARGET_OPENCL_VERSION=300
endif

LOCAL_LDFLAGS +=  -fsanitize=undefined

ifeq ($(CLANG_COVERAGE),true)
# enable code coverage (these flags are copied from build/soong/cc/coverage.go)
LOCAL_CFLAGS += -fprofile-instr-generate -fcoverage-mapping
LOCAL_CFLAGS += -Wno-frame-larger-than=
LOCAL_WHOLE_STATIC_LIBRARIES += libprofile-clang-extras_ndk
LOCAL_LDFLAGS += -fprofile-instr-generate
LOCAL_LDFLAGS += -Wl,--wrap,open

ifeq ($(CLANG_COVERAGE_CONTINUOUS_MODE),true)
LOCAL_CFLAGS += -mllvm -runtime-counter-relocation
LOCAL_LDFLAGS += -Wl,-mllvm=-runtime-counter-relocation
endif
endif

include $(BUILD_SHARED_LIBRARY)

#opencl test app
include $(CLEAR_VARS)
LOCAL_MODULE := ocl_converter_test

LOCAL_SRC_FILES := ocl_converter_test.c 

LOCAL_VENDOR_MODULE := true
LOCAL_C_INCLUDES += \
                    vendor/nxp-opensource/imx_opencl_converter/ghdr \
                    vendor/nxp/fsl-proprietary/include

ifeq ($(BOARD_GPU_DRIVERS),mali)
LOCAL_CFLAGS += -DOCL_VENDOR_ARM -DCL_TARGET_OPENCL_VERSION=120
else
LOCAL_CFLAGS += -DOCL_VENDOR_VIV -DCL_TARGET_OPENCL_VERSION=300
endif

LOCAL_LDFLAGS +=  -fsanitize=undefined

LOCAL_SHARED_LIBRARIES := liblog \
                          libcutils \
                          libutils \
						  lib_imx_opencl_converter


include $(BUILD_EXECUTABLE)

#opencl kernel file
include $(CLEAR_VARS)
LOCAL_SRC_FILES := ocl_converter.cl
LOCAL_MODULE := ocl_converter.cl
LOCAL_MODULE_CLASS := ETC
LOCAL_VENDOR_MODULE := true
include $(BUILD_PREBUILT)

#opencl kernel file
include $(CLEAR_VARS)
LOCAL_MODULE := ocl_converter_ext.cl
LOCAL_MODULE_CLASS := ETC
LOCAL_VENDOR_MODULE := true

ifeq ($(BOARD_GPU_DRIVERS),mali)
LOCAL_SRC_FILES := ocl_converter_arm.cl
else
LOCAL_SRC_FILES := ocl_converter_viv.cl
endif

ifeq ($(CLANG_COVERAGE),true)

# enable code coverage (these flags are copied from build/soong/cc/coverage.go)
LOCAL_CFLAGS += -fprofile-instr-generate -fcoverage-mapping
LOCAL_CFLAGS += -Wno-frame-larger-than=
LOCAL_WHOLE_STATIC_LIBRARIES += libprofile-clang-extras_ndk
LOCAL_LDFLAGS += -fprofile-instr-generate
LOCAL_LDFLAGS += -Wl,--wrap,open

ifeq ($(CLANG_COVERAGE_CONTINUOUS_MODE),true)
LOCAL_CFLAGS += -mllvm -runtime-counter-relocation
LOCAL_LDFLAGS += -Wl,-mllvm=-runtime-counter-relocation
endif
endif

include $(BUILD_PREBUILT)

endif
endif
