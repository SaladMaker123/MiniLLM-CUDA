cmake_minimum_required(VERSION 3.22)

# 默认针对 Blackwell SM120 编译
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING
        "CUDA architectures")
endif()

project(MiniLLMNative LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

# 原生 CUDA Runtime 静态库
add_library(minillm_runtime STATIC
    src/smoke_test.cu
)

target_include_directories(minillm_runtime PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(minillm_runtime PUBLIC
    CUDA::cudart
)

# 原生 C++ 可执行程序
add_executable(minillm_cli
    src/main.cpp
)

target_link_libraries(minillm_cli PRIVATE
    minillm_runtime
)

# 基础测试
include(CTest)

if(BUILD_TESTING)
    add_test(
        NAME cuda_smoke_test
        COMMAND minillm_cli --smoke
    )
endif()

# TASK015: Device 与 DType 测试
if(BUILD_TESTING)
    add_executable(test_device_dtype
        tests/test_device_dtype.cpp
    )

    target_include_directories(test_device_dtype PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    add_test(
        NAME device_dtype_test
        COMMAND test_device_dtype
    )
endif()

# TASK015: Buffer 内存资源管理
target_sources(minillm_runtime PRIVATE
    src/buffer.cpp
)

if(BUILD_TESTING)
    add_executable(test_buffer
        tests/test_buffer.cpp
    )

    target_link_libraries(test_buffer PRIVATE
        minillm_runtime
    )

    add_test(
        NAME buffer_test
        COMMAND test_buffer
    )
endif()

# TASK015: Tensor 元数据及资源管理
target_sources(minillm_runtime PRIVATE
    src/tensor.cpp
)

if(BUILD_TESTING)
    add_executable(test_tensor
        tests/test_tensor.cpp
    )

    target_link_libraries(test_tensor PRIVATE
        minillm_runtime
    )

    add_test(
        NAME tensor_test
        COMMAND test_tensor
    )
endif()

# Tensor 数据复制与设备迁移
target_sources(minillm_runtime PRIVATE
    src/tensor_copy.cpp
)

add_executable(test_tensor_copy
    tests/test_tensor_copy.cpp
)

target_link_libraries(test_tensor_copy PRIVATE
    minillm_runtime
)

add_test(
    NAME tensor_copy_test
    COMMAND test_tensor_copy
)

# Tensor Reshape 测试
add_executable(test_tensor_reshape
    tests/test_tensor_reshape.cpp
)

target_link_libraries(test_tensor_reshape PRIVATE
    minillm_runtime
)

add_test(
    NAME tensor_reshape_test
    COMMAND test_tensor_reshape
)

# CUDA Runtime 与 Stream 管理
target_sources(minillm_runtime PRIVATE
    src/cuda_context.cpp
)

add_executable(test_cuda_context
    tests/test_cuda_context.cu
)

target_link_libraries(test_cuda_context PRIVATE
    minillm_runtime
)

add_test(
    NAME cuda_context_test
    COMMAND test_cuda_context
)

# 原生 RMSNorm 与 SwiGLU
target_sources(minillm_runtime PRIVATE
    src/operators/rmsnorm.cu
    src/operators/swiglu.cu
)

add_executable(test_norm_activation
    tests/test_norm_activation.cu
)

target_link_libraries(test_norm_activation PRIVATE
    minillm_runtime
)

add_test(
    NAME norm_activation_test
    COMMAND test_norm_activation
)

# 原生 RoPE 与 Softmax
target_sources(minillm_runtime PRIVATE
    src/operators/rope.cu
    src/operators/softmax.cu
)

add_executable(test_rope_softmax
    tests/test_rope_softmax.cu
)

target_link_libraries(test_rope_softmax PRIVATE
    minillm_runtime
)

add_test(
    NAME rope_softmax_test
    COMMAND test_rope_softmax
)
