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

# 原生 GEMV
target_sources(minillm_runtime PRIVATE
    src/operators/gemv.cu
)

# 原生 GEMV 测试
add_executable(test_gemv
    tests/test_gemv.cu
)

target_link_libraries(test_gemv PRIVATE
    minillm_runtime
)

add_test(
    NAME gemv_test
    COMMAND test_gemv
)

# 原生 GEMM
target_sources(minillm_runtime PRIVATE
    src/operators/gemm.cu
)

# 原生 GEMM 测试
add_executable(test_gemm
    tests/test_gemm.cu
)

target_link_libraries(test_gemm PRIVATE
    minillm_runtime
)

add_test(
    NAME gemm_test
    COMMAND test_gemm
)

# 原生 Prefill Attention
target_sources(minillm_runtime PRIVATE
    src/operators/prefill_attention.cu
)

# 原生 Prefill Attention 测试
add_executable(test_prefill_attention
    tests/test_prefill_attention.cu
)

target_link_libraries(test_prefill_attention PRIVATE
    minillm_runtime
)

add_test(
    NAME prefill_attention_test
    COMMAND test_prefill_attention
)

# 原生 Decode Attention
target_sources(minillm_runtime PRIVATE
    src/operators/decode_attention.cu
)

# 原生 Decode Attention 测试
add_executable(test_decode_attention
    tests/test_decode_attention.cu
)

target_link_libraries(test_decode_attention PRIVATE
    minillm_runtime
)

add_test(
    NAME decode_attention_test
    COMMAND test_decode_attention
)

# 原生算子联合测试
add_executable(test_native_pipeline
    tests/test_native_pipeline.cu
)

target_link_libraries(test_native_pipeline PRIVATE
    minillm_runtime
)

add_test(
    NAME native_pipeline_test
    COMMAND test_native_pipeline
)

# TASK017: ModelConfig
find_package(nlohmann_json REQUIRED)

target_sources(minillm_runtime PRIVATE
    src/model_config.cpp
)

target_link_libraries(minillm_runtime PRIVATE
    nlohmann_json::nlohmann_json
)

if(BUILD_TESTING)
    add_executable(test_model_config
        tests/test_model_config.cpp
    )

    target_link_libraries(test_model_config PRIVATE
        minillm_runtime
    )
endif()

# TASK017: Safetensors Reader
target_sources(minillm_runtime PRIVATE
    src/safetensors_reader.cpp
)

if(BUILD_TESTING)
    add_executable(test_safetensors_reader
        tests/test_safetensors_reader.cpp
    )

    target_link_libraries(test_safetensors_reader PRIVATE
        minillm_runtime
        nlohmann_json::nlohmann_json
    )
endif()

# TASK017: ModelWeights
target_sources(minillm_runtime PRIVATE
    src/model_weights.cpp
)

if(BUILD_TESTING)
    add_executable(test_model_weights
        tests/test_model_weights.cpp
    )

    target_link_libraries(test_model_weights PRIVATE
        minillm_runtime
    )
endif()

# TASK018: Basic operators
target_sources(minillm_runtime PRIVATE
    src/operators/basic_ops.cu
)

if(BUILD_TESTING)
    add_executable(test_basic_ops
        tests/test_basic_ops.cu
    )

    target_link_libraries(test_basic_ops PRIVATE
        minillm_runtime
    )

    add_test(
        NAME basic_ops_test
        COMMAND test_basic_ops --full
    )
endif()

# TASK018: Layout conversion
target_sources(minillm_runtime PRIVATE
    src/operators/layout.cu
)

if(BUILD_TESTING)
    add_executable(test_layout
        tests/test_layout.cu
    )

    target_link_libraries(test_layout PRIVATE
        minillm_runtime
    )

    add_test(
        NAME layout_test
        COMMAND test_layout --full
    )
endif()

# TASK018: RoPE Table
target_sources(minillm_runtime PRIVATE
    src/rope_table.cu
)

if(BUILD_TESTING)
    add_executable(test_rope_table
        tests/test_rope_table.cu
    )

    target_link_libraries(test_rope_table PRIVATE
        minillm_runtime
    )
endif()

# TASK018: KV Cache
target_sources(minillm_runtime PRIVATE
    src/kv_cache.cu
)

if(BUILD_TESTING)
    add_executable(test_kv_cache
        tests/test_kv_cache.cu
    )

    target_link_libraries(test_kv_cache PRIVATE
        minillm_runtime
    )
endif()

# TASK018: Cached Decode Attention
if(BUILD_TESTING)
    add_executable(test_decode_cached
        tests/test_decode_cached.cu
    )

    target_link_libraries(test_decode_cached PRIVATE
        minillm_runtime
    )

    add_test(
        NAME decode_cached_test
        COMMAND test_decode_cached --full
    )
endif()

# TASK018: Generation operators
target_sources(minillm_runtime PRIVATE
    src/operators/generation_ops.cu
)

if(BUILD_TESTING)
    add_executable(test_generation_ops
        tests/test_generation_ops.cu
    )

    target_link_libraries(test_generation_ops PRIVATE
        minillm_runtime
    )

    add_test(
        NAME generation_ops_test
        COMMAND test_generation_ops --full
    )
endif()


# TASK019: Linear
target_sources(minillm_runtime PRIVATE
    src/operators/linear.cpp
)

if(BUILD_TESTING)
    add_executable(test_linear
        tests/test_linear.cu
    )

    target_link_libraries(test_linear PRIVATE
        minillm_runtime
    )

    add_test(
        NAME linear_test
        COMMAND test_linear --full
    )
endif()


# TASK019: Decoder Layer Workspace
target_sources(minillm_runtime PRIVATE
    src/decoder_layer_workspace.cpp
)

if(BUILD_TESTING)
    add_executable(test_decoder_layer_workspace
        tests/test_decoder_layer_workspace.cu
    )

    target_link_libraries(
        test_decoder_layer_workspace PRIVATE
        minillm_runtime
    )

    add_test(
        NAME decoder_layer_workspace_test
        COMMAND test_decoder_layer_workspace --full
    )
endif()


# TASK019: Decoder Layer Forward
target_sources(minillm_runtime PRIVATE
    src/decoder_layer.cpp
)

if(BUILD_TESTING)
    add_executable(test_decoder_layer
        tests/test_decoder_layer.cu
    )

    target_link_libraries(test_decoder_layer PRIVATE
        minillm_runtime
    )

    add_test(
        NAME decoder_layer_test
        COMMAND test_decoder_layer --full
    )
endif()


# TASK020: Native Model
target_sources(minillm_runtime PRIVATE
    src/model.cpp
)

if(BUILD_TESTING)
    add_executable(test_model
        tests/test_model.cu
    )

    target_link_libraries(test_model PRIVATE
        minillm_runtime
    )

    add_test(
        NAME native_model_test
        COMMAND test_model --full
    )
endif()


# TASK020: Greedy Generation
target_sources(minillm_runtime PRIVATE
    src/generation.cu
)

if(BUILD_TESTING)
    add_executable(test_generation
        tests/test_generation.cu
    )

    target_link_libraries(test_generation PRIVATE
        minillm_runtime
    )

    add_test(
        NAME native_generation_test
        COMMAND test_generation --full
    )
endif()

# TASK021: Native Tokenizer
option(
    MINILLM_ENABLE_TOKENIZER
    "Build native tokenizer support"
    OFF
)

if(MINILLM_ENABLE_TOKENIZER)

    set(
        MINILLM_TOKENIZERS_CPP_DIR
        "${CMAKE_CURRENT_SOURCE_DIR}/../.cache/tokenizers-cpp"
        CACHE PATH
        "Path to tokenizers-cpp"
    )

    if(NOT EXISTS "${MINILLM_TOKENIZERS_CPP_DIR}/CMakeLists.txt")
        message(FATAL_ERROR "tokenizers-cpp not found")
    endif()

    add_subdirectory(
        "${MINILLM_TOKENIZERS_CPP_DIR}"
        "${CMAKE_CURRENT_BINARY_DIR}/third_party/tokenizers-cpp"
        EXCLUDE_FROM_ALL
    )

    add_library(minillm_tokenizer STATIC
        src/tokenizer.cpp
    )

    target_include_directories(
        minillm_tokenizer PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    target_link_libraries(
        minillm_tokenizer PRIVATE
        tokenizers_cpp
        nlohmann_json::nlohmann_json
    )

    if(BUILD_TESTING)
        add_executable(test_tokenizer
            tests/test_tokenizer.cpp
        )

        target_link_libraries(test_tokenizer PRIVATE
            minillm_tokenizer
            nlohmann_json::nlohmann_json
        )
    endif()

endif()

# TASK021: Native Text Inference
if(MINILLM_ENABLE_TOKENIZER)

    add_executable(minillm_infer
        src/infer_main.cpp
    )

    target_link_libraries(
        minillm_infer PRIVATE
        minillm_runtime
        minillm_tokenizer
        nlohmann_json::nlohmann_json
    )

endif()

# TASK022: Native Generation Benchmark

add_executable(benchmark_native_generation
    benchmarks/benchmark_native_generation.cpp
)

target_link_libraries(
    benchmark_native_generation PRIVATE
    minillm_runtime
)
