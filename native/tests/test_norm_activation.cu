#include "minillm/operators.h"

#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace minillm;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template<typename Function>
void expectThrow(Function fn, const char* message) {
    bool thrown = false;

    try {
        fn();
    } catch (const std::exception&) {
        thrown = true;
    }

    require(thrown, message);

    std::cout << "[PASS] " << message << '\n';
}

template<typename T>
float asFloat(T x) {
    return static_cast<float>(x);
}

template<typename T>
T fromFloat(float x) {
    return static_cast<T>(x);
}

// 生成确定性的 CPU 输入数据
template<typename T>
void fill(Tensor& tensor, bool weight = false) {
    auto* data =
        static_cast<T*>(tensor.data());

    for (std::size_t i = 0; i < tensor.numel(); ++i) {
        float value;

        if (weight) {
            value = 0.5f +
                static_cast<float>(i % 31) * 0.03125f;
        } else {
            const int v =
                static_cast<int>((i * 17) % 257) - 128;

            value = static_cast<float>(v) * 0.015625f;
        }

        data[i] = fromFloat<T>(value);
    }
}

void compare(
    float actual,
    float expected,
    DType dtype
) {
    const float atol =
        dtype == DType::FP16 ? 2e-3f : 2e-5f;

    const float rtol =
        dtype == DType::FP16 ? 5e-3f : 1e-4f;

    require(
        std::isfinite(actual) &&
        std::fabs(actual - expected) <=
            atol + rtol * std::fabs(expected),
        "Numerical mismatch"
    );
}

// 保存 CPU Tensor 数据，用于旧版算子对照
void saveTensor(
    const std::string& path,
    const Tensor& tensor
) {
    std::ofstream out(path, std::ios::binary);

    require(
        static_cast<bool>(out),
        "Cannot create comparison fixture"
    );

    out.write(
        static_cast<const char*>(tensor.data()),
        static_cast<std::streamsize>(tensor.nbytes())
    );

    require(
        static_cast<bool>(out),
        "Cannot write comparison fixture"
    );
}

void dumpCase(
    const std::string& directory,
    std::ofstream& manifest,
    const std::string& op,
    int M,
    int N,
    DType dtype,
    const Tensor& A,
    const Tensor& B,
    const Tensor& Y
) {
    if (
        !manifest.is_open() ||
        A.numel() > 1000000
    ) {
        return;
    }

    std::string type =
        dtype == DType::FP16 ? "fp16" : "fp32";

    std::string name =
        op + "_" + type + "_" +
        std::to_string(M) + "_" +
        std::to_string(N);

    saveTensor(
        directory + "/" + name + "_a.bin", A
    );

    saveTensor(
        directory + "/" + name + "_b.bin", B
    );

    saveTensor(
        directory + "/" + name + "_y.bin", Y
    );

    manifest
        << op << ' '
        << type << ' '
        << M << ' '
        << N << ' '
        << name << '\n';
}

template<typename T>
void testRMSNorm(
    int M,
    int N,
    DType dtype,
    const CudaContext& context,
    const std::string& directory,
    std::ofstream& manifest
) {
    constexpr float eps = 1e-6f;

    Tensor X({M, N}, dtype);
    Tensor W({N}, dtype);

    fill<T>(X);
    fill<T>(W, true);

    Tensor x = X.to(context.device());
    Tensor w = W.to(context.device());

    Tensor y(
        {M, N}, dtype, context.device()
    );

    void* address = y.data();

    ops::rmsNorm(x, w, y, eps, context);

    context.synchronize();

    Tensor Y = y.to(Device::cpu());

    const auto* xp =
        static_cast<const T*>(X.data());

    const auto* wp =
        static_cast<const T*>(W.data());

    const auto* yp =
        static_cast<const T*>(Y.data());

    // CPU 数值参考
    for (int row = 0; row < M; ++row) {
        float sum = 0.0f;

        for (int col = 0; col < N; ++col) {
            float v = asFloat(
                xp[row * N + col]
            );

            sum += v * v;
        }

        float inv =
            1.0f / std::sqrt(sum / N + eps);

        for (int col = 0; col < N; ++col) {
            const int idx = row * N + col;

            // 保留中间 FP16 舍入顺序
            T normalized = fromFloat<T>(
                asFloat(xp[idx]) * inv
            );

            T expected = fromFloat<T>(
                asFloat(normalized) *
                asFloat(wp[col])
            );

            compare(
                asFloat(yp[idx]),
                asFloat(expected),
                dtype
            );
        }
    }

    require(
        y.data() == address,
        "RMSNorm output storage changed"
    );

    dumpCase(
        directory, manifest, "rms",
        M, N, dtype, X, W, Y
    );

    std::cout
        << "[PASS] RMSNorm "
        << M << "x" << N << '\n';
}

template<typename T>
void testSwiGLU(
    int M,
    int N,
    DType dtype,
    const CudaContext& context,
    const std::string& directory,
    std::ofstream& manifest
) {
    Tensor G({M, N}, dtype);
    Tensor U({M, N}, dtype);

    fill<T>(G);
    fill<T>(U, true);

    Tensor g = G.to(context.device());
    Tensor u = U.to(context.device());

    Tensor y(
        {M, N}, dtype, context.device()
    );

    void* address = y.data();

    ops::swiGLU(g, u, y, context);

    context.synchronize();

    Tensor Y = y.to(Device::cpu());

    const auto* gp =
        static_cast<const T*>(G.data());

    const auto* up =
        static_cast<const T*>(U.data());

    const auto* yp =
        static_cast<const T*>(Y.data());

    for (std::size_t i = 0; i < G.numel(); ++i) {
        float gate = asFloat(gp[i]);

        T activated = fromFloat<T>(
            gate / (1.0f + std::exp(-gate))
        );

        T expected = fromFloat<T>(
            asFloat(activated) *
            asFloat(up[i])
        );

        compare(
            asFloat(yp[i]),
            asFloat(expected),
            dtype
        );
    }

    require(
        y.data() == address,
        "SwiGLU output storage changed"
    );

    dumpCase(
        directory, manifest, "swi",
        M, N, dtype, G, U, Y
    );

    std::cout
        << "[PASS] SwiGLU "
        << M << "x" << N << '\n';
}

void testInvalid(const CudaContext& context) {
    const Device device = context.device();

    Tensor x({2, 8}, DType::FP16, device);
    Tensor w({8}, DType::FP16, device);
    Tensor y({2, 8}, DType::FP16, device);

    Tensor badShape(
        {2, 9}, DType::FP16, device
    );

    Tensor badType(
        {2, 8}, DType::FP32, device
    );

    Tensor cpu({2, 8}, DType::FP16);

    Tensor wrongWeight(
        {7}, DType::FP16, device
    );

    expectThrow([&] {
        ops::rmsNorm(x, w, badShape, 1e-6f, context);
    }, "RMSNorm rejects invalid shape");

    expectThrow([&] {
        ops::rmsNorm(x, wrongWeight, y, 1e-6f, context);
    }, "RMSNorm rejects invalid weight");

    expectThrow([&] {
        ops::rmsNorm(x, w, y, 0.0f, context);
    }, "RMSNorm rejects invalid epsilon");

    expectThrow([&] {
        ops::rmsNorm(x, w, x, 1e-6f, context);
    }, "RMSNorm rejects output alias");

    expectThrow([&] {
        ops::swiGLU(x, badType, y, context);
    }, "SwiGLU rejects invalid dtype");

    expectThrow([&] {
        ops::swiGLU(x, badShape, y, context);
    }, "SwiGLU rejects invalid shape");

    expectThrow([&] {
        ops::swiGLU(x, cpu, y, context);
    }, "SwiGLU rejects CPU Tensor");

    expectThrow([&] {
        ops::swiGLU(x, y, x, context);
    }, "SwiGLU rejects output alias");

    // 零元素输入不启动 Kernel
    Tensor emptyX(
        {0, 8}, DType::FP16, device
    );

    Tensor emptyY(
        {0, 8}, DType::FP16, device
    );

    ops::rmsNorm(
        emptyX, w, emptyY, 1e-6f, context
    );

    ops::swiGLU(
        emptyX, emptyX, emptyY, context
    );

    context.synchronize();

    std::cout << "[PASS] Empty Tensor cases\n";
}

int main(int argc, char** argv) {
    try {
        CudaContext context(Device::cuda(0));

        std::string mode =
            argc > 1 ? argv[1] : "--full";

        std::string directory;

        std::ofstream manifest;

        if (mode == "--dump") {
            require(argc == 3, "Missing dump directory");

            directory = argv[2];

            manifest.open(
                directory + "/manifest.txt"
            );

            require(
                manifest.is_open(),
                "Cannot open manifest"
            );
        }

        if (mode != "--special") {
            // RMSNorm：覆盖 uint4、half2 和标量路径
            testRMSNorm<__half>(
                1, 896, DType::FP16,
                context, directory, manifest
            );

            testRMSNorm<__half>(
                2, 896, DType::FP16,
                context, directory, manifest
            );

            testRMSNorm<__half>(
                3, 898, DType::FP16,
                context, directory, manifest
            );

            testRMSNorm<__half>(
                3, 897, DType::FP16,
                context, directory, manifest
            );

            testRMSNorm<float>(
                3, 12, DType::FP32,
                context, directory, manifest
            );

            testRMSNorm<float>(
                3, 17, DType::FP32,
                context, directory, manifest
            );

            // SwiGLU：覆盖 Decode 和向量化路径
            testSwiGLU<__half>(
                1, 4864, DType::FP16,
                context, directory, manifest
            );

            testSwiGLU<__half>(
                4, 4864, DType::FP16,
                context, directory, manifest
            );

            testSwiGLU<__half>(
                1, 10, DType::FP16,
                context, directory, manifest
            );

            testSwiGLU<__half>(
                1, 17, DType::FP16,
                context, directory, manifest
            );

            testSwiGLU<float>(
                2, 12, DType::FP32,
                context, directory, manifest
            );

            testSwiGLU<float>(
                1, 17, DType::FP32,
                context, directory, manifest
            );
        }

        if (mode != "--quick") {
            testInvalid(context);

            testRMSNorm<__half>(
                1, 1, DType::FP16,
                context, directory, manifest
            );

            testSwiGLU<__half>(
                1, 1, DType::FP16,
                context, directory, manifest
            );
        }

        if (mode == "--full" || mode == "--dump") {
            testRMSNorm<__half>(
                256, 896, DType::FP16,
                context, directory, manifest
            );

            testSwiGLU<__half>(
                128, 4864, DType::FP16,
                context, directory, manifest
            );
        }

        if (mode == "--full") {
            // 验证 FP32 大规模输入专用分派
            testSwiGLU<float>(
                2048, 4864, DType::FP32,
                context, directory, manifest
            );
        }

        std::cout
            << "[PASS] All native RMSNorm and SwiGLU tests\n";

        return 0;

    } catch (const std::exception& error) {
        std::cerr
            << "[FAIL] " << error.what() << '\n';

        return 1;
    }
}
