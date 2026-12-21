#include "minillm/operators.h"
#include "minillm/cuda_check.h"

#include <cuda_fp16.h>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace minillm;

// 创建指定常量的 GPU Tensor
Tensor makeConstant(
    std::vector<int64_t> shape,
    float value,
    Device device
)
{
    Tensor host(shape, DType::FP16);

    auto* ptr =
        static_cast<__half*>(host.data());

    for (std::size_t i = 0;
         i < host.numel();
         ++i)
    {
        ptr[i] = __float2half_rn(value);
    }

    return host.to(device);
}

// 创建单位矩阵权重
Tensor makeIdentity(
    int64_t size,
    Device device
)
{
    Tensor host(
        {size, size}, DType::FP16
    );

    auto* ptr =
        static_cast<__half*>(host.data());

    for (int64_t i = 0; i < size; ++i)
    {
        for (int64_t j = 0; j < size; ++j)
        {
            ptr[i * size + j] =
                __float2half_rn(
                    i == j ? 1.0f : 0.0f
                );
        }
    }

    return host.to(device);
}

// 检查计算结果
void check(
    const Tensor& tensor,
    float expected,
    float tolerance,
    const char* name
)
{
    Tensor host = tensor.to(Device::cpu());

    const auto* ptr =
        static_cast<const __half*>(host.data());

    for (std::size_t i = 0;
         i < host.numel();
         ++i)
    {
        float actual =
            __half2float(ptr[i]);

        if (
            !std::isfinite(actual) ||
            std::fabs(actual - expected) > tolerance
        )
        {
            throw std::runtime_error(name);
        }
    }

    std::cout << "[PASS] " << name << '\n';
}

int main()
{
    try
    {
        CudaContext context(Device::cuda(0));

        Device dev = context.device();

        // 测试使用的简化模型维度
        constexpr int64_t S = 4;
        constexpr int64_t D = 64;

        // 提前创建全部输入
        Tensor X =
            makeConstant({S,D}, 1.0f, dev);

        Tensor weight =
            makeConstant({D}, 1.0f, dev);

        Tensor projection =
            makeIdentity(D, dev);

        Tensor cos =
            makeConstant({S,D/2}, 1.0f, dev);

        Tensor sin =
            makeConstant({S,D/2}, 0.0f, dev);

        Tensor decodeInput =
            makeConstant({D}, 1.0f, dev);

        // 提前申请全部中间 Tensor
        Tensor normalized(
            {S,D}, DType::FP16, dev
        );

        Tensor Q({S,D}, DType::FP16, dev);
        Tensor K({S,D}, DType::FP16, dev);
        Tensor V({S,D}, DType::FP16, dev);

        Tensor QRot(
            {S,1,D}, DType::FP16, dev
        );

        Tensor KRot(
            {S,1,D}, DType::FP16, dev
        );

        Tensor prefillOut(
            {1,1,S,D}, DType::FP16, dev
        );

        Tensor decodeQ(
            {D}, DType::FP16, dev
        );

        Tensor decodeOut(
            {1,1,1,D}, DType::FP16, dev
        );

        Tensor probabilities(
            {1,D}, DType::FP16, dev
        );

        Tensor activation(
            {1,D}, DType::FP16, dev
        );

        // 提前申请 GEMM Workspace
        Buffer gemmWorkspace;

        const std::size_t gemmBytes =
            ops::gemmWorkspaceBytes(S,D,D);

        if (gemmBytes > 0)
            gemmWorkspace = Buffer(gemmBytes, dev);

        // 提前申请 Decode Workspace
        Buffer decodeWorkspace(
            ops::decodeAttentionWorkspaceBytes(
                1,1,1,S
            ),
            dev
        );

        // 所有输出初始化为无效值
        Tensor* outputs[] = {
            &normalized,
            &Q, &K, &V,
            &QRot, &KRot,
            &prefillOut,
            &decodeQ, &decodeOut,
            &probabilities,
            &activation
        };

        for (Tensor* tensor : outputs)
        {
            CUDA_CHECK(
                cudaMemsetAsync(
                    tensor->data(),
                    0xff,
                    tensor->nbytes(),
                    context.stream()
                )
            );
        }

        // 1. RMSNorm
        ops::rmsNorm(
            X,weight,normalized,
            1e-6f,context
        );

        // 2. GEMM 线性投影
        ops::gemm(
            normalized,projection,Q,
            gemmWorkspace,context
        );

        ops::gemm(
            normalized,projection,K,
            gemmWorkspace,context
        );

        ops::gemm(
            normalized,projection,V,
            gemmWorkspace,context
        );

        // 单 Head 可通过 Reshape 转换布局
        Q.reshape({S,1,D});
        K.reshape({S,1,D});

        // 3. RoPE
        ops::rope(
            Q,K,cos,sin,
            QRot,KRot,context
        );

        QRot.reshape({1,1,S,D});
        KRot.reshape({1,1,S,D});
        V.reshape({1,1,S,D});

        // 4. Prefill Attention
        ops::prefillAttention(
            QRot,KRot,V,prefillOut,
            true,context
        );

        // 5. GEMV
        ops::gemv(
            projection,
            decodeInput,
            decodeQ,
            context
        );

        decodeQ.reshape({1,1,1,D});

        // 6. Decode Attention
        ops::decodeAttention(
            decodeQ,KRot,V,decodeOut,
            decodeWorkspace,context
        );

        decodeOut.reshape({1,D});

        // 7. Softmax
        ops::softmax(
            decodeOut,
            probabilities,
            context
        );

        // 8. SwiGLU
        ops::swiGLU(
            decodeOut,
            probabilities,
            activation,
            context
        );

        // 全部算子启动后统一同步
        context.synchronize();

        // 统一读取并检查输出
        check(normalized,1.0f,1e-3f,
              "RMSNorm");

        check(Q,1.0f,1e-3f,
              "GEMM Q");

        check(K,1.0f,1e-3f,
              "GEMM K");

        check(V,1.0f,1e-3f,
              "GEMM V");

        check(QRot,1.0f,1e-3f,
              "RoPE Q");

        check(KRot,1.0f,1e-3f,
              "RoPE K");

        check(prefillOut,1.0f,1e-3f,
              "Prefill Attention");

        check(decodeQ,1.0f,1e-3f,
              "GEMV");

        check(decodeOut,1.0f,1e-3f,
              "Decode Attention");

        check(probabilities,1.0f/64.0f,1e-5f,
              "Softmax");

        const float expected =
            1.0f /
            (1.0f + std::exp(-1.0f)) /
            64.0f;

        check(
            activation,
            expected,
            2e-5f,
            "SwiGLU"
        );

        std::cout
            << "[PASS] All native operators "
            << "executed in one context\n";

        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr
            << "[FAIL] "
            << error.what()
            << '\n';

        return 1;
    }
}
