#include "minillm/generation.h"
#include "minillm/operators.h"
#include "minillm/cuda_check.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace minillm {
namespace {

void require(bool condition, const char* message)
{
    if (!condition) {
        throw std::invalid_argument(message);
    }
}

GenerationOptions checkOptions(
    const NativeModel& model,
    int64_t B,
    int64_t S,
    GenerationOptions options)
{
    const int64_t V = model.config().vocabSize;

    require(
        B > 0 && S > 0 && S <= model.capacity(),
        "Invalid generation input dimensions");

    require(
        options.maxNewTokens >= 0,
        "Invalid maxNewTokens");

    // 最后一个生成 Token 不需要再次 Decode
    require(
        options.maxNewTokens <=
            model.capacity() - S + 1,
        "Generation exceeds cache capacity");

    for (int64_t id : options.eosTokenIds) {
        require(
            id >= 0 && id < V,
            "Invalid EOS token");
    }

    if (options.padTokenId == -1) {
        options.padTokenId =
            options.eosTokenIds.empty()
            ? 0
            : options.eosTokenIds.front();
    }

    require(
        options.padTokenId >= 0 &&
        options.padTokenId < V,
        "Invalid padding token");

    return options;
}

// ============================================================
// 记录生成的 Token，并处理 EOS 与 Padding
// ============================================================

__global__ void recordTokenKernel(
    int64_t* nextIds,
    int64_t* generated,
    int32_t* finished,
    const int64_t* eosIds,
    int64_t eosCount,
    int32_t* anyUnfinished,
    int64_t B,
    int64_t step,
    int64_t maxNewTokens,
    int64_t padToken)
{
    int64_t b =
        static_cast<int64_t>(blockIdx.x) *
        blockDim.x + threadIdx.x;

    const int64_t stride =
        static_cast<int64_t>(gridDim.x) *
        blockDim.x;

    for (; b < B; b += stride) {
        int64_t id = nextIds[b];

        if (eosCount > 0) {
            // 已经生成 EOS 的 Batch 使用 Padding
            if (finished[b] != 0) {
                id = padToken;
            }
            else {
                for (int64_t i = 0; i < eosCount; ++i) {
                    if (id == eosIds[i]) {
                        finished[b] = 1;
                        break;
                    }
                }
            }

            // 是否还有尚未结束的 Batch
            if (finished[b] == 0) {
                atomicExch(anyUnfinished, 1);
            }
        }

        // 当前 Token 直接作为下一轮 Decode 的输入
        nextIds[b] = id;

        // 保存生成结果
        generated[b * maxNewTokens + step] = id;
    }
}

} // namespace

GreedyGenerator::GreedyGenerator(
    const NativeModel& model,
    int64_t batchSize,
    int64_t promptLength,
    GenerationOptions options)
    : model_(model),
      batchSize_(batchSize),
      promptLength_(promptLength),
      options_(
          checkOptions(
              model,
              batchSize,
              promptLength,
              std::move(options))),
      session_(
          model,
          batchSize,
          promptLength)
{
    const auto device = model_.context().device();

    const int64_t B = batchSize_;
    const int64_t S = promptLength_;
    const int64_t T = options_.maxNewTokens;

    // 提前申请生成循环使用的全部 GPU 空间
    promptIds_ = Tensor(
        {B, S}, DType::INT64, device);

    nextIds_ = Tensor(
        {B, 1}, DType::INT64, device);

    generated_ = Tensor(
        {B, T}, DType::INT64, device);

    finished_ = Tensor(
        {B}, DType::INT32, device);

    anyUnfinished_ = Tensor(
        {1}, DType::INT32, device);

    argmaxScratch_ = Buffer(
        ops::argmaxWorkspaceBytes(
            B,
            model_.config().vocabSize),
        device);

    // EOS ID 只需要上传一次
    if (!options_.eosTokenIds.empty()) {
        Tensor cpu(
            {static_cast<int64_t>(
                options_.eosTokenIds.size())},
            DType::INT64);

        std::memcpy(
            cpu.data(),
            options_.eosTokenIds.data(),
            cpu.nbytes());

        eosIds_ = cpu.to(device);
    }
}

// ============================================================
// Greedy Decoding
// ============================================================

Tensor GreedyGenerator::generate(
    const Tensor& inputIds,
    GenerationTiming* timing)
{
    using Clock = std::chrono::steady_clock;

    Clock::time_point timingStart;

    if (timing != nullptr) {
        *timing = GenerationTiming{};
    }
    const int64_t B = batchSize_;
    const int64_t S = promptLength_;
    const int64_t T = options_.maxNewTokens;
    const int64_t V = model_.config().vocabSize;

    const auto& ctx = model_.context();

    // 外部输入必须是 CPU INT64 Tensor
    require(
        inputIds.shape() ==
            std::vector<int64_t>{B, S} &&
        inputIds.dtype() == DType::INT64 &&
        inputIds.device().isCPU() &&
        inputIds.isContiguous(),
        "Invalid generation input");

    // 在 CPU 检查 Token ID，避免 GPU Embedding 越界
    const auto* ids =
        static_cast<const int64_t*>(inputIds.data());

    for (std::size_t i = 0; i < inputIds.numel(); ++i) {
        require(
            ids[i] >= 0 && ids[i] < V,
            "Invalid input token ID");
    }

    // 支持重复使用同一个 Generator
    session_.reset();

    if (T == 0) {
        return Tensor({B, 0}, DType::INT64);
    }

    ScopedCudaDevice guard(ctx.device().index());

    const auto stream = ctx.stream();

    const bool useEOS =
        !options_.eosTokenIds.empty();

    // ========================================================
    // 1. 上传输入
    // ========================================================

    CUDA_CHECK(cudaMemcpyAsync(
        promptIds_.data(),
        inputIds.data(),
        inputIds.nbytes(),
        cudaMemcpyHostToDevice,
        stream));

    if (useEOS) {
        CUDA_CHECK(cudaMemsetAsync(
            finished_.data(),
            0,
            finished_.nbytes(),
            stream));
    }

    // ========================================================
    // 2. Prefill
    // ========================================================

    // 输入上传不包含在模型性能计时中
    if (timing != nullptr) {
        ctx.synchronize();
        timingStart = Clock::now();
    }

    const Tensor* logits =
        &session_.prefill(promptIds_);

    int64_t generatedCount = 0;

    constexpr int BLOCK_SIZE = 128;

    const int blocks = static_cast<int>(
        std::min<int64_t>(
            (B - 1) / BLOCK_SIZE + 1,
            65535));

    // ========================================================
    // 3. 自回归生成
    // ========================================================

    for (int64_t step = 0; step < T; ++step) {
        // 从 Logits 中寻找最大值对应的 Token ID
        ops::argmax(
            *logits,
            nextIds_,
            argmaxScratch_,
            ctx);

        if (useEOS) {
            CUDA_CHECK(cudaMemsetAsync(
                anyUnfinished_.data(),
                0,
                anyUnfinished_.nbytes(),
                stream));
        }

        // 保存 Token，同时处理 EOS 与 Padding
        recordTokenKernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            static_cast<int64_t*>(nextIds_.data()),
            static_cast<int64_t*>(generated_.data()),
            static_cast<int32_t*>(finished_.data()),
            static_cast<const int64_t*>(eosIds_.data()),
            static_cast<int64_t>(
                options_.eosTokenIds.size()),
            static_cast<int32_t*>(anyUnfinished_.data()),
            B,
            step,
            T,
            options_.padTokenId);

        CUDA_CHECK(cudaGetLastError());

        ++generatedCount;

        // 第一个生成 Token 已在 GPU 上准备完成
        if (timing != nullptr && generatedCount == 1) {
            ctx.synchronize();

            timing->ttftMs =
                std::chrono::duration<double, std::milli>(
                    Clock::now() - timingStart
                ).count();
        }

        // 最后一个 Token 无需继续 Decode
        if (generatedCount == T) {
            break;
        }

        // 开启 EOS 时才需要回传结束状态
        if (useEOS) {
            int32_t anyUnfinished = 0;

            CUDA_CHECK(cudaMemcpyAsync(
                &anyUnfinished,
                anyUnfinished_.data(),
                sizeof(int32_t),
                cudaMemcpyDeviceToHost,
                stream));

            ctx.synchronize();

            if (anyUnfinished == 0) {
                break;
            }
        }

        // Token ID 保留在 GPU，直接进入下一轮
        logits = &session_.decode(nextIds_);
    }

    // ========================================================
    // 4. 一次性取回生成结果
    // ========================================================

    ctx.synchronize();

    // 最终结果回传不包含在模型性能计时中
    if (timing != nullptr) {
        timing->totalMs =
            std::chrono::duration<double, std::milli>(
                Clock::now() - timingStart
            ).count();
    }

    Tensor result(
        {B, generatedCount},
        DType::INT64);

    const std::size_t width =
        static_cast<std::size_t>(generatedCount) *
        sizeof(int64_t);

    const std::size_t pitch =
        static_cast<std::size_t>(T) *
        sizeof(int64_t);

    CUDA_CHECK(cudaMemcpy2D(
        result.data(),
        width,
        generated_.data(),
        pitch,
        width,
        B,
        cudaMemcpyDeviceToHost));

    return result;
}

int64_t GreedyGenerator::seqLen() const noexcept
{
    return session_.seqLen();
}

std::size_t GreedyGenerator::allocatedBytes() const noexcept
{
    return
        session_.allocatedBytes() +
        promptIds_.nbytes() +
        nextIds_.nbytes() +
        generated_.nbytes() +
        eosIds_.nbytes() +
        finished_.nbytes() +
        anyUnfinished_.nbytes() +
        argmaxScratch_.bytes();
}

} // namespace minillm
