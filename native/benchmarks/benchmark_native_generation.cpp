#include "minillm/generation.h"

#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace minillm;

namespace fs = std::filesystem;

using Clock = std::chrono::steady_clock;

namespace {

struct BenchmarkCase {
    int64_t B;
    int64_t S;
    int64_t N;
};

const std::vector<BenchmarkCase> CASES = {
    {1, 37, 128},
    {1, 256, 128},
    {1, 1024, 128},
    {1, 4096, 32},
    {4, 37, 128}
};

void require(
    bool condition,
    const char* message
) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// 统计实际权重显存，避免重复计算共享 LM Head
std::size_t weightBytes(
    const ModelWeights& weights
) {
    std::size_t bytes =
        weights.embedTokens.nbytes() +
        weights.finalNorm.nbytes() +
        weights.separateLmHead.nbytes();

    for (const auto& layer : weights.layers) {
        bytes +=
            layer.inputLayerNorm.nbytes() +
            layer.qWeight.nbytes() +
            layer.qBias.nbytes() +
            layer.kWeight.nbytes() +
            layer.kBias.nbytes() +
            layer.vWeight.nbytes() +
            layer.vBias.nbytes() +
            layer.oWeight.nbytes() +
            layer.postAttentionLayerNorm.nbytes() +
            layer.gateWeight.nbytes() +
            layer.upWeight.nbytes() +
            layer.downWeight.nbytes();
    }

    return bytes;
}

Tensor readInput(
    const fs::path& inputPath,
    int64_t B,
    int64_t S
) {
    Tensor input(
        {B, S},
        DType::INT64,
        Device::cpu()
    );

    std::ifstream file(
        inputPath,
        std::ios::binary
    );

    require(
        static_cast<bool>(file),
        "Cannot open input tokens"
    );

    file.read(
        static_cast<char*>(input.data()),
        static_cast<std::streamsize>(input.nbytes())
    );

    require(
        static_cast<bool>(file),
        "Cannot read input tokens"
    );

    require(
        file.peek() == std::char_traits<char>::eof(),
        "Unexpected input file size"
    );

    return input;
}

void checkOutput(
    const Tensor& output,
    const Tensor& reference,
    int64_t B,
    int64_t N
) {
    require(
        output.shape() ==
            std::vector<int64_t>{B, N},
        "Incorrect generation shape"
    );

    require(
        output.shape() == reference.shape(),
        "Reference shape mismatch"
    );

    require(
        std::memcmp(
            output.data(),
            reference.data(),
            output.nbytes()
        ) == 0,
        "Timed and untimed generation mismatch"
    );
}

void benchmark(
    const fs::path& modelDir,
    const fs::path& inputDir,
    const fs::path& outputPath,
    int warmup,
    int repeat
) {
    std::ofstream csv(outputPath);

    require(
        static_cast<bool>(csv),
        "Cannot create benchmark CSV"
    );

    csv << "backend,batch,prompt_len,new_tokens,"
        << "repeat,ttft_ms,tpot_ms,total_ms,"
        << "throughput,decode_throughput,"
        << "memory_gib,memory_kind,session_setup_ms\n";

    csv << std::fixed << std::setprecision(9);

    constexpr double GIB =
        1024.0 * 1024.0 * 1024.0;

    for (std::size_t i = 0; i < CASES.size(); ++i) {
        const auto& c = CASES[i];

        const int64_t B = c.B;
        const int64_t S = c.S;
        const int64_t N = c.N;

        const int64_t capacity = S + N - 1;

        std::cout
            << "\n========== NATIVE CASE ==========\n"
            << "B=" << B
            << " S=" << S
            << " N=" << N
            << " Capacity=" << capacity
            << std::endl;

        Tensor input = readInput(
            inputDir /
                ("case_" + std::to_string(i) + ".bin"),
            B,
            S
        );

        // 加载权重不计入正式性能测试
        NativeModel model(
            (modelDir / "config.json").string(),
            (modelDir / "model.safetensors").string(),
            capacity
        );

        model.context().synchronize();

        GenerationOptions options;

        options.maxNewTokens = N;
        options.eosTokenIds.clear();

        // 单独统计 Session 和 Workspace 创建开销
        const auto setupStart = Clock::now();

        GreedyGenerator generator(
            model,
            B,
            S,
            options
        );

        model.context().synchronize();

        const double setupMs =
            std::chrono::duration<double, std::milli>(
                Clock::now() - setupStart
            ).count();

        // 第一轮预热采用正常推理路径
        Tensor reference = generator.generate(input);

        require(
            reference.shape() ==
                std::vector<int64_t>{B, N},
            "Incorrect reference output shape"
        );

        // 剩余预热使用计时路径
        for (int w = 1; w < warmup; ++w) {
            GenerationTiming timing;

            Tensor output =
                generator.generate(input, &timing);

            checkOutput(output, reference, B, N);
        }

        // Native 使用固定容量内存，记录已知实际申请量
        const std::size_t bytes =
            weightBytes(model.weights()) +
            model.rope().cosTable().nbytes() +
            model.rope().sinTable().nbytes() +
            generator.allocatedBytes();

        const double memoryGiB =
            static_cast<double>(bytes) / GIB;

        for (int r = 0; r < repeat; ++r) {
            GenerationTiming timing;

            Tensor output =
                generator.generate(input, &timing);

            checkOutput(output, reference, B, N);

            require(
                generator.seqLen() == capacity,
                "Incorrect final cache length"
            );

            require(
                timing.ttftMs > 0.0 &&
                timing.totalMs > timing.ttftMs,
                "Invalid benchmark timing"
            );

            const double decodeMs =
                timing.totalMs - timing.ttftMs;

            const double tpot =
                decodeMs / (N - 1);

            const double throughput =
                1000.0 * B * N / timing.totalMs;

            const double decodeThroughput =
                1000.0 * B * (N - 1) / decodeMs;

            csv << "native,"
                << B << ','
                << S << ','
                << N << ','
                << r + 1 << ','
                << timing.ttftMs << ','
                << tpot << ','
                << timing.totalMs << ','
                << throughput << ','
                << decodeThroughput << ','
                << memoryGiB << ','
                << "native_tracked_allocated,"
                << setupMs << '\n';

            csv.flush();

            std::cout
                << std::fixed << std::setprecision(3)
                << "Repeat " << r + 1 << "/" << repeat
                << " | TTFT=" << timing.ttftMs << " ms"
                << " | TPOT=" << tpot << " ms"
                << " | Total=" << timing.totalMs << " ms"
                << " | Throughput=" << throughput
                << " tok/s"
                << " | Memory=" << memoryGiB << " GiB"
                << std::endl;
        }

        std::cout
            << "[PASS] Timed and untimed outputs match\n"
            << "Session setup: "
            << setupMs << " ms\n";
    }

    require(
        static_cast<bool>(csv),
        "Failed to save benchmark results"
    );
}

}  // namespace

int main(int argc, char** argv) {
    try {
        require(
            argc == 6,
            "Usage: benchmark_native_generation "
            "MODEL_DIR INPUT_DIR OUTPUT_CSV WARMUP REPEAT"
        );

        const int warmup = std::stoi(argv[4]);
        const int repeat = std::stoi(argv[5]);

        require(
            warmup >= 2 && repeat >= 1,
            "Invalid benchmark repeat count"
        );

        benchmark(
            argv[1],
            argv[2],
            argv[3],
            warmup,
            repeat
        );

        std::cout
            << "\n========== NATIVE BENCHMARK COMPLETED ==========\n";

        return 0;
    }
    catch (const std::exception& error) {
        std::cerr
            << "[FAIL] "
            << error.what()
            << '\n';

        return 1;
    }
}
