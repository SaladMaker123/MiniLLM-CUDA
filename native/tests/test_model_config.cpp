#include "minillm/model_config.h"

#include <cmath>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace minillm;

void check(bool condition, const char* name)
{
    if (!condition) {
        throw std::runtime_error(name);
    }

    std::cout << "[PASS] " << name << '\n';
}

int main(int argc, char** argv)
{
    if (argc != 2 && argc != 3) {
        std::cerr << "Usage: test_model_config <config.json> "
                     "[--expect-invalid]\n";
        return 1;
    }

    const bool expectInvalid =
        argc == 3 && std::string(argv[2]) == "--expect-invalid";

    if (expectInvalid) {
        try {
            loadModelConfig(argv[1]);
        }
        catch (const std::exception& e) {
            std::cout << "[PASS] Invalid config rejected: "
                      << e.what() << '\n';
            return 0;
        }

        std::cerr << "[FAIL] Invalid config accepted\n";
        return 1;
    }

    try {
        const ModelConfig config = loadModelConfig(argv[1]);

        check(config.hiddenSize == 896, "Hidden size");
        check(config.intermediateSize == 4864, "MLP size");
        check(config.numHiddenLayers == 24, "Layer count");
        check(config.numAttentionHeads == 14, "Query heads");
        check(config.numKeyValueHeads == 2, "KV heads");
        check(config.headDim == 64, "Head dimension");
        check(config.groupSize == 7, "GQA group size");
        check(config.vocabSize == 151936, "Vocabulary size");

        check(config.maxPositionEmbeddings == 32768,
              "Maximum positions");

        check(config.ropeTheta == 1000000.0, "RoPE theta");

        check(std::abs(config.rmsNormEps - 1e-6) < 1e-12,
              "RMSNorm epsilon");

        check(config.tieWordEmbeddings,
              "Tied embedding weights");

        check(config.bosTokenId == 151643, "BOS token");
        check(config.eosTokenId == 151645, "EOS token");

        std::cout << "[PASS] All model config tests passed\n";

        return 0;
    }
    catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << '\n';
        return 1;
    }
}
