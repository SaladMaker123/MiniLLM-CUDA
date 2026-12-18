#include "minillm/operators.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace minillm;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template<typename F>
void expectThrow(F fn, const char* message) {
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
float rounded(float x) {
    return static_cast<float>(static_cast<T>(x));
}

template<typename T>
void fill(Tensor& tensor, int mode = 0) {
    auto* p = static_cast<T*>(tensor.data());

    for (std::size_t i = 0; i < tensor.numel(); ++i) {
        float value;

        if (mode == 1) {
            value = std::cos(
                static_cast<float>(i % 1000) * 0.013f
            );
        } else if (mode == 2) {
            value = std::sin(
                static_cast<float>(i % 1000) * 0.013f
            );
        } else {
            value = static_cast<float>(
                static_cast<int>((i * 17) % 113) - 56
            ) * 0.0625f;
        }

        p[i] = static_cast<T>(value);
    }
}

void close(
    float actual,
    float expected,
    float atol,
    float rtol
) {
    if (std::isnan(expected)) {
        require(
            std::isnan(actual),
            "Expected NaN"
        );
        return;
    }

    require(
        std::isfinite(actual) &&
        std::fabs(actual - expected) <=
            atol + rtol * std::fabs(expected),
        "Numerical mismatch"
    );
}

void save(
    const std::string& path,
    const Tensor& tensor
) {
    std::ofstream out(path, std::ios::binary);

    require(
        out.is_open(),
        "Cannot create numerical fixture"
    );

    out.write(
        static_cast<const char*>(tensor.data()),
        static_cast<std::streamsize>(tensor.nbytes())
    );

    require(
        static_cast<bool>(out),
        "Cannot write numerical fixture"
    );
}

template<typename T>
void checkRotation(
    const Tensor& input,
    const Tensor& cos,
    const Tensor& sin,
    const Tensor& output
) {
    const auto* x =
        static_cast<const T*>(input.data());

    const auto* c =
        static_cast<const T*>(cos.data());

    const auto* s =
        static_cast<const T*>(sin.data());

    const auto* y =
        static_cast<const T*>(output.data());

    int64_t tokens = input.shape()[0];
    int64_t heads = input.shape()[1];
    int64_t D = input.shape()[2];

    for (int64_t t = 0; t < tokens; ++t) {
        for (int64_t h = 0; h < heads; ++h) {
            for (int64_t d = 0; d < D / 2; ++d) {
                int64_t a = (t * heads + h) * D + d;
                int64_t b = a + D / 2;
                int64_t p = t * (D / 2) + d;

                float x0 = static_cast<float>(x[a]);
                float x1 = static_cast<float>(x[b]);
                float cv = static_cast<float>(c[p]);
                float sv = static_cast<float>(s[p]);

                // 匹配原有 RoPE 的分步舍入
                float e0 = rounded<T>(
                    rounded<T>(x0 * cv) -
                    rounded<T>(x1 * sv)
                );

                float e1 = rounded<T>(
                    rounded<T>(x1 * cv) +
                    rounded<T>(x0 * sv)
                );

                close(
                    static_cast<float>(y[a]),
                    e0, 1e-3f, 1e-3f
                );

                close(
                    static_cast<float>(y[b]),
                    e1, 1e-3f, 1e-3f
                );
            }
        }
    }
}

template<typename T>
void testRope(
    int tokens,
    int Hq,
    int Hk,
    int D,
    DType dtype,
    const CudaContext& context,
    const std::string& dir,
    std::ofstream& manifest
) {
    Tensor Q({tokens, Hq, D}, dtype);
    Tensor K({tokens, Hk, D}, dtype);
    Tensor C({tokens, D / 2}, dtype);
    Tensor S({tokens, D / 2}, dtype);

    fill<T>(Q);
    fill<T>(K);
    fill<T>(C, 1);
    fill<T>(S, 2);

    const Device device = context.device();

    Tensor q = Q.to(device);
    Tensor k = K.to(device);
    Tensor c = C.to(device);
    Tensor s = S.to(device);

    Tensor qo(Q.shape(), dtype, device);
    Tensor ko(K.shape(), dtype, device);

    void* qa = qo.data();
    void* ka = ko.data();

    ops::rope(q, k, c, s, qo, ko, context);

    context.synchronize();

    Tensor QOut = qo.to(Device::cpu());
    Tensor KOut = ko.to(Device::cpu());

    checkRotation<T>(Q, C, S, QOut);
    checkRotation<T>(K, C, S, KOut);

    require(
        qo.data() == qa && ko.data() == ka,
        "RoPE output address changed"
    );

    std::string type =
        dtype == DType::FP16 ? "fp16" : "fp32";

    if (manifest.is_open()) {
        std::string name =
            "rope_" + type + "_" +
            std::to_string(tokens) + "_" +
            std::to_string(Hq) + "_" +
            std::to_string(Hk) + "_" +
            std::to_string(D);

        save(dir + "/" + name + "_q.bin", Q);
        save(dir + "/" + name + "_k.bin", K);
        save(dir + "/" + name + "_c.bin", C);
        save(dir + "/" + name + "_s.bin", S);
        save(dir + "/" + name + "_qo.bin", QOut);
        save(dir + "/" + name + "_ko.bin", KOut);

        manifest
            << "rope " << type << ' '
            << tokens << ' ' << Hq << ' '
            << Hk << ' ' << D << ' '
            << name << '\n';
    }

    std::cout
        << "[PASS] RoPE " << type
        << " T=" << tokens
        << " Hq=" << Hq
        << " Hk=" << Hk
        << " D=" << D << '\n';
}

void testSoftmax(
    int M,
    int N,
    const CudaContext& context,
    const std::string& dir,
    std::ofstream& manifest,
    const std::string& suffix = "",
    const std::vector<float>& special = {}
) {
    Tensor X({M, N}, DType::FP16);

    fill<__half>(X);

    if (!special.empty()) {
        require(
            special.size() == X.numel(),
            "Invalid special case"
        );

        auto* p = static_cast<__half*>(X.data());

        for (std::size_t i = 0; i < special.size(); ++i) {
            p[i] = __float2half_rn(special[i]);
        }
    }

    Tensor x = X.to(context.device());

    Tensor y(
        X.shape(),
        DType::FP16,
        context.device()
    );

    void* address = y.data();

    ops::softmax(x, y, context);

    context.synchronize();

    Tensor Y = y.to(Device::cpu());

    const auto* xp =
        static_cast<const __half*>(X.data());

    const auto* yp =
        static_cast<const __half*>(Y.data());

    for (int row = 0; row < M && N > 0; ++row) {
        float maximum =
            -std::numeric_limits<float>::infinity();

        bool invalid = false;

        for (int col = 0; col < N; ++col) {
            float v = __half2float(
                xp[row * N + col]
            );

            if (
                std::isnan(v) ||
                (std::isinf(v) && v > 0)
            ) {
                invalid = true;
            }

            maximum = std::max(maximum, v);
        }

        invalid = invalid || !std::isfinite(maximum);

        double sum = 0.0;

        if (!invalid) {
            for (int col = 0; col < N; ++col) {
                sum += std::exp(
                    static_cast<double>(
                        __half2float(xp[row * N + col])
                    ) - maximum
                );
            }
        }

        for (int col = 0; col < N; ++col) {
            float expected;

            if (invalid) {
                expected =
                    std::numeric_limits<float>::quiet_NaN();
            } else {
                expected = rounded<__half>(
                    static_cast<float>(
                        std::exp(
                            static_cast<double>(
                                __half2float(
                                    xp[row * N + col]
                                )
                            ) - maximum
                        ) / sum
                    )
                );
            }

            close(
                __half2float(yp[row * N + col]),
                expected,
                1e-5f, 1e-3f
            );
        }
    }

    require(
        y.data() == address,
        "Softmax output address changed"
    );

    if (manifest.is_open() && X.numel() > 0) {
        std::string name =
            "softmax_" + std::to_string(M) +
            "_" + std::to_string(N) +
            suffix;

        save(dir + "/" + name + "_x.bin", X);
        save(dir + "/" + name + "_y.bin", Y);

        manifest
            << "soft fp16 "
            << M << ' ' << N
            << " 0 0 " << name << '\n';
    }

    std::cout
        << "[PASS] Softmax "
        << M << "x" << N
        << suffix << '\n';
}

void specialTests(
    const CudaContext& context,
    const std::string& dir,
    std::ofstream& manifest
) {
    const float inf =
        std::numeric_limits<float>::infinity();

    const float nan =
        std::numeric_limits<float>::quiet_NaN();

    testSoftmax(
        1, 4, context, dir, manifest,
        "_negative", {-1, -2, -3, -4}
    );

    testSoftmax(
        1, 4, context, dir, manifest,
        "_large", {1000, 1001, 1002, 1003}
    );

    testSoftmax(
        1, 4, context, dir, manifest,
        "_range", {-65504, -100, 100, 65504}
    );

    testSoftmax(
        1, 4, context, dir, manifest,
        "_masked", {1, 2, -inf, -inf}
    );

    testSoftmax(
        1, 4, context, dir, manifest,
        "_all_inf", {-inf, -inf, -inf, -inf}
    );

    testSoftmax(
        1, 4, context, dir, manifest,
        "_positive_inf", {1, 2, inf, 4}
    );

    testSoftmax(
        1, 4, context, dir, manifest,
        "_nan", {1, 2, nan, 4}
    );

    testSoftmax(0, 128, context, dir, manifest);
    testSoftmax(4, 0, context, dir, manifest);

    const Device device = context.device();

    Tensor x({2, 8}, DType::FP16, device);
    Tensor y({2, 9}, DType::FP16, device);
    Tensor fp32({2, 8}, DType::FP32, device);
    Tensor cpu({2, 8}, DType::FP16);

    expectThrow([&] {
        ops::softmax(x, y, context);
    }, "Softmax rejects mismatched shape");

    expectThrow([&] {
        ops::softmax(fp32, fp32, context);
    }, "Softmax rejects FP32");

    expectThrow([&] {
        ops::softmax(cpu, x, context);
    }, "Softmax rejects CPU input");

    expectThrow([&] {
        ops::softmax(x, x, context);
    }, "Softmax rejects output alias");

    Tensor q({1, 14, 64}, DType::FP16, device);
    Tensor k({1, 2, 64}, DType::FP16, device);
    Tensor c({1, 32}, DType::FP16, device);
    Tensor s({1, 32}, DType::FP16, device);

    Tensor qo(q.shape(), DType::FP16, device);
    Tensor ko(k.shape(), DType::FP16, device);

    Tensor badCos(
        {1, 31}, DType::FP16, device
    );

    expectThrow([&] {
        ops::rope(
            q, k, badCos, s,
            qo, ko, context
        );
    }, "RoPE rejects invalid coefficient shape");

    expectThrow([&] {
        ops::rope(
            q, k, c, s,
            q, ko, context
        );
    }, "RoPE rejects output alias");

    Tensor eq({0, 14, 64}, DType::FP16, device);
    Tensor ek({0, 2, 64}, DType::FP16, device);
    Tensor ec({0, 32}, DType::FP16, device);
    Tensor es({0, 32}, DType::FP16, device);

    Tensor eqo(eq.shape(), DType::FP16, device);
    Tensor eko(ek.shape(), DType::FP16, device);

    ops::rope(
        eq, ek, ec, es,
        eqo, eko, context
    );

    context.synchronize();

    std::cout << "[PASS] Empty RoPE\n";
}

int main(int argc, char** argv) {
    try {
        CudaContext context(Device::cuda(0));

        std::string mode =
            argc > 1 ? argv[1] : "--full";

        std::string dir;

        std::ofstream manifest;

        if (mode == "--dump") {
            require(argc == 3, "Missing dump directory");

            dir = argv[2];

            manifest.open(dir + "/manifest.txt");

            require(
                manifest.is_open(),
                "Cannot open manifest"
            );
        }

        if (mode != "--special") {
            testRope<__half>(
                1, 14, 2, 64,
                DType::FP16, context, dir, manifest
            );

            testRope<__half>(
                129, 14, 2, 64,
                DType::FP16, context, dir, manifest
            );

            testRope<__half>(
                17, 14, 2, 128,
                DType::FP16, context, dir, manifest
            );

            testRope<__half>(
                3, 4, 2, 32,
                DType::FP16, context, dir, manifest
            );

            testRope<float>(
                17, 14, 2, 64,
                DType::FP32, context, dir, manifest
            );

            testRope<float>(
                3, 3, 1, 18,
                DType::FP32, context, dir, manifest
            );

            for (int n : {
                1, 63, 128, 257,
                1024, 1025, 4097
            }) {
                testSoftmax(
                    4, n, context, dir, manifest
                );
            }
        }

        if (mode != "--quick") {
            specialTests(context, dir, manifest);

            for (int n : {
                64, 65, 129, 512, 513, 4096
            }) {
                testSoftmax(
                    4, n, context, dir, manifest
                );
            }
        }

        if (mode == "--full" || mode == "--dump") {
            for (int t : {128, 192, 193, 512}) {
                testRope<__half>(
                    t, 14, 2, 64,
                    DType::FP16, context, dir, manifest
                );
            }

            for (int t : {
                160, 161, 224, 225,
                512, 513, 1536, 1537
            }) {
                testRope<__half>(
                    t, 14, 2, 128,
                    DType::FP16, context, dir, manifest
                );
            }

            testSoftmax(
                129, 127, context, dir, manifest
            );

            testSoftmax(
                8192, 128, context, dir, manifest
            );

            testSoftmax(
                8192, 124, context, dir, manifest
            );

            testSoftmax(
                8192, 127, context, dir, manifest
            );

            testSoftmax(
                512, 512, context, dir, manifest
            );

            testSoftmax(
                512, 1024, context, dir, manifest
            );

            testSoftmax(
                129, 2048, context, dir, manifest
            );

            testSoftmax(
                14, 32768, context, dir, manifest
            );
        }

        std::cout
            << "[PASS] All native RoPE and Softmax tests\n";

        return 0;

    } catch (const std::exception& error) {
        std::cerr << "[FAIL] "
                  << error.what() << '\n';

        return 1;
    }
}
