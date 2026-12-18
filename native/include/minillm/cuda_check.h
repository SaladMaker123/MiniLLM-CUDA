#pragma once

#include <cuda_runtime_api.h>

#include <stdexcept>
#include <string>

namespace minillm
{

inline void checkCuda(
    cudaError_t status,
    const char* operation,
    const char* file,
    int line)
{
    if (status != cudaSuccess)
    {
        throw std::runtime_error(
            std::string(file) + ":" +
            std::to_string(line) + " | " +
            operation + " | " +
            cudaGetErrorString(status)
        );
    }
}

} // namespace minillm

#define CUDA_CHECK(expr) \
    ::minillm::checkCuda( \
        (expr), #expr, __FILE__, __LINE__)
