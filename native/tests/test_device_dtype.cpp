#include "minillm/device.h"
#include "minillm/dtype.h"

#include <iostream>
#include <stdexcept>
#include <string>

namespace
{

void expect(bool condition, const char* message)
{
    if (!condition)
    {
        throw std::runtime_error(message);
    }
}

void testDevice()
{
    using namespace minillm;

    Device default_device;
    Device cpu = Device::cpu();
    Device gpu = Device::cuda(0);

    expect(default_device == cpu,
           "Default device should be CPU");

    expect(cpu.isCPU(), "CPU type mismatch");
    expect(!cpu.isCUDA(), "CPU reported as CUDA");
    expect(cpu.index() == -1, "CPU index mismatch");
    expect(cpu.toString() == "cpu", "CPU name mismatch");

    expect(gpu.isCUDA(), "CUDA type mismatch");
    expect(!gpu.isCPU(), "CUDA reported as CPU");
    expect(gpu.index() == 0, "CUDA index mismatch");
    expect(gpu.toString() == "cuda:0", "CUDA name mismatch");

    expect(cpu != gpu, "Device comparison failed");
    expect(gpu == Device::cuda(0),
           "Same CUDA devices should be equal");

    expect(gpu != Device::cuda(1),
           "Different indices should not be equal");

    std::cout << "[PASS] Device metadata\n";

    bool rejected = false;

    try
    {
        Device invalid = Device::cuda(-1);
        (void)invalid;
    }
    catch (const std::invalid_argument&)
    {
        rejected = true;
    }

    expect(rejected, "Negative CUDA index accepted");

    std::cout << "[PASS] Invalid device index\n";
}

void testDType()
{
    using namespace minillm;

    struct Case
    {
        DType type;
        std::size_t bytes;
        const char* name;
    };

    const Case cases[] =
    {
        {DType::FP16,  2, "FP16"},
        {DType::FP32,  4, "FP32"},
        {DType::BF16,  2, "BF16"},
        {DType::INT32, 4, "INT32"},
        {DType::INT64, 8, "INT64"}
    };

    for (const Case& c : cases)
    {
        expect(dtypeSize(c.type) == c.bytes,
               "DType size mismatch");

        expect(std::string(dtypeName(c.type)) == c.name,
               "DType name mismatch");

        std::cout << "[PASS] " << c.name
                  << ": " << c.bytes << " bytes\n";
    }

    bool size_rejected = false;

    try
    {
        dtypeSize(static_cast<DType>(999));
    }
    catch (const std::invalid_argument&)
    {
        size_rejected = true;
    }

    expect(size_rejected, "Invalid DType size accepted");

    bool name_rejected = false;

    try
    {
        dtypeName(static_cast<DType>(999));
    }
    catch (const std::invalid_argument&)
    {
        name_rejected = true;
    }

    expect(name_rejected, "Invalid DType name accepted");

    std::cout << "[PASS] Invalid DType\n";
}

} // namespace

int main()
{
    try
    {
        testDevice();
        testDType();

        std::cout
            << "[PASS] All Device and DType tests\n";

        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "[FAIL] " << e.what() << '\n';
        return 1;
    }
}
