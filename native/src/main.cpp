#include "minillm/smoke_test.h"

#include <exception>
#include <iostream>
#include <string>

int main(int argc, char* argv[])
{
    if (argc != 2 ||
        std::string(argv[1]) != "--smoke")
    {
        std::cout << "Usage: minillm_cli --smoke\n";
        return 1;
    }

    try
    {
        std::cout << "MiniLLM-CUDA Native Runtime\n";

        minillm::runCudaSmokeTest();

        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "[FAIL] "
                  << e.what()
                  << '\n';

        return 1;
    }
}
