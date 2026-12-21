cmake_minimum_required(VERSION 3.20)
project(nbody CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# --- Google Test ---
include(FetchContent)
FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip)
FetchContent_MakeAvailable(googletest)

# --- Google Benchmark ---
include(FetchContent)
FetchContent_Declare(
    benchmark
    GIT_REPOSITORY https://github.com/google/benchmark.git
    GIT_TAG        v1.8.3
)
set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(benchmark)

option(NBODY_HAVE_OPENMP "Enable OpenMP" ON)
option(NBODY_HAVE_SIMD "Enable AVX2 SIMD acceleration" ON)

add_library(nbody_core
    src/naive.cpp
    src/octree.cpp
    src/octreeV1.cpp)
target_include_directories(nbody_core PUBLIC include)

if(CMAKE_CXX_COMPILER_ID MATCHES "IntelLLVM")
    target_compile_options(nbody_core PRIVATE -O3 -xHost)
else()
    target_compile_options(nbody_core PRIVATE -O2 -Wall -Wextra)
endif()

find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(nbody_core PUBLIC OpenMP::OpenMP_CXX)
    target_compile_definitions(nbody_core PUBLIC NBODY_HAVE_OPENMP)
endif()

if(NBODY_HAVE_SIMD)
    target_compile_definitions(nbody_core PUBLIC NBODY_HAVE_SIMD)
    target_compile_options(nbody_core PRIVATE -mavx2 -mfma)
endif()

add_executable(nbody_tests tests/accuracy_tests.cpp)
target_link_libraries(nbody_tests PRIVATE nbody_core GTest::gtest_main)
target_compile_definitions(nbody_tests PRIVATE
    TEST_DATA_DIR="${CMAKE_SOURCE_DIR}/test_data")

enable_testing()
include(GoogleTest)
gtest_discover_tests(nbody_tests)

add_executable(nbody_perf tests/perf_tests.cpp)
target_link_libraries(nbody_perf PRIVATE nbody_core benchmark::benchmark_main)
target_compile_definitions(nbody_perf PRIVATE
    TEST_DATA_DIR="${CMAKE_SOURCE_DIR}/test_data")
