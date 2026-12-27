cmake_minimum_required(VERSION 3.18)
project(fft_comparison LANGUAGES C CXX)

# Include the checkout in a separate directory to keep its headers and
# link interfaces out of the stock FFTW benchmark.
set(BUILD_TESTS OFF)
set(BUILD_SHARED_LIBS OFF)
set(ENABLE_HPX ON)
set(ENABLE_SSE2 ON)
set(ENABLE_AVX ON)
set(ENABLE_AVX2 ON)
set(DISABLE_FORTRAN ON)
add_subdirectory(../.. fftw)
add_executable(bench_hpx driver.cpp)
target_compile_definitions(bench_hpx PRIVATE USE_HPX)
target_link_libraries(bench_hpx PRIVATE fftw3_hpx)

add_executable(bench_verify EXCLUDE_FROM_ALL ../test.cpp)
target_link_libraries(bench_verify PRIVATE fftw3_hpx)

find_package(MPI REQUIRED COMPONENTS CXX)
find_package(Threads REQUIRED)
add_executable(bench_stock driver.cpp)
target_compile_features(bench_stock PRIVATE cxx_std_20)
target_include_directories(bench_stock PRIVATE "${STOCK_PREFIX}/include")
target_link_libraries(bench_stock PRIVATE
  "${STOCK_PREFIX}/lib/libfftw3_mpi.a"
  "${STOCK_PREFIX}/lib/libfftw3_threads.a"
  "${STOCK_PREFIX}/lib/libfftw3.a"
  MPI::MPI_CXX Threads::Threads m)
