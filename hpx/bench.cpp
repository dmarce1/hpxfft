// SPDX-License-Identifier: GPL-2.0-or-later
#include <fftw3-hpx-runtime.hpp>
#include <hpx/hpx_init.hpp>

extern "C" int bench_main(int, char **);

int hpx_main(int argc, char **argv)
{
    int result = bench_main(argc, argv);
    hpx::finalize();
    return result;
}

int main(int argc, char **argv)
{
    hpx::init_params params;
    fftw_hpx::configure_runtime(params);
    return hpx::init(argc, argv, params);
}
