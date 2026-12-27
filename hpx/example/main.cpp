// SPDX-License-Identifier: GPL-2.0-or-later
#include <fftw3-hpx.h>
#include <hpx/collectives/all_reduce.hpp>
#include <fftw3-hpx-runtime.hpp>
#include <hpx/hpx_init.hpp>
#include <hpx/runtime.hpp>
#include <hpx/runtime_local/get_os_thread_count.hpp>

#include <cstdio>
#include <functional>
#include <limits>

int hpx_main()
{
    fftw_init_threads();
    fftw_plan_with_nthreads(static_cast<int>(hpx::get_os_thread_count()));

    const ptrdiff_t n[] = {64, 48, 32};
    ptrdiff_t nx, x0, ny, y0;
    auto capacity = fftw_hpx_local_size_3d_transposed(n[0], n[1], n[2], &nx, &x0, &ny, &y0);
    auto data = fftw_alloc_complex(capacity);
#ifndef NDEBUG
    if (data)
        for (ptrdiff_t i = 0; i < capacity; ++i)
            data[i][0] = data[i][1] = std::numeric_limits<double>::signaling_NaN();
#endif
    auto plan = fftw_hpx_plan_dft_3d(n[0], n[1], n[2], data, data, FFTW_FORWARD,
                                  FFTW_ESTIMATE | FFTW_HPX_TRANSPOSED_OUT);
    int failed = !plan;
    if (plan) {
        // A unit impulse at the global origin has a constant spectrum.
        for (ptrdiff_t i = 0; i < nx * n[1] * n[2]; ++i) {
            data[i][0] = (x0 == 0 && i == 0) ? 1.0 : 0.0;
            data[i][1] = 0.0;
        }
        failed = fftw_hpx_execute(plan);
        if (!failed)
            for (ptrdiff_t i = 0; i < ny * n[0] * n[2]; ++i)
                if (data[i][0] != 1.0 || data[i][1] != 0.0)
                    failed = 1;
        fftw_hpx_destroy_plan(plan);
    }
    fftw_free(data);
    fftw_cleanup_threads();

    auto result = hpx::collectives::all_reduce("/hpxfftw3/example/",
                                               failed, std::bit_or<int>{}).get();
    if (hpx::get_locality_id() == 0) {
        std::printf("64 x 48 x 32 on %u HPX localities: %s\n",
                    hpx::get_initial_num_localities(), result ? "failed" : "passed");
        hpx::finalize();
    }
    return result;
}

int main(int argc, char** argv)
{
    hpx::init_params params;
    params.cfg = {"hpx.run_hpx_main!=1"};
    fftw_hpx::configure_runtime(params);
    return hpx::init(argc, argv, params);
}
