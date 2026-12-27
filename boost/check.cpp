// SPDX-License-Identifier: BSL-1.0
#include "transpose.hpp"
#include "fftw3-hpx-runtime.hpp"
#include <hpx/hpx_init.hpp>
#include <hpx/runtime.hpp>
#include <cstdio>
#include <functional>

int hpx_main()
{
    world w;
    if (w.size != 2 && w.size != 4) {
        std::fprintf(stderr, "Run this check on two or four HPX localities.\n");
        if (!w.here) hpx::finalize();
        return 2;
    }
    constexpr matrix m{64, 64, 128};
    const auto rows = m.rows / w.size;
    const auto count = rows * m.cols * m.tuple;
    const auto block = rows * rows * m.tuple;
    auto values = std::make_unique_for_overwrite<real[]>(count);
    debug_fill(values.get(), count);
    const auto start = count * w.here;
    for (extent i = 0; i != count; ++i)
        values[i] = static_cast<real>(start + i);
    packet send(block);
    transport link;
    link.open(1, w, block, w.size == 2 ? 2 : 3);
    auto sum = [&](const char* key, int value) {
        return collective::all_reduce(key, value, std::plus<int>{},
            collective::num_sites_arg(w.size), collective::this_site_arg(w.here)).get();
    };
    // Wait for every mailbox to be registered before the first send.
    sum("/hpxt/registered/", 1);
    int failed = 0;
    for (int i = 0; i != 10; ++i) {
        exchange(w, 2, link, send, m, values.get(), values.get(), 0, 0);
        for (extent j = 0; j != count; ++j) {
            const auto index = start + j;
            const auto row = index / m.tuple / m.cols;
            const auto col = index / m.tuple % m.cols;
            const auto transposed = (col * m.rows + row) * m.tuple + index % m.tuple;
            if (values[j] != static_cast<real>(i % 2 ? index : transposed))
                failed = 1;
        }
    }
    const int errors = sum("/hpxt/check/", failed);
    if (!w.here)
        std::printf("%td localities, 10 transposes, %d failures\n", w.size, errors);
    if (!w.here) hpx::finalize();
    return errors ? 1 : 0;
}

int main(int argc, char** argv)
{
    hpx::init_params params;
    params.cfg = {"hpx.run_hpx_main!=1"};
    fftw_hpx::configure_runtime(params);
    return hpx::init(argc, argv, params);
}
