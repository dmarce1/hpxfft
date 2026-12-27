// SPDX-License-Identifier: BSL-1.0
// Private implementation header for one translation unit in an HPX application.
#pragma once

#include "dependencies.hpp"
#include <hpx/parallel/algorithms/for_loop.hpp>
#include <cmath>
#include "slabs.hpp"

#define HPX_TRANSPOSE_NAME(name) hpxt_##name

namespace {
using real = double;

extent hpxt_isqrt(extent n)
{
    extent q = static_cast<extent>(std::sqrt(static_cast<long double>(n)));
    while (q > 0 && q > n / q)
        --q;
    while (q + 1 <= n / (q + 1))
        ++q;
    return q;
}

struct spawn_data {
    extent min, max;
    void* data;
};

template<class F>
void hpxt_spawn_copy(int jobs, F function, void* data)
{
    hpx::experimental::for_loop(hpx::execution::par, 0, jobs,
        [=](int i) {
            spawn_data range{i, i + 1, data};
            function(&range);
        });
}

} // namespace

#include "exchange.hpp"

#undef HPX_TRANSPOSE_NAME
