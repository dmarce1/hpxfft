// SPDX-License-Identifier: BSL-1.0 OR GPL-2.0-or-later
#pragma once

#include "dependencies.hpp"

namespace {
namespace collective = hpx::collectives;
using extent = std::ptrdiff_t;

struct slab {
    extent size, start;
};

struct world {
    extent size = hpx::get_initial_num_localities();
    extent here = hpx::get_locality_id();

    slab partition(extent n, extent rank) const
    {
        const extent q = n / size, r = n % size;
        return {q + (rank < r), q * rank + std::min(rank, r)};
    }
};

extent product(extent a, extent b)
{
    if (a <= 0 || b <= 0 || a > std::numeric_limits<extent>::max() / b)
        throw std::invalid_argument("invalid or overflowing FFT dimensions");
    return a * b;
}

// A matrix of contiguous tuples. Rows are distributed over localities.
struct matrix {
    extent rows, cols, tuple;

    matrix transposed() const { return {cols, rows, tuple}; }
    extent count(world w) const { return w.partition(rows, w.here).size * cols * tuple; }
};
} // namespace
