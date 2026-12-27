// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>

#include <fftw3-hpx.h>

namespace fftw_hpx {

// Real convolution on an even m^d mesh. The input occupies [g,g+n)^d,
// the requested output [0,n+2g)^d. The transposed spectrum and FFTW's
// unnormalized scaling are identical to a full padded transform.
// Call collectively on HPX tasks. No requirement that slab counts divide
// any of the dimensions. Use the same buffer for both directions.
class PrunedPlan {
    using Index = std::ptrdiff_t;
    using Local = std::unique_ptr<fftw_plan_s, decltype(&fftw_destroy_plan)>;
    using Transpose = std::unique_ptr<fftw_hpx_plan_s, decltype(&fftw_hpx_destroy_plan)>;
    using Dim = fftw_iodim64;

    Index const n, m, g, w, r, y, lanes;
    bool const three;
    Index in = 0, out = 0, modes = 0, offset = 0, size = 0;
    double *base = nullptr;
    Transpose send{nullptr, fftw_hpx_destroy_plan}, receive{nullptr, fftw_hpx_destroy_plan};
    Local realForward{nullptr, fftw_destroy_plan}, realInverse{nullptr, fftw_destroy_plan};
    Local middle{nullptr, fftw_destroy_plan}, undoMiddle{nullptr, fftw_destroy_plan};
    Local leading{nullptr, fftw_destroy_plan}, undoLeading{nullptr, fftw_destroy_plan};

    static fftw_complex *complexData(double *p) {
        return reinterpret_cast<fftw_complex *>(p);
    }

    fftw_plan columns(double *p, Index count, Index stride, int sign) const {
        Dim const axis{m, stride, stride};
        Dim const batch[]{{count, m * stride, m * stride}, {stride, 1, 1}};
        return fftw_plan_guru64_dft(1, &axis, 2, batch,
            complexData(p), complexData(p), sign, FFTW_ESTIMATE);
    }

public:
    PrunedPlan(int dimensions, int source, int padded, int halo)
      : n(source), m(padded), g(halo), w(n + 2 * g), r(m / 2 + 1)
      , y(dimensions == 3 ? m : r), lanes(dimensions == 3 ? r : 1)
      , three(dimensions == 3) {
        if ((dimensions != 2 && dimensions != 3) || n <= 0 || g < 0 || m < w || m % 2)
            throw std::invalid_argument("Invalid pruned FFT geometry");
        Index const input[]{n, y}, output[]{w, y}, full[]{m, y};
        Index x0, y0, rows;
        auto const capacity = fftw_hpx_local_size_many_transposed(2, full, 2 * lanes,
            &rows, &x0, &modes, &y0);
        if (capacity < 0 ||
            fftw_hpx_local_size_many_transposed(2, input, 2 * lanes, &in, &x0, &rows, &y0) < 0 ||
            fftw_hpx_local_size_many_transposed(2, output, 2 * lanes, &out, &x0, &rows, &y0) < 0 ||
            capacity > (std::numeric_limits<Index>::max() / Index(sizeof(double)) - 7) / 2)
            throw std::overflow_error("Invalid pruned FFT partition");
        // Compact transposes need disjoint input and output. The high
        // part becomes disposable before expanding the leading axis.
        offset = (modes * w * 2 * lanes + 7) / 8 * 8;
        size = std::max(modes * m * 2 * lanes, offset + out * y * 2 * lanes);
    }

    Index doubles() const { return std::max<Index>(1, size); }
    double *spatial() const { return base + offset; }

    // Check success on all localities before executing a plan.
    bool bind(double *arena) {
        base = arena;
        auto *const p = spatial();
        send.reset(fftw_hpx_plan_many_transpose(n, y, 2 * lanes, p, base));
        receive.reset(fftw_hpx_plan_many_transpose(y, w, 2 * lanes, base, p));
        Dim const axis{m, 1, 1};
        Index const stride = y * lanes;
        if (in) {
            auto *const a = p + (three ? g * 2 * r : 0);
            Dim const batch[]{{in, 2 * stride, stride}, {n, 2 * r, r}};
            realForward.reset(fftw_plan_guru64_dft_r2c(1, &axis, three ? 2 : 1, batch,
                a, complexData(a), FFTW_ESTIMATE));
            if (three)
                middle.reset(columns(p, in, r, FFTW_FORWARD));
        }
        if (out) {
            Dim const batch[]{{out, stride, 2 * stride}, {w, r, 2 * r}};
            realInverse.reset(fftw_plan_guru64_dft_c2r(1, &axis, three ? 2 : 1, batch,
                complexData(p), p, FFTW_ESTIMATE));
            if (three)
                undoMiddle.reset(columns(p, out, r, FFTW_BACKWARD));
        }
        if (modes) {
            leading.reset(columns(base, modes, lanes, FFTW_FORWARD));
            undoLeading.reset(columns(base, modes, lanes, FFTW_BACKWARD));
        }
        return send && receive && (!in || (realForward && (!three || middle))) &&
            (!out || (realInverse && (!three || undoMiddle))) && (!modes || (leading && undoLeading));
    }

    // Fill only physical lines. Zero rows bypass the real transform,
    // and zero planes are inserted only after the forward transpose.
    void load(double const *source, double scale) const {
        auto *line = spatial();
        for (Index i = 0; i < in; ++i) {
            if (three)
                line = std::fill_n(line, g * 2 * r, 0.);
            for (Index j = 0; j < (three ? n : 1); ++j, source += n, line += 2 * r) {
                std::fill_n(line, g, 0.);
                for (Index k = 0; k < n; ++k)
                    line[g + k] = source[k] * scale;
                std::fill(line + g + n, line + m, 0.);
            }
            if (three)
                line = std::fill_n(line, (m - n - g) * 2 * r, 0.);
        }
    }

    void forward() const {
        if (realForward)
            fftw_execute(realForward.get());
        if (middle)
            fftw_execute(middle.get());
        if (fftw_hpx_execute(send.get()))
            throw std::runtime_error("Pruned forward transpose failed");
        Index const tuple = 2 * lanes;
        for (Index i = modes; i-- > 0;) {
            auto *const row = base + i * m * tuple;
            std::memmove(row + g * tuple, base + i * n * tuple, n * tuple * sizeof(double));
            std::fill_n(row, g * tuple, 0.);
            std::fill(row + (g + n) * tuple, row + m * tuple, 0.);
        }
        if (leading)
            fftw_execute(leading.get());
    }

    void inverse() const {
        if (undoLeading)
            fftw_execute(undoLeading.get());
        Index const tuple = 2 * lanes;
        for (Index i = 1; i < modes; ++i)
            std::memmove(base + i * w * tuple, base + i * m * tuple, w * tuple * sizeof(double));
        if (fftw_hpx_execute(receive.get()))
            throw std::runtime_error("Pruned inverse transpose failed");
        if (undoMiddle)
            fftw_execute(undoMiddle.get());
        if (realInverse)
            fftw_execute(realInverse.get());
    }
};

}    // namespace fftw_hpx
