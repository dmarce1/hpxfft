// SPDX-License-Identifier: GPL-2.0-or-later
// FFTW planning and the adapter to the separately licensed HPX transpose.
#include "../boost/dependencies.hpp"

#include "fftw3-hpx.h"
extern "C" {
#include "threads/threads.h"
}

using real = R;

namespace {
// Some development snapshots identify as 2.0.0 but can strand work
// on exited workers during MPI shutdown (HPX #7864).
#if HPX_VERSION_FULL == 0x020000
template<class Scheduler> constexpr bool drains_queues = requires(Scheduler& scheduler) {
    scheduler.leave_scheduling_loop();
};
static_assert(drains_queues<hpx::threads::policies::scheduler_base>,
    "Use the released HPX 2.0.0 with the scheduler shutdown fix (#7864)");
#endif
using scalar_pair = X(complex);
using dim = X(iodim64);

enum class transform { dft, r2c, c2r, r2r, transpose };

} // namespace

#include "../boost/slabs.hpp"

namespace {
matrix shape(int rank, const extent* n, extent howmany, bool packed = false)
{
    if (rank < 2 || !n || n[rank - 1] <= 0)
        throw std::invalid_argument("expected at least two positive dimensions");
    auto length = [=](int i) {
        return packed && i == rank - 1 ? n[i] / 2 + 1 : n[i];
    };
    matrix m{n[0], length(1), howmany};
    for (int i = 2; i < rank; ++i)
        m.tuple = product(m.tuple, length(i));
    product(product(m.rows, m.cols), m.tuple);
    return m;
}

// Six-step DFT, as in mpi/dft-rank1.c. Reversing the factor order
// makes the forward output distribution the inverse input distribution.
matrix factor(world w, extent n, int sign, extent howmany)
{
    product(product(n, howmany), 2 * sizeof(real));
    if (sign != FFTW_FORWARD && sign != FFTW_BACKWARD)
        throw std::invalid_argument("invalid direction");
    if (w.size == 1)
        return {1, n, howmany};
    extent r = X(isqrt)(n);
    while (r > 1 && n % r)
        --r;
    if (r < 2)
        throw std::invalid_argument("distributed 1D DFT requires composite length");
    return sign == FFTW_FORWARD ? matrix{r, n/r, howmany} : matrix{n/r, r, howmany};
}

} // namespace

#define HPX_TRANSPOSE_NAME(name) X(name)
#include "../boost/exchange.hpp"
#undef HPX_TRANSPOSE_NAME

namespace {
scalar_pair* pairs(real* p) { return reinterpret_cast<scalar_pair*>(p); }

// Guru64 retains ptrdiff_t strides for large slabs. The last real dimension
// is padded to 2*(n/2+1) even out of place, matching FFTW's distributed ABI.
X(plan) trailing(transform type, int rank, const extent* n, extent rows,
                 extent howmany, real* in, real* out, int sign,
                 const X(r2r_kind)* kinds, unsigned flags)
{
    auto dims = std::make_unique_for_overwrite<dim[]>(rank);
#ifndef NDEBUG
    std::memset(dims.get(), 0xff, rank * sizeof(dim));
#endif
    extent is = howmany, os = howmany;
    for (int i = rank - 1; i >= 0; --i) {
        dims[i] = {n[i], is, os};
        if (i == rank - 1 && (type == transform::r2c || type == transform::c2r)) {
            const extent nc = n[i] / 2 + 1;
            is *= (type == transform::r2c ? 2 : 1) * nc;
            os *= (type == transform::c2r ? 2 : 1) * nc;
        } else {
            is *= n[i];
            os *= n[i];
        }
    }
    const dim batch[] = {{rows, is, os}, {howmany, 1, 1}};
    switch (type) {
    case transform::r2c:
        return X(plan_guru64_dft_r2c)(rank, dims.get(), 2, batch, in, pairs(out), flags);
    case transform::c2r:
        return X(plan_guru64_dft_c2r)(rank, dims.get(), 2, batch, pairs(in), out, flags);
    case transform::r2r:
        return X(plan_guru64_r2r)(rank, dims.get(), 2, batch, in, out, kinds, flags);
    default:
        return X(plan_guru64_dft)(rank, dims.get(), 2, batch, pairs(in), pairs(out), sign, flags);
    }
}

// Axis zero is local in the transposed layout [local_n1][n0][tuple].
X(plan) leading(matrix m, extent rows, real* in, real* out, int sign,
                const X(r2r_kind)* kinds, unsigned flags)
{
    const dim axis{m.rows, m.tuple, m.tuple};
    const dim batch[] = {{rows, m.rows * m.tuple, m.rows * m.tuple}, {m.tuple, 1, 1}};
    if (kinds)
        return X(plan_guru64_r2r)(1, &axis, 2, batch, in, out, kinds, flags);
    return X(plan_guru64_dft)(1, &axis, 2, batch, pairs(in), pairs(out), sign, flags);
}
} // namespace

// At most three transposes, two local FFTs and a twiddle pass (1D).
// The schedule and FFTW scratch space are reused on every execution.
struct X(hpx_plan_s) {
    world w;
    const int workers = X(planner_nthreads)();
    const extent limit = w.size > 1 ? buffer_limit("HPXFFTW_STRIP_KIB", 8192) : 0;
    const bool rendezvous = w.size > 1 && rendezvous_enabled();
    transport link;
    real* scratch = nullptr;
    exchange_buffers buffers;
    struct stage {
        X(plan) local;
        matrix layout;
        real *in, *out;
        int twiddle_sign;
        extent tile = 0;
    };
    stage steps[6];
    triggen* roots = nullptr;
    int count = 0;
    extent copy_back = 0;
    bool failed = false;

    ~X(hpx_plan_s)()
    {
        for (int i = 0; i < count; ++i)
            if (steps[i].local)
                X(destroy_plan)(steps[i].local);
        if (roots)
            X(triggen_destroy)(roots);
        X(free)(scratch);
    }

    real* workspace(extent size)
    {
        if (size) {
            scratch = X(alloc_real)(size);
            if (!scratch)
                throw std::bad_alloc();
            debug_fill(scratch, size);
        }
        return scratch;
    }

    void fft(X(plan) p)
    {
        if (!p)
            throw std::runtime_error("FFTW could not create a local plan");
        steps[count++] = {p, {}, nullptr, nullptr, 0};
    }

    void transpose(matrix m, real* src, real* dst)
    {
        steps[count++] = {nullptr, m, src, dst, 0};
    }

    void prepare_buffers(std::size_t id)
    {
        if (w.size == 1)
            return;
        extent capacity = 0, inbound = 0;
        // Limit extra receive storage per rank. Every transpose must
        // use the same single-packet schedule and identical slot size.
        const extent extra = rendezvous && (w.size == 2 || w.size == 4)
            ? buffer_limit("HPXFFTW_PEER_KIB", 1024) : 0;
        bool direct = extra != 0;
        for (int i = 0; i < count; ++i) {
            auto& s = steps[i];
            if (s.local || s.twiddle_sign)
                continue;
            const matrix m = s.layout;
            if (direct) {
                const extent side = m.rows / w.size;
                direct = m.rows == m.cols && m.rows % w.size == 0;
                if (direct) {
                    const extent block = side * side * m.tuple;
                    direct = (!inbound || inbound == block) &&
                        (!limit || block <= limit) && block <= extra / (w.size == 2 ? 1 : 2);
                }
            }
            if (rendezvous)
                s.tile = tile_side(w, m, limit);
            for (extent peer = 0; peer < w.size; ++peer) {
                if (peer == w.here)
                    continue;
                for_strips(w, peer, m, limit, s.tile, [&](region from, region to, region = {}) {
                    const extent size = to.rows.size * to.cols.size * m.tuple;
                    if (rendezvous)
                        inbound = std::max(inbound, size);
                    else
                        buffers.expect(size, w.size);
                    if (from.rows.size > 1 && from.cols.size != m.cols)
                        capacity = std::max(capacity, from.rows.size * from.cols.size * m.tuple);
                });
            }
        }
        if (capacity)
            buffers.send = packet(capacity);
        if (rendezvous)
            link.open(id, w, inbound, direct ? (w.size == 2 ? 2 : 3) : 1);
    }

    static bool reusable(real* in, real* out, unsigned flags)
    {
        return in != out && (flags & FFTW_DESTROY_INPUT) && !(flags & FFTW_PRESERVE_INPUT);
    }

    void build_1d(extent n, extent howmany, real* in, real* out, int sign, unsigned flags)
    {
        const matrix m = factor(w, n, sign, howmany);
        const matrix data{m.rows, m.cols, 2 * howmany};
        const extent nx = w.partition(m.rows, w.here).size;
        const extent ny = w.partition(m.cols, w.here).size;
        if ((nx && !in) || (ny && !out))
            throw std::invalid_argument("missing 1D data");
        if (w.size == 1) {
            fft(trailing(transform::dft, 1, &n, 1, howmany, in, out, sign, nullptr, flags));
            return;
        }
        // Equal factors allow all subsequent stages to run in the output.
        // Rectangular in-place transforms need a copy after three transposes.
        real* a = out;
        real* b = out;
        if (data.rows != data.cols) {
            b = reusable(in, out, flags) ? in :
                workspace(in == out ? data.transposed().count(w) : data.count(w));
            if (in == out) {
                std::swap(a, b);
                copy_back = data.transposed().count(w);
            }
        }
        transpose(data, in, a);
        if (ny) {
            fft(leading(m, ny, a, a, sign, nullptr, flags));
            roots = X(mktriggen)(AWAKE_SQRTN_TABLE, n);
            steps[count++] = {nullptr, m.transposed(), a, a, sign};
        }
        transpose(data.transposed(), a, b);
        if (nx)
            fft(trailing(transform::dft, 1, &m.cols, nx, howmany, b, b, sign, nullptr, flags));
        transpose(data, b, a);
    }

    void rotate(const stage& s)
    {
        const matrix m = s.layout;
        const auto local = w.partition(m.rows, w.here);
        const extent direction = s.twiddle_sign * FFT_SIGN;
        for (extent i = 0; i < local.size; ++i) {
            const extent row = direction * (local.start + i);
            if (!row)
                continue;
            for (extent j = 1; j < m.cols; ++j) {
                auto* v = pairs(s.in) + (i * m.cols + j) * m.tuple;
                for (extent k = 0; k < m.tuple; ++k)
                    roots->rotate(roots, row * j, v[k][0], v[k][1], v[k]);
            }
        }
    }

    void build(transform type, int rank, const extent* n, extent howmany,
               real* in, real* out, int sign, const X(r2r_kind)* kinds, unsigned flags)
    {
        const bool tin = flags & FFTW_HPX_TRANSPOSED_IN;
        const bool tout = flags & FFTW_HPX_TRANSPOSED_OUT;
        flags &= ~(FFTW_HPX_TRANSPOSED_IN | FFTW_HPX_TRANSPOSED_OUT);
        const bool r2c = type == transform::r2c;
        const bool c2r = type == transform::c2r;
        if ((tin && r2c) || (tout && c2r) || (type == transform::r2r && !kinds) ||
            (sign != FFTW_FORWARD && sign != FFTW_BACKWARD))
            throw std::invalid_argument("invalid transform arguments");

        if (rank == 1 && n && type == transform::dft && !tin && !tout) {
            build_1d(n[0], howmany, in, out, sign, flags);
            return;
        }
        const matrix m = shape(rank, n, howmany, r2c || c2r);
        if (kinds)
            for (int i = 0; i < rank; ++i)
                if (kinds[i] < FFTW_R2HC || kinds[i] > FFTW_RODFT11 ||
                    (kinds[i] == FFTW_REDFT00 && n[i] < 2))
                    throw std::invalid_argument("invalid real transform");
        const extent lanes = (type == transform::r2r || type == transform::transpose) ? 1 : 2;
        matrix data{m.rows, m.cols, product(lanes, m.tuple)};
        product(product(data.rows, data.cols), data.tuple);
        const extent normal = data.count(w), swapped = data.transposed().count(w);
        product(std::max<extent>(1, std::max(normal, swapped)), sizeof(real));
        if ((!in && (tin ? swapped : normal)) || (!out && (tout ? swapped : normal)))
            throw std::invalid_argument("missing local data");

        if (type == transform::transpose) {
            if (in == out && data.rows != data.cols) {
                copy_back = swapped;
                transpose(data, in, workspace(swapped));
            } else {
                transpose(data, in, out);
            }
            return;
        }

        if (w.size == 1 && !tin && !tout) {
            fft(trailing(type, rank, n, 1, howmany, in, out, sign, kinds, flags));
            return;
        }

        auto rows = [&](real* src, real* dst) {
            if (normal)
                fft(trailing(type, rank - 1, n + 1, w.partition(m.rows, w.here).size,
                             howmany, src, dst, sign, kinds ? kinds + 1 : nullptr, flags));
        };
        auto columns = [&](real* src, real* dst) {
            if (swapped)
                fft(leading(m, w.partition(m.cols, w.here).size, src, dst,
                            sign, kinds, flags));
        };

        // Equal physical axes have identical row and column partitions.
        // Use the output for every intermediate stage. For rectangular
        // layouts reuse a disposable input when its capacity permits.
        const extent needed = tout ? normal : swapped;
        const bool reuse = reusable(in, out, flags) && (tin || !c2r) &&
                           needed <= (tin ? swapped : normal);
        real* tmp = data.rows == data.cols ? out : (reuse ? in : workspace(needed));
        if (tin && tout) {
            columns(in, out);
            transpose(data.transposed(), out, tmp);
            rows(tmp, tmp);
            transpose(data, tmp, out);
        } else if (tin) {
            columns(in, tmp);
            transpose(data.transposed(), tmp, out);
            rows(out, out);
        } else if (tout) {
            rows(in, tmp);
            transpose(data, tmp, out);
            columns(out, out);
        } else {
            // Inverse real transforms must perform the packed axis last.
            if (!c2r)
                rows(in, out);
            transpose(data, c2r ? in : out, tmp);
            columns(tmp, tmp);
            transpose(data.transposed(), tmp, out);
            if (c2r)
                rows(out, out);
        }
    }

    void execute()
    {
        for (int i = 0; i < count; ++i) {
            const auto& s = steps[i];
            if (s.local)
                X(execute)(s.local);
            else if (s.twiddle_sign)
                rotate(s);
            else
                exchange(w, workers, link, buffers.send, s.layout, s.in, s.out, limit, s.tile);
        }
        if (copy_back)
            std::memcpy(steps[0].in, scratch, copy_back * sizeof(real));
    }
};

namespace {
// Exchange one word per participant during planning. A failed plan or
// disagreement is absorbing, so every locality observes the same result.
struct agree {
    std::uint64_t operator()(std::uint64_t a, std::uint64_t b) const
    {
        return a == b ? a : 0;
    }
};

std::uint64_t signature(transform type, int rank, const extent* n, extent howmany,
                        int sign, const X(r2r_kind)* kinds, unsigned flags, extent limit, unsigned slots)
{
    std::uint64_t value = 14695981039346656037ULL;
    auto add = [&](std::uint64_t word) { value = (value ^ word) * 1099511628211ULL; };
    add(static_cast<unsigned>(type));
    add(rank);
    add(howmany);
    add(limit);
    add(slots);
    add(sign);
    add(flags & (FFTW_HPX_TRANSPOSED_IN | FFTW_HPX_TRANSPOSED_OUT));
    for (int i = 0; i < rank; ++i) {
        add(n[i]);
        if (kinds)
            add(kinds[i]);
    }
    return value ? value : 1;
}

X(hpx_plan) make_plan(transform type, int rank, const extent* n, extent howmany,
                      void* in, void* out, int sign, const X(r2r_kind)* kinds,
                      unsigned flags) noexcept
{
    if (!hpx::threads::get_self_ptr())
        return nullptr;
    try {
        static std::size_t sequence = 0;
        const world w;
        const auto id = w.size > 1 ? ++sequence : 0;
        std::unique_ptr<X(hpx_plan_s)> p;
        try {
            p.reset(new X(hpx_plan_s));
            p->build(type, rank, n, howmany, static_cast<real*>(in),
                     static_cast<real*>(out), sign, kinds, flags);
            p->prepare_buffers(id);
        } catch (...) {
            p.reset();
        }

        if (hpx::get_initial_num_localities() > 1) {
            // Plan creation is ordered, just like the FFTW planner. Agree
            // before execution even if only one local planner failed.
            auto name = "/hpxfftw3/" + std::to_string(sizeof(real)) + "/" +
                        std::to_string(id) + "/";
            const auto key = p ? signature(type, rank, n, howmany, sign, kinds, flags,
                p->limit, p->link.box ? p->link.box->slots : 0) : 0;
            if (!collective::all_reduce((name + "valid/").c_str(), key, agree{},
                    collective::num_sites_arg(w.size), collective::this_site_arg(w.here)).get())
                return nullptr;
            if (!p->rendezvous)
                p->link.channel = collective::create_channel_communicator(
                    hpx::launch::sync, name.c_str(), collective::num_sites_arg(w.size),
                    collective::this_site_arg(w.here));
        }
        return p.release();
    } catch (...) {
        return nullptr;
    }
}
} // namespace

extern "C" {
extent X(hpx_local_size_1d)(extent n, int sign, extent* ni, extent* i0,
                             extent* no, extent* o0)
{
    if (!hpx::threads::get_self_ptr() || !ni || !i0 || !no || !o0)
        return -1;
    try {
        const world w;
        const auto m = factor(w, n, sign, 1);
        const auto x = w.partition(m.rows, w.here);
        const auto y = w.partition(m.cols, w.here);
        *ni = x.size * m.cols;
        *i0 = x.start * m.cols;
        *no = y.size * m.rows;
        *o0 = y.start * m.rows;
        return std::max(*ni, *no);
    } catch (...) {
        return -1;
    }
}

X(hpx_plan) X(hpx_plan_dft_1d)(extent n, scalar_pair* in, scalar_pair* out,
                                int sign, unsigned flags)
{
    return X(hpx_plan_dft)(1, &n, in, out, sign, flags);
}

extent X(hpx_local_size_many_transposed)(int rank, const extent* n, extent howmany,
    extent* nx, extent* x0, extent* ny, extent* y0)
{
    if (!hpx::threads::get_self_ptr() || !nx || !x0 || !ny || !y0)
        return -1;
    try {
        const world w;
        const matrix m = shape(rank, n, howmany);
        const auto x = w.partition(m.rows, w.here);
        const auto y = w.partition(m.cols, w.here);
        *nx = x.size;
        *x0 = x.start;
        *ny = y.size;
        *y0 = y.start;
        return std::max(m.count(w), m.transposed().count(w));
    } catch (...) {
        return -1;
    }
}

extent X(hpx_local_size_transposed)(int rank, const extent* n, extent* nx,
                                    extent* x0, extent* ny, extent* y0)
{
    return X(hpx_local_size_many_transposed)(rank, n, 1, nx, x0, ny, y0);
}

extent X(hpx_local_size)(int rank, const extent* n, extent* nx, extent* x0)
{
    extent ny, y0;
    return X(hpx_local_size_transposed)(rank, n, nx, x0, &ny, &y0);
}

X(hpx_plan) X(hpx_plan_many_dft)(int rank, const extent* n, extent howmany,
    scalar_pair* in, scalar_pair* out, int sign, unsigned flags)
{
    return make_plan(transform::dft, rank, n, howmany, in, out, sign, nullptr, flags);
}

X(hpx_plan) X(hpx_plan_many_dft_r2c)(int rank, const extent* n, extent howmany,
    real* in, scalar_pair* out, unsigned flags)
{
    return make_plan(transform::r2c, rank, n, howmany, in, out, FFTW_FORWARD, nullptr, flags);
}

X(hpx_plan) X(hpx_plan_many_dft_c2r)(int rank, const extent* n, extent howmany,
    scalar_pair* in, real* out, unsigned flags)
{
    return make_plan(transform::c2r, rank, n, howmany, in, out, FFTW_BACKWARD, nullptr, flags);
}

X(hpx_plan) X(hpx_plan_many_r2r)(int rank, const extent* n, extent howmany,
    real* in, real* out, const X(r2r_kind)* kinds, unsigned flags)
{
    return make_plan(transform::r2r, rank, n, howmany, in, out, FFTW_FORWARD, kinds, flags);
}

X(hpx_plan) X(hpx_plan_dft)(int rank, const extent* n, scalar_pair* in,
                             scalar_pair* out, int sign, unsigned flags)
{
    return X(hpx_plan_many_dft)(rank, n, 1, in, out, sign, flags);
}

X(hpx_plan) X(hpx_plan_dft_r2c)(int rank, const extent* n, real* in,
                                 scalar_pair* out, unsigned flags)
{
    return X(hpx_plan_many_dft_r2c)(rank, n, 1, in, out, flags);
}

X(hpx_plan) X(hpx_plan_dft_c2r)(int rank, const extent* n, scalar_pair* in,
                                 real* out, unsigned flags)
{
    return X(hpx_plan_many_dft_c2r)(rank, n, 1, in, out, flags);
}

X(hpx_plan) X(hpx_plan_r2r)(int rank, const extent* n, real* in, real* out,
                             const X(r2r_kind)* kinds, unsigned flags)
{
    return X(hpx_plan_many_r2r)(rank, n, 1, in, out, kinds, flags);
}

X(hpx_plan) X(hpx_plan_many_transpose)(extent n0, extent n1, extent howmany,
                                        real* in, real* out)
{
    const extent n[] = {n0, n1};
    return make_plan(transform::transpose, 2, n, howmany, in, out, FFTW_FORWARD,
                     nullptr, FFTW_HPX_TRANSPOSED_OUT);
}

X(hpx_plan) X(hpx_plan_transpose)(extent n0, extent n1, real* in, real* out)
{
    return X(hpx_plan_many_transpose)(n0, n1, 1, in, out);
}

int X(hpx_execute)(X(hpx_plan) p)
{
    if (!p || p->failed || !hpx::threads::get_self_ptr())
        return -1;
    try {
        // A borrowed input must stay alive until send completion.
        hpx::this_thread::disable_interruption guard;
        p->execute();
        return 0;
    } catch (...) {
        // A late packet must never be consumed by a subsequent execution.
        p->failed = true;
        return -1;
    }
}

void X(hpx_destroy_plan)(X(hpx_plan) p)
{
    delete p;
}
} // extern "C"
