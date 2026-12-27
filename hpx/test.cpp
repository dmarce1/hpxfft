// SPDX-License-Identifier: GPL-2.0-or-later
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include <hpx/collectives/all_reduce.hpp>
#include <hpx/hpx_init.hpp>
#include <hpx/runtime.hpp>
#include <hpx/runtime_local/get_os_thread_count.hpp>
#include <hpx/executors/parallel_executor.hpp>
#include <hpx/synchronization/latch.hpp>
#include <hpx/threading_base/scheduler_base.hpp>
#include <hpx/threading_base/thread_data.hpp>

#include <fftw3-hpx.h>
#include <fftw3-hpx-pruned.hpp>
#include <fftw3-hpx-runtime.hpp>

namespace {
using index_t = std::ptrdiff_t;
using buffer = std::unique_ptr<double[], decltype(&fftw_free)>;

buffer allocate(index_t size)
{
    buffer p(fftw_alloc_real(std::max<index_t>(size, 1)), fftw_free);
    if (!p)
        throw std::bad_alloc();
#ifndef NDEBUG
    std::fill_n(p.get(), size, std::numeric_limits<double>::signaling_NaN());
#endif
    return p;
}

fftw_complex* complex_data(double* p)
{
    return reinterpret_cast<fftw_complex*>(p);
}

int errors = 0;

void check(bool ok, const char* what)
{
    if (!ok && errors++ == 0)
        std::fprintf(stderr, "Locality %u: %s\n", hpx::get_locality_id(), what);
}

// An impulse has a known phase at every mode, including Nyquist.
// Verify the shifted input, frequency ownership and the cropped inverse
// independently, then reuse the arena with a different amplitude.
void verify_pruned(int d, int n, int m, int g)
{
    int const y = d == 2 ? m / 2 + 1 : m, w = n + 2 * g;
    int const rows = d == 2 ? 1 : n, lanes = d == 2 ? 1 : m / 2 + 1;
    index_t nx, x0, ny, y0, nw, w0;
    fftw_hpx_local_size_2d_transposed(n, y, &nx, &x0, &ny, &y0);
    fftw_hpx_local_size_2d(w, y, &nw, &w0);
    std::vector<double> source(nx * rows * n);
    if (x0 <= n - 1 && n - 1 < x0 + nx)
        source[((n - 1 - x0) * rows) * n + n - 1] = 1.;

    fftw_hpx::PrunedPlan plan(d, n, m, g);
    auto arena = allocate(plan.doubles());
    if (!plan.bind(arena.get()))
        throw std::runtime_error("Cannot plan pruned transform");
    for (double scale : {0.5, -1.}) {
        plan.load(source.data(), scale);
        plan.forward();
        auto *p = complex_data(arena.get());
        for (index_t j = y0; j < y0 + ny; ++j)
            for (int i = 0; i < m; ++i)
                for (int k = 0; k < lanes; ++k, ++p) {
                    auto const dot = (i + k) * (n - 1 + g) + j * (d == 2 ? n - 1 + g : g);
                    double const phase = -2. * std::acos(-1.) * dot / m;
                    check(std::abs((*p)[0] - scale * std::cos(phase)) < 1.e-11 &&
                          std::abs((*p)[1] - scale * std::sin(phase)) < 1.e-11,
                          "pruned spectrum mismatch");
                }
        plan.inverse();
        auto *line = plan.spatial();
        double const norm = m * m * (d == 2 ? 1 : m);
        for (index_t i = w0; i < w0 + nw; ++i) {
            for (int j = 0; j < (d == 2 ? 1 : w); ++j, line += m + 2)
                for (int k = 0; k < w; ++k) {
                    bool const hit = i == n - 1 + g && (d == 2 || j == g) && k == n - 1 + g;
                    check(std::abs(line[k] / norm - (hit ? scale : 0.)) < 1.e-11,
                          "pruned output mismatch");
                }
            if (d == 3)
                line += (m - w) * (m + 2);
        }
    }
}

void local_transform(int workers)
{
    constexpr int n = 256;
    auto a = allocate(2 * n * n);
    auto p = fftw_plan_dft_2d(n, n, complex_data(a.get()), complex_data(a.get()),
                              FFTW_FORWARD, FFTW_ESTIMATE);
    check(p != nullptr, "local plan failed");
    if (!p)
        return;
    if (workers > 1) {
        char* description = fftw_sprint_plan(p);
        check(description && std::strstr(description, "-thr-"),
              "local plan did not select a threaded solver");
        fftw_free(description);
    }
    // A unit impulse at (n/2,n/2) transforms to a checkerboard.
    std::fill_n(a.get(), 2 * n * n, 0.0);
    a[n * n + n] = 1.0;
    fftw_execute(p);
    for (int i = 0; i < n * n; ++i)
        check(a[2*i] == ((i/n + i%n) % 2 ? -1.0 : 1.0) && a[2*i+1] == 0.0,
              "incorrect local impulse transform");
    fftw_destroy_plan(p);
}

// Sixteen planes at the small-batch cutoff and one case above it.
// Request more workers than planes to exercise the nested planner.
void verify_batches(int n)
{
    constexpr int batches = 16;
    const int size = n * n;
    const int dims[] = {n, n};
    auto storage = allocate(2 * batches * size);
    auto data = complex_data(storage.get());
    auto plan = fftw_plan_many_dft(2, dims, batches, data, nullptr, 1, size,
                                   data, nullptr, 1, size, FFTW_FORWARD, FFTW_ESTIMATE);
    check(plan != nullptr, "batched DFT plan failed");
    if (!plan)
        return;
    for (int repeat = 1; repeat <= 2; ++repeat) {
        std::fill_n(storage.get(), 2 * batches * size, 0.0);
        for (int i = 0; i < batches; ++i)
            data[i * size + n / 2][0] = i + repeat;
        fftw_execute(plan);
        for (int i = 0; i < batches; ++i)
            for (int k = 0; k < size; ++k) {
                auto& z = data[i * size + k];
                check(z[0] == (k % 2 ? -1 : 1) * (i + repeat) && z[1] == 0.0,
                      "incorrect batched DFT");
            }
    }
    fftw_destroy_plan(plan);
}

void verify_1d(int n, bool inplace)
{
    index_t ni, i0, no, o0;
    const auto size = fftw_hpx_local_size_1d(n, FFTW_FORWARD, &ni, &i0, &no, &o0);
    index_t rn, r0, sn, s0;
    check(fftw_hpx_local_size_1d(n, FFTW_BACKWARD, &rn, &r0, &sn, &s0) == size &&
          rn == no && r0 == o0 && sn == ni && s0 == i0, "1D inverse layout mismatch");
    auto input = allocate(2 * size);
    auto output = inplace ? buffer(nullptr, fftw_free) : allocate(2 * size);
    auto ref = allocate(2 * n);
    double *a = input.get(), *b = inplace ? a : output.get();
    auto r = complex_data(ref.get());
    const int threads = fftw_planner_nthreads();
    fftw_plan_with_nthreads(1);
    auto serial = fftw_plan_dft_1d(n, r, r, FFTW_FORWARD, FFTW_ESTIMATE);
    fftw_plan_with_nthreads(threads);
    auto forward = fftw_hpx_plan_dft_1d(n, complex_data(a), complex_data(b),
                                        FFTW_FORWARD, FFTW_ESTIMATE);
    auto backward = fftw_hpx_plan_dft_1d(n, complex_data(b), complex_data(a),
                                         FFTW_BACKWARD, FFTW_ESTIMATE);
    check(serial && forward && backward, "1D plan creation failed");
    if (forward && backward) {
        for (int i = 0; i < 2*n; ++i)
            ref[i] = std::sin(0.3*i);
        std::copy_n(ref.get() + 2*i0, 2*ni, a);
        if (serial)
            fftw_execute(serial);
        check(fftw_hpx_execute(forward) == 0, "1D forward execution failed");
        for (index_t i = 0; i < 2*no; ++i)
            check(std::abs(b[i] - ref[2*o0+i]) < 1e-10, "1D forward differs from FFTW");
        check(fftw_hpx_execute(backward) == 0, "1D backward execution failed");
        for (index_t i = 0; i < 2*ni; ++i)
            check(std::abs(a[i]/n - std::sin(0.3*(2*i0+i))) < 1e-10, "1D inverse mismatch");
    }
    fftw_hpx_destroy_plan(backward);
    fftw_hpx_destroy_plan(forward);
    fftw_destroy_plan(serial);
}

void verify_transpose(index_t x, index_t y, index_t batch, bool inplace, bool alternate = false)
{
    const index_t n[] = {x, y};
    index_t nx, x0, ny, y0;
    const auto size = fftw_hpx_local_size_many_transposed(2, n, batch, &nx, &x0, &ny, &y0);
    auto input = allocate(size);
    auto output = inplace ? buffer(nullptr, fftw_free) : allocate(size);
    double* dst = inplace ? input.get() : output.get();
    auto p = fftw_hpx_plan_many_transpose(x, y, batch, input.get(), dst);
    check(p != nullptr, "transpose plan failed");
    // A faster locality can start sending readiness for the next plan
    // before its peer has completed this one. Keep both mailboxes live.
    auto other = alternate ? fftw_hpx_plan_many_transpose(x, y, batch, input.get(), dst)
                           : nullptr;
    check(!alternate || other, "second transpose plan failed");
    // Give each pass a disjoint range so stale packets cannot pass the check.
    // Refill immediately after verification, with no inter-pass barrier.
    for (index_t pass = 1; p && (!alternate || other) && pass <= 8; ++pass) {
        const auto base = pass * x * y * batch;
        const auto start = base + x0 * y * batch;
        for (index_t i = 0; i < nx * y * batch; ++i)
            input[i] = start + i;
        if (fftw_hpx_execute(other && pass % 2 == 0 ? other : p) != 0) {
            check(false, "transpose execution failed");
            continue;
        }
        if (!inplace)
            for (index_t i = 0; i < nx * y * batch; ++i)
                check(input[i] == start + i, "transpose changed input");
        for (index_t j = 0; j < ny; ++j)
            for (index_t i = 0; i < x; ++i)
                for (index_t k = 0; k < batch; ++k)
                    check(dst[(j*x+i)*batch+k] == base + (i*y+y0+j)*batch+k,
                          "transpose mismatch");
    }
    fftw_hpx_destroy_plan(other);
    fftw_hpx_destroy_plan(p);
}

enum transform { c2c, batched_dft, real_dft, r2r };

void verify(transform type, int x, int y, int z, bool transpose, bool inplace,
            unsigned options = FFTW_ESTIMATE)
{
    // z == 0 denotes a 2D transform. Only the real DFT needs row padding.
    const auto before = errors;
    const int rank = z ? 3 : 2;
    const int dims[] = {x, y, z};
    const index_t n[] = {x, y, z};
    index_t shape[] = {x, y, z};
    if (type == real_dft)
        shape[rank-1] = n[rank-1] / 2 + 1;

    index_t nx, x0, ny, y0;
    const int batch = type == batched_dft ? 2 : 1;
    const auto size = batch == 1
        ? fftw_hpx_local_size_transposed(rank, shape, &nx, &x0, &ny, &y0)
        : fftw_hpx_local_size_many_transposed(rank, shape, batch, &nx, &x0, &ny, &y0);
    const int lanes = type == r2r ? 1 : 2;
    const auto pitch = batch * lanes * shape[rank-1];
    const auto width = type == real_dft ? n[rank-1] : pitch;
    const auto tuple = z ? pitch : batch * lanes;
    const auto columns = transpose ? x : shape[1];
    const auto rows = z ? y : 1;
    // Each DCT-II/DCT-III or DST-II/DST-III pair contributes a factor of 2n.
    const auto scale = x * y * (z ? z : 1) * (type == r2r ? 1 << rank : 1);
    auto input = allocate(size * lanes);
    auto output = inplace ? buffer(nullptr, fftw_free) : allocate(size * lanes);
    auto ref = allocate(x * rows * pitch);
    double *a = input.get(), *b = inplace ? a : output.get(), *r = ref.get();
    const fftw_r2r_kind kinds[] = {FFTW_REDFT10, FFTW_RODFT10, FFTW_REDFT10};
    const fftw_r2r_kind inverse[] = {FFTW_REDFT01, FFTW_RODFT01, FFTW_REDFT01};

    // The reference is a serial, in-place FFTW plan on a small global field.
    const int threads = fftw_planner_nthreads();
    fftw_plan_with_nthreads(1);
    fftw_plan serial;
    if (type == c2c)
        serial = fftw_plan_dft(rank, dims, complex_data(r), complex_data(r),
                               FFTW_FORWARD, FFTW_ESTIMATE);
    else if (type == batched_dft)
        serial = fftw_plan_many_dft(rank, dims, batch, complex_data(r), nullptr, batch, 1,
                                     complex_data(r), nullptr, batch, 1, FFTW_FORWARD, FFTW_ESTIMATE);
    else if (type == real_dft)
        serial = fftw_plan_dft_r2c(rank, dims, r, complex_data(r), FFTW_ESTIMATE);
    else
        serial = fftw_plan_r2r(rank, dims, r, r, kinds, FFTW_ESTIMATE);
    fftw_plan_with_nthreads(threads);

    const unsigned f = options | (transpose ? FFTW_HPX_TRANSPOSED_OUT : 0);
    const unsigned g = options | (transpose ? FFTW_HPX_TRANSPOSED_IN : 0);
    fftw_hpx_plan forward, backward;
    if (type == c2c) {
        forward = fftw_hpx_plan_dft(rank, n, complex_data(a), complex_data(b), FFTW_FORWARD, f);
        backward = fftw_hpx_plan_dft(rank, n, complex_data(b), complex_data(a), FFTW_BACKWARD, g);
    } else if (type == batched_dft) {
        forward = fftw_hpx_plan_many_dft(rank, n, batch, complex_data(a), complex_data(b), FFTW_FORWARD, f);
        backward = fftw_hpx_plan_many_dft(rank, n, batch, complex_data(b), complex_data(a), FFTW_BACKWARD, g);
    } else if (type == real_dft) {
        forward = fftw_hpx_plan_dft_r2c(rank, n, a, complex_data(b), f);
        backward = fftw_hpx_plan_dft_c2r(rank, n, complex_data(b), a, g);
    } else {
        forward = fftw_hpx_plan_r2r(rank, n, a, b, kinds, f);
        backward = fftw_hpx_plan_r2r(rank, n, b, a, inverse, g);
    }

    check(serial && forward && backward, "plan creation failed");
    for (int pass = 0; pass < 2 && forward && backward; ++pass) {
        auto sample = [=](index_t i) { return std::sin(0.7 * i + pass) + 0.01 * i; };
        for (index_t i = 0; i < x * rows; ++i)
            for (index_t j = 0; j < width; ++j)
                r[i*pitch+j] = sample(i*width+j);
        for (index_t i = 0; i < nx * rows; ++i)
            std::copy_n(r + (x0*rows+i)*pitch, width, a + i*pitch);
        if (serial)
            fftw_execute(serial);

        check(fftw_hpx_execute(forward) == 0, "forward execution failed");
        if (!inplace && !(options & FFTW_DESTROY_INPUT))
            for (index_t i = 0; i < nx * rows; ++i)
                for (index_t j = 0; j < width; ++j)
                    check(a[i*pitch+j] == sample((x0*rows+i)*width+j), "input changed");
        for (index_t i = 0; i < (transpose ? ny : nx); ++i)
            for (index_t j = 0; j < columns; ++j) {
                auto local = (i * columns + j) * tuple;
                auto global = (transpose ? j*shape[1]+y0+i : (x0+i)*shape[1]+j) * tuple;
                for (index_t k = 0; k < tuple; ++k)
                    check(std::abs(b[local+k] - r[global+k]) < 1e-9,
                          "forward differs from serial FFTW");
            }

        check(fftw_hpx_execute(backward) == 0, "backward execution failed");
        for (index_t i = 0; i < nx * rows; ++i)
            for (index_t j = 0; j < width; ++j)
                check(std::abs(a[i*pitch+j] / scale - sample((x0*rows+i)*width+j)) < 1e-10,
                      "inverse failed to recover input");
    }
    fftw_hpx_destroy_plan(backward);
    fftw_hpx_destroy_plan(forward);
    fftw_destroy_plan(serial);
    const char* names[] = {"DFT", "batched DFT", "real DFT", "R2R"};
    if (before != errors)
        std::fprintf(stderr, "Locality %u: %s (%d,%d,%d) %s %s, %d failures\n",
                     hpx::get_locality_id(), names[type],
                     x, y, z, transpose ? "transposed" : "normal",
                     inplace ? "in-place" : "out-of-place", errors - before);
}

void collective_failure()
{
    // One bad argument must reject the plan everywhere, including empty slabs.
    const index_t n[] = {3, 4};
    index_t nx, x0;
    auto a = allocate(2 * fftw_hpx_local_size(2, n, &nx, &x0));
    auto p = fftw_hpx_plan_dft(2, n, hpx::get_locality_id() ? complex_data(a.get()) : nullptr,
                               complex_data(a.get()), FFTW_FORWARD, FFTW_ESTIMATE);
    check(!p, "invalid input on locality zero should fail collectively");
    fftw_hpx_destroy_plan(p);
    if (hpx::get_initial_num_localities() > 1) {
        const index_t mismatch[] = {3, hpx::get_locality_id() ? 4 : 2};
        p = fftw_hpx_plan_dft(2, mismatch, complex_data(a.get()), complex_data(a.get()),
                              FFTW_FORWARD, FFTW_ESTIMATE);
        check(!p, "inconsistent shapes should fail collectively");
        fftw_hpx_destroy_plan(p);
    }
}
} // namespace

int hpx_main()
{
    const int workers = static_cast<int>(hpx::get_os_thread_count());
    if (auto expected = std::getenv("HPXFFTW_EXPECT_QUEUES")) {
        const auto* scheduler = hpx::threads::get_self_id_data()->get_scheduler_base();
        const bool compact = std::strcmp(scheduler->get_description(),
                                         "fftw-local-priority-fifo") == 0;
        check(compact == (*expected == '1'), "unexpected scheduler");
    }
    // A single worker must keep the full burst until the caller waits.
    // Repeat on the same queues to exercise wraparound and reuse.
    using priority = hpx::threads::thread_priority;
    const auto burst = [](unsigned size, priority level) {
        hpx::execution::parallel_executor exec(level);
        hpx::latch done(size);
        std::atomic<unsigned> sum{0};
        for (unsigned i = 1; i <= size; ++i)
            exec.post([&, i] {
                sum.fetch_add(i, std::memory_order_relaxed);
                done.count_down(1);
            });
        done.wait();
        check(sum.load() == size * (size + 1) / 2, "lost or repeated staged task");
    };
    for (unsigned size : {17u, 257u, 129u}) {
        burst(size, priority::normal);
        burst(size, priority::high);
    }
    // Force more live IDs than the inline capacity, including with a
    // single worker. Every task must suspend until the final one arrives.
    for (unsigned size : {9u, 17u, 5u}) {
        hpx::execution::parallel_executor exec(priority::normal);
        hpx::latch ready(size), done(size);
        std::atomic<unsigned> sum{0};
        for (unsigned i = 1; i <= size; ++i)
            exec.post([&, i] {
                ready.arrive_and_wait();
                sum.fetch_add(i, std::memory_order_relaxed);
                done.count_down(1);
            });
        done.wait();
        check(sum.load() == size * (size + 1) / 2, "lost task during queue growth");
    }
    if (auto expected = std::getenv("HPXFFTW_EXPECT_SITES"))
        check(hpx::get_initial_num_localities() == std::strtoul(expected, nullptr, 10),
              "unexpected locality count");
    check(fftw_init_threads() != 0, "thread initialization failed");
    fftw_plan_with_nthreads(workers);
    check(fftw_planner_nthreads() == workers, "wrong thread count");
    local_transform(workers);
    // Exercise the inline block when a loop occupies only part of the
    // pool, then verify ordinary scheduling for an oversubscribed plan.
    for (int budget : {(workers + 1) / 2, workers + 2}) {
        fftw_plan_with_nthreads(budget);
        local_transform(budget);
    }
    if (hpx::get_initial_num_localities() == 1) {
        fftw_plan_with_nthreads(32);
        verify_batches(128);
        verify_batches(160);
    }
    fftw_plan_with_nthreads(workers);
    collective_failure();
    for (int n : {30, 36}) { // rectangular and square six-step layouts
        verify_1d(n, false);
        verify_1d(n, true);
    }
    for (int d : {2, 3}) {
        verify_pruned(d, 2, 4, 1);
        verify_pruned(d, 7, 18, 2);
    }
    verify_transpose(5, 7, 2, true);
    // Equal blocks on two and four localities. Alternate plans and
    // exercise repeated slot reuse without an intervening collective.
    verify_transpose(64, 64, 128, true, true);
    verify_transpose(64, 64, 128, false);
    // Four equal slabs use the completed send buffer for the next
    // peer while writing the preceding packet into its own columns.
    // Exercise both single-packet and split exchanges in the MPI tests.
    if (hpx::get_initial_num_localities() == 4) {
        verify_transpose(32, 32, 65, true, true);
        verify_transpose(128, 128, 256, true, true);
        // With a 128 KiB strip limit these give sixteen 32x32 tiles
        // per peer, the same geometry as a 512-cubed double DFT.
        const auto* cap = std::getenv("HPXFFTW_STRIP_KIB");
        if (cap && std::strcmp(cap, "128") == 0) {
            verify_transpose(512, 512, 16, true, true);
            verify_transpose(512, 512, 16, false);
        }
    }
    // Square slabs can overwrite a peer's columns once the send completes.
    // At three sites even the smallest block is 32 x 32 x 129 doubles,
    // just over 1 MiB. Odd tuple lengths exercise partial copy chunks.
    verify_transpose(97, 97, 129, true, true);
    // With the 3-site test budget these have uneven strips, a short tail
    // and both a referenced one-row send and strided packed sends.
    verify_transpose(97, 97, 129, false);
    verify_transpose(19, 19, 1025, true);
    verify_transpose(2, 2, 1025, true); // one-row sends and empty sites
    // Uneven packed blocks large enough for HPX zero-copy transfers.
    verify_transpose(67, 71, 17, false);
    verify_transpose(67, 71, 17, true);
    // Two localities give one peer just two rows of five wide tuples.
    // Exercise column splits in both packing and unpacking, including
    // an uneven final task and an input that must remain unchanged.
    verify_transpose(3, 11, 13109, false);
    verify_transpose(11, 3, 13109, true);
    // Empty input or output slabs with large, contiguous one-way payloads.
    verify_transpose(1, 5, 1025, false);
    verify_transpose(5, 1, 1025, true);
    // Check both orders against serial FFTW, including the inverse and
    // an out-of-place plan whose input must survive both transposes.
    verify(c2c, 11, 11, 7, false, true);
    verify(c2c, 11, 11, 7, true, true);
    verify(c2c, 9, 9, 4, false, false, FFTW_ESTIMATE | FFTW_PRESERVE_INPUT);
    verify(batched_dft, 2, 2, 0, false, true);
    verify(real_dft, 9, 9, 7, false, true);
    verify(real_dft, 8, 8, 6, true, true);
    verify(real_dft, 5, 8, 0, false, true); // packed shape is 5 x 5
    verify(r2r, 7, 7, 0, false, true);
    verify(batched_dft, 5, 7, 0, true, false);
    verify(c2c, 5, 7, 0, false, false);
    verify(c2c, 7, 4, 3, true, true);
    verify(c2c, 32, 17, 8, false, false);
    verify(c2c, 12, 10, 3, false, false, FFTW_MEASURE | FFTW_DESTROY_INPUT);
    verify(c2c, 5, 9, 0, true, false, FFTW_ESTIMATE | FFTW_DESTROY_INPUT);
    verify(real_dft, 7, 11, 0, true, false, FFTW_ESTIMATE | FFTW_DESTROY_INPUT);
    verify(c2c, 1, 5, 0, true, false);
    verify(c2c, 3, 1, 0, false, true);
    verify(real_dft, 5, 9, 0, true, false);
    verify(real_dft, 4, 3, 6, false, true);
    verify(real_dft, 7, 4, 5, true, true);
    verify(r2r, 5, 3, 4, true, false);
    verify(r2r, 4, 5, 0, false, true);
    fftw_cleanup_threads();

    const auto total = hpx::collectives::all_reduce(
        "/hpxfftw3/test/errors", errors, std::plus<int>{}).get();
    if (hpx::get_locality_id() == 0) {
        std::printf("HPX FFTW: %u localities, %d workers here, %d failures\n",
                    hpx::get_num_localities(hpx::launch::sync), workers, total);
        hpx::finalize();
    }
    return total != 0;
}

int main(int argc, char** argv)
{
    hpx::init_params params;
    params.cfg = {"hpx.run_hpx_main!=1"};
    fftw_hpx::configure_runtime(params);
    return hpx::init(argc, argv, params);
}
