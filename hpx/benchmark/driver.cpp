// SPDX-License-Identifier: GPL-2.0-or-later
// One fresh launch per (backend, grid, ranks, threads). Use an MPI-only HPX
// build and launch one HPX locality per MPI rank with --hpx:threads=BENCH_THREADS.
#ifdef USE_HPX
#include <fftw3-hpx.h>
#include <hpx/collectives/all_reduce.hpp>
#include <hpx/include/plain_actions.hpp>
#include <hpx/async_distributed/post.hpp>
#include <hpx/synchronization/binary_semaphore.hpp>
#include <mutex>
#include <vector>
#include <fftw3-hpx-runtime.hpp>
#include <hpx/hpx_init.hpp>
#include <hpx/runtime.hpp>
#include <hpx/runtime_local/get_os_thread_count.hpp>
#else
#include <fftw3-mpi.h>
#endif

#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>

namespace {
using clock_type = std::chrono::steady_clock;

int parameter(const char* name)
{
    const auto value = std::getenv(name);
    if (!value)
        return 0;
    char* end = nullptr;
    const long n = std::strtol(value, &end, 10);
    return !*end && n > 0 && n < INT_MAX ? static_cast<int>(n) : 0;
}

#ifdef USE_HPX
constexpr const char* backend = "hpx";
// Fold all post-execution statistics into one reduction.
struct measurement {
    double seconds;
    long sum_kib, max_kib;
    bool failed;

    template<class Archive>
    void serialize(Archive& ar, unsigned)
    {
        ar & seconds & sum_kib & max_kib & failed;
    }
};
struct combine {
    measurement operator()(const measurement& a, const measurement& b) const
    {
        return {std::max(a.seconds, b.seconds), a.sum_kib + b.sum_kib,
                std::max(a.max_kib, b.max_kib), a.failed || b.failed};
    }
};

struct maximum {
    double operator()(double x, double y) const { return std::max(x, y); }
};

// The benchmark runs one plan at a time. The timed loop alternates
// rendezvous and statistics. A remote rank cannot contribute to the next
// phase until it receives the current release from rank zero. This lets
// every phase reuse one counter, result and signal per locality without
// allocating a promise component for every collective.
struct reduction {
    std::mutex lock;
    int expected = 0, arrived = 0;
    measurement total{0, 0, 0, false};
    hpx::binary_semaphore done{0};

    void arrive(const measurement* sample)
    {
        {
            std::lock_guard guard(lock);
            if (sample)
                total = combine{}(total, *sample);
            if (++arrived != expected)
                return;
            arrived = 0;
        }
        done.release();
    }
};

reduction state;
void ready() { state.arrive(nullptr); }
void submit(measurement value) { state.arrive(&value); }
void resume(bool failed)
{
    state.total.failed = failed;
    state.done.release();
}
} // namespace

HPX_PLAIN_DIRECT_ACTION(ready, bench_ready_action)
HPX_PLAIN_DIRECT_ACTION(submit, bench_submit_action)
HPX_PLAIN_DIRECT_ACTION(resume, bench_resume_action)

namespace {
struct group {
    int rank = static_cast<int>(hpx::get_locality_id());
    int size = static_cast<int>(hpx::get_initial_num_localities());
    hpx::collectives::communicator comm = hpx::collectives::create_communicator(
        hpx::launch::sync, "/hpxfftw3/benchmark/");
    std::size_t generation = 0;
    std::vector<hpx::id_type> peers;

    group()
    {
        // Setup reductions on comm complete before any direct actions.
        state.expected = size - 1;
        if (size > 1) {
            const int count = rank ? 1 : size - 1;
            peers.reserve(count);
            for (int i = 0; i < count; ++i)
                peers.push_back(hpx::naming::get_id_from_locality_id(rank ? 0 : i + 1));
        }
    }

    double max(double x)
    {
        return hpx::collectives::all_reduce(
            comm, x, maximum{}, hpx::collectives::generation_arg(++generation)).get();
    }

    void synchronize()
    {
        if (size == 1)
            return;
        if (rank)
            hpx::post<bench_ready_action>(peers.front());
        state.done.acquire();
        if (!rank)
            for (const auto& peer : peers)
                hpx::post<bench_resume_action>(peer, false);
    }

    measurement collect(measurement local)
    {
        if (size == 1)
            return local;
        if (rank) {
            hpx::post<bench_submit_action>(peers.front(), local);
            state.done.acquire();
            // Only the console prints the reduced values.
            local.failed = state.total.failed;
            return local;
        }
        state.done.acquire();
        const auto result = combine{}(local, state.total);
        state.total = {0, 0, 0, false};
        for (const auto& peer : peers)
            hpx::post<bench_resume_action>(peer, result.failed);
        return result;
    }
};
#else
constexpr const char* backend = "stock";
struct group {
    int rank, size;
    group()
    {
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);
    }

    double reduce(double x, MPI_Op op)
    {
        double result;
        MPI_Allreduce(&x, &result, 1, MPI_DOUBLE, op, MPI_COMM_WORLD);
        return result;
    }

    double max(double x) { return reduce(x, MPI_MAX); }
    double sum(double x) { return reduce(x, MPI_SUM); }
};
#endif

// A unit impulse at (N/2, N/4, 3N/4) has phase (-i)^(2x+y+3z).
// Unlike a constant spectrum this detects sign and transpose mistakes.
void refill(fftw_complex* data, ptrdiff_t count, ptrdiff_t start, ptrdiff_t n)
{
    for (ptrdiff_t i = 0; i < count; ++i)
        data[i][0] = data[i][1] = 0.0;
    const auto row = n / 2 - start;
    if (row >= 0 && row < count / (n * n))
        data[(row * n + n / 4) * n + 3 * n / 4][0] = 1.0;
}

bool correct(const fftw_complex* data, ptrdiff_t rows, ptrdiff_t start, ptrdiff_t n)
{
    constexpr double re[] = {1, 0, -1, 0};
    constexpr double im[] = {0, -1, 0, 1};
    for (ptrdiff_t x = start; x < start + rows; ++x)
        for (ptrdiff_t y = 0; y < n; ++y)
            for (ptrdiff_t z = 0; z < n; ++z, ++data) {
                const auto k = (2 * x + y + 3 * z) & 3;
                if (!(std::abs((*data)[0] - re[k]) < 1e-10 &&
                      std::abs((*data)[1] - im[k]) < 1e-10))
                    return false;
            }
    return true;
}

int run(group& g, ptrdiff_t n, int threads, int reps)
{
    ptrdiff_t rows, start;
#ifdef USE_HPX
    const auto capacity = fftw_hpx_local_size_3d(n, n, n, &rows, &start);
#else
    const auto capacity = fftw_mpi_local_size_3d(n, n, n, MPI_COMM_WORLD, &rows, &start);
#endif
    const auto count = n / g.size * n * n;
    if (g.max(capacity < count || rows != n / g.size || start != g.rank * rows ||
              capacity > std::numeric_limits<ptrdiff_t>::max() / ptrdiff_t(sizeof(fftw_complex)))) {
        if (!g.rank)
            std::fprintf(stderr, "Unexpected slab layout or capacity\n");
        return 1;
    }
    auto data = fftw_alloc_complex(capacity);
    if (g.max(!data)) {
        if (!g.rank)
            std::fprintf(stderr, "FFT allocation failed\n");
        fftw_free(data);
        return 1;
    }
#ifndef NDEBUG
    for (ptrdiff_t i = 0; i < capacity; ++i)
        data[i][0] = data[i][1] = std::numeric_limits<double>::signaling_NaN();
#endif

#ifdef USE_HPX
    auto plan = fftw_hpx_plan_dft_3d(n, n, n, data, data, FFTW_FORWARD, FFTW_ESTIMATE);
#else
    auto plan = fftw_mpi_plan_dft_3d(n, n, n, data, data, MPI_COMM_WORLD,
                                    FFTW_FORWARD, FFTW_ESTIMATE);
#endif
    int failed = g.max(!plan) != 0;
    if (failed && !g.rank)
        std::fprintf(stderr, "FFT plan creation failed\n");

    for (int rep = 0; !failed && rep <= reps; ++rep) {
        refill(data, count, start, n);
        // Rendezvous outside the timed region on both backends.
#ifdef USE_HPX
        g.synchronize();
#else
        g.max(0);
#endif
        const auto begin = clock_type::now();
#ifdef USE_HPX
        const int status = fftw_hpx_execute(plan);
#else
        fftw_execute(plan);
        constexpr int status = 0;
#endif
        const auto end = clock_type::now();
#ifdef USE_HPX
        struct rusage usage;
        const bool bad_rss = getrusage(RUSAGE_SELF, &usage) != 0;
        const long peak = bad_rss ? 0 : usage.ru_maxrss;
        const auto stats = g.collect({std::chrono::duration<double>(end - begin).count(),
            peak, peak, status != 0 || bad_rss || !correct(data, rows, start, n)});
        const double seconds = stats.seconds;
        const double sum_kib = static_cast<double>(stats.sum_kib);
        const double max_kib = static_cast<double>(stats.max_kib);
        if (stats.failed) {
#else
        const double seconds = g.max(std::chrono::duration<double>(end - begin).count());

        // Linux reports the high-water mark of the entire process in KiB.
        // Summing these peaks does not measure simultaneous system-wide RSS.
        struct rusage usage;
        if (g.max(status || getrusage(RUSAGE_SELF, &usage) != 0 ||
                  !correct(data, rows, start, n))) {
#endif
            if (!g.rank)
                std::fprintf(stderr, "Execution, validation or getrusage failed in rep %d\n", rep);
            failed = 1;
            break;
        }
#ifndef USE_HPX
        const auto sum_kib = g.sum(usage.ru_maxrss);
        const auto max_kib = g.max(usage.ru_maxrss);
#endif
        if (rep && !g.rank) {
            std::printf("FFT_BENCH,%s,%td,%d,%d,%d,%.9f,%.0f,%.0f\n",
                        backend, n, g.size, threads, rep, seconds, sum_kib, max_kib);
            std::fflush(stdout);
        }
    }
#ifdef USE_HPX
    fftw_hpx_destroy_plan(plan);
#else
    fftw_destroy_plan(plan);
#endif
    fftw_free(data);
    return failed;
}

int benchmark()
{
    group g;
    const ptrdiff_t n = parameter("BENCH_N");
    const int threads = parameter("BENCH_THREADS");
    const int reps = parameter("BENCH_REPS");
    const auto max_n = g.max(n);
    const auto max_threads = g.max(threads);
    const auto max_reps = g.max(reps);
    bool bad = n < 4 || (n & (n - 1)) || n % g.size || !threads || !reps ||
               n != max_n || threads != max_threads || reps != max_reps ||
               parameter("BENCH_RANKS") != g.size ||
               n > std::numeric_limits<ptrdiff_t>::max() / n / n;
#ifdef USE_HPX
    bad = bad || hpx::get_os_thread_count() != static_cast<std::size_t>(threads);
#endif
    if (g.max(bad)) {
        if (!g.rank)
            std::fprintf(stderr, "Invalid BENCH_N, BENCH_THREADS, BENCH_REPS or BENCH_RANKS\n");
        return 1;
    }
    if (g.max(!fftw_init_threads())) {
        if (!g.rank)
            std::fprintf(stderr, "FFTW threading unavailable\n");
        return 1;
    }
#ifndef USE_HPX
    // FFTW's thread hooks must be installed before fftw_mpi_init().
    fftw_mpi_init();
#endif
    fftw_plan_with_nthreads(threads);
    const bool mismatch = g.max(fftw_planner_nthreads() != threads) != 0;
    if (mismatch && !g.rank)
        std::fprintf(stderr, "Unexpected FFTW thread count\n");
    const int result = mismatch ? 1 : run(g, n, threads, reps);
#ifndef USE_HPX
    fftw_mpi_cleanup();
#endif
    fftw_cleanup_threads();
    return result;
}
} // namespace

#ifdef USE_HPX
int hpx_main()
{
    const int local = benchmark();
    // All plans, communicators and FFTW state have left scope on every
    // locality before the console asks HPX to stop the whole application.
    const auto result = hpx::collectives::all_reduce(
        "/hpxfftw3/benchmark/done/", local, std::plus<int>{}).get();
    if (hpx::get_locality_id() == 0)
        hpx::finalize();
    return result != 0;
}

int main(int argc, char** argv)
{
    hpx::init_params params;
    params.cfg = {"hpx.run_hpx_main!=1", "hpx.parcel.mpi.enable!=1",
                  "hpx.parcel.bootstrap!=mpi"};
    const std::size_t n = parameter("BENCH_N");
    constexpr auto bytes = sizeof(fftw_complex);
    const auto input = n && n <= std::numeric_limits<std::size_t>::max() / bytes / n / n
        ? bytes * n * n * n : 0;
    fftw_hpx::configure_runtime(params, input);
    return hpx::init(argc, argv, params);
}
#else
int main(int argc, char** argv)
{
    int provided;
    if (MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided) != MPI_SUCCESS)
        return 1;
    const int result = provided < MPI_THREAD_FUNNELED ? 1 : benchmark();
    if (provided < MPI_THREAD_FUNNELED)
        std::fprintf(stderr, "MPI_THREAD_FUNNELED unavailable\n");
    MPI_Finalize();
    return result;
}
#endif
