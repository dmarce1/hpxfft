// SPDX-License-Identifier: BSL-1.0 OR GPL-2.0-or-later
#pragma once

#include <hpx/hpx_init_params.hpp>

#include <cstddef>
#include <cstdlib>
#if defined(__linux__)
#include <unistd.h>
#if defined(__GLIBC__)
#include <malloc.h>
#include <string_view>
#endif
#endif

namespace fftw_hpx {

namespace detail {
void configure_queues(hpx::init_params& params);
#if defined(__linux__)
bool configure_numa(std::size_t input_bytes) noexcept;
#endif
}

// Call on the main thread before MPI or HPX startup. Keep explicit
// application settings later in the HPX config list.
// Pass the largest expected global FFT input size in bytes if known.
// Leave it zero for mixed workloads or unknown sizes.
inline void configure_runtime(hpx::init_params& params,
    [[maybe_unused]] std::size_t input_bytes = 0)
{
#if defined(__linux__)
    const bool mlx5 = ::access("/sys/module/mlx5_ib", F_OK) == 0;
    [[maybe_unused]] const bool single_arena = mlx5 && detail::configure_numa(input_bytes);
#if defined(__GLIBC__) && defined(M_ARENA_MAX) && defined(HPX_HAVE_MALLOC)
    // A heap per worker can strand small free blocks in every arena.
    // Bound the number before workers start. Respect launcher overrides.
    if (mlx5 && std::string_view(HPX_HAVE_MALLOC) == "system" &&
        !std::getenv("HPXFFTW_KEEP_MALLOC_DEFAULTS") &&
        !std::getenv("MALLOC_ARENA_TEST")) {
        const char* limit = std::getenv("MALLOC_ARENA_MAX");
        const char* tunables = std::getenv("GLIBC_TUNABLES");
        // The low-memory launcher marks only settings it chose itself.
        const bool launcher = single_arena && std::getenv("HPXFFTW_AUTO_ARENAS") &&
            limit && std::string_view(limit) == "2" && tunables &&
            std::string_view(tunables) == "glibc.malloc.tcache_count=0";
        if (launcher || (!limit && !tunables))
            ::mallopt(M_ARENA_MAX, single_arena ? 1 : 2);
    }
#endif

#if defined(HPX_HAVE_THREAD_STACK_MMAP)
    // UCX hooks a stack reset even though HPX will reuse the same pages.
    // Avoid growing the registration cache on these repeated notifications.
    if (mlx5)
        params.cfg.insert(params.cfg.begin(),
            "hpx.stacks.unbind_on_reset=${HPX_STACKS_UNBIND_ON_RESET:0}");
#endif

    // UCX's aligned "thp" allocations leave sparse padding that Linux can
    // later promote to full huge pages. Skip just that method for mlx5
    // transport pools. Keep explicit UCX settings and the FFT page policy.
    if (mlx5 && !std::getenv("HPXFFTW_KEEP_UCX_DEFAULTS")) {
        constexpr auto methods = "huge,md,mmap,heap";
        ::setenv("UCX_RC_MLX5_ALLOC", methods, 0);
        ::setenv("UCX_UD_MLX5_ALLOC", methods, 0);
        ::setenv("UCX_DC_MLX5_ALLOC", methods, 0);

        // One outstanding peer per rank needs only a small send pool.
        // Grow it on demand without limiting send credits or pool size.
        // More specific transport settings take priority in UCX.
        if (!std::getenv("UCX_RC_TX_BUFS_GROW") &&
            !std::getenv("UCX_IB_TX_BUFS_GROW"))
            ::setenv("UCX_RC_MLX5_TX_BUFS_GROW", "64", 0);
    }
#endif

    // On the measured Open MPI layouts each rank talks to one peer at
    // a time. Preserve HPX's scalable receive window for larger jobs and
    // for launchers that do not report the world size before MPI_Init.
    bool compact_headers = false;
#if defined(__linux__)
    const char* world = std::getenv("OMPI_COMM_WORLD_SIZE");
    compact_headers = mlx5 && world && world[0] >= '1' && world[0] <= '4' &&
        world[1] == '\0';
    if (compact_headers && !std::getenv("HPX_HAVE_PARCELPORT_MPI_MAX_HEADER_RECEIVES")) {
        bool configured = false;
        for (auto const& setting : params.cfg)
            if (setting.find("max_header_receives") != setting.npos)
                configured = true;
        if (!configured)
            params.cfg.insert(params.cfg.begin(), "hpx.parcel.mpi.max_header_receives=4");
    }
#endif

    // Each MPI receive header and each cached sender can retain a full
    // threshold-sized buffer. Keep short metadata inline and let larger
    // serialized chunks use the MPI parcelport's zero-copy path.
    if (!std::getenv("HPX_PARCEL_MPI_ZERO_COPY_SERIALIZATION_THRESHOLD") &&
        !std::getenv("HPX_PARCEL_ZERO_COPY_SERIALIZATION_THRESHOLD")) {
        bool configured = false;
        for (auto const& setting : params.cfg)
            if (setting.find("zero_copy_serialization_threshold") != setting.npos)
                configured = true;
        if (!configured)
            params.cfg.insert(params.cfg.begin(),
                compact_headers ? "hpx.parcel.mpi.zero_copy_serialization_threshold=512" :
                                  "hpx.parcel.mpi.zero_copy_serialization_threshold=1024");
    }

    detail::configure_queues(params);

    // Each background task needs a stack. FFT leaf jobs have no stack, but
    // control actions can otherwise fill a stack cache on every worker queue.
    params.cfg.insert(params.cfg.begin(), {
        "hpx.max_background_threads=${HPX_MAX_BACKGROUND_THREADS:2}",
        "hpx.thread_queue.init_threads_count=${HPX_THREAD_QUEUE_INIT_THREADS_COUNT:0}",
        "hpx.thread_queue.cached_threads_count=${HPX_THREAD_QUEUE_CACHED_THREADS_COUNT:1}",
        "hpx.thread_queue.min_delete_count=${HPX_THREAD_QUEUE_MIN_DELETE_COUNT:1}",
        "hpx.thread_queue.max_terminated_threads=${HPX_THREAD_QUEUE_MAX_TERMINATED_THREADS:1}"
    });
}

} // namespace fftw_hpx
