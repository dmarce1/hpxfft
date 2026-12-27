// SPDX-License-Identifier: BSL-1.0 OR GPL-2.0-or-later
// Set the calling thread's policy before starting MPI and HPX so their
// workers inherit it. Never move or rebind the application's existing data.
#if defined(__linux__)
#include <sys/syscall.h>
#if defined(SYS_get_mempolicy) && defined(SYS_set_mempolicy) && __has_include(<linux/mempolicy.h>)
#include <linux/mempolicy.h>
#include <fcntl.h>
#include <sched.h>
#include <unistd.h>

#include <cerrno>
#include <climits>
#include <cstdlib>
#include <string_view>

namespace fftw_hpx::detail {
namespace {
bool range_matches(const char* path, std::string_view expected) noexcept
{
    const int fd = ::open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return false;
    char text[16];
    const ssize_t n = ::read(fd, text, sizeof text);
    ::close(fd);
    return n > 0 && std::string_view(text, static_cast<std::size_t>(n)) == expected;
}

// The tested mlx5 hosts expose 16 cores per NUMA domain. Use only complete
// domains in the rank's CPU mask. In particular, a half-node rank should
// never interleave over the other socket.
unsigned long rank_domains() noexcept
{
    cpu_set_t cpus;
    if (::sched_getaffinity(0, sizeof cpus, &cpus) != 0)
        return 0;
    const int width = CPU_COUNT(&cpus);
    if (width != 16 && width != 32 && width != 64)
        return 0;
    for (int i = 0; i < width; ++i)
        if (!CPU_ISSET(i, &cpus))
            return 0;

    if (!range_matches("/sys/devices/system/node/node0/cpulist", "0-15\n") ||
        !range_matches("/sys/devices/system/node/node1/cpulist", "16-31\n"))
        return 0;
    if (width == 16)
        return 0x1;
    if (width == 32)
        return 0x3;
    if (!range_matches("/sys/devices/system/node/node2/cpulist", "32-47\n") ||
        !range_matches("/sys/devices/system/node/node3/cpulist", "48-63\n"))
        return 0;
    return 0xf;
}

bool place_rank(std::size_t input_bytes) noexcept
{
    // Preserve numactl and application policies. If Linux denies policy
    // queries or confines this rank to fewer memory nodes, do nothing.
    int mode;
    if (::syscall(SYS_get_mempolicy, &mode, nullptr, 0UL, nullptr, 0UL) != 0 ||
        mode != MPOL_DEFAULT)
        return false;
    unsigned long nodes = rank_domains();
    if (!nodes)
        return false;
    unsigned long allowed;
    constexpr unsigned long bits = sizeof allowed * CHAR_BIT;
    if (::syscall(SYS_get_mempolicy, nullptr, &allowed, bits, nullptr,
                  MPOL_F_MEMS_ALLOWED) != 0 || (allowed & nodes) != nodes)
        return false;

    // On the measured full-node layout, one domain per socket helps
    // small grids. Larger streams need the bandwidth of all four.
    // One glibc arena also suffices for the next size class. Keep all
    // four memory domains above 32 MiB for streaming bandwidth.
    bool single_arena = false;
    if (nodes == 0xf && input_bytes && input_bytes <= 256u * 1024 * 1024) {
        const char* world = std::getenv("OMPI_COMM_WORLD_SIZE");
        if (world && std::string_view(world) == "4" &&
            range_matches("/sys/class/infiniband/mlx5_0/device/numa_node", "0\n")) {
            single_arena = true;
            if (input_bytes <= 32u * 1024 * 1024)
                nodes = 0x5;
        }
    }
    if (::syscall(SYS_set_mempolicy, MPOL_INTERLEAVE, &nodes, bits) != 0)
        return false;
    if (std::getenv("HPXFFTW_REPORT_NUMA")) {
        const char* label = nodes == 1 ? "HPX_FFTW_NUMA 0-15\n" :
            nodes == 3 ? "HPX_FFTW_NUMA 0-31\n" : "HPX_FFTW_NUMA 0-63\n";
        const auto written = ::write(STDERR_FILENO, label, sizeof("HPX_FFTW_NUMA 0-31\n") - 1);
        (void) written;
        if (nodes == 0x5) {
            constexpr char note[] = "HPX_FFTW_INTERLEAVE 0,2\n";
            const auto reported = ::write(STDERR_FILENO, note, sizeof note - 1);
            (void) reported;
        }
    }
    return single_arena;
}
} // namespace

bool configure_numa(std::size_t input_bytes) noexcept
{
    if (std::getenv("HPXFFTW_KEEP_NUMA_DEFAULTS"))
        return false;
    const int saved = errno;
    const bool single_arena = place_rank(input_bytes);
    errno = saved;
    return single_arena;
}
} // namespace fftw_hpx::detail
#else
#include <cstddef>
namespace fftw_hpx::detail { bool configure_numa(std::size_t) noexcept { return false; } }
#endif
#endif
