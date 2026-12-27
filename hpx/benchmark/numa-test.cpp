// SPDX-License-Identifier: BSL-1.0 OR GPL-2.0-or-later
// Linux integration test for the four-domain Queen Bee 4 compute nodes.
// Link with ../../boost/numa.cpp. See qb4-32.md for affinity and policy cases.
#include <linux/mempolicy.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <climits>
#include <cstdio>
#include <cstdlib>

namespace fftw_hpx::detail { bool configure_numa(std::size_t) noexcept; }

int main(int argc, char** argv)
{
    if (argc < 2 || argc > 4)
        return 2;
    const auto expected = std::strtoul(argv[1], nullptr, 0);
    const auto input = argc >= 3 ? std::strtoul(argv[2], nullptr, 0) : 0;
    const bool single = argc == 4 ? std::atoi(argv[3]) == 1 : expected == 5;
    if (fftw_hpx::detail::configure_numa(input) != single)
        return 1;
    int mode;
    unsigned long nodes;
    if (::syscall(SYS_get_mempolicy, &mode, &nodes, sizeof nodes * CHAR_BIT,
                  nullptr, 0UL) != 0) {
        std::perror("get_mempolicy");
        return 1;
    }
    std::printf("NUMA mode %d mask %#lx expected %#lx\n", mode, nodes, expected);
    return mode != (expected ? MPOL_INTERLEAVE : MPOL_DEFAULT) || nodes != expected;
}
