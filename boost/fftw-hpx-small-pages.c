/* SPDX-License-Identifier: BSL-1.0 OR GPL-2.0-or-later */
#include <stdio.h>
#include <sys/prctl.h>
#include <unistd.h>

/* Apply the policy to one rank, before HPX or MPI allocates any storage.
   Linux preserves PR_SET_THP_DISABLE across exec. */
int main(int argc, char **argv)
{
    if (argc < 2) {
        fputs("Usage: fftw-hpx-small-pages PROGRAM [ARG ...]\n", stderr);
        return 2;
    }
    if (prctl(PR_SET_THP_DISABLE, 1UL, 0UL, 0UL, 0UL) != 0) {
        perror("fftw-hpx-small-pages: PR_SET_THP_DISABLE");
        return 1;
    }
    execvp(argv[1], argv + 1);
    perror(argv[1]);
    return 1;
}
