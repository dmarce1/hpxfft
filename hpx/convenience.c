/* SPDX-License-Identifier: GPL-2.0-or-later */
#define COMPILING_FFTW
#include "fftw3-hpx.h"
#include "kernel/ifftw.h"

typedef X(complex) C;

ptrdiff_t X(hpx_local_size_2d)(
    ptrdiff_t n0, ptrdiff_t n1,
    ptrdiff_t *local_n0, ptrdiff_t *start0)
{
    const ptrdiff_t n[] = {n0, n1};
    return X(hpx_local_size)(2, n, local_n0, start0);
}

ptrdiff_t X(hpx_local_size_3d)(
    ptrdiff_t n0, ptrdiff_t n1, ptrdiff_t n2,
    ptrdiff_t *local_n0, ptrdiff_t *start0)
{
    const ptrdiff_t n[] = {n0, n1, n2};
    return X(hpx_local_size)(3, n, local_n0, start0);
}

ptrdiff_t X(hpx_local_size_2d_transposed)(
    ptrdiff_t n0, ptrdiff_t n1,
    ptrdiff_t *local_n0, ptrdiff_t *start0,
    ptrdiff_t *local_n1, ptrdiff_t *start1)
{
    const ptrdiff_t n[] = {n0, n1};
    return X(hpx_local_size_transposed)(2, n, local_n0, start0,
                                        local_n1, start1);
}

ptrdiff_t X(hpx_local_size_3d_transposed)(
    ptrdiff_t n0, ptrdiff_t n1, ptrdiff_t n2,
    ptrdiff_t *local_n0, ptrdiff_t *start0,
    ptrdiff_t *local_n1, ptrdiff_t *start1)
{
    const ptrdiff_t n[] = {n0, n1, n2};
    return X(hpx_local_size_transposed)(3, n, local_n0, start0,
                                        local_n1, start1);
}

X(hpx_plan) X(hpx_plan_dft_2d)(
    ptrdiff_t n0, ptrdiff_t n1,
    C *in, C *out, int sign, unsigned flags)
{
    const ptrdiff_t n[] = {n0, n1};
    return X(hpx_plan_dft)(2, n, in, out, sign, flags);
}

X(hpx_plan) X(hpx_plan_dft_3d)(
    ptrdiff_t n0, ptrdiff_t n1, ptrdiff_t n2,
    C *in, C *out, int sign, unsigned flags)
{
    const ptrdiff_t n[] = {n0, n1, n2};
    return X(hpx_plan_dft)(3, n, in, out, sign, flags);
}

X(hpx_plan) X(hpx_plan_dft_r2c_2d)(
    ptrdiff_t n0, ptrdiff_t n1,
    R *in, C *out, unsigned flags)
{
    const ptrdiff_t n[] = {n0, n1};
    return X(hpx_plan_dft_r2c)(2, n, in, out, flags);
}

X(hpx_plan) X(hpx_plan_dft_r2c_3d)(
    ptrdiff_t n0, ptrdiff_t n1, ptrdiff_t n2,
    R *in, C *out, unsigned flags)
{
    const ptrdiff_t n[] = {n0, n1, n2};
    return X(hpx_plan_dft_r2c)(3, n, in, out, flags);
}

X(hpx_plan) X(hpx_plan_dft_c2r_2d)(
    ptrdiff_t n0, ptrdiff_t n1,
    C *in, R *out, unsigned flags)
{
    const ptrdiff_t n[] = {n0, n1};
    return X(hpx_plan_dft_c2r)(2, n, in, out, flags);
}

X(hpx_plan) X(hpx_plan_dft_c2r_3d)(
    ptrdiff_t n0, ptrdiff_t n1, ptrdiff_t n2,
    C *in, R *out, unsigned flags)
{
    const ptrdiff_t n[] = {n0, n1, n2};
    return X(hpx_plan_dft_c2r)(3, n, in, out, flags);
}

X(hpx_plan) X(hpx_plan_r2r_2d)(
    ptrdiff_t n0, ptrdiff_t n1,
    R *in, R *out,
    X(r2r_kind) kind0, X(r2r_kind) kind1, unsigned flags)
{
    const ptrdiff_t n[] = {n0, n1};
    const X(r2r_kind) kind[] = {kind0, kind1};
    return X(hpx_plan_r2r)(2, n, in, out, kind, flags);
}

X(hpx_plan) X(hpx_plan_r2r_3d)(
    ptrdiff_t n0, ptrdiff_t n1, ptrdiff_t n2,
    R *in, R *out,
    X(r2r_kind) kind0, X(r2r_kind) kind1, X(r2r_kind) kind2, unsigned flags)
{
    const ptrdiff_t n[] = {n0, n1, n2};
    const X(r2r_kind) kind[] = {kind0, kind1, kind2};
    return X(hpx_plan_r2r)(3, n, in, out, kind, flags);
}
