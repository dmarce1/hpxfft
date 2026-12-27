/* SPDX-License-Identifier: GPL-2.0-or-later */
#ifndef FFTW3_HPX_H
#define FFTW3_HPX_H

#include <fftw3.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FFTW_HPX_TRANSPOSED_IN  (1U << 29)
#define FFTW_HPX_TRANSPOSED_OUT (1U << 30)

/* Call on HPX tasks. All initial localities participate in planning and
   execution in the same order. Sizes use the complex shape for r2c/c2r.
   See hpx/README.md for storage, lifetime and layout requirements. */
#define FFTW_HPX_API(X, R, C)                                                  \
typedef struct X(hpx_plan_s) *X(hpx_plan);                                     \
FFTW_EXTERN ptrdiff_t X(hpx_local_size_1d)(ptrdiff_t n, int sign,              \
    ptrdiff_t *ni, ptrdiff_t *start_in, ptrdiff_t *no, ptrdiff_t *start_out);  \
FFTW_EXTERN X(hpx_plan) X(hpx_plan_dft_1d)(ptrdiff_t n, C *in, C *out,         \
    int sign, unsigned flags);                                                 \
FFTW_EXTERN ptrdiff_t X(hpx_local_size_many_transposed)(                       \
    int rank, const ptrdiff_t *n, ptrdiff_t howmany,                           \
    ptrdiff_t *local_n0, ptrdiff_t *start0, ptrdiff_t *local_n1, ptrdiff_t *start1); \
FFTW_EXTERN ptrdiff_t X(hpx_local_size_transposed)(                            \
    int rank, const ptrdiff_t *n,                                              \
    ptrdiff_t *local_n0, ptrdiff_t *start0, ptrdiff_t *local_n1, ptrdiff_t *start1); \
FFTW_EXTERN ptrdiff_t X(hpx_local_size)(int rank, const ptrdiff_t *n,          \
    ptrdiff_t *local_n0, ptrdiff_t *start0);                                   \
FFTW_EXTERN ptrdiff_t X(hpx_local_size_2d)(                                    \
    ptrdiff_t n0, ptrdiff_t n1,                                                \
    ptrdiff_t *local_n0, ptrdiff_t *start0);                                   \
FFTW_EXTERN ptrdiff_t X(hpx_local_size_3d)(                                    \
    ptrdiff_t n0, ptrdiff_t n1, ptrdiff_t n2,                                  \
    ptrdiff_t *local_n0, ptrdiff_t *start0);                                   \
FFTW_EXTERN ptrdiff_t X(hpx_local_size_2d_transposed)(                         \
    ptrdiff_t n0, ptrdiff_t n1,                                                \
    ptrdiff_t *local_n0, ptrdiff_t *start0,                                    \
    ptrdiff_t *local_n1, ptrdiff_t *start1);                                   \
FFTW_EXTERN ptrdiff_t X(hpx_local_size_3d_transposed)(                         \
    ptrdiff_t n0, ptrdiff_t n1, ptrdiff_t n2,                                  \
    ptrdiff_t *local_n0, ptrdiff_t *start0,                                    \
    ptrdiff_t *local_n1, ptrdiff_t *start1);                                   \
FFTW_EXTERN X(hpx_plan) X(hpx_plan_many_dft)(int rank, const ptrdiff_t *n,     \
    ptrdiff_t howmany, C *in, C *out, int sign, unsigned flags);               \
FFTW_EXTERN X(hpx_plan) X(hpx_plan_many_dft_r2c)(int rank, const ptrdiff_t *n, \
    ptrdiff_t howmany, R *in, C *out, unsigned flags);                         \
FFTW_EXTERN X(hpx_plan) X(hpx_plan_many_dft_c2r)(int rank, const ptrdiff_t *n, \
    ptrdiff_t howmany, C *in, R *out, unsigned flags);                         \
FFTW_EXTERN X(hpx_plan) X(hpx_plan_many_r2r)(int rank, const ptrdiff_t *n,     \
    ptrdiff_t howmany, R *in, R *out, const X(r2r_kind) *kind, unsigned flags); \
FFTW_EXTERN X(hpx_plan) X(hpx_plan_dft)(int rank, const ptrdiff_t *n,          \
    C *in, C *out, int sign, unsigned flags);                                  \
FFTW_EXTERN X(hpx_plan) X(hpx_plan_dft_r2c)(int rank, const ptrdiff_t *n,      \
    R *in, C *out, unsigned flags);                                            \
FFTW_EXTERN X(hpx_plan) X(hpx_plan_dft_c2r)(int rank, const ptrdiff_t *n,      \
    C *in, R *out, unsigned flags);                                            \
FFTW_EXTERN X(hpx_plan) X(hpx_plan_r2r)(int rank, const ptrdiff_t *n,          \
    R *in, R *out, const X(r2r_kind) *kind, unsigned flags);                   \
FFTW_EXTERN X(hpx_plan) X(hpx_plan_dft_2d)(                                    \
    ptrdiff_t n0, ptrdiff_t n1,                                                \
    C *in, C *out, int sign, unsigned flags);                                  \
FFTW_EXTERN X(hpx_plan) X(hpx_plan_dft_3d)(                                    \
    ptrdiff_t n0, ptrdiff_t n1, ptrdiff_t n2,                                  \
    C *in, C *out, int sign, unsigned flags);                                  \
FFTW_EXTERN X(hpx_plan) X(hpx_plan_dft_r2c_2d)(                                \
    ptrdiff_t n0, ptrdiff_t n1,                                                \
    R *in, C *out, unsigned flags);                                            \
FFTW_EXTERN X(hpx_plan) X(hpx_plan_dft_r2c_3d)(                                \
    ptrdiff_t n0, ptrdiff_t n1, ptrdiff_t n2,                                  \
    R *in, C *out, unsigned flags);                                            \
FFTW_EXTERN X(hpx_plan) X(hpx_plan_dft_c2r_2d)(                                \
    ptrdiff_t n0, ptrdiff_t n1,                                                \
    C *in, R *out, unsigned flags);                                            \
FFTW_EXTERN X(hpx_plan) X(hpx_plan_dft_c2r_3d)(                                \
    ptrdiff_t n0, ptrdiff_t n1, ptrdiff_t n2,                                  \
    C *in, R *out, unsigned flags);                                            \
FFTW_EXTERN X(hpx_plan) X(hpx_plan_r2r_2d)(                                    \
    ptrdiff_t n0, ptrdiff_t n1,                                                \
    R *in, R *out,                                                             \
    X(r2r_kind) kind0, X(r2r_kind) kind1, unsigned flags);                     \
FFTW_EXTERN X(hpx_plan) X(hpx_plan_r2r_3d)(                                    \
    ptrdiff_t n0, ptrdiff_t n1, ptrdiff_t n2,                                  \
    R *in, R *out,                                                             \
    X(r2r_kind) kind0, X(r2r_kind) kind1, X(r2r_kind) kind2, unsigned flags);  \
FFTW_EXTERN X(hpx_plan) X(hpx_plan_many_transpose)(ptrdiff_t n0, ptrdiff_t n1, \
    ptrdiff_t howmany, R *in, R *out);                                         \
FFTW_EXTERN X(hpx_plan) X(hpx_plan_transpose)(ptrdiff_t n0, ptrdiff_t n1,      \
    R *in, R *out);                                                            \
FFTW_EXTERN int X(hpx_execute)(X(hpx_plan) plan);                              \
FFTW_EXTERN void X(hpx_destroy_plan)(X(hpx_plan) plan);

FFTW_HPX_API(FFTW_MANGLE_DOUBLE, double, fftw_complex)
FFTW_HPX_API(FFTW_MANGLE_FLOAT, float, fftwf_complex)
FFTW_HPX_API(FFTW_MANGLE_LONG_DOUBLE, long double, fftwl_complex)
#undef FFTW_HPX_API

#ifdef __cplusplus
}
#endif

#endif
