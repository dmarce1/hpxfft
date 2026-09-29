# HPX FFT layout planner prototype

This prototype plans distributed FFT layout changes for uniform or mixed
radices. It treats each independent index digit as either:

- an owner digit, which selects an HPX locality; or
- a local digit, whose FFT radix stage can execute on that locality.

`plan_transpositions` accepts an initial ownership layout and an optional
required final layout. It returns the local FFT stages and intervening
transpositions that minimize aggregate network bytes, excluding self-copies.
Concatenate the factor digits for the transform dimensions in any documented
order. Thus `2^n`, `3^n`, a composite radix such as 6, and arbitrary products
such as `2 * 3 * 5` use the same interface.

```cpp
#include <hpxfft/layout_planner.hpp>

// A 3-D 81 x 81 x 81 transform: four radix-3 digits per dimension.
// Digit indices are x=[0,3], y=[4,7], z=[8,11].
hpxfft::data_layout input{
    12,
    hpxfft::make_digit_mask({0, 4, 8, 1, 5, 9}),
    3
};

// No final layout: leave the result wherever the cheapest plan ends.
auto free_output = hpxfft::plan_transpositions(input);

// Restore the original distribution.
auto restored = hpxfft::plan_transpositions(input, input);

// Mixed radix. The two layouts both describe six localities even though one
// owns one radix-6 digit and the other owns radix-2 and radix-3 digits.
hpxfft::data_layout mixed_from{
    {6, 2, 3, 2, 3}, hpxfft::make_digit_mask({0})
};
hpxfft::data_layout mixed_to{
    {6, 2, 3, 2, 3}, hpxfft::make_digit_mask({1, 2})
};
auto mixed_plan = hpxfft::plan_transpositions(mixed_from, mixed_to);
```

Run the tests and the illustrated demonstration together with:

```bash
make test
```

Run only the demonstration with `make demo`.

## Transfer formula

Suppose consecutive layouts have owner sets `A` and `B`. Balanced layouts
obey

```text
∏(d in A) radix[d] = ∏(d in B) radix[d] = number of localities.
```

The source-locality fanout and moved fraction are

```text
F(A,B) = ∏(d in A ∖ B) radix[d] = ∏(d in B ∖ A) radix[d]
moved(A,B) / array_size = 1 - 1/F(A,B).
```

For a complete route `L0, L1, ..., Lk`, add these fractions. Multiply the sum
by the global element count and element size to obtain bytes. This includes
radix 2 as the special case `F = 2^r`, and it explains why a mixed-radix
exchange may remove one digit but add two.

Uniform-radix free-output planning and restoration to the initial layout use
scalable exact constructions. Mixed radices and arbitrary final layouts use an
exact A* search over balanced ownership masks. That search is deliberately
bounded by `planner_options::max_candidate_layouts`, since the number of
arbitrary digit layouts is combinatorial. The default comfortably covers the
12-digit examples used to explore 3-D decompositions.

## Bluestein transfer planning

`plan_bluestein_transfers` plans the forward and inverse convolution FFTs as
one operation. Supply the exact factorization of the padded convolution length
`M`; its product must satisfy `M >= 2*N-1`.

```cpp
// N=25, M=2^3*3^2=72. One radix-2 and one radix-3 digit select six
// localities. Requiring the same final mask restores that distribution.
auto owners = hpxfft::make_digit_mask({0, 3});
auto factors = hpxfft::make_radix_factorization({{2, 3}, {3, 2}});
auto bluestein = hpxfft::plan_bluestein_transfers(
    25,
    factors,
    owners,
    owners
);
```

There is also a pure-radix convenience overload:

```cpp
// Chooses the smallest power of two at least 2*17-1: M=64.
auto radix2 = hpxfft::plan_bluestein_transfers(
    17, 2, hpxfft::make_digit_mask({0, 1, 2})
);
```

The final forward layout is the initial inverse layout, so the cached kernel
spectrum can be multiplied pointwise without a transpose. With an arbitrary
required final layout, the two FFT routes are optimized jointly rather than
planning each pass independently.

If `C_F` and `C_I` are the returned forward and inverse costs measured in
complete `M`-value convolution buffers, then

```text
convolution-array equivalents = C_F + C_I
input-array equivalents       = (C_F + C_I) * M/N
bytes                          = (C_F + C_I) * M * batch_count * value_size.
```

This is a dense-buffer communication model. It assumes zero padding, chirp
multiplication, the pointwise multiplication, and final extraction are local.
The convolution-kernel FFT is assumed precomputed and is not charged. A future
sparsity-aware model could avoid sending known padded zeros before the first
stages make the buffer dense.

## Prime-factor (Good--Thomas) coordinates

For pairwise-coprime factors, a Good--Thomas/PFA transform uses CRT digits
instead of positional Cooley--Tukey digits. Once every layout in a plan is
expressed in one CRT basis, those digits are still independent and the product
and fanout formulas above apply unchanged. For example, factors 3 and 5 can be
represented by radix digits `{3, 5}`.

What is *not* interchangeable is a physical block/positional layout and a CRT
layout. For arbitrary partitions `A_p` and `B_q` over `P` localities, and with
free relabeling of logical locality coordinates, the general one-transition
formula is

```text
moved(A,B) = N - max over permutations pi of
                 Σ_p |A_p ∩ B_pi(p)|.
```

That is a maximum-weight matching on the layout-overlap matrix. The current C++
API stores one shared digit basis, so it handles plans wholly inside a PFA/CRT
basis but does not yet calculate a positional-to-CRT (or block-to-CRT) overlap.
Such cross-basis layouts need a coordinate-map descriptor and this overlap
oracle; treating them as an ordinary digit transpose would undercount or
miscount communication.

The model assumes that locality-coordinate relabeling is free and that the
chosen Cooley--Tukey or same-basis PFA schedule permits any newly local radix
stage to execute. It minimizes aggregate bytes rather than latency, topology
congestion, or HPX action count; those can be added as alternative edge-cost
policies later.
