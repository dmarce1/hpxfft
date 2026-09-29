#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <utility>
#include <vector>

namespace hpxfft {

// A layout is represented by the radix digits that select the owning locality.
// Digits not present in owner_digits are local address digits. All dimensions
// share this ordered digit system, but individual digits may have different
// radices. Locality-coordinate relabeling is assumed to be free, so ordering
// inside owner_digits is irrelevant.
struct data_layout {
  std::vector<std::uint32_t> digit_radices;
  std::uint64_t owner_digits = 0;

  data_layout() = default;

  // Convenience constructor for a uniform radix. Radix 2 remains the default.
  data_layout(std::uint32_t total_digits, std::uint64_t owners,
              std::uint32_t radix = 2)
      : digit_radices(total_digits, radix), owner_digits(owners) {}

  // General mixed-radix layout. The vector order defines the digit indices.
  data_layout(std::vector<std::uint32_t> radices, std::uint64_t owners)
      : digit_radices(std::move(radices)), owner_digits(owners) {}

  data_layout(std::initializer_list<std::uint32_t> radices,
              std::uint64_t owners)
      : digit_radices(radices), owner_digits(owners) {}

  [[nodiscard]] std::uint32_t total_digits() const noexcept {
    return static_cast<std::uint32_t>(digit_radices.size());
  }

  friend bool operator==(data_layout const &, data_layout const &) = default;
};

struct transpose_step {
  data_layout from;
  data_layout to;
  std::uint32_t removed_owner_digits = 0;
  std::uint32_t added_owner_digits = 0;
  std::uint64_t destination_count = 1;
  long double moved_array_fraction = 0.0L;
};

struct local_phase {
  data_layout layout;

  // FFT digit stages that become local for the first time in this layout.
  std::uint64_t newly_local_fft_digits = 0;

  // Empty for the first phase.
  std::optional<transpose_step> incoming_transpose;
};

struct transpose_plan {
  std::vector<local_phase> phases;

  // Aggregate bytes sent over the network divided by the byte size of the
  // complete array. Self-copies are excluded.
  long double moved_array_equivalents = 0.0L;

  bool proven_optimal = true;

  [[nodiscard]] long double
  aggregate_bytes(std::uint64_t value_count,
                  std::size_t bytes_per_value) const noexcept;
};

struct planner_options {
  // Mixed-radix planning and an arbitrary required final layout use an exact
  // combinatorial search. Uniform-radix free output and final == initial are
  // solved analytically and ignore this limit. Raise it deliberately when
  // planning with more atomic digits.
  std::size_t max_candidate_layouts = 2'000;
};

// Communication accounting for one Bluestein transform. The convolution
// kernel spectrum is assumed to be precomputed and stored in the forward
// FFT's final layout. Padding, chirp multiplication, pointwise multiplication,
// and extraction are assumed local, so the reported traffic is the traffic of
// the two dense convolution FFTs.
struct bluestein_transfer_plan {
  std::uint64_t transform_length = 0;
  std::uint64_t convolution_length = 0;
  std::vector<std::uint32_t> convolution_radices;

  transpose_plan forward_fft;
  transpose_plan inverse_fft;

  // Network traffic normalized first by the M-value convolution buffer and
  // then by the N-value input/output array.
  long double moved_convolution_array_equivalents = 0.0L;
  long double moved_input_array_equivalents = 0.0L;

  [[nodiscard]] long double
  aggregate_bytes(std::uint64_t batch_count,
                  std::size_t bytes_per_value) const noexcept;
};

// Find a minimum-aggregate-byte sequence of transpositions. Every index digit
// must be local in at least one returned phase. This models a uniform- or
// mixed-radix FFT whose schedule permits any local subset of digit stages to
// execute. Every layout in one call uses the same positional or CRT digit
// basis; transitions between different coordinate maps are outside this API.
//
// With no final_layout, the result may remain in whichever ownership layout
// minimizes communication. With final_layout, the returned final phase uses
// exactly that layout.
[[nodiscard]] transpose_plan
plan_transpositions(data_layout initial_layout,
                    std::optional<data_layout> final_layout = std::nullopt,
                    planner_options options = {});

// Plan the two distributed FFTs used by a length-N Bluestein transform. The
// supplied radices are the exact factorization of the convolution length M;
// for example {2, 2, 2, 3, 3} describes M = 2^3 * 3^2 = 72. M must be at
// least 2*N-1. Owner masks refer to the digits of that padded M-value buffer.
//
// With no final_owner_digits, the extracted result may remain in the inverse
// FFT's cheapest final layout. A supplied mask requires the padded buffer to
// reach that layout before extraction. The forward and inverse plans share
// their middle layout without a transpose.
[[nodiscard]] bluestein_transfer_plan plan_bluestein_transfers(
    std::uint64_t transform_length,
    std::vector<std::uint32_t> convolution_radices,
    std::uint64_t initial_owner_digits,
    std::optional<std::uint64_t> final_owner_digits = std::nullopt,
    planner_options options = {});

// Convenience overload: choose the smallest power of convolution_radix that
// is at least 2*N-1.
[[nodiscard]] bluestein_transfer_plan plan_bluestein_transfers(
    std::uint64_t transform_length, std::uint32_t convolution_radix,
    std::uint64_t initial_owner_digits,
    std::optional<std::uint64_t> final_owner_digits = std::nullopt,
    planner_options options = {});

[[nodiscard]] std::uint64_t
make_digit_mask(std::initializer_list<std::uint32_t> digit_indices);

// Expand (radix, exponent) pairs into a digit-radix vector. For example,
// {{2, 3}, {3, 2}} returns {2, 2, 2, 3, 3} for 2^3 * 3^2.
[[nodiscard]] std::vector<std::uint32_t> make_radix_factorization(
    std::initializer_list<std::pair<std::uint32_t, std::uint32_t>>
        radix_powers);

// Backward-compatible spelling for the original radix-2-only API.
[[nodiscard]] std::uint64_t
make_bit_mask(std::initializer_list<std::uint32_t> bit_indices);

// Number of destinations reached by each source locality. This is the product
// of the radices of owner digits present only in `from`.
[[nodiscard]] std::uint64_t transpose_exchange_factor(data_layout const &from,
                                                      data_layout const &to);

[[nodiscard]] long double
moved_array_fraction(std::uint32_t replaced_owner_digits,
                     std::uint32_t radix = 2);

[[nodiscard]] long double
moved_array_fraction_from_fanout(std::uint64_t destination_count);

} // namespace hpxfft
