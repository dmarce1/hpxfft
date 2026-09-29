#include <hpxfft/layout_planner.hpp>

#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <vector>

namespace {

using hpxfft::data_layout;

[[nodiscard]] bool close(long double lhs, long double rhs) {
  return std::fabs(lhs - rhs) < 1.0e-15L;
}

[[nodiscard]] std::uint64_t low_bits(unsigned count, unsigned offset = 0) {
  if (count == 0) {
    return 0;
  }
  return ((std::uint64_t{1} << count) - 1) << offset;
}

void assert_covers_every_digit(hpxfft::transpose_plan const &plan) {
  assert(!plan.phases.empty());
  std::uint64_t covered = 0;
  for (auto const &phase : plan.phases) {
    covered |= phase.newly_local_fft_digits;
  }
  auto const total_digits = plan.phases.front().layout.total_digits();
  auto const universe = (std::uint64_t{1} << total_digits) - 1;
  assert(covered == universe);
}

void test_two_dimensional_slabs() {
  // x0..x3, y0..y3, z0..z3. Four x owner digits describe
  // x-normal slabs; four y owner digits describe y-normal slabs.
  data_layout const x_slabs{12, low_bits(4, 0)};
  data_layout const y_slabs{12, low_bits(4, 4)};

  auto const plan = hpxfft::plan_transpositions(x_slabs, y_slabs);
  assert(plan.phases.size() == 2);
  assert(plan.phases.back().layout == y_slabs);
  assert(plan.phases.back().incoming_transpose->removed_owner_digits == 4);
  assert(plan.phases.back().incoming_transpose->added_owner_digits == 4);
  assert(plan.phases.back().incoming_transpose->destination_count == 16);
  assert(close(plan.moved_array_equivalents, 15.0L / 16.0L));
  assert_covers_every_digit(plan);
}

void test_square_root_mixed_layout() {
  // Owner digits x0,y0,z0,x1,y1,z1 under the indexing convention
  // x=[0,3], y=[4,7], z=[8,11].
  auto const owner = hpxfft::make_digit_mask({0, 4, 8, 1, 5, 9});
  data_layout const block{12, owner};

  auto const free = hpxfft::plan_transpositions(block);
  assert(free.phases.size() == 2);
  assert(free.phases.back().incoming_transpose->removed_owner_digits == 6);
  assert(close(free.moved_array_equivalents, 63.0L / 64.0L));
  assert_covers_every_digit(free);

  auto const restored = hpxfft::plan_transpositions(block, block);
  assert(restored.phases.size() == 3);
  assert(restored.phases.back().layout == block);
  assert(close(restored.moved_array_equivalents, 126.0L / 64.0L));
  assert_covers_every_digit(restored);
}

void test_required_final_layout_needs_a_detour() {
  // Three digits are owned in both endpoints. They must temporarily leave
  // ownership, so the direct endpoint transpose alone is insufficient.
  data_layout const initial{8, hpxfft::make_digit_mask({0, 1, 2, 3})};
  data_layout const final{8, hpxfft::make_digit_mask({0, 1, 2, 4})};

  auto const plan = hpxfft::plan_transpositions(initial, final);
  assert(plan.phases.size() == 3);
  assert(plan.phases.back().layout == final);
  assert(close(plan.moved_array_equivalents, 7.0L / 4.0L));
  assert_covers_every_digit(plan);
}

void test_more_owner_digits_than_local_digits() {
  data_layout const initial{9, low_bits(6)};
  auto const plan = hpxfft::plan_transpositions(initial);

  // q=3, so six initially nonlocal digits require two maximal batches.
  assert(plan.phases.size() == 3);
  assert(close(plan.moved_array_equivalents, 2.0L * 7.0L / 8.0L));
  assert_covers_every_digit(plan);
}

void test_disjoint_required_layout_uses_one_transpose() {
  data_layout const initial{12, low_bits(6, 0)};
  data_layout const final{12, low_bits(6, 6)};

  // A zero search limit confirms that this scalable direct case bypasses
  // candidate-layout enumeration.
  auto const plan =
      hpxfft::plan_transpositions(initial, final, hpxfft::planner_options{0});
  assert(plan.phases.size() == 2);
  assert(plan.phases.back().layout == final);
  assert(close(plan.moved_array_equivalents, 63.0L / 64.0L));
  assert_covers_every_digit(plan);
}

void test_uniform_radix_three() {
  auto const owner = hpxfft::make_digit_mask({0, 4, 8, 1, 5, 9});
  data_layout const block{12, owner, 3};

  auto const free = hpxfft::plan_transpositions(block);
  assert(free.phases.size() == 2);
  assert(free.phases.back().incoming_transpose->destination_count == 729);
  assert(close(free.moved_array_equivalents, 728.0L / 729.0L));
  assert_covers_every_digit(free);

  auto const restored = hpxfft::plan_transpositions(block, block);
  assert(close(restored.moved_array_equivalents, 1456.0L / 729.0L));
  assert_covers_every_digit(restored);
}

void test_mixed_radix_exchange_changes_digit_count() {
  // A radix-6 ownership digit is exchanged for radix-2 and radix-3 digits.
  data_layout const initial{{6, 2, 3, 2, 3}, hpxfft::make_digit_mask({0})};
  data_layout const final{{6, 2, 3, 2, 3}, hpxfft::make_digit_mask({1, 2})};

  auto const plan = hpxfft::plan_transpositions(initial, final);
  assert(plan.phases.size() == 2);
  auto const &transpose = *plan.phases.back().incoming_transpose;
  assert(transpose.removed_owner_digits == 1);
  assert(transpose.added_owner_digits == 2);
  assert(transpose.destination_count == 6);
  assert(close(plan.moved_array_equivalents, 5.0L / 6.0L));
  assert_covers_every_digit(plan);
}

void test_mixed_radix_required_final_needs_detour() {
  data_layout const initial{{2, 3, 2, 3}, hpxfft::make_digit_mask({0, 1})};
  data_layout const final{{2, 3, 2, 3}, hpxfft::make_digit_mask({0, 3})};

  auto const plan = hpxfft::plan_transpositions(initial, final);
  assert(plan.phases.size() == 3);
  assert(plan.phases.back().layout == final);
  assert(close(plan.moved_array_equivalents, 4.0L / 3.0L));
  assert_covers_every_digit(plan);
}

void test_prime_factor_basis() {
  // Inside one Good--Thomas/CRT basis, pairwise-coprime coordinate factors
  // behave as independent digits. This does not model a positional-to-CRT
  // conversion; both endpoint layouts deliberately use the same CRT basis.
  data_layout const initial{{3, 5, 7, 3, 5, 7},
                            hpxfft::make_digit_mask({0, 1, 2})};
  data_layout const final{{3, 5, 7, 3, 5, 7},
                          hpxfft::make_digit_mask({3, 4, 5})};

  auto const plan = hpxfft::plan_transpositions(initial, final);
  assert(plan.phases.size() == 2);
  auto const &transpose = *plan.phases.back().incoming_transpose;
  assert(transpose.destination_count == 105);
  assert(close(plan.moved_array_equivalents, 104.0L / 105.0L));
  assert_covers_every_digit(plan);
}

void test_bluestein_pure_radix() {
  // N=17 needs M>=33, so the pure radix-2 convenience overload chooses 64.
  // Three of its six radix-2 digits select eight localities.
  auto const plan = hpxfft::plan_bluestein_transfers(17, 2, low_bits(3));

  assert(plan.convolution_length == 64);
  assert(plan.convolution_radices ==
         std::vector<std::uint32_t>(6, std::uint32_t{2}));
  assert(close(plan.forward_fft.moved_array_equivalents, 7.0L / 8.0L));
  assert(close(plan.inverse_fft.moved_array_equivalents, 7.0L / 8.0L));
  assert(close(plan.moved_convolution_array_equivalents, 7.0L / 4.0L));
  assert(close(plan.moved_input_array_equivalents, 112.0L / 17.0L));
  assert(close(plan.aggregate_bytes(1, 16), 1792.0L));
  assert(plan.forward_fft.phases.back().layout ==
         plan.inverse_fft.phases.front().layout);
  assert_covers_every_digit(plan.forward_fft);
  assert_covers_every_digit(plan.inverse_fft);
}

void test_bluestein_mixed_factorization() {
  // M=2^3*3^2=72 is large enough for N=25 (2*N-1=49). The requested
  // restoration uses the reverse of an optimal forward route.
  auto const factorization = hpxfft::make_radix_factorization({{2, 3}, {3, 2}});
  auto const owners = hpxfft::make_digit_mask({0, 3});
  auto const plan =
      hpxfft::plan_bluestein_transfers(25, factorization, owners, owners);

  assert(plan.convolution_length == 72);
  assert(plan.convolution_radices == factorization);
  assert(close(plan.moved_convolution_array_equivalents, 5.0L / 3.0L));
  assert(plan.inverse_fft.phases.back().layout.owner_digits == owners);
  assert_covers_every_digit(plan.forward_fft);
  assert_covers_every_digit(plan.inverse_fft);
}

void test_bluestein_joint_endpoint_optimization() {
  // With four radix-2 digits and two owner digits, the forward and inverse
  // routes must be optimized together to finish in this overlapping layout.
  auto const initial = hpxfft::make_digit_mask({0, 1});
  auto const final = hpxfft::make_digit_mask({0, 2});
  auto const plan = hpxfft::plan_bluestein_transfers(7, 2, initial, final);

  assert(plan.convolution_length == 16);
  assert(close(plan.moved_convolution_array_equivalents, 7.0L / 4.0L));
  assert(plan.forward_fft.phases.back().layout ==
         plan.inverse_fft.phases.front().layout);
  assert(plan.inverse_fft.phases.back().layout.owner_digits == final);
  assert_covers_every_digit(plan.forward_fft);
  assert_covers_every_digit(plan.inverse_fft);
}

void test_bluestein_rejects_short_convolution() {
  bool rejected = false;
  try {
    static_cast<void>(hpxfft::plan_bluestein_transfers(
        17, std::vector<std::uint32_t>{2, 2, 2, 2, 2}, 0));
  } catch (std::invalid_argument const &) {
    rejected = true;
  }
  assert(rejected);
}

} // namespace

int main() {
  test_two_dimensional_slabs();
  test_square_root_mixed_layout();
  test_required_final_layout_needs_a_detour();
  test_more_owner_digits_than_local_digits();
  test_disjoint_required_layout_uses_one_transpose();
  test_uniform_radix_three();
  test_mixed_radix_exchange_changes_digit_count();
  test_mixed_radix_required_final_needs_detour();
  test_prime_factor_basis();
  test_bluestein_pure_radix();
  test_bluestein_mixed_factorization();
  test_bluestein_joint_endpoint_optimization();
  test_bluestein_rejects_short_convolution();
  std::cout << "layout planner tests passed\n";
}
