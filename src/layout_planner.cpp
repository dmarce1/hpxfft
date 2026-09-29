#include <hpxfft/layout_planner.hpp>

#include <algorithm>
#include <bit>
#include <functional>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace hpxfft {
namespace {

using mask_type = std::uint64_t;

[[nodiscard]] mask_type universe_mask(std::uint32_t total_digits) {
  if (total_digits == 0) {
    return 0;
  }
  return (mask_type{1} << total_digits) - 1;
}

[[nodiscard]] std::uint32_t digit_count(mask_type value) noexcept {
  return static_cast<std::uint32_t>(std::popcount(value));
}

[[nodiscard]] std::uint64_t checked_multiply(std::uint64_t lhs,
                                             std::uint32_t rhs) {
  if (lhs > std::numeric_limits<std::uint64_t>::max() / rhs) {
    throw std::overflow_error("radix product does not fit in uint64_t");
  }
  return lhs * rhs;
}

[[nodiscard]] std::uint64_t checked_power(std::uint32_t base,
                                          std::uint32_t exponent) {
  std::uint64_t result = 1;
  for (std::uint32_t i = 0; i < exponent; ++i) {
    result = checked_multiply(result, base);
  }
  return result;
}

[[nodiscard]] std::uint64_t
product_for_mask(std::vector<std::uint32_t> const &radices, mask_type mask) {
  std::uint64_t result = 1;
  for (std::uint32_t digit = 0; digit < radices.size(); ++digit) {
    if ((mask & (mask_type{1} << digit)) != 0) {
      result = checked_multiply(result, radices[digit]);
    }
  }
  return result;
}

void validate_layout(data_layout const &layout, char const *name) {
  if (layout.total_digits() > 63) {
    throw std::invalid_argument(std::string(name) +
                                ".digit_radices may contain at most 63 digits");
  }
  for (auto const radix : layout.digit_radices) {
    if (radix < 2) {
      throw std::invalid_argument(std::string(name) +
                                  " contains a radix smaller than 2");
    }
  }

  auto const universe = universe_mask(layout.total_digits());
  if ((layout.owner_digits & ~universe) != 0) {
    throw std::invalid_argument(std::string(name) +
                                ".owner_digits contains an out-of-range digit");
  }

  // Locality counts and transpose fanouts are reported exactly as uint64_t.
  static_cast<void>(
      product_for_mask(layout.digit_radices, layout.owner_digits));
}

void validate_compatible_layouts(data_layout const &from,
                                 data_layout const &to) {
  validate_layout(from, "from");
  validate_layout(to, "to");
  if (from.digit_radices != to.digit_radices) {
    throw std::invalid_argument("layouts use different radix digit systems");
  }

  auto const from_localities =
      product_for_mask(from.digit_radices, from.owner_digits);
  auto const to_localities =
      product_for_mask(to.digit_radices, to.owner_digits);
  if (from_localities != to_localities) {
    throw std::invalid_argument(
        "layouts describe different numbers of localities");
  }
}

[[nodiscard]] std::optional<std::uint32_t>
uniform_radix(data_layout const &layout) {
  if (layout.digit_radices.empty()) {
    return std::uint32_t{2};
  }
  auto const radix = layout.digit_radices.front();
  if (std::all_of(layout.digit_radices.begin(), layout.digit_radices.end(),
                  [radix](std::uint32_t value) { return value == radix; })) {
    return radix;
  }
  return std::nullopt;
}

[[nodiscard]] std::uint64_t
exchange_factor(std::vector<std::uint32_t> const &radices, mask_type from,
                mask_type to) {
  auto const removed_product = product_for_mask(radices, from & ~to);
  auto const added_product = product_for_mask(radices, to & ~from);
  if (removed_product != added_product) {
    throw std::logic_error(
        "balanced layouts have unequal removed and added radix products");
  }
  return removed_product;
}

[[nodiscard]] mask_type take_lowest_digits(mask_type source,
                                           std::uint32_t count) {
  mask_type result = 0;
  while (count != 0) {
    if (source == 0) {
      throw std::logic_error("not enough digits to construct a layout");
    }
    auto const digit = source & (~source + 1);
    result |= digit;
    source &= source - 1;
    --count;
  }
  return result;
}

[[nodiscard]] transpose_step make_transpose(data_layout from, data_layout to) {
  validate_compatible_layouts(from, to);
  auto const removed = from.owner_digits & ~to.owner_digits;
  auto const added = to.owner_digits & ~from.owner_digits;
  auto const fanout =
      exchange_factor(from.digit_radices, from.owner_digits, to.owner_digits);
  return transpose_step{std::move(from),
                        std::move(to),
                        digit_count(removed),
                        digit_count(added),
                        fanout,
                        moved_array_fraction_from_fanout(fanout)};
}

[[nodiscard]] transpose_plan
make_plan(std::vector<data_layout> const &layouts) {
  if (layouts.empty()) {
    throw std::logic_error("a transpose plan must contain a layout");
  }

  auto const universe = universe_mask(layouts.front().total_digits());
  mask_type processed = 0;
  transpose_plan result;
  result.phases.reserve(layouts.size());

  for (std::size_t index = 0; index < layouts.size(); ++index) {
    auto const local_digits = universe & ~layouts[index].owner_digits;
    auto const newly_local = local_digits & ~processed;
    processed |= local_digits;

    local_phase phase{layouts[index], newly_local, std::nullopt};
    if (index != 0) {
      phase.incoming_transpose =
          make_transpose(layouts[index - 1], layouts[index]);
      result.moved_array_equivalents +=
          phase.incoming_transpose->moved_array_fraction;
    }
    result.phases.push_back(std::move(phase));
  }

  if (processed != universe) {
    throw std::logic_error("constructed plan does not expose every FFT digit");
  }
  return result;
}

// Uniform radices admit the packed closed-form construction: swap as many
// equal-radix digits as local capacity permits on every transition.
[[nodiscard]] std::vector<data_layout>
make_uniform_free_output_layouts(data_layout initial) {
  if (!uniform_radix(initial)) {
    throw std::logic_error("uniform construction received mixed radices");
  }

  auto const universe = universe_mask(initial.total_digits());
  auto const locality_digits = digit_count(initial.owner_digits);
  auto const local_digits = initial.total_digits() - locality_digits;
  std::vector<data_layout> result{initial};

  auto const maximum_batch = std::min(locality_digits, local_digits);
  auto remaining = initial.owner_digits;
  auto current = initial.owner_digits;
  while (remaining != 0) {
    auto const batch = std::min(digit_count(remaining), maximum_batch);
    auto const removed = take_lowest_digits(remaining, batch);
    auto const available = universe & ~current;
    auto const added = take_lowest_digits(available, batch);
    current = (current & ~removed) | added;
    remaining &= ~removed;
    result.emplace_back(initial.digit_radices, current);
  }
  return result;
}

// Enumerate balanced ownership masks. For mixed radices, balanced means that
// the product of the selected radices equals the initial locality count.
[[nodiscard]] bool
generate_layout_masks(std::vector<std::uint32_t> const &radices,
                      std::uint64_t target_product, std::uint32_t next_digit,
                      std::uint64_t current_product, mask_type partial,
                      std::size_t limit, std::vector<mask_type> &output) {
  if (current_product == target_product) {
    output.push_back(partial);
    return output.size() <= limit;
  }
  if (next_digit == radices.size()) {
    return true;
  }

  if (!generate_layout_masks(radices, target_product, next_digit + 1,
                             current_product, partial, limit, output)) {
    return false;
  }

  auto const radix = radices[next_digit];
  if (current_product <= target_product / radix) {
    auto const included_product = current_product * radix;
    if (target_product % included_product == 0 &&
        !generate_layout_masks(
            radices, target_product, next_digit + 1, included_product,
            partial | (mask_type{1} << next_digit), limit, output)) {
      return false;
    }
  }
  return true;
}

struct search_state {
  std::uint32_t layout_index = 0;
  mask_type unexposed_initial_digits = 0;

  friend bool operator==(search_state const &, search_state const &) = default;
};

struct search_state_hash {
  [[nodiscard]] std::size_t
  operator()(search_state const &state) const noexcept {
    auto value = std::hash<mask_type>{}(state.unexposed_initial_digits);
    value ^= std::hash<std::uint32_t>{}(state.layout_index) + 0x9e3779b9U +
             (value << 6U) + (value >> 2U);
    return value;
  }
};

struct queue_entry {
  long double estimated_total = 0.0L;
  long double cost_so_far = 0.0L;
  search_state state;
};

struct greater_queue_entry {
  [[nodiscard]] bool operator()(queue_entry const &lhs,
                                queue_entry const &rhs) const noexcept {
    return lhs.estimated_total > rhs.estimated_total;
  }
};

struct bluestein_search_state {
  std::uint32_t layout_index = 0;
  mask_type unexposed_digits = 0;
  bool inverse_fft = false;

  friend bool operator==(bluestein_search_state const &,
                         bluestein_search_state const &) = default;
};

struct bluestein_search_state_hash {
  [[nodiscard]] std::size_t
  operator()(bluestein_search_state const &state) const noexcept {
    auto value = std::hash<mask_type>{}(state.unexposed_digits);
    value ^= std::hash<std::uint32_t>{}(state.layout_index) + 0x9e3779b9U +
             (value << 6U) + (value >> 2U);
    value ^= std::hash<bool>{}(state.inverse_fft) + 0x9e3779b9U +
             (value << 6U) + (value >> 2U);
    return value;
  }
};

struct bluestein_queue_entry {
  long double cost = 0.0L;
  bluestein_search_state state;
};

struct greater_bluestein_queue_entry {
  [[nodiscard]] bool
  operator()(bluestein_queue_entry const &lhs,
             bluestein_queue_entry const &rhs) const noexcept {
    return lhs.cost > rhs.cost;
  }
};

[[nodiscard]] long double
endpoint_heuristic(search_state state, std::vector<mask_type> const &layouts,
                   std::optional<std::uint32_t> final_index,
                   std::vector<std::uint32_t> const &radices) {
  if (!final_index) {
    return 0.0L;
  }
  auto const fanout = exchange_factor(radices, layouts[state.layout_index],
                                      layouts[*final_index]);
  return moved_array_fraction_from_fanout(fanout);
}

[[nodiscard]] std::vector<data_layout>
exact_layout_path(data_layout initial, std::optional<data_layout> final,
                  planner_options options) {
  auto const locality_count =
      product_for_mask(initial.digit_radices, initial.owner_digits);

  std::vector<mask_type> layouts;
  layouts.reserve(std::min<std::size_t>(options.max_candidate_layouts, 256));
  if (!generate_layout_masks(initial.digit_radices, locality_count, 0, 1, 0,
                             options.max_candidate_layouts, layouts)) {
    throw std::length_error(
        "exact layout planning exceeds max_candidate_layouts; raise the "
        "limit or coarsen the radix digit factorization");
  }

  std::unordered_map<mask_type, std::uint32_t> layout_indices;
  layout_indices.reserve(layouts.size());
  for (std::uint32_t index = 0; index < layouts.size(); ++index) {
    layout_indices.emplace(layouts[index], index);
  }

  auto const initial_index = layout_indices.at(initial.owner_digits);
  std::optional<std::uint32_t> final_index;
  if (final) {
    final_index = layout_indices.at(final->owner_digits);
  }
  search_state const start{initial_index, initial.owner_digits};

  std::priority_queue<queue_entry, std::vector<queue_entry>,
                      greater_queue_entry>
      open;
  std::unordered_map<search_state, long double, search_state_hash> distance;
  std::unordered_map<search_state, search_state, search_state_hash> previous;

  distance.emplace(start, 0.0L);
  open.push(queue_entry{
      endpoint_heuristic(start, layouts, final_index, initial.digit_radices),
      0.0L, start});

  std::optional<search_state> goal;
  while (!open.empty()) {
    auto const current = open.top();
    open.pop();

    auto const known = distance.find(current.state);
    if (known == distance.end() || current.cost_so_far > known->second) {
      continue;
    }

    auto const coverage_complete = current.state.unexposed_initial_digits == 0;
    if (coverage_complete &&
        (!final_index || current.state.layout_index == *final_index)) {
      goal = current.state;
      break;
    }

    std::uint32_t first_neighbor = 0;
    std::uint32_t last_neighbor = static_cast<std::uint32_t>(layouts.size());
    if (coverage_complete && final_index) {
      first_neighbor = *final_index;
      last_neighbor = *final_index + 1;
    }

    auto const current_mask = layouts[current.state.layout_index];
    for (auto next_index = first_neighbor; next_index < last_neighbor;
         ++next_index) {
      if (next_index == current.state.layout_index) {
        continue;
      }

      auto const next_mask = layouts[next_index];
      auto const next_unexposed =
          current.state.unexposed_initial_digits & next_mask;
      if (!coverage_complete &&
          next_unexposed == current.state.unexposed_initial_digits) {
        continue;
      }

      auto const fanout =
          exchange_factor(initial.digit_radices, current_mask, next_mask);
      auto const next_cost =
          current.cost_so_far + moved_array_fraction_from_fanout(fanout);
      search_state const next{next_index, next_unexposed};

      auto const old = distance.find(next);
      if (old != distance.end() && old->second <= next_cost) {
        continue;
      }

      distance[next] = next_cost;
      previous[next] = current.state;
      auto const estimate =
          next_cost +
          endpoint_heuristic(next, layouts, final_index, initial.digit_radices);
      open.push(queue_entry{estimate, next_cost, next});
    }
  }

  if (!goal) {
    throw std::logic_error("no valid transpose plan exists");
  }

  std::vector<data_layout> result;
  for (auto state = *goal;; state = previous.at(state)) {
    result.emplace_back(initial.digit_radices, layouts[state.layout_index]);
    if (state == start) {
      break;
    }
  }
  std::reverse(result.begin(), result.end());
  return result;
}

[[nodiscard]] std::pair<std::vector<data_layout>, std::vector<data_layout>>
exact_bluestein_layout_paths(data_layout initial,
                             std::optional<data_layout> final,
                             planner_options options) {
  auto const locality_count =
      product_for_mask(initial.digit_radices, initial.owner_digits);

  std::vector<mask_type> layouts;
  layouts.reserve(std::min<std::size_t>(options.max_candidate_layouts, 256));
  if (!generate_layout_masks(initial.digit_radices, locality_count, 0, 1, 0,
                             options.max_candidate_layouts, layouts)) {
    throw std::length_error(
        "exact Bluestein planning exceeds max_candidate_layouts; raise the "
        "limit or coarsen the convolution factorization");
  }

  std::unordered_map<mask_type, std::uint32_t> layout_indices;
  layout_indices.reserve(layouts.size());
  for (std::uint32_t index = 0; index < layouts.size(); ++index) {
    layout_indices.emplace(layouts[index], index);
  }

  auto const initial_index = layout_indices.at(initial.owner_digits);
  std::optional<std::uint32_t> final_index;
  if (final) {
    final_index = layout_indices.at(final->owner_digits);
  }

  bluestein_search_state const start{initial_index, initial.owner_digits,
                                     false};
  std::priority_queue<bluestein_queue_entry, std::vector<bluestein_queue_entry>,
                      greater_bluestein_queue_entry>
      open;
  std::unordered_map<bluestein_search_state, long double,
                     bluestein_search_state_hash>
      distance;
  std::unordered_map<bluestein_search_state, bluestein_search_state,
                     bluestein_search_state_hash>
      previous;

  auto relax = [&](bluestein_search_state from, bluestein_search_state to,
                   long double cost) {
    auto const old = distance.find(to);
    if (old != distance.end() && old->second <= cost) {
      return;
    }
    distance[to] = cost;
    previous[to] = from;
    open.push(bluestein_queue_entry{cost, to});
  };

  distance.emplace(start, 0.0L);
  open.push(bluestein_queue_entry{0.0L, start});

  std::optional<bluestein_search_state> goal;
  while (!open.empty()) {
    auto const current = open.top();
    open.pop();

    auto const known = distance.find(current.state);
    if (known == distance.end() || current.cost > known->second) {
      continue;
    }

    auto const coverage_complete = current.state.unexposed_digits == 0;
    if (current.state.inverse_fft && coverage_complete &&
        (!final_index || current.state.layout_index == *final_index)) {
      goal = current.state;
      break;
    }

    auto const current_mask = layouts[current.state.layout_index];
    if (!current.state.inverse_fft && coverage_complete) {
      // The pointwise kernel multiply is local. The inverse FFT begins in
      // exactly the layout where the forward FFT ended; its currently local
      // stages execute immediately, leaving only owner digits unexposed.
      bluestein_search_state const next{current.state.layout_index,
                                        current_mask, true};
      relax(current.state, next, current.cost);
      continue;
    }

    if (current.state.inverse_fft && coverage_complete && final_index) {
      auto const next_mask = layouts[*final_index];
      auto const fanout =
          exchange_factor(initial.digit_radices, current_mask, next_mask);
      bluestein_search_state const next{*final_index, 0, true};
      relax(current.state, next,
            current.cost + moved_array_fraction_from_fanout(fanout));
      continue;
    }

    for (std::uint32_t next_index = 0; next_index < layouts.size();
         ++next_index) {
      if (next_index == current.state.layout_index) {
        continue;
      }

      auto const next_mask = layouts[next_index];
      auto const next_unexposed = current.state.unexposed_digits & next_mask;
      if (next_unexposed == current.state.unexposed_digits) {
        continue;
      }

      auto const fanout =
          exchange_factor(initial.digit_radices, current_mask, next_mask);
      bluestein_search_state const next{next_index, next_unexposed,
                                        current.state.inverse_fft};
      relax(current.state, next,
            current.cost + moved_array_fraction_from_fanout(fanout));
    }
  }

  if (!goal) {
    throw std::logic_error("no valid Bluestein transpose plan exists");
  }

  std::vector<bluestein_search_state> states;
  for (auto state = *goal;; state = previous.at(state)) {
    states.push_back(state);
    if (state == start) {
      break;
    }
  }
  std::reverse(states.begin(), states.end());

  std::vector<data_layout> forward_layouts;
  std::vector<data_layout> inverse_layouts;
  for (auto const &state : states) {
    auto &destination = state.inverse_fft ? inverse_layouts : forward_layouts;
    auto const owner_mask = layouts[state.layout_index];
    if (destination.empty() || destination.back().owner_digits != owner_mask) {
      destination.emplace_back(initial.digit_radices, owner_mask);
    }
  }
  if (forward_layouts.empty() || inverse_layouts.empty()) {
    throw std::logic_error("Bluestein plan is missing an FFT pass");
  }
  return {std::move(forward_layouts), std::move(inverse_layouts)};
}

[[nodiscard]] std::uint64_t
required_bluestein_convolution_length(std::uint64_t transform_length) {
  if (transform_length == 0) {
    throw std::invalid_argument("Bluestein transform length must be positive");
  }
  auto const maximum = std::numeric_limits<std::uint64_t>::max();
  if (transform_length > maximum / 2 + 1) {
    throw std::overflow_error("2*N-1 does not fit in uint64_t");
  }
  return (transform_length - 1) * 2 + 1;
}

[[nodiscard]] std::vector<std::uint32_t>
pure_radix_factorization(std::uint64_t transform_length, std::uint32_t radix) {
  if (radix < 2) {
    throw std::invalid_argument(
        "Bluestein convolution radix must be at least 2");
  }
  auto const required = required_bluestein_convolution_length(transform_length);
  std::vector<std::uint32_t> radices;
  std::uint64_t product = 1;
  while (product < required) {
    if (radices.size() == 63) {
      throw std::length_error(
          "Bluestein convolution factorization exceeds 63 digits");
    }
    product = checked_multiply(product, radix);
    radices.push_back(radix);
  }
  return radices;
}

} // namespace

long double
transpose_plan::aggregate_bytes(std::uint64_t value_count,
                                std::size_t bytes_per_value) const noexcept {
  return moved_array_equivalents * static_cast<long double>(value_count) *
         static_cast<long double>(bytes_per_value);
}

long double bluestein_transfer_plan::aggregate_bytes(
    std::uint64_t batch_count, std::size_t bytes_per_value) const noexcept {
  return moved_convolution_array_equivalents *
         static_cast<long double>(convolution_length) *
         static_cast<long double>(batch_count) *
         static_cast<long double>(bytes_per_value);
}

transpose_plan plan_transpositions(data_layout initial_layout,
                                   std::optional<data_layout> final_layout,
                                   planner_options options) {
  validate_layout(initial_layout, "initial_layout");
  auto const local_digits =
      initial_layout.total_digits() - digit_count(initial_layout.owner_digits);

  if (final_layout) {
    validate_compatible_layouts(initial_layout, *final_layout);
  }
  if (initial_layout.owner_digits != 0 && local_digits == 0) {
    throw std::invalid_argument(
        "no FFT digit can become local when every digit selects a locality");
  }

  auto const uniform = uniform_radix(initial_layout);
  if (!final_layout) {
    if (uniform) {
      return make_plan(make_uniform_free_output_layouts(initial_layout));
    }
    return make_plan(exact_layout_path(initial_layout, std::nullopt, options));
  }

  if (*final_layout == initial_layout && uniform) {
    auto layouts = make_uniform_free_output_layouts(initial_layout);
    if (layouts.back() != initial_layout) {
      layouts.push_back(initial_layout);
    }
    return make_plan(layouts);
  }

  if ((final_layout->owner_digits & initial_layout.owner_digits) == 0) {
    return make_plan({initial_layout, *final_layout});
  }

  return make_plan(exact_layout_path(initial_layout, final_layout, options));
}

bluestein_transfer_plan
plan_bluestein_transfers(std::uint64_t transform_length,
                         std::vector<std::uint32_t> convolution_radices,
                         std::uint64_t initial_owner_digits,
                         std::optional<std::uint64_t> final_owner_digits,
                         planner_options options) {
  auto const required = required_bluestein_convolution_length(transform_length);
  if (convolution_radices.size() > 63) {
    throw std::invalid_argument(
        "Bluestein convolution may contain at most 63 radix digits");
  }

  std::uint64_t convolution_length = 1;
  for (auto const radix : convolution_radices) {
    if (radix < 2) {
      throw std::invalid_argument(
          "Bluestein convolution contains a radix smaller than 2");
    }
    convolution_length = checked_multiply(convolution_length, radix);
  }
  if (convolution_length < required) {
    throw std::invalid_argument(
        "Bluestein convolution length must be at least 2*N-1");
  }

  data_layout const initial{convolution_radices, initial_owner_digits};
  validate_layout(initial, "Bluestein initial layout");
  std::optional<data_layout> final;
  if (final_owner_digits) {
    final.emplace(convolution_radices, *final_owner_digits);
    validate_compatible_layouts(initial, *final);
  }

  transpose_plan forward;
  transpose_plan inverse;
  auto const uniform = uniform_radix(initial);
  if (final && *final == initial) {
    forward = plan_transpositions(initial, std::nullopt, options);
    std::vector<data_layout> reverse_layouts;
    reverse_layouts.reserve(forward.phases.size());
    for (auto phase = forward.phases.rbegin(); phase != forward.phases.rend();
         ++phase) {
      reverse_layouts.push_back(phase->layout);
    }
    inverse = make_plan(reverse_layouts);
  } else if (!final && uniform) {
    forward = plan_transpositions(initial, std::nullopt, options);
    inverse = plan_transpositions(forward.phases.back().layout, std::nullopt,
                                  options);
  } else {
    auto paths = exact_bluestein_layout_paths(initial, final, options);
    forward = make_plan(paths.first);
    inverse = make_plan(paths.second);
  }

  auto const moved_convolution =
      forward.moved_array_equivalents + inverse.moved_array_equivalents;
  auto const moved_input = moved_convolution *
                           static_cast<long double>(convolution_length) /
                           static_cast<long double>(transform_length);
  return bluestein_transfer_plan{
      transform_length,   convolution_length, std::move(convolution_radices),
      std::move(forward), std::move(inverse), moved_convolution,
      moved_input,
  };
}

bluestein_transfer_plan plan_bluestein_transfers(
    std::uint64_t transform_length, std::uint32_t convolution_radix,
    std::uint64_t initial_owner_digits,
    std::optional<std::uint64_t> final_owner_digits, planner_options options) {
  return plan_bluestein_transfers(
      transform_length,
      pure_radix_factorization(transform_length, convolution_radix),
      initial_owner_digits, final_owner_digits, options);
}

std::uint64_t
make_digit_mask(std::initializer_list<std::uint32_t> digit_indices) {
  mask_type result = 0;
  for (auto const digit : digit_indices) {
    if (digit >= 63) {
      throw std::invalid_argument("digit index must be less than 63");
    }
    result |= mask_type{1} << digit;
  }
  return result;
}

std::vector<std::uint32_t> make_radix_factorization(
    std::initializer_list<std::pair<std::uint32_t, std::uint32_t>>
        radix_powers) {
  std::vector<std::uint32_t> result;
  for (auto const &[radix, exponent] : radix_powers) {
    if (radix < 2) {
      throw std::invalid_argument("factorization radix must be at least 2");
    }
    if (exponent > 63 - result.size()) {
      throw std::length_error("factorization exceeds 63 radix digits");
    }
    result.insert(result.end(), exponent, radix);
  }
  return result;
}

std::uint64_t make_bit_mask(std::initializer_list<std::uint32_t> bit_indices) {
  return make_digit_mask(bit_indices);
}

std::uint64_t transpose_exchange_factor(data_layout const &from,
                                        data_layout const &to) {
  validate_compatible_layouts(from, to);
  return exchange_factor(from.digit_radices, from.owner_digits,
                         to.owner_digits);
}

long double moved_array_fraction(std::uint32_t replaced_owner_digits,
                                 std::uint32_t radix) {
  if (radix < 2) {
    throw std::invalid_argument("radix must be at least 2");
  }
  return moved_array_fraction_from_fanout(
      checked_power(radix, replaced_owner_digits));
}

long double moved_array_fraction_from_fanout(std::uint64_t destination_count) {
  if (destination_count == 0) {
    throw std::invalid_argument("destination_count must be positive");
  }
  return 1.0L - 1.0L / static_cast<long double>(destination_count);
}

} // namespace hpxfft
