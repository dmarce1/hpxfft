#include <hpxfft/layout_planner.hpp>

#include <array>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

namespace {

constexpr std::uint32_t dimensions = 3;
constexpr std::uint32_t digits_per_dimension = 4;
constexpr std::uint32_t total_digits = dimensions * digits_per_dimension;
constexpr std::uint32_t radix = 3;

[[nodiscard]] constexpr std::uint64_t integer_power(std::uint64_t base,
                                                    std::uint32_t exponent) {
  std::uint64_t result = 1;
  for (std::uint32_t i = 0; i < exponent; ++i) {
    result *= base;
  }
  return result;
}

[[nodiscard]] std::uint32_t digit_index(std::uint32_t axis,
                                        std::uint32_t digit) {
  return axis * digits_per_dimension + digit;
}

[[nodiscard]] std::string subscript(std::uint32_t number) {
  static constexpr std::array<char const *, 10> digits{"₀", "₁", "₂", "₃", "₄",
                                                       "₅", "₆", "₇", "₈", "₉"};
  if (number < digits.size()) {
    return digits[number];
  }
  return "_" + std::to_string(number);
}

[[nodiscard]] std::string digit_name(std::uint32_t axis, std::uint32_t digit) {
  static constexpr std::array<char, dimensions> names{'x', 'y', 'z'};
  return std::string(1, names[axis]) + subscript(digit + 1);
}

[[nodiscard]] std::string digit_list(std::uint64_t mask) {
  std::ostringstream output;
  bool first = true;

  // Digit-major display recreates x1 y1 z1 x2 y2 z2 ... even though the
  // internal digit numbering is axis-major.
  for (std::uint32_t digit = 0; digit < digits_per_dimension; ++digit) {
    for (std::uint32_t axis = 0; axis < dimensions; ++axis) {
      auto const digit_mask = std::uint64_t{1} << digit_index(axis, digit);
      if ((mask & digit_mask) == 0) {
        continue;
      }
      if (!first) {
        output << ' ';
      }
      first = false;
      output << digit_name(axis, digit);
    }
  }
  return output.str();
}

void print_axis_map(hpxfft::local_phase const &phase) {
  static constexpr std::array<char, dimensions> names{'x', 'y', 'z'};

  for (std::uint32_t axis = 0; axis < dimensions; ++axis) {
    std::cout << "  │  " << names[axis] << "   ";
    for (std::uint32_t digit = 0; digit < digits_per_dimension; ++digit) {
      auto const digit_mask = std::uint64_t{1} << digit_index(axis, digit);
      if ((phase.layout.owner_digits & digit_mask) != 0) {
        std::cout << "■ ";
      } else if ((phase.newly_local_fft_digits & digit_mask) != 0) {
        std::cout << "◆ ";
      } else {
        std::cout << "· ";
      }
    }
    std::cout << "  ";
    for (std::uint32_t digit = 0; digit < digits_per_dimension; ++digit) {
      std::cout << digit_name(axis, digit) << ' ';
    }
    std::cout << '\n';
  }
}

void print_phase(hpxfft::local_phase const &phase, std::size_t phase_number) {
  auto const universe = (std::uint64_t{1} << total_digits) - 1;
  auto const local = universe & ~phase.layout.owner_digits;

  std::cout << "  ├─ Phase " << phase_number << '\n'
            << "  │  owner digits    [" << digit_list(phase.layout.owner_digits)
            << "]\n"
            << "  │  local digits    [" << digit_list(local) << "]\n"
            << "  │  run FFT stages ["
            << digit_list(phase.newly_local_fft_digits) << "]\n";
  print_axis_map(phase);
}

void print_transpose(hpxfft::transpose_step const &transpose) {
  std::cout << "  │\n"
            << "  ╰───╮  exchange " << transpose.removed_owner_digits << " → "
            << transpose.added_owner_digits << " owner digits\n"
            << "      ├─ fanout       " << transpose.destination_count
            << " destinations/locality\n"
            << "      ├─ network      " << std::fixed << std::setprecision(4)
            << 100.0L * transpose.moved_array_fraction << "% of the array\n"
            << "      ╰───────────────────────────────▼\n";
}

} // namespace

int main() {
  // x1,y1,z1,x2,y2,z2 choose the locality. The other six radix-3 digits are
  // initially local, giving 3^6 localities with 3^6 values each.
  auto const initial_owner = hpxfft::make_digit_mask(
      {digit_index(0, 0), digit_index(1, 0), digit_index(2, 0),
       digit_index(0, 1), digit_index(1, 1), digit_index(2, 1)});
  hpxfft::data_layout const initial{total_digits, initial_owner, radix};

  auto const free_output = hpxfft::plan_transpositions(initial);
  auto const restored = hpxfft::plan_transpositions(initial, initial);

  constexpr auto dimension_length = integer_power(radix, digits_per_dimension);
  constexpr auto locality_count = integer_power(radix, 6);
  constexpr auto value_count = integer_power(radix, total_digits);
  constexpr std::size_t complex_double_bytes = 16;

  std::cout << "╭─ Uniform-radix FFT layout demo\n"
            << "│  radix " << radix << "  •  " << dimension_length << " × "
            << dimension_length << " × " << dimension_length << "  •  "
            << locality_count << " HPX localities\n"
            << "╰─────────────────────────────────────────────────────\n"
            << "  Legend: ■ owner digit   ◆ newly local FFT digit\n\n";

  for (std::size_t index = 0; index < free_output.phases.size(); ++index) {
    auto const &phase = free_output.phases[index];
    if (phase.incoming_transpose) {
      print_transpose(*phase.incoming_transpose);
    }
    print_phase(phase, index);
  }

  auto const free_bytes =
      free_output.aggregate_bytes(value_count, complex_double_bytes);
  auto const restored_bytes =
      restored.aggregate_bytes(value_count, complex_double_bytes);

  std::cout << "  │\n"
            << "  ╰─ Result may remain in Phase 1 layout\n\n"
            << "  ┌─ Communication summary\n"
            << "  │ free output     " << std::setw(9) << std::setprecision(6)
            << free_output.moved_array_equivalents << " arrays  •  "
            << std::setprecision(0) << free_bytes / 1024.0L << " KiB\n"
            << "  │ restore input   " << std::setw(9) << std::setprecision(6)
            << restored.moved_array_equivalents << " arrays  •  "
            << std::setprecision(0) << restored_bytes / 1024.0L << " KiB\n"
            << "  │ saved           " << std::setw(9) << std::setprecision(6)
            << restored.moved_array_equivalents -
                   free_output.moved_array_equivalents
            << " arrays by accepting the final layout\n"
            << "  └────────────────────────────────────────────────────\n\n";

  // Mixed radices can replace a different number of coordinate digits so
  // long as their products (the number of localities) agree.
  hpxfft::data_layout const mixed_from{{6, 2, 3, 2, 3},
                                       hpxfft::make_digit_mask({0})};
  hpxfft::data_layout const mixed_to{{6, 2, 3, 2, 3},
                                     hpxfft::make_digit_mask({1, 2})};
  auto const mixed = hpxfft::plan_transpositions(mixed_from, mixed_to);
  auto const &exchange = *mixed.phases.back().incoming_transpose;
  std::cout << "  ┌─ Mixed-radix balance\n"
            << "  │ radices       [6, 2, 3, 2, 3]\n"
            << "  │ ownership     {6} → {2, 3}\n"
            << "  │ owner digits  " << exchange.removed_owner_digits << " → "
            << exchange.added_owner_digits << "  •  fanout "
            << exchange.destination_count << "  •  moves " << std::fixed
            << std::setprecision(4) << 100.0L * exchange.moved_array_fraction
            << "%\n"
            << "  └────────────────────────────────────────────────────\n\n";

  // Bluestein can use an explicitly selected smooth convolution length.
  // Here N=25 is embedded in M=2^3*3^2=72, with six localities selected by
  // one radix-2 and one radix-3 owner digit.
  auto const factorization = hpxfft::make_radix_factorization({{2, 3}, {3, 2}});
  auto const bluestein_owners = hpxfft::make_digit_mask({0, 3});
  auto const bluestein = hpxfft::plan_bluestein_transfers(
      25, factorization, bluestein_owners, bluestein_owners);

  std::cout << "  ┌─ Bluestein transfer plan\n"
            << "  │ N=25 → M=72 = 2³ × 3²  •  6 localities\n"
            << "  │ forward FFT    " << std::setprecision(6)
            << bluestein.forward_fft.moved_array_equivalents
            << " padded arrays\n"
            << "  │ inverse FFT    "
            << bluestein.inverse_fft.moved_array_equivalents
            << " padded arrays\n"
            << "  │ total          "
            << bluestein.moved_convolution_array_equivalents
            << " padded = " << bluestein.moved_input_array_equivalents
            << " input arrays\n"
            << "  │ traffic        " << std::setprecision(0)
            << bluestein.aggregate_bytes(1, complex_double_bytes)
            << " bytes/transform\n"
            << "  │ padding, chirps, cached kernel multiply: local\n"
            << "  └────────────────────────────────────────────────────\n";
}
