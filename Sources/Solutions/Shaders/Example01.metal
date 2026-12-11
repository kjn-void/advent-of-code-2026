// Example 1 — AoC 2023 day 1 "Trebuchet?!" (compute kernels)
//
// Two kernels dispatched back-to-back in a single serial compute encoder (`Example01.evaluate`)
// for both Part 1 (`spelledDigits = 0`) and Part 2 (`spelledDigits = 1`):
//   1. `example01_scan`    — finds the first and last digit offset on every line in parallel
//   2. `example01_combine` — forms each line's 2-digit calibration value and sums all lines
#include "AoCKernels.h"
#include "Example01Types.h"

using namespace metal;

namespace {

constant uint kNone = 0xffffffffu;

constant uchar kWords[9][6] = {"one", "two", "three", "four", "five", "six", "seven", "eight", "nine"};
constant uint kWordLength[9] = {3, 3, 5, 4, 4, 3, 5, 5, 4};

/// Digit value (0-9) of the token starting at byte `i`, or -1. `wordLength` receives the token
/// length (1 for a plain digit). Spelled digits may overlap ("eightwo" holds 8 and 2).
int digitAt(const device uchar* bytes, uint i, uint count, bool spelled, thread uint& wordLength) {
    const uchar first = bytes[i];

    wordLength = 1;

    if (first >= '0' && first <= '9') {
        return int(first - '0');
    }

    if (!spelled) {
        return -1;
    }

    for (uint word = 0; word < 9; ++word) {
        const uint length = kWordLength[word];
        const bool fits = i + length <= count;

        if (!fits || first != kWords[word][0]) {
            continue;
        }

        bool match = true;

        for (uint k = 1; k < length && match; ++k) {
            match = bytes[i + k] == kWords[word][k];
        }

        if (match) {
            wordLength = length;
            return int(word + 1);  // "one" is 1
        }
    }

    return -1;
}

}  // namespace

/// Pass 1: scans every input byte in parallel to find each line's earliest and latest digit token.
///
/// Inputs (from `Example01.evaluate`):
///   bytes  [buffer(0)]  All input lines concatenated with newline terminators (`params.byteCount`
///                       bytes), uploaded once in `Example01.init`.
///   lineOf [buffer(1)]  Line index `0..<params.lineCount` for every byte offset in `bytes`.
///   first  [buffer(2)]  Per-line earliest digit offset, initialized to `0xffffffff` (`kNone`).
///   last   [buffer(3)]  Per-line latest digit offset, initialized to `0`.
///   params [buffer(4)]  `Example01Params { byteCount, lineCount, spelledDigits }` where
///                       `spelledDigits` is `0` (Part 1: ASCII digits only) or `1` (Part 2: also
///                       spelled words `"one".."nine"`, allowing overlaps).
///
/// GPU computation:
///   One thread per byte checks `digitAt`. Whenever a digit token begins at byte `i`, the thread
///   atomically updates `first[line] = min(..., i)` and `last[line] = max(..., i)`.
///
/// Output -> Pass 2:
///   `first[line]` and `last[line]` hold the byte offsets of the first and last digit tokens on
///   each line (or `first[line] == kNone` if a line has no digits). Read immediately by
///   `example01_combine` in the same serial command buffer (and reused by `Example01Viz.metal`).
[[kernel]] void example01_scan(const device uchar* bytes [[buffer(0)]], const device uint* lineOf [[buffer(1)]],
                               device atomic_uint* first [[buffer(2)]], device atomic_uint* last [[buffer(3)]],
                               constant Example01Params& params [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= params.byteCount) {
        return;
    }

    uint tokenLength;
    const bool startsDigit = digitAt(bytes, i, params.byteCount, params.spelledDigits != 0, tokenLength) >= 0;

    if (!startsDigit) {
        return;
    }

    const uint line = lineOf[i];

    atomic_fetch_min_explicit(&first[line], i, memory_order_relaxed);
    atomic_fetch_max_explicit(&last[line], i, memory_order_relaxed);
}

/// Pass 2: converts each line's first and last digit offsets into a 2-digit calibration value and
/// sums them across all lines.
///
/// Inputs (from `Example01.evaluate`, following `example01_scan` in the same encoder):
///   bytes     [buffer(0)]  Concatenated input bytes.
///   first     [buffer(1)]  Per-line earliest digit offset written by `example01_scan`.
///   last      [buffer(2)]  Per-line latest digit offset written by `example01_scan`.
///   lineValue [buffer(3)]  Per-line output buffer (`params.lineCount` entries) for the visualizer.
///   total     [buffer(4)]  Zeroed 2-element `{lo, hi}` 64-bit atomic accumulator.
///   params    [buffer(5)]  `Example01Params { byteCount, lineCount, spelledDigits }`.
///
/// GPU computation:
///   One thread per line decodes `tens = digitAt(first[line])` and `ones = digitAt(last[line])`,
///   stores `value = tens * 10 + ones` into `lineValue[line]`, and adds `value` into `total` via
///   SIMD-group reduction (`aoc::reduceAdd64`).
///
/// Output -> Final answer (`Example01.part1` / `Example01.part2`):
///   CPU reads `total.uint64()` (`lo | (hi << 32)`) directly as the calibration sum (Part 1 with
///   `spelledDigits = 0`, Part 2 with `spelledDigits = 1`).
[[kernel]] void example01_combine(const device uchar* bytes [[buffer(0)]], const device uint* first [[buffer(1)]],
                                  const device uint* last [[buffer(2)]], device uint* lineValue [[buffer(3)]],
                                  device atomic_uint* total [[buffer(4)]],
                                  constant Example01Params& params [[buffer(5)]],
                                  uint line [[thread_position_in_grid]]) {
    if (line >= params.lineCount) {
        return;
    }

    uint value = 0;

    if (first[line] != kNone) {
        uint tokenLength;
        const bool spelled = params.spelledDigits != 0;
        const int tens = digitAt(bytes, first[line], params.byteCount, spelled, tokenLength);
        const int ones = digitAt(bytes, last[line], params.byteCount, spelled, tokenLength);

        value = uint(tens * 10 + ones);
    }

    lineValue[line] = value;
    aoc::reduceAdd64(value, total);
}
