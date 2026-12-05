// Day 5 — Rhythmic Factory (compute kernels)
//
// Every number reachable in at most `presses` button presses, summed once each:
//   * `day05_press`        one thread per press sequence plays it from 0
//   * `day05_sort`         bitonic sort of the results, one dispatch per compare-exchange step
//   * `day05_sum_distinct` one thread per sorted value adds it if it differs from its neighbor
// Part 2 (any number of presses, four digits at most) floods the 10,000 screens instead:
//   * `day05_flood`        one threadgroup runs a breadth-first search, then sums what it reached
#include "AoCKernels.h"
#include "Day05Types.h"

using namespace metal;

namespace {

constant ulong kMax = 0xffffffffffffffffUL;

/// `r * 10 + digit`, or false when it leaves 64 bits.
bool pushDigit(thread ulong& r, ulong digit) {
    if (r > (kMax - digit) / 10) {
        return false;
    }
    r = r * 10 + digit;
    return true;
}

/// Presses `button` on a display showing `v`. False when the display leaves 64 bits.
bool press(thread ulong& v, Day05Button button) {
    switch (button.kind) {
        case DAY05_APPEND:
            if (v == 0) {
                v = button.a;  // 0 is replaced, not appended to
                return true;
            }
            if (v > (kMax - button.a) / button.pow10a) {
                return false;
            }
            v = v * button.pow10a + button.a;
            return true;
        case DAY05_MUL:
            if (mulhi(v, button.a) != 0) {
                return false;
            }
            v *= button.a;
            return true;
        case DAY05_DIV:
            v /= button.a;
            return true;
        case DAY05_BKSP:
            v /= 10;
            return true;
        case DAY05_OCT: {
            ulong r = 0;
            for (int shift = 63; shift >= 0; shift -= 3) {
                if (!pushDigit(r, (v >> uint(shift)) & 7)) {
                    return false;
                }
            }
            v = r;
            return true;
        }
        case DAY05_REPLACE: {
            // The display's decimal digits, most significant first ("0" for 0).
            uchar digits[20];
            uint length = 0;
            ulong rest = v;
            do {
                digits[length++] = uchar(rest % 10);
                rest /= 10;
            } while (rest != 0);
            for (uint lo = 0, hi = length - 1; lo < hi; ++lo, --hi) {
                const uchar swap = digits[lo];
                digits[lo] = digits[hi];
                digits[hi] = swap;
            }
            // Left to right, every occurrence of A's digits (leading zeros included) becomes B's.
            ulong r = 0;
            for (uint i = 0; i < length;) {
                bool match = i + button.aDigits <= length;
                ulong place = button.pow10a / 10;
                for (uint k = 0; match && k < button.aDigits; ++k, place /= 10) {
                    match = digits[i + k] == uchar(button.a / place % 10);
                }
                if (!match) {
                    if (!pushDigit(r, digits[i++])) {
                        return false;
                    }
                    continue;
                }
                ulong bPlace = 1;
                for (uint k = 1; k < button.bDigits; ++k) {
                    bPlace *= 10;
                }
                for (uint k = 0; k < button.bDigits; ++k, bPlace /= 10) {
                    if (!pushDigit(r, button.b / bPlace % 10)) {
                        return false;
                    }
                }
                i += button.aDigits;
            }
            v = r;
            return true;
        }
        default:
            return true;
    }
}

}  // namespace

/// Plays every press sequence of length 0...presses.
///
/// Inputs (from `Day05.part1` / `part2`):
///   buttons [buffer(0)]  `params.buttons` buttons parsed in `Day05.init`.
///   values  [buffer(1)]  `params.padded` slots for the displayed values.
///   result  [buffer(2)]  `Day05Result` as atomic words; word 4 is the overflow flag.
///   params  [buffer(3)]  `Day05Params`.
///
/// GPU computation:
///   Thread t picks its sequence's length (lengths are laid out shortest first, `buttons^len`
///   sequences each) and its buttons (the digits of its index within that length, base
///   `buttons`), then plays it from 0. Threads past `sequences` pad the sort with kMax.
///
/// Output -> `day05_sort`: `values[t]`, kMax (and the flag) when a value left 64 bits.
[[kernel]] void day05_press(const device Day05Button* buttons [[buffer(0)]], device ulong* values [[buffer(1)]],
                            device atomic_uint* result [[buffer(2)]], constant Day05Params& params [[buffer(3)]],
                            uint t [[thread_position_in_grid]]) {
    if (t >= params.padded) {
        return;
    }
    if (t >= params.sequences) {
        values[t] = kMax;
        return;
    }
    uint start = 0;
    uint width = 1;
    uint length = 0;
    while (t >= start + width) {
        start += width;
        width *= params.buttons;
        ++length;
    }
    uint index = t - start;
    ulong v = 0;
    for (uint p = 0; p < length; ++p) {
        if (!press(v, buttons[index % params.buttons])) {
            atomic_store_explicit(result + 4, 1u, memory_order_relaxed);
            v = kMax;
            break;
        }
        index /= params.buttons;
    }
    values[t] = v;
}

/// One compare-exchange step of a bitonic sort (ascending).
///
/// Inputs: `values [buffer(0)]` (`params.padded` slots, a power of two), `params [buffer(1)]`
/// with the stage `k` and step `j` set by `Day05.part*`'s dispatch loop.
///
/// GPU computation:
///   Thread i swaps with `i ^ j` when the pair is out of order for its run's direction.
///
/// Output -> next step, and after the last one `day05_sum_distinct`.
[[kernel]] void day05_sort(device ulong* values [[buffer(0)]], constant Day05Params& params [[buffer(1)]],
                           uint i [[thread_position_in_grid]]) {
    const uint partner = i ^ params.j;
    if (i >= params.padded || partner <= i) {
        return;
    }
    const ulong a = values[i];
    const ulong b = values[partner];
    if ((a > b) == ((i & params.k) == 0)) {
        values[i] = b;
        values[partner] = a;
    }
}

/// Adds every distinct value once.
///
/// Inputs: `values [buffer(0)]` sorted by `day05_sort`, `result [buffer(1)]` (atomic words of a
/// zeroed `Day05Result`), `params [buffer(2)]`.
///
/// GPU computation:
///   Thread i adds `values[i]` when it differs from `values[i - 1]`, its low and high 32 bits
///   into separate 64-bit sums so neither can overflow.
///
/// Output -> Final answer: the CPU reads `low + high << 32` (and throws on the overflow flag).
[[kernel]] void day05_sum_distinct(const device ulong* values [[buffer(0)]], device atomic_uint* result [[buffer(1)]],
                                   constant Day05Params& params [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= params.sequences) {
        return;
    }
    const ulong v = values[i];
    if (v == kMax || (i > 0 && values[i - 1] == v)) {
        return;
    }
    aoc::atomicAdd64(result, v & 0xffffffff);
    aoc::atomicAdd64(result + 2, v >> 32);
}

/// Part 2: every screen reachable in any number of presses, summed.
///
/// Inputs (from `Day05.part2`):
///   buttons [buffer(0)]  `params.buttons` buttons parsed in `Day05.init`.
///   level   [buffer(1)]  DAY05_SCREEN zeroed words: 0 = not reached, else the round it was reached.
///   total   [buffer(2)]  Zeroed `{lo, hi}` 64-bit accumulator.
///   params  [buffer(3)]  `Day05Params` (only `buttons`).
///   parents [buffer(4)]  DAY05_SCREEN slots: (screen, button) each reached screen was first reached
///                        from (for the visualization's press sequences; not read for the answer).
///
/// GPU computation:
///   One threadgroup, so barriers can separate the rounds of a breadth-first search. Round r:
///   every screen reached in round r presses every button; a result that fits the screen and is
///   new is claimed for round r + 1 with a compare-exchange. It stops after a round that claims
///   nothing; then each thread adds up its share of the reached screens.
///
/// Output -> Final answer: the CPU reads `total.uint64()`.
[[kernel]] void day05_flood(const device Day05Button* buttons [[buffer(0)]], device atomic_uint* level [[buffer(1)]],
                            device atomic_uint* total [[buffer(2)]], constant Day05Params& params [[buffer(3)]],
                            device uint2* parents [[buffer(4)]], uint tid [[thread_index_in_threadgroup]],
                            uint threads [[threads_per_threadgroup]]) {
    threadgroup atomic_uint grew;  // whether the current round claimed any screen
    if (tid == 0) {
        atomic_store_explicit(level, 1u, memory_order_relaxed);  // 0 is on the screen to start with
        atomic_store_explicit(&grew, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    for (uint round = 1;; ++round) {
        for (uint v = tid; v < DAY05_SCREEN; v += threads) {
            if (atomic_load_explicit(level + v, memory_order_relaxed) != round) {
                continue;
            }
            for (uint b = 0; b < params.buttons; ++b) {
                ulong w = v;
                if (!press(w, buttons[b]) || w >= DAY05_SCREEN) {
                    continue;  // the button does nothing
                }
                uint expected = 0;
                while (!atomic_compare_exchange_weak_explicit(level + w, &expected, round + 1, memory_order_relaxed,
                                                              memory_order_relaxed)) {
                    if (expected != 0) {
                        break;
                    }
                }
                if (expected == 0) {
                    parents[w] = uint2(v, b);  // only the claiming thread writes it
                    atomic_store_explicit(&grew, 1u, memory_order_relaxed);
                }
            }
        }
        // Every claim and flag is in; every thread reads the flag before thread 0 resets it, and
        // the reset lands before the next round can set it again.
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        const bool more = atomic_load_explicit(&grew, memory_order_relaxed) != 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!more) {
            break;
        }
        if (tid == 0) {
            atomic_store_explicit(&grew, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint sum = 0;
    for (uint v = tid; v < DAY05_SCREEN; v += threads) {
        sum += atomic_load_explicit(level + v, memory_order_relaxed) != 0 ? v : 0;
    }
    aoc::reduceAdd64(sum, total);
}
