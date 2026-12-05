// Day 5 — Rhythmic Factory (compute kernels)
//
// Every number reachable in at most three button presses, summed once each:
//   * `day05_press`        one thread per press sequence plays it from 0
//   * `day05_sort`         bitonic sort of the results, one dispatch per compare-exchange step
//   * `day05_sum_distinct` one thread per sorted value adds it if it differs from its neighbor
// Part 2 (any number of presses, four digits at most) floods the 10,000 screens instead:
//   * `day05_flood`        one threadgroup runs a breadth-first search, then sums what it reached
#include "AoCKernels.h"
#include "Day05Types.h"

using namespace metal;

namespace {

/// Sentinel for a display that overflowed and for the sort's padding (it sorts last).
constant ulong kOverflow = 0xffffffffffffffffUL;
/// Largest displayable value; `kOverflow` itself is reserved as the sentinel.
constant ulong kMaxDisplay = kOverflow - 1;

/// Appends a decimal digit to `number`, or returns false when that leaves 64 bits (or hits `kOverflow`).
bool appendDigit(thread ulong& number, ulong digit) {
    const ulong largestThatFits = (kMaxDisplay - digit) / 10;

    if (number > largestThatFits) {
        return false;
    }

    number = number * 10 + digit;
    return true;
}

/// `[oct]`: the digits of `display` in octal, read as a decimal number. False when that leaves
/// 64 bits.
bool octalAsDecimal(thread ulong& display) {
    if (display < 32768UL) {
        const uint bits = uint(display);

        display = ((bits >> 12) & 7u) * 10000u + ((bits >> 9) & 7u) * 1000u + ((bits >> 6) & 7u) * 100u +
                  ((bits >> 3) & 7u) * 10u + (bits & 7u);
        return true;
    }

    constexpr int kTopDigitShift = 63;  // 64 bits make 22 octal digits; the top one holds 1 bit
    ulong decimal = 0;

    for (int shift = kTopDigitShift; shift >= 0; shift -= 3) {
        const ulong octalDigit = (display >> uint(shift)) & 7;

        if (!appendDigit(decimal, octalDigit)) {
            return false;
        }
    }

    display = decimal;
    return true;
}

/// `[A->B]`: left to right, every occurrence of A's digits (leading zeros included) in `display`
/// becomes B's. False when the result leaves 64 bits.
bool replaceDigits(thread ulong& display, Day05Button button) {
    // Fast path: 1-digit -> 1-digit on a value under 10^9 uses 32-bit math and cannot overflow.
    if (button.aDigits == 1 && button.bDigits == 1 && display < 1000000000UL) {
        const uint target = uint(button.a);
        const uint replacement = uint(button.b);
        uint rest = uint(display);
        uint place = 1;
        uint replaced = 0;

        do {
            const uint digit = rest % 10;

            replaced += (digit == target ? replacement : digit) * place;
            rest /= 10;
            place *= 10;
        } while (rest != 0);

        display = replaced;
        return true;
    }

    // The display's decimal digits, most significant first ("0" for 0).
    constexpr uint kMaxDigits = 20;  // 2^64 has 20 decimal digits
    uchar digits[kMaxDigits];
    uint digitCount = 0;
    ulong rest = display;

    do {
        digits[digitCount++] = uchar(rest % 10);
        rest /= 10;
    } while (rest != 0);

    for (uint lo = 0, hi = digitCount - 1; lo < hi; ++lo, --hi) {
        const uchar swap = digits[lo];

        digits[lo] = digits[hi];
        digits[hi] = swap;
    }

    // Place values of A's and B's leading digits: 10^(digits - 1).
    const ulong aLeadingPlace = button.pow10a / 10;
    ulong bLeadingPlace = 1;

    for (uint k = 1; k < button.bDigits; ++k) {
        bLeadingPlace *= 10;
    }

    ulong replaced = 0;

    for (uint at = 0; at < digitCount;) {
        bool matchesA = at + button.aDigits <= digitCount;
        ulong aPlace = aLeadingPlace;

        for (uint k = 0; matchesA && k < button.aDigits; ++k, aPlace /= 10) {
            const uchar aDigit = uchar(button.a / aPlace % 10);

            matchesA = digits[at + k] == aDigit;
        }

        if (!matchesA) {
            if (!appendDigit(replaced, digits[at])) {
                return false;
            }
            ++at;
            continue;
        }

        ulong bPlace = bLeadingPlace;

        for (uint k = 0; k < button.bDigits; ++k, bPlace /= 10) {
            const ulong bDigit = button.b / bPlace % 10;

            if (!appendDigit(replaced, bDigit)) {
                return false;
            }
        }
        at += button.aDigits;
    }

    display = replaced;
    return true;
}

/// Presses `button` on `display`. False when the display leaves 64 bits.
bool press(thread ulong& display, Day05Button button) {
    switch (button.kind) {
        case DAY05_APPEND: {
            if (display == 0) {
                display = button.a;  // 0 is replaced, not appended to
                return true;
            }

            // Below 10^9 with at most 9 appended digits, the result is < 10^18 and cannot overflow.
            if (display < 1000000000UL && button.aDigits <= 9u) {
                display = display * button.pow10a + button.a;
                return true;
            }

            const ulong largestThatFits = (kMaxDisplay - button.a) / button.pow10a;

            if (display > largestThatFits) {
                return false;
            }

            display = display * button.pow10a + button.a;
            return true;
        }

        case DAY05_MUL: {
            const bool overflows = mulhi(display, button.a) != 0 || display * button.a == kOverflow;

            if (overflows) {
                return false;
            }

            display *= button.a;
            return true;
        }

        case DAY05_DIV:
            if (display <= 0xffffffffUL) {
                display = button.a <= 0xffffffffUL ? ulong(uint(display) / uint(button.a)) : 0;
            } else {
                display /= button.a;
            }
            return true;

        case DAY05_BKSP:
            display = display <= 0xffffffffUL ? ulong(uint(display) / 10u) : display / 10;
            return true;

        case DAY05_OCT:
            return octalAsDecimal(display);

        case DAY05_REPLACE:
            return replaceDigits(display, button);

        default:
            return true;
    }
}

}  // namespace

/// Plays every press sequence in `0..<params.sequences`.
///
/// Inputs (from `Day05.part1` / `Day05Scene`):
///   buttons [buffer(0)]  `params.buttons` buttons parsed in `Day05.init`.
///   values  [buffer(1)]  `params.padded` slots for the displayed values.
///   result  [buffer(2)]  `Day05Result` as atomic words; word 4 is the overflow flag.
///   params  [buffer(3)]  `Day05Params`.
///
/// GPU computation:
///   Thread `sequence` picks its length (lengths are laid out shortest first, `buttons^length`
///   sequences each) and its buttons (the digits of its index within that length, base
///   `buttons`), then plays it from 0. Threads past `sequences` pad the sort with kOverflow.
///
/// Output -> `day05_sort`: `values[sequence]`, kOverflow (and the flag) when a value left 64 bits.
[[kernel]] void day05_press(const device Day05Button* buttons [[buffer(0)]], device ulong* values [[buffer(1)]],
                            device atomic_uint* result [[buffer(2)]], constant Day05Params& params [[buffer(3)]],
                            uint sequence [[thread_position_in_grid]]) {
    constexpr uint kOverflowFlagWord = 4;  // Day05Result.overflow

    if (sequence >= params.padded) {
        return;
    }
    if (sequence >= params.sequences) {
        values[sequence] = kOverflow;  // padding: sorts last, never summed
        return;
    }

    // Which length this sequence has: skip the shorter lengths, buttons^length sequences each.
    uint firstOfLength = 0;
    uint sequencesOfLength = 1;
    uint length = 0;

    while (sequence >= firstOfLength + sequencesOfLength) {
        firstOfLength += sequencesOfLength;
        sequencesOfLength *= params.buttons;
        ++length;
    }

    // Press p is digit p of the index within that length, base `buttons`, least significant first.
    uint buttonDigits = sequence - firstOfLength;
    ulong display = 0;

    for (uint p = 0; p < length; ++p) {
        const uint button = buttonDigits % params.buttons;

        if (!press(display, buttons[button])) {
            atomic_store_explicit(result + kOverflowFlagWord, 1u, memory_order_relaxed);
            display = kOverflow;
            break;
        }
        buttonDigits /= params.buttons;
    }

    values[sequence] = display;
}

/// One compare-exchange step of a bitonic sort (ascending).
///
/// Inputs: `values [buffer(0)]` (`params.padded` slots, a power of two), `params [buffer(1)]`
/// with the stage `k` and step `j` set by `Day05.part1`'s dispatch loop.
///
/// GPU computation:
///   Thread i swaps with `i ^ j` when the pair is out of order for its run's direction.
///
/// Output -> next step, and after the last one `day05_sum_distinct`.
[[kernel]] void day05_sort(device ulong* values [[buffer(0)]], constant Day05Params& params [[buffer(1)]],
                           uint i [[thread_position_in_grid]]) {
    const uint partner = i ^ params.j;
    const bool lowerOfPair = partner > i;  // each pair is handled once, by its lower index

    if (i >= params.padded || !lowerOfPair) {
        return;
    }

    const ulong mine = values[i];
    const ulong theirs = values[partner];
    const bool ascendingRun = (i & params.k) == 0;
    const bool outOfOrder = (mine > theirs) == ascendingRun;

    if (outOfOrder) {
        values[i] = theirs;
        values[partner] = mine;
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
    constexpr uint kLowSumWord = 0;   // Day05Result.low
    constexpr uint kHighSumWord = 2;  // Day05Result.high

    if (i >= params.sequences) {
        return;
    }

    const ulong value = values[i];
    const bool overflowed = value == kOverflow;
    const bool repeat = i > 0 && values[i - 1] == value;  // sorted, so equal values are neighbors

    if (overflowed || repeat) {
        return;
    }

    aoc::atomicAdd64(result + kLowSumWord, value & 0xffffffff);
    aoc::atomicAdd64(result + kHighSumWord, value >> 32);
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
    constexpr uint kUnreached = 0;
    constexpr uint kFirstRound = 1;  // the screen starts on 0
    threadgroup atomic_uint grew;    // whether the current round claimed any screen

    if (tid == 0) {
        atomic_store_explicit(level + 0, kFirstRound, memory_order_relaxed);
        atomic_store_explicit(&grew, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    for (uint round = kFirstRound;; ++round) {
        // Each thread expands its share of the screens reached last round.
        for (uint screen = tid; screen < DAY05_SCREEN; screen += threads) {
            if (atomic_load_explicit(level + screen, memory_order_relaxed) != round) {
                continue;
            }

            for (uint button = 0; button < params.buttons; ++button) {
                ulong next = screen;
                const bool fits = press(next, buttons[button]) && next < DAY05_SCREEN;

                if (!fits) {
                    continue;  // the button does nothing
                }

                // Skip screens already claimed by an earlier round (avoids contended atomic RMWs).
                if (atomic_load_explicit(level + next, memory_order_relaxed) != kUnreached) {
                    continue;
                }

                // Claim `next` for the next round, unless some thread already reached it.
                uint seen = kUnreached;

                while (!atomic_compare_exchange_weak_explicit(level + next, &seen, round + 1, memory_order_relaxed,
                                                              memory_order_relaxed)) {
                    if (seen != kUnreached) {
                        break;
                    }
                }

                const bool claimed = seen == kUnreached;

                if (claimed) {
                    parents[next] = uint2(screen, button);  // only the claiming thread writes it
                    atomic_store_explicit(&grew, 1u, memory_order_relaxed);
                }
            }
        }

        // Every claim and flag is in; every thread reads the flag before thread 0 resets it, and
        // the reset lands before the next round can set it again.
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        const bool anyNew = atomic_load_explicit(&grew, memory_order_relaxed) != 0;

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!anyNew) {
            break;
        }

        if (tid == 0) {
            atomic_store_explicit(&grew, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint reachedSum = 0;

    for (uint screen = tid; screen < DAY05_SCREEN; screen += threads) {
        const bool reached = atomic_load_explicit(level + screen, memory_order_relaxed) != kUnreached;

        reachedSum += reached ? screen : 0;
    }

    aoc::reduceAdd64(reachedSum, total);
}
