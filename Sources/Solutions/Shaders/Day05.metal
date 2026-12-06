// Day 5 — Rhythmic Factory (compute kernels)
//
// Every number reachable in at most three button presses, summed once each. Up to 1,024 padded
// sequences (up to 9 buttons) fit one threadgroup, so one dispatch does all of it:
//   * `day05_part1_local`  one thread per sequence plays it, a bitonic sort in threadgroup memory,
//                          then each thread adds its value if it differs from its neighbor
// More buttons than that take three stages, in the same encoder:
//   * `day05_press`        one thread per press sequence plays it from 0
//   * `day05_sort`         bitonic sort of the results, one dispatch per compare-exchange step
//   * `day05_sum_distinct` one thread per sorted value adds it if it differs from its neighbor
// Part 2 (any number of presses, four digits at most) floods the 10,000 screens instead:
//   * `day05_flood`        one threadgroup runs a breadth-first search over bitsets in threadgroup
//                          memory, pressing in 32 bits, then sums what it reached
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

/// `[A->B]` on a 4-digit screen (`screen < DAY05_SCREEN`), using register-packed nibbles instead of
/// a stack array. Returns `DAY05_SCREEN` when the result needs five or more digits.
uint replaceScreen(uint screen, Day05Button button) {
    if (button.aDigits == 1 && button.bDigits == 1) {
        const uint target = uint(button.a);
        const uint replacement = uint(button.b);
        uint rest = screen;
        uint place = 1;
        uint replaced = 0;

        do {
            const uint digit = rest % 10u;

            replaced += (digit == target ? replacement : digit) * place;
            rest /= 10u;
            place *= 10u;
        } while (rest != 0u);

        return replaced;
    }

    // Pack the 1..4 decimal digits into nibbles (MSB at nibble 0).
    uint digits = 0;
    uint digitCount = 0;
    uint rest = screen;

    do {
        digits = (digits << 4) | (rest % 10u);
        rest /= 10u;
        ++digitCount;
    } while (rest != 0u);

    if (button.aDigits > digitCount) {
        return screen;
    }

    const uint aDigits = button.aDigits;
    uint aNibbles = 0;
    uint aRest = uint(button.a);

    for (uint k = 0; k < aDigits; ++k) {
        aNibbles = (aNibbles << 4) | (aRest % 10u);
        aRest /= 10u;
    }

    uint replaced = 0;

    for (uint at = 0; at < digitCount;) {
        bool matches = at + aDigits <= digitCount;

        for (uint k = 0; matches && k < aDigits; ++k) {
            const uint d = (digits >> (4u * (at + k))) & 0xFu;
            const uint a = (aNibbles >> (4u * k)) & 0xFu;

            matches = d == a;
        }

        if (!matches) {
            replaced = replaced * 10u + ((digits >> (4u * at)) & 0xFu);
            if (replaced >= DAY05_SCREEN) {
                return DAY05_SCREEN;
            }
            ++at;
            continue;
        }

        if (button.b >= DAY05_SCREEN) {
            return DAY05_SCREEN;
        }

        if (replaced != 0u) {
            if (button.bDigits >= 4u) {
                return DAY05_SCREEN;
            }

            uint shift = 1u;

            for (uint k = 0; k < button.bDigits; ++k) {
                shift *= 10u;
            }
            replaced = replaced * shift + uint(button.b);
        } else {
            replaced = uint(button.b);
        }

        if (replaced >= DAY05_SCREEN) {
            return DAY05_SCREEN;
        }
        at += aDigits;
    }

    return replaced;
}

/// Presses `button` on a 4-digit screen (`screen < DAY05_SCREEN`), or returns `DAY05_SCREEN` when
/// the result would need a fifth digit.
uint pressScreen(uint screen, Day05Button button) {
    switch (button.kind) {
        case DAY05_APPEND:
            if (screen == 0u) {
                return button.a < DAY05_SCREEN ? uint(button.a) : DAY05_SCREEN;
            }
            if (button.aDigits >= 4u) {
                return DAY05_SCREEN;
            }
            return screen * uint(button.pow10a) + uint(button.a);

        case DAY05_MUL:
            if (screen == 0u || button.a == 0UL) {
                return 0u;
            }
            if (button.a >= DAY05_SCREEN) {
                return DAY05_SCREEN;
            }
            return screen * uint(button.a);

        case DAY05_DIV:
            return button.a < DAY05_SCREEN ? screen / uint(button.a) : 0u;

        case DAY05_BKSP:
            return screen / 10u;

        case DAY05_OCT:
            if (screen >= 4096u) {
                return DAY05_SCREEN;
            }
            return ((screen >> 9) & 7u) * 1000u + ((screen >> 6) & 7u) * 100u + ((screen >> 3) & 7u) * 10u +
                   (screen & 7u);

        case DAY05_REPLACE:
            return replaceScreen(screen, button);

        default:
            return screen;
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

/// Single-dispatch Part 1 when `params.padded <= 1024`: plays, bitonic-sorts in threadgroup memory,
/// and sums distinct values in one threadgroup.
///
/// Inputs (from `Day05.part1`):
///   buttons [buffer(0)]  `params.buttons` buttons parsed in `Day05.init`.
///   result  [buffer(1)]  Zeroed `Day05Result` as atomic words.
///   params  [buffer(2)]  `Day05Params`.
///
/// Output -> Final answer: CPU reads `low + high << 32` (and throws on the overflow flag).
[[kernel]] void day05_part1_local(const device Day05Button* buttons [[buffer(0)]],
                                  device atomic_uint* result [[buffer(1)]], constant Day05Params& params [[buffer(2)]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint kOverflowFlagWord = 4;  // Day05Result.overflow
    constexpr uint kLowSumWord = 0;        // Day05Result.low
    constexpr uint kHighSumWord = 2;       // Day05Result.high
    threadgroup ulong shared[1024];

    if (tid < params.sequences) {
        uint firstOfLength = 0;
        uint sequencesOfLength = 1;
        uint length = 0;

        while (tid >= firstOfLength + sequencesOfLength) {
            firstOfLength += sequencesOfLength;
            sequencesOfLength *= params.buttons;
            ++length;
        }

        uint buttonDigits = tid - firstOfLength;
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

        shared[tid] = display;
    } else if (tid < params.padded) {
        shared[tid] = kOverflow;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 2; k <= params.padded; k <<= 1) {
        for (uint j = k >> 1; j > 0; j >>= 1) {
            const uint partner = tid ^ j;
            const bool lowerOfPair = partner > tid;

            if (tid < params.padded && lowerOfPair) {
                const ulong mine = shared[tid];
                const ulong theirs = shared[partner];
                const bool ascendingRun = (tid & k) == 0;
                const bool outOfOrder = (mine > theirs) == ascendingRun;

                if (outOfOrder) {
                    shared[tid] = theirs;
                    shared[partner] = mine;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid >= params.sequences) {
        return;
    }

    const ulong value = shared[tid];
    const bool overflowed = value == kOverflow;
    const bool repeat = tid > 0 && shared[tid - 1] == value;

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
///   One threadgroup keeps `visited`, `frontier`, and `nextFrontier` bitsets in threadgroup memory
///   (3.75 KB total) and expands every screen in the current frontier using 32-bit `pressScreen`,
///   writing `level` and `parents` to device memory only once when a screen is first claimed.
///
/// Output -> Final answer: the CPU reads `total.uint64()`.
[[kernel]] void day05_flood(const device Day05Button* buttons [[buffer(0)]], device uint* level [[buffer(1)]],
                            device atomic_uint* total [[buffer(2)]], constant Day05Params& params [[buffer(3)]],
                            device uint2* parents [[buffer(4)]], uint tid [[thread_index_in_threadgroup]],
                            uint threads [[threads_per_threadgroup]]) {
    constexpr uint kFirstRound = 1;  // the screen starts on 0
    constexpr uint kWords = (DAY05_SCREEN + 31u) / 32u;
    threadgroup uint frontier[kWords];
    threadgroup atomic_uint visited[kWords];
    threadgroup atomic_uint nextFrontier[kWords];
    threadgroup atomic_uint grew;  // whether the current round claimed any screen

    for (uint word = tid; word < kWords; word += threads) {
        frontier[word] = 0u;
        atomic_store_explicit(&visited[word], 0u, memory_order_relaxed);
        atomic_store_explicit(&nextFrontier[word], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        frontier[0] = 1u;
        atomic_store_explicit(&visited[0], 1u, memory_order_relaxed);
        atomic_store_explicit(&grew, 0u, memory_order_relaxed);
        level[0] = kFirstRound;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint round = kFirstRound;; ++round) {
        // Each thread expands its share of the screens in this round's frontier.
        for (uint screen = tid; screen < DAY05_SCREEN; screen += threads) {
            if ((frontier[screen >> 5] & (1u << (screen & 31u))) == 0u) {
                continue;
            }

            for (uint button = 0; button < params.buttons; ++button) {
                const uint next = pressScreen(screen, buttons[button]);

                if (next >= DAY05_SCREEN) {
                    continue;  // the button does nothing
                }

                const uint word = next >> 5;
                const uint bit = 1u << (next & 31u);

                if ((atomic_load_explicit(&visited[word], memory_order_relaxed) & bit) != 0u) {
                    continue;
                }

                const uint previous = atomic_fetch_or_explicit(&visited[word], bit, memory_order_relaxed);
                const bool claimed = (previous & bit) == 0u;

                if (claimed) {
                    atomic_fetch_or_explicit(&nextFrontier[word], bit, memory_order_relaxed);
                    level[next] = round + 1;
                    parents[next] = uint2(screen, button);  // only the claiming thread writes it
                    atomic_store_explicit(&grew, 1u, memory_order_relaxed);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool anyNew = atomic_load_explicit(&grew, memory_order_relaxed) != 0;

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!anyNew) {
            break;
        }

        for (uint word = tid; word < kWords; word += threads) {
            frontier[word] = atomic_load_explicit(&nextFrontier[word], memory_order_relaxed);
            atomic_store_explicit(&nextFrontier[word], 0u, memory_order_relaxed);
        }
        if (tid == 0) {
            atomic_store_explicit(&grew, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint reachedSum = 0;

    for (uint screen = tid; screen < DAY05_SCREEN; screen += threads) {
        const bool reached =
            (atomic_load_explicit(&visited[screen >> 5], memory_order_relaxed) & (1u << (screen & 31u))) != 0u;

        reachedSum += reached ? screen : 0u;
    }

    aoc::reduceAdd64(reachedSum, total);
}
