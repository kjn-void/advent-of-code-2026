// Day 5 — Rhythmic Factory (compute kernels)
//
// Every number reachable in at most three button presses, summed once each. Up to 1,024 padded
// sequences (up to 9 buttons) fit one threadgroup, so one dispatch does all of it:
//   * `day05_play_sort_sum`  one thread per sequence plays it, a bitonic sort in threadgroup memory,
//                          then each thread adds its value if it differs from its neighbor
// More buttons than that take three stages, in the same encoder:
//   * `day05_play`        one thread per press sequence plays it from 0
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

uint replaceSingleDigit(uint value, uint target, uint replacement) {
    uint rest = value;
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

uint unpackDecimalDigits(ulong value, thread uchar* digits) {
    uint digitCount = 0;
    ulong rest = value;

    do {
        digits[digitCount++] = uchar(rest % 10);
        rest /= 10;
    } while (rest != 0);

    for (uint lo = 0, hi = digitCount - 1; lo < hi; ++lo, --hi) {
        const uchar swap = digits[lo];

        digits[lo] = digits[hi];
        digits[hi] = swap;
    }

    return digitCount;
}

bool matchDecimalAt(const thread uchar* digits, uint at, uint digitCount, Day05Button button) {
    if (at + button.aDigits > digitCount) {
        return false;
    }

    ulong aPlace = button.pow10a / 10;

    for (uint k = 0; k < button.aDigits; ++k, aPlace /= 10) {
        if (digits[at + k] != uchar(button.a / aPlace % 10)) {
            return false;
        }
    }

    return true;
}

bool appendButtonB(thread ulong& replaced, Day05Button button, ulong bLeadingPlace) {
    ulong bPlace = bLeadingPlace;

    for (uint k = 0; k < button.bDigits; ++k, bPlace /= 10) {
        if (!appendDigit(replaced, button.b / bPlace % 10)) {
            return false;
        }
    }

    return true;
}

/// `[A->B]`: left to right, every occurrence of A's digits (leading zeros included) in `display`
/// becomes B's. False when the result leaves 64 bits.
bool replaceDigits(thread ulong& display, Day05Button button) {
    if (button.aDigits == 1 && button.bDigits == 1 && display < 1000000000UL) {
        display = replaceSingleDigit(uint(display), uint(button.a), uint(button.b));
        return true;
    }

    constexpr uint kMaxDigits = 20;  // 2^64 has 20 decimal digits
    uchar digits[kMaxDigits];
    const uint digitCount = unpackDecimalDigits(display, digits);

    ulong bLeadingPlace = 1;

    for (uint k = 1; k < button.bDigits; ++k) {
        bLeadingPlace *= 10;
    }

    ulong replaced = 0;

    for (uint at = 0; at < digitCount;) {
        if (!matchDecimalAt(digits, at, digitCount, button)) {
            if (!appendDigit(replaced, digits[at++])) {
                return false;
            }

            continue;
        }

        if (!appendButtonB(replaced, button, bLeadingPlace)) {
            return false;
        }

        at += button.aDigits;
    }

    display = replaced;
    return true;
}

bool pressAppend(thread ulong& display, Day05Button button) {
    if (display == 0) {
        display = button.a;
        return true;
    }

    if (display < 1000000000UL && button.aDigits <= 9u) {
        display = display * button.pow10a + button.a;
        return true;
    }

    if (display > (kMaxDisplay - button.a) / button.pow10a) {
        return false;
    }

    display = display * button.pow10a + button.a;
    return true;
}

bool pressMul(thread ulong& display, ulong factor) {
    if (mulhi(display, factor) != 0 || display * factor == kOverflow) {
        return false;
    }

    display *= factor;
    return true;
}

/// Presses `button` on `display`. False when the display leaves 64 bits.
bool press(thread ulong& display, Day05Button button) {
    switch (button.kind) {
        case DAY05_APPEND:
            return pressAppend(display, button);
        case DAY05_MUL:
            return pressMul(display, button.a);
        case DAY05_DIV:
            display = display <= 0xffffffffUL ? (button.a <= 0xffffffffUL ? ulong(uint(display) / uint(button.a)) : 0)
                                              : display / button.a;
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

bool matchNibblesAt(uint digits, uint at, uint digitCount, uint aNibbles, uint aDigits) {
    if (at + aDigits > digitCount) {
        return false;
    }

    for (uint k = 0; k < aDigits; ++k) {
        if (((digits >> (4u * (at + k))) & 0xFu) != ((aNibbles >> (4u * k)) & 0xFu)) {
            return false;
        }
    }

    return true;
}

uint appendScreenReplacement(uint replaced, Day05Button button) {
    if (button.b >= DAY05_SCREEN) {
        return DAY05_SCREEN;
    }

    if (replaced == 0u) {
        return uint(button.b);
    }

    if (button.bDigits >= 4u) {
        return DAY05_SCREEN;
    }

    uint shift = 1u;

    for (uint k = 0; k < button.bDigits; ++k) {
        shift *= 10u;
    }

    const uint combined = replaced * shift + uint(button.b);

    return combined >= DAY05_SCREEN ? DAY05_SCREEN : combined;
}

uint packNibbles(uint value, uint count) {
    uint nibbles = 0;

    for (uint k = 0; k < count; ++k) {
        nibbles = (nibbles << 4) | (value % 10u);
        value /= 10u;
    }

    return nibbles;
}

/// `[A->B]` on a 4-digit screen (`screen < DAY05_SCREEN`), using register-packed nibbles instead of
/// a stack array. Returns `DAY05_SCREEN` when the result needs five or more digits.
uint replaceScreen(uint screen, Day05Button button) {
    if (button.aDigits == 1 && button.bDigits == 1) {
        return replaceSingleDigit(screen, uint(button.a), uint(button.b));
    }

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

    const uint aNibbles = packNibbles(uint(button.a), button.aDigits);
    uint replaced = 0;

    for (uint at = 0; at < digitCount;) {
        if (!matchNibblesAt(digits, at, digitCount, aNibbles, button.aDigits)) {
            replaced = replaced * 10u + ((digits >> (4u * at)) & 0xFu);

            if (replaced >= DAY05_SCREEN) {
                return DAY05_SCREEN;
            }

            ++at;
            continue;
        }

        replaced = appendScreenReplacement(replaced, button);

        if (replaced >= DAY05_SCREEN) {
            return DAY05_SCREEN;
        }

        at += button.aDigits;
    }

    return replaced;
}

uint pressScreenAppend(uint screen, Day05Button button) {
    if (screen == 0u) {
        return button.a < DAY05_SCREEN ? uint(button.a) : DAY05_SCREEN;
    }

    return button.aDigits >= 4u ? DAY05_SCREEN : screen * uint(button.pow10a) + uint(button.a);
}

uint pressScreenMul(uint screen, ulong factor) {
    if (screen == 0u || factor == 0UL) {
        return 0u;
    }

    return factor >= DAY05_SCREEN ? DAY05_SCREEN : screen * uint(factor);
}

/// Presses `button` on a 4-digit screen (`screen < DAY05_SCREEN`), or returns `DAY05_SCREEN` when
/// the result would need a fifth digit.
uint pressScreen(uint screen, Day05Button button) {
    switch (button.kind) {
        case DAY05_APPEND:
            return pressScreenAppend(screen, button);
        case DAY05_MUL:
            return pressScreenMul(screen, button.a);
        case DAY05_DIV:
            return button.a < DAY05_SCREEN ? screen / uint(button.a) : 0u;
        case DAY05_BKSP:
            return screen / 10u;
        case DAY05_OCT:
            return screen >= 4096u ? DAY05_SCREEN
                                   : ((screen >> 9) & 7u) * 1000u + ((screen >> 6) & 7u) * 100u +
                                         ((screen >> 3) & 7u) * 10u + (screen & 7u);
        case DAY05_REPLACE:
            return replaceScreen(screen, button);
        default:
            return screen;
    }
}

ulong playSequence(uint tid, const device Day05Button* buttons, constant Day05Params& params,
                   device atomic_uint* result) {
    constexpr uint kOverflowFlagWord = 4;  // Day05Result.overflow
    uint firstOfLength = 0;
    uint sequencesOfLength = 1;
    uint length = 0;

    while (tid >= firstOfLength + sequencesOfLength) {
        firstOfLength += sequencesOfLength;
        sequencesOfLength *= params.buttonCount;
        ++length;
    }

    uint buttonDigits = tid - firstOfLength;
    ulong display = 0;

    for (uint p = 0; p < length; ++p) {
        if (!press(display, buttons[buttonDigits % params.buttonCount])) {
            atomic_store_explicit(result + kOverflowFlagWord, 1u, memory_order_relaxed);
            return kOverflow;
        }

        buttonDigits /= params.buttonCount;
    }

    return display;
}

void bitonicSort(threadgroup ulong* values, uint paddedCount, uint tid) {
    for (uint runLength = 2; runLength <= paddedCount; runLength <<= 1) {
        for (uint swapDistance = runLength >> 1; swapDistance > 0; swapDistance >>= 1) {
            const uint partner = tid ^ swapDistance;

            if (tid < paddedCount && partner > tid) {
                const ulong mine = values[tid];
                const ulong theirs = values[partner];

                if ((mine > theirs) == ((tid & runLength) == 0)) {
                    values[tid] = theirs;
                    values[partner] = mine;
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

void expandScreen(uint screen, uint round, const device Day05Button* buttons, uint buttonCount,
                  threadgroup atomic_uint* visited, threadgroup atomic_uint* nextFrontier,
                  threadgroup atomic_uint* grew, device uint* reachedRound, device uint2* reachedFrom) {
    for (uint button = 0; button < buttonCount; ++button) {
        const uint next = pressScreen(screen, buttons[button]);

        if (next >= DAY05_SCREEN) {
            continue;
        }

        const uint word = next >> 5;
        const uint bit = 1u << (next & 31u);

        if ((atomic_load_explicit(&visited[word], memory_order_relaxed) & bit) != 0u) {
            continue;
        }

        if ((atomic_fetch_or_explicit(&visited[word], bit, memory_order_relaxed) & bit) == 0u) {
            atomic_fetch_or_explicit(&nextFrontier[word], bit, memory_order_relaxed);
            reachedRound[next] = round + 1;
            reachedFrom[next] = uint2(screen, button);
            atomic_store_explicit(grew, 1u, memory_order_relaxed);
        }
    }
}

uint sumReachedScreens(threadgroup atomic_uint* visited, uint tid, uint threads) {
    uint reachedSum = 0;

    for (uint screen = tid; screen < DAY05_SCREEN; screen += threads) {
        const bool reached =
            (atomic_load_explicit(&visited[screen >> 5], memory_order_relaxed) & (1u << (screen & 31u))) != 0u;

        reachedSum += reached ? screen : 0u;
    }

    return reachedSum;
}

}  // namespace

/// Plays every press sequence in `0..<params.sequenceCount`.
///
/// Inputs (from `Day05.part1` / `Day05Scene`):
///   buttons [buffer(0)]  `params.buttonCount` buttons parsed in `Day05.init`.
///   values  [buffer(1)]  `params.paddedCount` slots for the displayed values.
///   result  [buffer(2)]  `Day05Result` as atomic words; word 4 is the overflow flag.
///   params  [buffer(3)]  `Day05Params`.
///
/// GPU computation:
///   Thread `sequence` picks its length (lengths are laid out shortest first, `buttons^length`
///   sequences each) and its buttons (the digits of its index within that length, base
///   `buttons`), then plays it from 0. Threads past `sequences` pad the sort with kOverflow.
///
/// Output -> `day05_sort`: `values[sequence]`, kOverflow (and the flag) when a value left 64 bits.
[[kernel]] void day05_play(const device Day05Button* buttons [[buffer(0)]], device ulong* values [[buffer(1)]],
                           device atomic_uint* result [[buffer(2)]], constant Day05Params& params [[buffer(3)]],
                           uint sequence [[thread_position_in_grid]]) {
    constexpr uint kOverflowFlagWord = 4;  // Day05Result.overflow

    if (sequence >= params.paddedCount) {
        return;
    }

    if (sequence >= params.sequenceCount) {
        values[sequence] = kOverflow;  // padding: sorts last, never summed
        return;
    }

    // Which length this sequence has: skip the shorter lengths, buttons^length sequences each.
    uint firstOfLength = 0;
    uint sequencesOfLength = 1;
    uint length = 0;

    while (sequence >= firstOfLength + sequencesOfLength) {
        firstOfLength += sequencesOfLength;
        sequencesOfLength *= params.buttonCount;
        ++length;
    }

    // Press p is digit p of the index within that length, base `buttons`, least significant first.
    uint buttonDigits = sequence - firstOfLength;
    ulong display = 0;

    for (uint p = 0; p < length; ++p) {
        const uint button = buttonDigits % params.buttonCount;

        if (!press(display, buttons[button])) {
            atomic_store_explicit(result + kOverflowFlagWord, 1u, memory_order_relaxed);
            display = kOverflow;
            break;
        }

        buttonDigits /= params.buttonCount;
    }

    values[sequence] = display;
}

/// One compare-exchange step of a bitonic sort (ascending).
///
/// Inputs: `values [buffer(0)]` (`params.paddedCount` slots, a power of two), `params [buffer(1)]`
/// with `runLength` and `swapDistance` set by `Day05.part1`'s dispatch loop.
///
/// GPU computation:
///   Thread i swaps with `i ^ swapDistance` when the pair is out of order for its run's direction.
///
/// Output -> next step, and after the last one `day05_sum_distinct`.
[[kernel]] void day05_sort(device ulong* values [[buffer(0)]], constant Day05Params& params [[buffer(1)]],
                           uint i [[thread_position_in_grid]]) {
    const uint partner = i ^ params.swapDistance;
    const bool lowerOfPair = partner > i;  // each pair is handled once, by its lower index

    if (i >= params.paddedCount || !lowerOfPair) {
        return;
    }

    const ulong mine = values[i];
    const ulong theirs = values[partner];
    const bool ascendingRun = (i & params.runLength) == 0;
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

    if (i >= params.sequenceCount) {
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

/// Single-dispatch Part 1 when `params.paddedCount <= 1024`: plays, bitonic-sorts in threadgroup memory,
/// and sums distinct values in one threadgroup.
///
/// Inputs (from `Day05.part1`):
///   buttons [buffer(0)]  `params.buttonCount` buttons parsed in `Day05.init`.
///   result  [buffer(1)]  Zeroed `Day05Result` as atomic words.
///   params  [buffer(2)]  `Day05Params`.
///
/// Output -> Final answer: CPU reads `low + high << 32` (and throws on the overflow flag).
[[kernel]] void day05_play_sort_sum(const device Day05Button* buttons [[buffer(0)]],
                                    device atomic_uint* result [[buffer(1)]],
                                    constant Day05Params& params [[buffer(2)]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint kLowSumWord = 0;   // Day05Result.low
    constexpr uint kHighSumWord = 2;  // Day05Result.high
    threadgroup ulong values[1024];

    if (tid < params.sequenceCount) {
        values[tid] = playSequence(tid, buttons, params, result);
    } else if (tid < params.paddedCount) {
        values[tid] = kOverflow;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    bitonicSort(values, params.paddedCount, tid);

    if (tid >= params.sequenceCount) {
        return;
    }

    const ulong value = values[tid];
    const bool skip = value == kOverflow || (tid > 0 && values[tid - 1] == value);

    if (skip) {
        return;
    }

    aoc::atomicAdd64(result + kLowSumWord, value & 0xffffffff);
    aoc::atomicAdd64(result + kHighSumWord, value >> 32);
}

/// Part 2: every screen reachable in any number of presses, summed.
///
/// Inputs (from `Day05.part2`):
///   buttons      [buffer(0)]  `params.buttonCount` buttons parsed in `Day05.init`.
///   reachedRound [buffer(1)]  DAY05_SCREEN zeroed words: 0 = not reached, else the round it was reached.
///   total        [buffer(2)]  Zeroed `{lo, hi}` 64-bit accumulator.
///   params       [buffer(3)]  `Day05Params` (only `buttons`).
///   reachedFrom  [buffer(4)]  DAY05_SCREEN slots: (screen, button) each reached screen was first reached
///                             from (for the visualization's press sequences; not read for the answer).
///
/// GPU computation:
///   One threadgroup keeps `visited`, `frontier`, and `nextFrontier` bitsets in threadgroup memory
///   (3.75 KB total) and expands every screen in the current frontier using 32-bit `pressScreen`,
///   writing `reachedRound` and `reachedFrom` to device memory only once when a screen is first claimed.
///
/// Output -> Final answer: the CPU reads `total.uint64()`.
[[kernel]] void day05_flood(const device Day05Button* buttons [[buffer(0)]], device uint* reachedRound [[buffer(1)]],
                            device atomic_uint* total [[buffer(2)]], constant Day05Params& params [[buffer(3)]],
                            device uint2* reachedFrom [[buffer(4)]], uint tid [[thread_index_in_threadgroup]],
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
        reachedRound[0] = kFirstRound;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint round = kFirstRound;; ++round) {
        for (uint screen = tid; screen < DAY05_SCREEN; screen += threads) {
            if ((frontier[screen >> 5] & (1u << (screen & 31u))) != 0u) {
                expandScreen(screen, round, buttons, params.buttonCount, visited, nextFrontier, &grew, reachedRound,
                             reachedFrom);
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

    aoc::reduceAdd64(sumReachedScreens(visited, tid, threads), total);
}
