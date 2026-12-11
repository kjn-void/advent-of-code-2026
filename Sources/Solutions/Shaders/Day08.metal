// Day 8 — Word Pass (compute kernels)
//
// The string is never built. Every letter past the seed is a copy of an earlier one, so each
// password letter follows its own chain of copies back to the seed:
//   * `day08_trace`  one thread per password letter
#include "AoCKernels.h"
#include "Day08Types.h"

using namespace metal;

/// The step that appended letter `offset` (1-based, counted from the end of the seed): the smallest
/// N with N(N+1)/2 >= offset. Exact for every offset below 2^63.
static ulong stepOf(ulong offset) {
    ulong low = 1;
    ulong high = 0xFFFFFFFFul;

    while (low < high) {
        const ulong middle = (low + high) / 2;

        if (middle * (middle + 1) / 2 >= offset) {
            high = middle;
        } else {
            low = middle + 1;
        }
    }

    return low;
}

/// Finds each letter of the password.
///
/// Inputs (from `Day08.password(shift:)`, both parts):
///   seed     [buffer(0)]  The seed's `params.seedLength` ASCII letters (`Day08.init`).
///   password [buffer(1)]  `params.length` bytes to fill.
///   params   [buffer(2)]  `Day08Params { start, length, seedLength }`.
///
/// GPU computation (one thread per password letter):
///   Step N appends N letters after the first seedLength + N(N-1)/2. Its j-th letter (j = 1...N) is
///   a copy of letter 2N - j, because the copied run N...2N-1 is reversed. The thread repeats that
///   hop until it lands in the seed; position p drops to the order of sqrt(p), so few hops are needed.
///
/// Output -> Final answer (both parts): `password`, as ASCII.
[[kernel]] void day08_trace(const device uchar* seed [[buffer(0)]], device uchar* password [[buffer(1)]],
                            constant Day08Params& params [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= params.length) {
        return;
    }

    const ulong seedLength = params.seedLength;
    ulong position = params.start + i;

    while (position > seedLength) {
        const ulong offset = position - seedLength;
        const ulong step = stepOf(offset);
        const ulong indexInStep = offset - step * (step - 1) / 2;

        position = 2 * step - indexInStep;
    }

    password[i] = seed[position - 1];
}
