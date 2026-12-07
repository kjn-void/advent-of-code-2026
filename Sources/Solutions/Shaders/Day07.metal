// Day 7 — Lava Flows (compute kernels)
//
// Every instruction places one location relative to others. Swift parses them into uniform rules,
// `target = midpoint(a, b) + offset`, and dispatches:
//   * `day07_resolve`  one threadgroup applies every rule round after round until no new location
//                      becomes known, then checks all rules and reports the target (part 1)
//   * `day07_eliminate` one threadgroup treats the rules as linear equations and eliminates every
//                      location but the target, which works in any direction (part 2)
#include "AoCKernels.h"
#include "Day07Types.h"

using namespace metal;

/// Works out every location that can be reached from the known ones, and reports one of them.
///
/// Inputs (from `Day07.part1`):
///   rules     [buffer(0)]  `params.rules` rules parsed in `Day07.init`.
///   positions [buffer(1)]  Scratch, `2 * params.locations`: x and y of every known location.
///   knownAt   [buffer(2)]  Scratch, `params.locations`: the round that resolved each location.
///   result    [buffer(3)]  `Day07Result` output.
///   params    [buffer(4)]  `Day07Params { locations, rules, target }`.
///
/// GPU computation (exactly one threadgroup; barriers separate the rounds):
///   1. Only the origin is known, as of round 0.
///   2. Round r: each rule whose sources were known before round r and whose target is not yet known
///      places its target. Sources must be from an earlier round, so nobody reads a position that is
///      still being written. Several rules may place the same target in one round; they write the
///      same position, or step 3 catches the disagreement.
///   3. When a round places nothing, every rule with known locations is checked against the result.
///
/// Output -> Final answer (`Day07.part1`): `result.x` and `result.y`, with `found`, `conflicts` and
///   `inexact` for the CPU to reject input that has no single answer.
[[kernel]] void day07_resolve(const device Day07Rule* rules [[buffer(0)]], device atomic_int* positions [[buffer(1)]],
                              device atomic_uint* knownAt [[buffer(2)]], device Day07Result* result [[buffer(3)]],
                              constant Day07Params& params [[buffer(4)]], uint tid [[thread_index_in_threadgroup]],
                              uint threads [[threads_per_threadgroup]]) {
    constexpr uint kUnknown = 0xFFFFFFFFu;

    threadgroup atomic_uint placed;  // whether the current round placed any location
    threadgroup atomic_uint conflicts;
    threadgroup atomic_uint inexact;

    // 1. Only the origin is known.
    for (uint location = tid; location < params.locations; location += threads) {
        const bool isOrigin = location == DAY07_ORIGIN;

        atomic_store_explicit(&knownAt[location], isOrigin ? 0u : kUnknown, memory_order_relaxed);
        atomic_store_explicit(&positions[2 * location], 0, memory_order_relaxed);
        atomic_store_explicit(&positions[2 * location + 1], 0, memory_order_relaxed);
    }
    if (tid == 0) {
        atomic_store_explicit(&placed, 0u, memory_order_relaxed);
        atomic_store_explicit(&conflicts, 0u, memory_order_relaxed);
        atomic_store_explicit(&inexact, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    // 2. Apply the rules until a round places nothing.
    for (uint round = 1;; ++round) {
        for (uint i = tid; i < params.rules; i += threads) {
            const Day07Rule rule = rules[i];
            const bool sourcesKnown = atomic_load_explicit(&knownAt[rule.a], memory_order_relaxed) < round &&
                                      atomic_load_explicit(&knownAt[rule.b], memory_order_relaxed) < round;

            if (!sourcesKnown || atomic_load_explicit(&knownAt[rule.target], memory_order_relaxed) < round) {
                continue;
            }

            for (uint axis = 0; axis < 2; ++axis) {
                const int sum = atomic_load_explicit(&positions[2 * rule.a + axis], memory_order_relaxed) +
                                atomic_load_explicit(&positions[2 * rule.b + axis], memory_order_relaxed);

                atomic_store_explicit(&positions[2 * rule.target + axis], (sum >> 1) + rule.offset[axis],
                                      memory_order_relaxed);
            }
            atomic_store_explicit(&knownAt[rule.target], round, memory_order_relaxed);
            atomic_store_explicit(&placed, 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        const bool anyPlaced = atomic_load_explicit(&placed, memory_order_relaxed) != 0;

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!anyPlaced) {
            break;
        }
        if (tid == 0) {
            atomic_store_explicit(&placed, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Every rule must agree with the positions found.
    for (uint i = tid; i < params.rules; i += threads) {
        const Day07Rule rule = rules[i];
        const bool allKnown = atomic_load_explicit(&knownAt[rule.a], memory_order_relaxed) != kUnknown &&
                              atomic_load_explicit(&knownAt[rule.b], memory_order_relaxed) != kUnknown;

        if (!allKnown) {
            continue;
        }

        bool agrees = true;
        bool exact = true;

        for (uint axis = 0; axis < 2; ++axis) {
            const int sum = atomic_load_explicit(&positions[2 * rule.a + axis], memory_order_relaxed) +
                            atomic_load_explicit(&positions[2 * rule.b + axis], memory_order_relaxed);
            const int actual = atomic_load_explicit(&positions[2 * rule.target + axis], memory_order_relaxed);

            agrees = agrees && actual == (sum >> 1) + rule.offset[axis];
            exact = exact && (sum & 1) == 0;
        }
        if (!agrees) {
            atomic_fetch_add_explicit(&conflicts, 1u, memory_order_relaxed);
        }
        if (!exact) {
            atomic_fetch_add_explicit(&inexact, 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        const uint target = params.target;

        result->x = atomic_load_explicit(&positions[2 * target], memory_order_relaxed);
        result->y = atomic_load_explicit(&positions[2 * target + 1], memory_order_relaxed);
        result->found = atomic_load_explicit(&knownAt[target], memory_order_relaxed) != kUnknown ? 1u : 0u;
        result->conflicts = atomic_load_explicit(&conflicts, memory_order_relaxed);
        result->inexact = atomic_load_explicit(&inexact, memory_order_relaxed);
    }
}

/// The prime 2^31 - 1. Elimination works modulo it, so every coefficient stays exact in 32 bits.
constant uint kPrime = 0x7FFFFFFFu;

/// `a * b` modulo `kPrime`, for `a` and `b` below it: 2^31 is 1 here, so the high bits just add on.
static inline uint multiply(uint a, uint b) {
    const ulong product = ulong(a) * ulong(b);
    const uint folded = uint(product & kPrime) + uint(product >> 31);

    return folded >= kPrime ? folded - kPrime : folded;
}

/// `a - b` modulo `kPrime`.
static inline uint subtract(uint a, uint b) {
    return a >= b ? a - b : a + kPrime - b;
}

/// The signed value `v` (smaller than `kPrime` either way) modulo `kPrime`.
static inline uint residue(int v) {
    return v < 0 ? kPrime - uint(-v) : uint(v);
}

/// `1 / a` modulo `kPrime`: `a^(kPrime - 2)`, by Fermat's little theorem.
static inline uint inverse(uint a) {
    uint power = 1;

    for (uint exponent = kPrime - 2; exponent != 0; exponent >>= 1) {
        if ((exponent & 1u) != 0) {
            power = multiply(power, a);
        }
        a = multiply(a, a);
    }
    return power;
}

/// Finds one location from all the rules together, even when no single rule can place it.
///
/// Inputs (from `Day07.part2`):
///   rules      [buffer(0)]  `params.rules` rules parsed in `Day07.init`.
///   matrix     [buffer(1)]  Scratch, `params.rules` rows of `params.locations + 2`.
///   used       [buffer(2)]  Scratch, `params.rules`: 1 for rows already used as a pivot.
///   candidates [buffer(3)]  Scratch, `params.rules`: the rows that have the current column.
///   result     [buffer(4)]  `Day07Result` output.
///   params     [buffer(5)]  `Day07Params { locations, rules, target }`.
///
/// GPU computation (exactly one threadgroup; barriers separate the stages of every column):
///   1. Rule `i` becomes row `i`: 2 * target - a - b = 2 * offset. One column per location, then the
///      right-hand sides for x and y. The origin is 0,0, so its column stays empty.
///   2. Per location except the target: list the unused rows that mention it, take one as the pivot,
///      and cancel the location from the others (row * pivot - pivotRow * coefficient). The threads
///      share out each row's columns.
///   3. The unused rows now mention the target only. One of them gives its position by a division,
///      and all of them must agree with it.
///   Arithmetic is modulo 2^31 - 1: exact, unlike floats. A nonzero pivot that happens to be a
///   multiple of the prime would be missed, but the odds are about 1 in 2^31 per column.
///
/// Output -> Final answer (`Day07.part2`): `result.x` and `result.y`, with `found`, `conflicts` and
///   `inexact` for the CPU to reject input that has no single answer.
[[kernel]] void day07_eliminate(const device Day07Rule* rules [[buffer(0)]], device uint* matrix [[buffer(1)]],
                                device uint* used [[buffer(2)]], device Day07Candidate* candidates [[buffer(3)]],
                                device Day07Result* result [[buffer(4)]], constant Day07Params& params [[buffer(5)]],
                                uint tid [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
    const uint rows = params.rules;
    const uint columns = params.locations + 2;
    const uint rightSide = params.locations;  // column of the x right-hand side; y is the next one

    threadgroup atomic_uint candidateCount;
    threadgroup atomic_uint conflicts;
    threadgroup uint solution[2];

    // 1. One equation per rule.
    for (uint i = tid; i < rows * columns; i += threads) {
        matrix[i] = 0;
    }
    if (tid == 0) {
        atomic_store_explicit(&candidateCount, 0u, memory_order_relaxed);
        atomic_store_explicit(&conflicts, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    for (uint row = tid; row < rows; row += threads) {
        const Day07Rule rule = rules[row];
        device uint* equation = matrix + row * columns;

        // One at a time: a location may appear more than once in the same rule.
        equation[rule.target] = 2;
        equation[rule.a] = subtract(equation[rule.a], 1);
        equation[rule.b] = subtract(equation[rule.b], 1);
        equation[DAY07_ORIGIN] = 0;
        equation[rightSide] = residue(2 * rule.offset.x);
        equation[rightSide + 1] = residue(2 * rule.offset.y);
        used[row] = 0;
    }
    threadgroup_barrier(mem_flags::mem_device);

    // 2. Cancel every location but the target. Step `params.locations` is the target's own column,
    // which is only listed, for stage 3.
    uint candidatesLeft = 0;

    for (uint step = DAY07_ORIGIN + 1; step <= params.locations; ++step) {
        const bool isLast = step == params.locations;
        const uint column = isLast ? params.target : step;

        if (!isLast && column == params.target) {
            continue;
        }

        for (uint row = tid; row < rows; row += threads) {
            const uint coefficient = matrix[row * columns + column];

            if (used[row] == 0 && coefficient != 0) {
                const uint slot = atomic_fetch_add_explicit(&candidateCount, 1u, memory_order_relaxed);

                candidates[slot] = Day07Candidate{row, coefficient};
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        candidatesLeft = atomic_load_explicit(&candidateCount, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (isLast) {
            break;
        }
        if (tid == 0) {
            atomic_store_explicit(&candidateCount, 0u, memory_order_relaxed);
            if (candidatesLeft > 0) {
                used[candidates[0].row] = 1;
            }
        }

        for (uint k = 1; k < candidatesLeft; ++k) {
            const Day07Candidate pivot = candidates[0];
            const Day07Candidate other = candidates[k];

            for (uint j = tid; j < columns; j += threads) {
                const uint scaled = multiply(matrix[other.row * columns + j], pivot.coefficient);
                const uint cancel = multiply(matrix[pivot.row * columns + j], other.coefficient);

                matrix[other.row * columns + j] = subtract(scaled, cancel);
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    // 3. Solve for the target, then check every row that was never a pivot.
    if (tid == 0) {
        solution[0] = 0;
        solution[1] = 0;
        if (candidatesLeft > 0) {
            const Day07Candidate last = candidates[0];
            const uint scale = inverse(last.coefficient);

            solution[0] = multiply(matrix[last.row * columns + rightSide], scale);
            solution[1] = multiply(matrix[last.row * columns + rightSide + 1], scale);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint row = tid; row < rows; row += threads) {
        if (used[row] != 0) {
            continue;
        }

        const device uint* equation = matrix + row * columns;
        const uint coefficient = equation[params.target];
        const bool agrees = multiply(coefficient, solution[0]) == equation[rightSide] &&
                            multiply(coefficient, solution[1]) == equation[rightSide + 1];

        if (!agrees) {
            atomic_fetch_add_explicit(&conflicts, 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        // A fraction such as 7/2 has a huge residue, far outside any real coordinate.
        constexpr int kMaxCoordinate = 1 << 24;
        const int x = solution[0] > kPrime / 2 ? -int(kPrime - solution[0]) : int(solution[0]);
        const int y = solution[1] > kPrime / 2 ? -int(kPrime - solution[1]) : int(solution[1]);

        result->x = x;
        result->y = y;
        result->found = candidatesLeft > 0 ? 1u : 0u;
        result->conflicts = atomic_load_explicit(&conflicts, memory_order_relaxed);
        result->inexact = abs(x) > kMaxCoordinate || abs(y) > kMaxCoordinate ? 1u : 0u;
    }
}
