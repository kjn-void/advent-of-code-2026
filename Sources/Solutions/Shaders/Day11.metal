// Day 11 — Sprawling Warehouse (compute kernels)
//
//   * `day11_run`              part 1: one thread runs the program on one item
//   * `day11_count_locations`  part 2: one thread counts the location IDs that end at one item, by
//                             carrying "how many location IDs are at accumulator y now" through it
#include "AoCKernels.h"
#include "Day11Types.h"

using namespace metal;

/// Whether `instruction`'s condition lets it run on `acc`.
static bool applies(const device Day11Instruction& instruction, long acc) {
    switch (instruction.condition) {
        case DAY11_IF_LESS:
            return acc < instruction.limit;
        case DAY11_IF_MORE:
            return acc > instruction.limit;
        default:
            return true;
    }
}

/// Runs the program on one item.
///
/// Inputs (from `Day11.part1`):
///   program    [buffer(0)]  The `params.instructionCount` instructions, top to bottom (`Day11.init`).
///   locationID [buffer(1)]  One 64-bit result.
///   params     [buffer(2)]  `Day11Params { item, instructionCount }`.
///
/// GPU computation (one thread): executes the instructions in order; each depends on the last.
///
/// Output -> Final answer (`Day11.part1`): `locationID`, the accumulator after the last instruction.
[[kernel]] void day11_run(const device Day11Instruction* program [[buffer(0)]], device long& locationID [[buffer(1)]],
                          constant Day11Params& params [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i != 0) {
        return;
    }

    long acc = params.item;

    for (uint line = 0; line < params.instructionCount; line++) {
        const device Day11Instruction& instruction = program[line];

        if (applies(instruction, acc)) {
            acc = instruction.sign * acc + instruction.operand;
        }
    }

    locationID = acc;
}

/// Where `instruction` takes one step of the count. Mirroring the axis turns a rise into a fall,
/// one past the mirrored position.
static Day11Step moved(const device Day11Instruction& instruction, Day11Step step) {
    if (instruction.sign > 0) {
        return {instruction.operand + step.position, step.delta};
    }

    return {instruction.operand - step.position + 1, -step.delta};
}

/// count() just before an instruction's cut, and towards plus infinity.
struct Levels {
    long beforeCut;
    long rightmost;
};

/// Moves the steps on the half of the axis that meets the condition. Returns the levels from before
/// the move; `leftmost` is the one towards minus infinity.
static Levels moveSteps(const device Day11Instruction& instruction, device Day11Step* steps, uint stepCount,
                        long leftmost, long cut) {
    Levels levels = {leftmost, leftmost};

    for (uint s = 0; s < stepCount; s++) {
        const Day11Step step = steps[s];

        levels.rightmost += step.delta;
        levels.beforeCut += step.position < cut ? step.delta : 0;

        if (applies(instruction, step.position)) {
            steps[s] = moved(instruction, step);
        }
    }

    return levels;
}

/// Adds the two ends made by cutting the axis: the lower half drops to zero at `cut`, the upper half
/// rises from zero there, and one of them has moved. Returns the new number of steps.
static uint addCutEnds(const device Day11Instruction& instruction, device Day11Step* steps, uint stepCount,
                       long beforeCut, long cut) {
    if (instruction.condition == DAY11_ALWAYS || beforeCut == 0) {
        return stepCount;
    }

    const bool lowerMoves = instruction.condition == DAY11_IF_LESS;
    const Day11Step lowerEnds = {cut, -beforeCut};
    const Day11Step upperStarts = {cut, beforeCut};

    steps[stepCount] = lowerMoves ? moved(instruction, lowerEnds) : lowerEnds;
    steps[stepCount + 1] = lowerMoves ? upperStarts : moved(instruction, upperStarts);
    return stepCount + 2;
}

/// count() towards minus infinity after `instruction`. Only mirroring changes it.
static long leftmostAfter(const device Day11Instruction& instruction, long leftmost, long rightmost) {
    if (instruction.sign > 0) {
        return leftmost;
    }

    switch (instruction.condition) {
        case DAY11_IF_LESS:
            return 0;  // The lower half now points the other way.
        case DAY11_IF_MORE:
            return leftmost + rightmost;  // The upper half was folded onto it.
        default:
            return rightmost;
    }
}

/// Counts the location IDs from which the program ends at `params.item`.
///
/// Inputs (from `Day11.part2`):
///   program [buffer(0)]  The `params.instructionCount` instructions, top to bottom (`Day11.init`).
///   steps   [buffer(1)]  Scratch: room for `2 * params.instructionCount` steps.
///   answer  [buffer(2)]  One 64-bit result.
///   params  [buffer(3)]  `Day11Params { item, instructionCount }`.
///
/// GPU computation (one thread):
///   count(y) = how many location IDs have the accumulator at y. It is 1 everywhere at first, and
///   always a step function: `leftmost` towards minus infinity, plus the steps at or before y.
///   A condition cuts it in two at `cut`; the half that meets the condition is shifted or mirrored,
///   and the halves are added up again. So an instruction adds at most two steps, however many
///   values it folds onto each other.
///
/// Output -> Final answer (`Day11.part2`): `answer` = count(params.item) after the last instruction.
[[kernel]] void day11_count_locations(const device Day11Instruction* program [[buffer(0)]],
                                      device Day11Step* steps [[buffer(1)]], device long& answer [[buffer(2)]],
                                      constant Day11Params& params [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i != 0) {
        return;
    }

    long leftmost = 1;
    uint stepCount = 0;

    for (uint line = 0; line < params.instructionCount; line++) {
        const device Day11Instruction& instruction = program[line];
        const bool lowerMoves = instruction.condition == DAY11_IF_LESS;
        const long cut = lowerMoves ? instruction.limit : instruction.limit + 1;  // First value of the upper half.
        const Levels levels = moveSteps(instruction, steps, stepCount, leftmost, cut);

        stepCount = addCutEnds(instruction, steps, stepCount, levels.beforeCut, cut);
        leftmost = leftmostAfter(instruction, leftmost, levels.rightmost);
    }

    long total = leftmost;

    for (uint s = 0; s < stepCount; s++) {
        total += steps[s].position <= params.item ? steps[s].delta : 0;
    }

    answer = total;
}
