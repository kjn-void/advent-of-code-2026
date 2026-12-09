// Day 9 — structs shared between Day09.swift and Day09.metal.
#ifndef DAY09_TYPES_H
#define DAY09_TYPES_H

#include <simd/simd.h>

// A cell is a byte. Bits 0-5 are the trace shapes it may still be, in the order | - F 7 L J.
// Obstructions carry DAY09_OBSTRUCTION and no shapes.
#define DAY09_SHAPES      0x3Fu
#define DAY09_OBSTRUCTION 0x40u

typedef struct Day09Params {
    uint32_t width;
    uint32_t height;
} Day09Params;

/// Written by `day09_deduce`: the total print time as a {lo, hi} pair, and how many traces were
/// left with no possible shape (a malformed board).
typedef struct Day09Result {
    uint32_t totalLo;
    uint32_t totalHi;
    uint32_t contradictions;
} Day09Result;

// Day09LoopResult.status after `day09_loop`.
#define DAY09_SOLVED        0u
#define DAY09_CONTRADICTION 1u
#define DAY09_UNDECIDED     2u

/// Written by `day09_loop`: the loop's print time as a {lo, hi} pair, and whether there is one.
typedef struct Day09LoopResult {
    uint32_t totalLo;
    uint32_t totalHi;
    uint32_t status;
} Day09LoopResult;

// The visualization (Day09Viz.metal) draws every cell as five boxes: its centre and an arm toward
// each side (up, right, down, left), and one more box for the board under them.
#define DAY09_CELL_BOXES 5u

/// Per-frame parameters of `day09_instances`. A frame is what every cell may still be after one
/// sweep (part 1) or one round of the loop rules (part 2); step N animates frame N - 1 to frame N.
typedef struct Day09VizParams {
    uint32_t width;
    uint32_t height;
    uint32_t firstFrame;  ///< This part's frame 0, counted in frames from the start of `frames`.
    uint32_t lastFrame;   ///< This part's last frame, counted from its frame 0.
    uint32_t part;        ///< 1 or 2.
    uint32_t loopLength;  ///< Traces on the loop (part 2), 0 without one.
    float time;           ///< Timeline position in steps.
    float pulseStart;     ///< Step at which the current starts round the loop (part 2).
    float pulseSteps;     ///< Steps it takes to go all the way round.
} Day09VizParams;

#endif  // DAY09_TYPES_H
