// Day 9 — structs shared between Day09.swift and Day09.metal.
#ifndef DAY09_TYPES_H
#define DAY09_TYPES_H

#include <simd/simd.h>

#include "AoCShared.h"

// A cell is a byte. Bits 0-5 are the trace shapes it may still be, in the order | - F 7 L J.
// Obstructions carry DAY09_OBSTRUCTION and no shapes.
#define DAY09_SHAPES      0x3Fu
#define DAY09_OBSTRUCTION 0x40u

typedef struct Day09Params {
    uint32_t width;
    uint32_t height;
} Day09Params;

AOC_ASSERT_SIZE(Day09Params, 8);

/// Written by `day09_deduce`: the total print time as a {lo, hi} pair, and how many traces were
/// left with no possible shape (a malformed board).
typedef struct Day09Result {
    uint32_t totalLo;
    uint32_t totalHi;
    uint32_t contradictions;
} Day09Result;

AOC_ASSERT_SIZE(Day09Result, 12);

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

AOC_ASSERT_SIZE(Day09LoopResult, 12);

// Visualization (Day09Scene.swift, Day09Viz.metal). Instances, in order:
//   cell boxes (5 per cell: trace center + 4 arms, or 3D PCB component for obstructions),
//   board slab + 4 silkscreen border rims, hero-cut 3D danger arc, cut spark bursts,
//   and the 3D floating answer plate + 5×7 pixel characters.
#define DAY09_CELL_BOXES  5u
#define DAY09_BOARD_BOXES 5u
#define DAY09_ARC_BEADS   32u
#define DAY09_SPARKS      64u
#define DAY09_LABEL_CHARS 16u

/// One forbidden early-loop join cut in part 2, for rendering spark flashes across the board.
typedef struct Day09Cut {
    uint32_t cellA;
    uint32_t cellB;
    uint32_t pathRoot;
    float cutTime;
} Day09Cut;

AOC_ASSERT_SIZE(Day09Cut, 16);

/// 3D floating answer plate text and placement.
typedef struct Day09VizLabel {
    simd_uint4 text;  ///< Packed ASCII answer (up to DAY09_LABEL_CHARS chars).
    float start;      ///< Timeline step when the 3D answer plate pops up.
    float z;          ///< Z position for the 3D answer plate.
    float scale;      ///< Pixel size for the 3D answer plate.
    float pad;
} Day09VizLabel;

AOC_ASSERT_SIZE(Day09VizLabel, 32);

/// Board dimensions, frame range, and part metadata.
typedef struct Day09VizBoard {
    uint32_t width;
    uint32_t height;
    uint32_t firstFrame;  ///< Part's frame 0 offset in `frames` (in whole frames).
    uint32_t lastFrame;   ///< Last valid frame index within this part.
    uint32_t part;        ///< 1 or 2.
    uint32_t loopLength;  ///< Traces on the closed loop (part 2), 0 without one.
    uint32_t cutCount;    ///< Entries in `cuts` buffer (part 2).
    uint32_t pad;
} Day09VizBoard;

AOC_ASSERT_SIZE(Day09VizBoard, 32);

/// Part 2 hero-cut spotlight, 3D danger arc, and snip burst state.
typedef struct Day09VizHero {
    uint32_t pathRoot;  ///< Root of the path lifted during an active hero cut, or UINT_MAX.
    uint32_t cellA;     ///< Endpoints of active hero cut, or UINT_MAX when none.
    uint32_t cellB;
    float focus;    ///< [0, 1] strength of hero-cut spotlight dimming and 3D lift.
    float arc;      ///< [0, 1] pulsing crimson danger arc intensity before snip.
    float snipAge;  ///< Timeline steps elapsed since hero snip fired (< 0 before snip).
} Day09VizHero;

AOC_ASSERT_SIZE(Day09VizHero, 24);

/// Playback clock, frame blend, and finale effects.
typedef struct Day09VizPlayback {
    float time;        ///< Current timeline position in steps.
    float framePos;    ///< Continuous frame index in [0, lastFrame] for this `time`.
    float part1Dim;    ///< [0, 1] Part 1 finale dimming of solved traces to spotlight undecided cracks.
    float pulseStart;  ///< Timeline step when the Hamiltonian rainbow finale starts (part 2).
    float pulseSteps;  ///< Steps the leading comet takes to sweep the full loop.
    float pad;
} Day09VizPlayback;

AOC_ASSERT_SIZE(Day09VizPlayback, 24);

/// Per-frame parameters of `day09_instances`.
typedef struct Day09VizParams {
    Day09VizLabel label;
    Day09VizBoard board;
    Day09VizHero hero;
    Day09VizPlayback playback;
} Day09VizParams;

AOC_ASSERT_SIZE(Day09VizParams, 112);

#endif  // DAY09_TYPES_H
