// Day 3 — structs shared between Day03.swift and Day03.metal.
#ifndef DAY03_TYPES_H
#define DAY03_TYPES_H

#include <simd/simd.h>

#include "AoCShared.h"

typedef struct Day03Params {
    /// Trees in `trees`, in row-major order.
    uint32_t treeCount;
    /// Map size; `grid` holds `width * height` cells, 1 for a tree.
    int32_t width;
    int32_t height;
} Day03Params;

AOC_ASSERT_SIZE(Day03Params, 12);

// Instance layout of day03_instances: three ranges, one per view.
//   main view   ground, then trunk + canopy per tree, then the square beads
//   minimap     ground, a flat tile per tree, the square beads again, the 4 sides of the view frame
//   score board the score's digits, then the size label's letters
// Beads: DAY03_BEADS per edge for each square on screen (the size being drawn and the one before,
// fading out): `beadSquares` x 4 x DAY03_BEADS per view.
#define DAY03_BEADS        28
#define DAY03_GLYPH_PIXELS 35  // 5x7 font
#define DAY03_SCORE_DIGITS 6
#define DAY03_LABEL_CHARS  12
#define DAY03_BOARD_COUNT  630  // (DAY03_SCORE_DIGITS + DAY03_LABEL_CHARS) x DAY03_GLYPH_PIXELS

/// `Day03VizSweep.flags` bits.
#define DAY03_SWEEP_DRAWING (1u << 0)  ///< Set while sizes are being drawn; clear in the finale.

/// The main view's footprint on the map, outlined on the minimap.
typedef struct Day03VizView {
    simd_float2 center;
    simd_float2 halfSize;
} Day03VizView;

AOC_ASSERT_SIZE(Day03VizView, 16);

/// Forest map dimensions and bead capacity.
typedef struct Day03VizMap {
    uint32_t treeCount;
    int32_t width;
    int32_t height;
    /// Squares the bead ranges have room for.
    uint32_t beadSquares;
} Day03VizMap;

AOC_ASSERT_SIZE(Day03VizMap, 16);

/// Active and fading square-size groups during the sweep.
typedef struct Day03VizSweep {
    /// Squares on screen, in this part's size-ordered list: the previous size
    /// [previousStart, groupStart) fading out and the current one [groupStart, groupEnd).
    uint32_t previousStart;
    uint32_t groupStart;
    uint32_t groupEnd;
    /// DAY03_SWEEP_* bitmask.
    uint32_t flags;
    /// Progress through the step: the edges draw on until `kCountAt` (0.6, Day03Viz.metal and
    /// `Day03Scene.countAt`), when the squares count and their corner trees pop.
    float progress;
    /// Age of the current size, in label-flash durations.
    float sizeAge;
    /// Size being drawn, shown as "side N" (part 1) or "area N" (part 2: dx^2 + dy^2).
    uint32_t size;
    /// Finale progress in [0, 1] (0 during the sweep).
    float finale;
} Day03VizSweep;

AOC_ASSERT_SIZE(Day03VizSweep, 32);

/// Score board counter and ambient clock.
typedef struct Day03VizHud {
    /// Squares counted so far (the score).
    uint32_t score;
    /// Age of the score's last increment in pop durations (>= 1: settled) and the pop's strength
    /// (smaller when the next size comes sooner than a pop takes).
    float scoreAge;
    float scorePop;
    float time;
    uint32_t part;
    uint32_t pad;
} Day03VizHud;

AOC_ASSERT_SIZE(Day03VizHud, 24);

typedef struct Day03VizParams {
    Day03VizView view;
    Day03VizMap map;
    Day03VizSweep sweep;
    Day03VizHud hud;
} Day03VizParams;

AOC_ASSERT_SIZE(Day03VizParams, 88);

#endif  // DAY03_TYPES_H
