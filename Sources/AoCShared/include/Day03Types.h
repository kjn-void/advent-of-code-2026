// Day 3 — structs shared between Day03.swift and Day03.metal.
#ifndef DAY03_TYPES_H
#define DAY03_TYPES_H

#include <simd/simd.h>

typedef struct Day03Params {
    /// Trees in `trees`, in row-major order; the kernel runs a `treeCount x treeCount` 2D grid.
    uint32_t treeCount;
    /// Map size; `grid` holds `width * height` cells, 1 for a tree.
    int32_t width;
    int32_t height;
    /// 0: grid-aligned squares only (part 1); 1: squares at any rotation (part 2).
    uint32_t rotated;
} Day03Params;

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

typedef struct Day03VizParams {
    uint32_t treeCount;
    int32_t width;
    int32_t height;
    /// Squares the bead ranges have room for.
    uint32_t beadSquares;
    /// Squares on screen, in this part's size-ordered list: the previous size
    /// [previousStart, groupStart) fading out and the current one [groupStart, groupEnd).
    uint32_t previousStart;
    uint32_t groupStart;
    uint32_t groupEnd;
    /// 1 while sizes are being drawn, 0 in the finale (nothing current; the last size fades out).
    uint32_t drawing;
    /// Progress through the step: the edges draw on until `kDone` (0.6, Day03Viz.metal and
    /// `Day03Scene.done`), when the squares count and their corner trees pop.
    float progress;
    /// Squares counted so far (the score).
    uint32_t score;
    /// Age of the score's last increment in pop durations (>= 1: settled) and the pop's strength
    /// (smaller when the next size comes sooner than a pop takes).
    float scoreAge;
    float scorePop;
    /// Age of the current size, in label-flash durations.
    float sizeAge;
    /// Size being drawn, shown as "side N" (part 1) or "area N" (part 2: dx^2 + dy^2).
    uint32_t size;
    /// The main view's center and half extents on the map, outlined on the minimap.
    simd_float2 viewCenter;
    simd_float2 viewHalfSize;
    /// Finale progress in [0, 1] (0 during the sweep).
    float finale;
    float time;
    uint32_t part;
} Day03VizParams;

#endif  // DAY03_TYPES_H
