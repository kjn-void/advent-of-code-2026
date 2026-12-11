// Example 3 (AoC 2022 day 17) — structs shared between Example03.swift and Example03.metal.
#ifndef EXAMPLE03_TYPES_H
#define EXAMPLE03_TYPES_H

#include <simd/simd.h>

#include "AoCShared.h"

/// Chamber width in columns.
#define EXAMPLE03_WIDTH 7
/// Visible vertical window of chamber rows drawn around the tower top.
#define EXAMPLE03_WINDOW_ROWS 42
/// Active falling rock occupies at most 5 cells (+ and J have 5 cells).
#define EXAMPLE03_ROCK_CELLS 5
/// Wall structure boxes: floor + lava strip + 3 translucent walls + 4 corner rails + 1 jet nozzle.
#define EXAMPLE03_FRAME_SLOTS 10
/// Animated hot-gas jet streaks shooting across the chamber.
#define EXAMPLE03_JET_STREAKS 12
/// Impact embers / warp-jump streaks.
#define EXAMPLE03_PARTICLES 24
/// Up to 13 digits for the Part 2 height counter (1_514_285_714_288).
#define EXAMPLE03_SCORE_DIGITS 13
/// Pixels per 5 x 7 voxel glyph.
#define EXAMPLE03_GLYPH_PIXELS 35
/// Sentinel for an empty chamber cell.
#define EXAMPLE03_NONE 0xffffffffu

/// Most chamber rows a cycle key's contour holds (`PyroclasticSim.contourRows`).
#define EXAMPLE03_CONTOUR_ROWS 128
/// Rock shapes, dropped in this order.
#define EXAMPLE03_SHAPES 5

/// Constants for `example03_height`.
typedef struct Example03Params {
    uint32_t jetCount;   ///< Jets in the pattern.
    uint32_t maxRocks;   ///< Rocks to simulate before giving up on a cycle (buffer capacity).
    uint32_t tableMask;  ///< Hash table slots - 1 (a power of two minus one).
    uint32_t padding;
    uint64_t target;  ///< Rocks to drop.
} Example03Params;

AOC_ASSERT_SIZE(Example03Params, 24);

/// Cycle-detection key of the chamber after one rock: next rock type (the rock count mod
/// `EXAMPLE03_SHAPES`), jet index and the contour rows stored beside it.
typedef struct Example03Key {
    uint64_t hash;  ///< FNV-1a over rock type, jet index and contour rows.
    uint32_t jetIndex;
    uint32_t rows;  ///< Contour rows, at most `EXAMPLE03_CONTOUR_ROWS`.
} Example03Key;

AOC_ASSERT_SIZE(Example03Key, 16);

/// Result of `example03_height`.
typedef struct Example03Answer {
    uint32_t status;       ///< 0 = ok, 1 = no repeating state within `maxRocks` rocks.
    uint32_t rocks;        ///< Rocks actually simulated.
    uint32_t cycleStart;   ///< The state after this rock repeats... (0 if the target came first)
    uint32_t cycleLength;  ///< ...this many rocks later.
    uint64_t height;       ///< Tower height after `target` rocks: the answer.
} Example03Answer;

AOC_ASSERT_SIZE(Example03Answer, 24);

/// Total instance slots rendered each frame:
///   chamber cells + active rock + frame/walls + jet streaks + particles + height readout.
#define EXAMPLE03_INSTANCE_COUNT                                                                                      \
    (EXAMPLE03_WINDOW_ROWS * EXAMPLE03_WIDTH + EXAMPLE03_ROCK_CELLS + EXAMPLE03_FRAME_SLOTS + EXAMPLE03_JET_STREAKS + \
     EXAMPLE03_PARTICLES + EXAMPLE03_SCORE_DIGITS * EXAMPLE03_GLYPH_PIXELS)

/// One settled cell in the chamber: which rock placed it and its shape (0..4).
typedef struct Example03Cell {
    uint32_t rockIndex;  ///< 0-based rock index, or EXAMPLE03_NONE if empty.
    uint32_t shape;      ///< 0..4 rock shape.
} Example03Cell;

AOC_ASSERT_SIZE(Example03Cell, 8);

/// Recorded fall path step for a rock (one jet push + optional drop).
typedef struct Example03FallStep {
    int32_t xAfterJet;    ///< Rock left column after jet push (0..6).
    int32_t yBeforeDrop;  ///< Rock bottom row before dropping.
    int32_t jetDir;       ///< -1 for '<', +1 for '>'.
    uint32_t blocked;     ///< 1 if the jet push hit a wall or settled rock.
} Example03FallStep;

AOC_ASSERT_SIZE(Example03FallStep, 16);

/// Metadata for one simulated rock.
typedef struct Example03RockInfo {
    uint32_t shape;        ///< 0..4 shape index.
    uint32_t finalX;       ///< Settled left column.
    uint32_t finalY;       ///< Settled bottom row.
    uint32_t towerHeight;  ///< Tower height after this rock settles.
    uint32_t fallOffset;   ///< Start index in the flat fall-steps buffer.
    uint32_t fallCount;    ///< Number of jet+drop iterations until landing.
} Example03RockInfo;

AOC_ASSERT_SIZE(Example03RockInfo, 24);

/// `Example03VizCycle.flags` bits.
#define EXAMPLE03_VIZ_HYPER_JUMP (1u << 0)  ///< Currently on the Part 2 warp-jump step.

/// Floating voxel height counter state.
typedef struct Example03VizCounter {
    uint64_t displayHeight;   ///< Exact tower height shown in the floating voxel counter.
    uint64_t previousHeight;  ///< Height before the latest increment (for digit hop).
    float impactAge;          ///< 0..1 right after landing or during jump pulse.
    float popAmount;          ///< 0..1 milestone/jump pop scale driver.
} Example03VizCounter;

AOC_ASSERT_SIZE(Example03VizCounter, 24);

/// Visible chamber window and settled rock slice.
typedef struct Example03VizWindow {
    uint32_t part;          ///< 1 or 2.
    uint32_t totalRows;     ///< Total rows stored in the GPU chamber buffer.
    uint32_t windowBottom;  ///< Lowest chamber row currently shown.
    uint32_t settledCount;  ///< Number of simulated rocks visible as settled in the tower.
} Example03VizWindow;

AOC_ASSERT_SIZE(Example03VizWindow, 16);

/// Active falling rock and camera timing.
typedef struct Example03VizMotion {
    uint32_t activeRock;  ///< Index into rocks buffer for the currently falling rock, or EXAMPLE03_NONE.
    float progress;       ///< Timeline step progress in [0, 1).
    float cameraY;        ///< World Y of the camera focus.
    float time;           ///< Elapsed seconds for subtle lava shimmer.
} Example03VizMotion;

AOC_ASSERT_SIZE(Example03VizMotion, 16);

/// Part 2 detected cycle bands and warp-jump state.
typedef struct Example03VizCycle {
    uint32_t start;   ///< Part 2: first rock of cycle 1.
    uint32_t length;  ///< Part 2: rocks per cycle.
    uint32_t flags;   ///< EXAMPLE03_VIZ_* bitmask.
    uint32_t pad;
} Example03VizCycle;

AOC_ASSERT_SIZE(Example03VizCycle, 16);

/// Per-frame parameters for `example03_instances`.
typedef struct Example03VizParams {
    Example03VizCounter counter;
    Example03VizWindow window;
    Example03VizMotion motion;
    Example03VizCycle cycle;
} Example03VizParams;

AOC_ASSERT_SIZE(Example03VizParams, 72);

#endif  // EXAMPLE03_TYPES_H
