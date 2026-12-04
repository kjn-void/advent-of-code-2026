// Day 4 — structs shared between Day04.swift and Day04.metal / Day04Viz.metal.
#ifndef DAY04_TYPES_H
#define DAY04_TYPES_H

#include <simd/simd.h>

/// Constants for `day04_periods` and `day04_giant`.
typedef struct Day04Params {
    uint32_t count;  ///< Number of barcodes (part 1) or colors in the joined barcode (part 2).
} Day04Params;

// ---- Visualization ----
//
// One instance buffer, three views (Day04Viz.metal):
//   [0, mainCount)                      main view: the dock (part 1) or the raster's corner (part 2:
//                                       one instance per color, hidden outside the window)
//   [mainCount, mainCount + miniCount)  minimap: the pier (part 1) or the whole raster (part 2)
//   then DAY04_BOARD_COUNT              score board on top
// Swift doesn't import arithmetic macros, so the board total is spelled out.

#define DAY04_NONE         0xffffffffu
#define DAY04_ARC_BEADS    24  // the arc between two clashing colors
#define DAY04_WINDOW_COLS  36  // part 2's close-up of the raster
#define DAY04_WINDOW_ROWS  26
#define DAY04_STACK        4   // containers per pile on the pier
#define DAY04_GLYPH_PIXELS 35  // 5x7 font
#define DAY04_SCORE_DIGITS 6
#define DAY04_LABEL_CHARS  12
#define DAY04_BOARD_COUNT  630  // (DAY04_SCORE_DIGITS + DAY04_LABEL_CHARS) x DAY04_GLYPH_PIXELS

/// Per-frame parameters for `day04_columns` and `day04_instances`.
typedef struct Day04VizParams {
    uint32_t part;
    uint32_t mainCount;  ///< Instances in the main view and the minimap (see the layout above).
    uint32_t miniCount;
    uint32_t barcodeCount;
    uint32_t maxLength;   ///< Longest barcode: a container's slot on the dock and the pier.
    uint32_t colorCount;  ///< Colors in all barcodes: part 2's joined barcode.

    // Part 1: the container on the dock.
    uint32_t barcode;     ///< Barcode on the dock, or DAY04_NONE.
    uint32_t period;      ///< Its shortest period.
    uint32_t trial;       ///< Period being tried (1-based); 0 once trials are over.
    uint32_t clashFrom;   ///< Positions of the trial's clashing pair (`clashTo - clashFrom` is a
    uint32_t clashTo;     ///  multiple of `trial`), or DAY04_NONE when the trial fits.
    float trialProgress;  ///< Progress through the trial, 0..1.
    float slideIn;        ///< The container sliding onto the dock, 0..1.
    float repaint;        ///< `?` stripes taking the tape's colors, 0..1.
    float lift;           ///< The container lifting off toward the pier, 0..1.
    uint32_t placed;      ///< Containers on the pier.
    float placedDrop;     ///< The newest container's drop onto its pile, 0..1 (1: landed).
    uint32_t bays;        ///< Piles per row on the pier.

    // Part 2: the raster `p` colors wide.
    uint32_t p;   ///< Period being tried.
    float wrap;   ///< Re-wrapping from `p - 1` columns to `p`, 0..1.
    float marks;  ///< Column markers and clash highlights appearing, 0..1.
    float fill;   ///< At the answer: `?` cells taking their column's color, row by row, 0..1.

    // Score board and effects.
    uint32_t score;  ///< Big number: running total (part 1) or `p` (part 2).
    float scoreAge;  ///< Age of the score's last change in pop durations (>= 1: settled).
    float scorePop;  ///< Strength of that pop (smaller when changes come faster than a pop).
    float finale;    ///< 0..1 after the last barcode / at the answer.
    float time;
    simd_float2 miniSize;  ///< Part 2: the whole raster's size on the minimap (x, z).
} Day04VizParams;

#endif  // DAY04_TYPES_H
