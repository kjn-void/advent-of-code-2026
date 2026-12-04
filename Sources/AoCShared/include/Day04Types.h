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
//   [0, mainCount)                      main view: the dock (part 1) or one thread's tape (part 2)
//   [mainCount, mainCount + miniCount)  minimap: the pier (part 1) or the race of every thread (part 2)
//   then DAY04_BOARD_COUNT              score board on top
// Swift doesn't import arithmetic macros, so the board total is spelled out.

#define DAY04_NONE         0xffffffffu
#define DAY04_ARC_BEADS    24   // the arc between two clashing colors
#define DAY04_STACK        4    // containers per pile on the pier
#define DAY04_CLOSE_COLS   24   // part 2's close-up: the first columns of a thread's tape and raster,
#define DAY04_CLOSE_ROWS   14   //   and up to this many rows of the raster
#define DAY04_RACE_ROWS    360  // part 2: lanes are drawn in this many rows (several periods each)
#define DAY04_SURVIVORS    32   // part 2: lanes of periods that fit, drawn on top (smallest first)
#define DAY04_GLYPH_PIXELS 35   // 5x7 font
#define DAY04_SCORE_DIGITS 6
#define DAY04_LABEL_CHARS  12
#define DAY04_CLOSE_CELLS  336  // DAY04_CLOSE_COLS x DAY04_CLOSE_ROWS
#define DAY04_BOARD_COUNT  630  // (DAY04_SCORE_DIGITS + DAY04_LABEL_CHARS) x DAY04_GLYPH_PIXELS

// Words the board's label can show (`kLabelWords` in Day04Viz.metal).
#define DAY04_LABEL_NONE   0
#define DAY04_LABEL_TAPE   1  // "tape N": part 1's trial
#define DAY04_LABEL_DONE   2  // "done"
#define DAY04_LABEL_THREAD 3  // "thread N": part 2's demo thread
#define DAY04_LABEL_ALIVE  4  // "alive N": threads still running
#define DAY04_LABEL_FIT    5  // "fit N": periods that survived every color
#define DAY04_LABEL_BEST   6  // "best"

/// Per-frame parameters for `day04_instances`.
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
    uint32_t trial;       ///< Period being tried (1-based); 0 before the trials.
    uint32_t clashFrom;   ///< Positions of the trial's clashing pair (`clashTo - clashFrom` is a
    uint32_t clashTo;     ///  multiple of `trial`), or DAY04_NONE when the trial fits.
    float trialProgress;  ///< Progress through the trial, 0..1.
    float slideIn;        ///< The container sliding onto the dock, 0..1.
    float repaint;        ///< `?` stripes taking the tape's colors, 0..1.
    float lift;           ///< The container lifting off toward the pier, 0..1.
    uint32_t placed;      ///< Containers on the pier.
    float placedDrop;     ///< The newest container's drop onto its pile, 0..1 (1: landed).
    uint32_t bays;        ///< Piles per row on the pier.

    // Part 2: one thread's tape over its raster (main view): the joined barcode `tapePeriod` colors
    // per row, so each color sits under the instruction it must match.
    uint32_t tapePeriod;  ///< The period (thread) shown, or 0.
    uint32_t threadFail;  ///< Its first clashing color, or colorCount when it fits.
    float head;           ///< Its read head: color floor(head) is being checked, the fraction animates it.
    uint32_t stepping;    ///< 1: one color at a time, each rising to its instruction.
    uint32_t closeCols;   ///< Columns shown: min(tapePeriod, DAY04_CLOSE_COLS).
    uint32_t rowStart;    ///< Raster rows shown: rowStart ..< rowStart + rowCount.
    uint32_t rowCount;

    // Part 2: the race of every thread (minimap).
    float clock;             ///< Colors every thread has checked (they run in lockstep).
    uint32_t lanes;          ///< Candidate periods 1..lanes (colorCount - 1).
    uint32_t raceRows;       ///< Rows the lanes are drawn in (Day04Scene.rowPeriods).
    uint32_t survivorCount;  ///< Periods that fit (up to DAY04_SURVIVORS are drawn).
    uint32_t best;           ///< The answer.
    float bestLane;          ///< The atomic minimum's line, as a period, rising to `best`; < 0: hidden.

    // Score board and effects.
    uint32_t score;        ///< Big number.
    uint32_t labelWord;    ///< DAY04_LABEL_*.
    uint32_t labelNumber;  ///< Number after the word (for words that take one).
    uint32_t labelTone;    ///< 0 neutral, 1 good (green), 2 bad (red).
    float scoreAge;        ///< Age of the score's last change in pop durations (>= 1: settled).
    float scorePop;        ///< Strength of that pop (smaller when changes come faster than a pop).
    float finale;          ///< 0..1 after the last barcode / at the answer.
    float time;
    simd_float2 raceSize;  ///< Part 2: the race plot's size on the minimap (x: colors, z: periods; both log).
} Day04VizParams;

#endif  // DAY04_TYPES_H
