// Day 5 — structs shared between Day05.swift and Day05.metal.
#ifndef DAY05_TYPES_H
#define DAY05_TYPES_H

#include <simd/simd.h>

#include "AoCShared.h"

// Button kinds (`Day05Button.kind`).
#define DAY05_APPEND  0  // [A]     appends A's digits
#define DAY05_MUL     1  // [*A]
#define DAY05_DIV     2  // [/A]    rounded down
#define DAY05_REPLACE 3  // [A->B]  every A in the decimal digits becomes B
#define DAY05_OCT     4  // [oct]   the digits of the octal representation, read as decimal
#define DAY05_BKSP    5  // [bksp]  drops the last digit

#define DAY05_SCREEN 10000  // part 2: the screen shows 0...9999; a press that would go past does nothing

/// One button. A and B keep their digit counts so leading zeros survive (`[01]`, `[1->05]`).
typedef struct Day05Button {
    uint64_t a;       ///< A (append, mul, div, replace).
    uint64_t b;       ///< B (replace).
    uint64_t pow10a;  ///< 10^aDigits: append shifts the display left by this.
    uint32_t kind;    ///< DAY05_*.
    uint32_t aDigits;
    uint32_t bDigits;
    uint32_t pad;
} Day05Button;

AOC_ASSERT_SIZE(Day05Button, 40);

typedef struct Day05Params {
    uint32_t buttonCount;    ///< Buttons on the microwave.
    uint32_t sequenceCount;  ///< Press sequences to play, shortest first: sum of buttonCount^length.
    uint32_t paddedCount;    ///< `sequenceCount` rounded up to a power of two (the bitonic sort's size).
    uint32_t runLength;      ///< Bitonic stage: length of the runs being merged.
    uint32_t swapDistance;   ///< Bitonic step: compare-exchange distance.
} Day05Params;

AOC_ASSERT_SIZE(Day05Params, 20);

// Metal writes each sum as two atomic words, low word first. Swift reads the completed sum.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
typedef metal::atomic_uint Day05Accumulator[2];
typedef metal::atomic_uint Day05Flag;
#else
typedef uint64_t Day05Accumulator;
typedef uint32_t Day05Flag;
#endif

/// Part 1 adds lowSum + (highSum << 32) in 128 bits. Part 2 needs only lowSum.
typedef struct Day05Result {
    Day05Accumulator lowSum;   ///< Sum of the values' low 32 bits.
    Day05Accumulator highSum;  ///< Sum of the values' high 32 bits.
    Day05Flag overflow;        ///< A single display exceeded the supported range.
    uint32_t pad;
} Day05Result;

AOC_ASSERT_SIZE(Day05Result, 24);

// ---- Visualization (Day05Viz.metal) ----
//
// Main view, front panel of the microwave (x right, y up, facing +z):
//   DAY05_PANEL boxes      body, LED window, tape strip, keypad well, sum window
//   digits x 7             the LED: seven-segment digits showing the display
//   buttons x DAY05_KEY    key caps, each with its label in 5x7 pixels
//   DAY05_TAPE x DAY05_TAPE_ROW  the receipt: one row per press of the sequence being played,
//                          its key's label and the display after it
//   DAY05_SUM_DIGITS x 7   the running sum (green), DAY05_COUNT_DIGITS x 7 numbers found (amber)
//   DAY05_TEXT_CHARS x 35  the words "sum" and "found"
// Minimap: 1 backing + DAY05_SCREEN cells, one per display 0...9999, lit once it is found.
// Swift doesn't import arithmetic macros, so derived counts are spelled out.

#define DAY05_NONE         0xffffffffu
#define DAY05_PANEL        5
#define DAY05_LABEL_CHARS  8    // key labels are drawn up to this many characters
#define DAY05_KEY          281  // 1 cap + DAY05_LABEL_CHARS x 35 pixels
#define DAY05_TAPE         32   // presses the receipt shows
#define DAY05_TAPE_CHARS   16   // per row: the label (DAY05_LABEL_CHARS), a gap, the display (7)
#define DAY05_TAPE_ROW     561  // 1 highlight + DAY05_TAPE_CHARS x 35 pixels
#define DAY05_SUM_DIGITS   12
#define DAY05_COUNT_DIGITS 5
#define DAY05_TEXT_CHARS   10  // "sum" and "found", 5 characters each
#define DAY05_MINI         10001

/// A number the visualization shows being reached: its press sequence is
/// `steps[first ..< first + presses]`.
typedef struct Day05Item {
    uint64_t value;
    uint32_t first;
    uint32_t presses;
} Day05Item;

AOC_ASSERT_SIZE(Day05Item, 16);

/// One press of an item's sequence: the button and the display after it.
typedef struct Day05Step {
    uint64_t value;
    uint32_t button;
    uint32_t pad;
} Day05Step;

AOC_ASSERT_SIZE(Day05Step, 16);

/// Front-panel geometry, keypad counts, and horizontal anchors.
typedef struct Day05VizPanel {
    simd_float4 bounds;    ///< minX, minY, maxX, maxY of the body.
    uint32_t buttonCount;  ///< Keys on the keypad.
    uint32_t columns;      ///< Keys per keypad row.
    uint32_t digits;       ///< LED digits.
    uint32_t mainCount;    ///< Instances in the main view (the minimap follows).
    uint32_t sumDigits;    ///< Digits the sum is shown in (up to DAY05_SUM_DIGITS).
    float keyWidth;        ///< Key cap width (fits the longest label).
    float centerX;         ///< Center of the LED, keypad and sum column.
    float rightX;          ///< Right edge of the sum and count digits.
} Day05VizPanel;

AOC_ASSERT_SIZE(Day05VizPanel, 48);

/// Active playback state, running sum, and animation clock.
typedef struct Day05VizState {
    uint64_t sum;  ///< Sum of the numbers found so far.
    uint32_t part;
    uint32_t item;        ///< Item being played, or DAY05_NONE.
    uint32_t found;       ///< Items found so far (the minimap lights them).
    uint32_t maxPresses;  ///< Longest sequence of any item (colors the minimap by presses).
    float presses;        ///< Presses of the item played so far; the fraction is the next key going down.
    float sumAge;         ///< Time since the sum last changed, in pop lengths (>= 1: settled).
    float finale;         ///< 0...1 once every number is found.
    float time;
} Day05VizState;

AOC_ASSERT_SIZE(Day05VizState, 40);

/// Vertical panel anchors and receipt spacing (Day05Scene.Layout).
typedef struct Day05VizMetrics {
    float ledY;
    float keyTop;  ///< Top of the keypad's first row.
    float sumY;
    float countY;
    float tapeLeft;
    float tapeTop;
    float tapePitch;  ///< Height of one receipt row.
    float pad;
} Day05VizMetrics;

AOC_ASSERT_SIZE(Day05VizMetrics, 32);

/// Per-frame parameters for `day05_instances`.
typedef struct Day05VizParams {
    Day05VizPanel panel;
    Day05VizState state;
    Day05VizMetrics metrics;
    uint32_t pad[2];
} Day05VizParams;

AOC_ASSERT_SIZE(Day05VizParams, 128);

#endif  // DAY05_TYPES_H
