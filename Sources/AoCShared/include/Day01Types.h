// Day 1 — structs shared between Day01.swift and Day01.metal.
#ifndef DAY01_TYPES_H
#define DAY01_TYPES_H

#include <simd/simd.h>

#include "AoCShared.h"

typedef struct Day01Params {
    uint32_t count;
} Day01Params;

AOC_ASSERT_SIZE(Day01Params, 4);

/// `Day01RankParams.flags` bits.
#define DAY01_RANK_MOST_COMMON (1u << 0)  ///< Set: most occurrences (part 1); clear: fewest > 0 (part 2).
#define DAY01_RANK_FROM_COUNTS (1u << 1)  ///< Set: read histogram (first pass); clear: read kept keys.

/// One pass of the top-k reduction (`day01_rank`): `count` entries in, the best 4 of every
/// SIMD-group of them out.
typedef struct Day01RankParams {
    uint32_t count;
    uint32_t flags;  ///< DAY01_RANK_* bitmask.
} Day01RankParams;

AOC_ASSERT_SIZE(Day01RankParams, 8);

/// `day01_answer`'s result: `status` 0 with the product and the three IDs (best first), 1 for
/// fewer than three distinct IDs, 2 for a tie for third place between `ids[2]` and `tied`.
typedef struct Day01Answer {
    uint32_t status;
    uint32_t productLo;
    uint32_t productHi;
    uint32_t ids[3];
    uint32_t tied;
} Day01Answer;

AOC_ASSERT_SIZE(Day01Answer, 28);

// Visualization: a leaderboard race. Each row is an ID, a bar as long as its count, and the count.

#define DAY01_ID_DIGITS    7   ///< Glyph slots for an ID (IDs are at most 2^21).
#define DAY01_COUNT_DIGITS 5   ///< Glyph slots for a count.
#define DAY01_SPARKS       12  ///< Confetti cubes per count increment.
#define DAY01_GLYPH_PIXELS 35  ///< 5 x 7 font.
/// Instances per row: ID glyphs, new count glyphs, old count glyphs (burst away), bar, sparks,
/// place glyphs (part 2).
/// A literal so Swift imports it; Day01Viz.metal static_asserts the sum.
#define DAY01_ROW_ELEMENTS        853
#define DAY01_MAX_ROWS            32   ///< Rows drawn at once (on the board plus those entering or leaving).
#define DAY01_PLACE_DIGITS        7    ///< Glyph slots for a place number beside each board row.
#define DAY01_RANK_LABEL_ELEMENTS 245  ///< DAY01_PLACE_DIGITS * DAY01_GLYPH_PIXELS

/// One row as drawn this frame (filled on the CPU from the precomputed boards).
typedef struct Day01Row {
    uint32_t id;
    uint32_t count;
    float rank;       ///< Eased board row: 0 = top; -1 (above) and boardSize (below) are off the board.
    float velocity;   ///< Rate of rank change, in ranks per overtake; negative while climbing.
    float pop;        ///< 0..1 through the latest count increment's animation; >= 1 once settled.
    uint32_t winner;  ///< 1 if this ID is one of the part's three answer IDs.
    uint32_t place;   ///< Place in the race now (0 = off the board); part 2 draws it with the row.
} Day01Row;

AOC_ASSERT_SIZE(Day01Row, 28);

typedef struct Day01VizParams {
    uint32_t rowCount;
    uint32_t boardSize;
    uint32_t places;      ///< Board rows with a place (fewer than boardSize early in the race).
    uint32_t firstPlace;  ///< Place number of the top board row (1 for the front of the race).
    uint32_t idDigits;    ///< Digits of the largest ID, so IDs line up.
    uint32_t maxCount;    ///< Final top count: the longest bar.
    uint32_t part;        ///< 1: the front of the race, 2: the tail.
    float highlight;      ///< 0 while racing, fades to 1 once every line is counted.
    uint32_t liftOff;     ///< 1 once the finale has taken the answer IDs off their rows.
    float viewTop;        ///< Place at the top of the view (part 2 pans down the field; 0 in part 1).
    uint32_t racers;      ///< IDs in the race.
} Day01VizParams;

AOC_ASSERT_SIZE(Day01VizParams, 44);

/// World-space placement and extent of the mini-map.
typedef struct Day01MinimapBounds {
    simd_float2 origin;  ///< Top-left corner.
    simd_float2 size;    ///< Bar length of maxCount, height of the whole field.
} Day01MinimapBounds;

AOC_ASSERT_SIZE(Day01MinimapBounds, 16);

/// Race snapshot drawn by the mini-map.
typedef struct Day01MinimapState {
    uint32_t line;      ///< Latest line counted.
    uint32_t racers;    ///< IDs seen so far.
    uint32_t maxField;  ///< IDs seen by the end (fixes the row height, so the map fills up).
    uint32_t maxCount;  ///< Final top count: the longest bar.
    uint32_t boardSize;
    uint32_t part;
    float windowTop;  ///< Place (0-based) at the top of the board's view, for the bracket.
    float time;       ///< step + progress
} Day01MinimapState;

AOC_ASSERT_SIZE(Day01MinimapState, 32);

/// Easing and highlight parameters for the mini-map.
typedef struct Day01MinimapMotion {
    float overtakeSteps;  ///< Steps a place change eases over.
    float popSteps;       ///< Steps a draw's flash lasts.
    float highlight;      ///< 0 while racing, 1 once the result is in.
    uint32_t pad;
} Day01MinimapMotion;

AOC_ASSERT_SIZE(Day01MinimapMotion, 16);

/// Mini-map: one thin bar per racer in the whole field, sorted by place, beside the board.
typedef struct Day01MinimapParams {
    Day01MinimapBounds bounds;
    Day01MinimapState state;
    Day01MinimapMotion motion;
} Day01MinimapParams;

AOC_ASSERT_SIZE(Day01MinimapParams, 64);

/// Finale: the three answer IDs fly to the top as "a x b x c", smash together and become the
/// product.
#define DAY01_PRODUCT_DIGITS 20  ///< Up to 2^64.
#define DAY01_FINALE_SPARKS  40
/// (3 IDs + 2 "x" + product) glyphs, a flash, sparks. A literal so Swift imports it; Day01Viz.metal
/// static_asserts the sum.
#define DAY01_FINALE_ELEMENTS 1546

typedef struct Day01FinaleParams {
    float progress;      ///< 0..1 through the finale.
    uint32_t ids[3];     ///< Answer IDs in board order, top to bottom.
    float rows[3];       ///< Their board rows (where they lift off from).
    float medals[3];     ///< Their medal positions (0 = gold), for color.
    uint32_t idDigits;   ///< As on the board, to start from the exact glyph positions.
    uint32_t productHi;  ///< The answer, high and low 32 bits.
    uint32_t productLo;
    float centerX;  ///< Where the equation is centered.
    float topY;     ///< Baseline of the equation.
    float rowHeight;
    uint32_t part;
} Day01FinaleParams;

AOC_ASSERT_SIZE(Day01FinaleParams, 68);

#endif  // DAY01_TYPES_H
