// Example 2 (AoC 2024 day 6) — structs shared between Example02.swift and Example02.metal.
#ifndef EXAMPLE02_TYPES_H
#define EXAMPLE02_TYPES_H

#include <simd/simd.h>

#include "AoCShared.h"

/// A guard state packs `cell * 4 + direction` (direction indexes aoc::kDirs4: right, down, left,
/// up). This value means "walked off the map".
#define EXAMPLE02_EXIT 0xffffffffu
/// Set in a jump-table entry whose straight run leaves the map after the stop cell.
#define EXAMPLE02_EXIT_BIT 0x80000000u
/// "No such tick / candidate / segment".
#define EXAMPLE02_NONE 0xffffffffu

/// Route segments drawn for one hypothetical obstruction. A route turns at most
/// 4 * (obstacles + 1) times before it must repeat, so this covers 130 x 130 maps with ~1000
/// obstacles; longer routes are cut off (drawing only).
#define EXAMPLE02_MAX_SEGMENTS 4096
/// Digits of the score display.
#define EXAMPLE02_SCORE_DIGITS 6
/// Simultaneous ripples (recent revisits in part 1, the loop burst in part 2).
#define EXAMPLE02_RIPPLES 8
/// Cubes per ripple ring.
#define EXAMPLE02_RIPPLE_CUBES 20
/// Boxes for the guard and the ghost guard (body, head, visor each).
#define EXAMPLE02_ACTOR_SLOTS 6
/// Pixels per 5 x 7 voxel glyph.
#define EXAMPLE02_GLYPH_PIXELS 35

/// Instance slots for a map of `cells` cells, in kernel order: floor or obstacle per cell, a
/// horizontal and a vertical trail bar per cell, route segments, actors, ripples, score.
#define EXAMPLE02_INSTANCE_COUNT(cells)                                                                           \
    (3u * (cells) + EXAMPLE02_MAX_SEGMENTS + EXAMPLE02_ACTOR_SLOTS + EXAMPLE02_RIPPLES * EXAMPLE02_RIPPLE_CUBES + \
     EXAMPLE02_SCORE_DIGITS * EXAMPLE02_GLYPH_PIXELS)

/// Constants for the solver kernels (`example02_jumps`, `example02_walk`, `example02_search`).
typedef struct Example02Params {
    AoCGridSize size;
    uint32_t startState;  ///< The guard's initial state, `cell * 4 + direction`.
} Example02Params;

AOC_ASSERT_SIZE(Example02Params, 12);

/// Summary of the guard's original walk, written by `example02_walk`.
typedef struct Example02Walk {
    uint32_t status;          ///< 0 = she leaves the map, 1 = she never does (malformed input).
    uint32_t ticks;           ///< Ticks written to the `ticks` buffer (the start included).
    uint32_t visited;         ///< Distinct cells visited: the part 1 answer.
    uint32_t candidateCount;  ///< `visited - 1`: every visited cell but the start.
} Example02Walk;

AOC_ASSERT_SIZE(Example02Walk, 16);

/// One straight run of the guard: `length` cells from `from` heading `direction`.
/// `start` is the distance walked before it (prefix sum), for animating the walk.
typedef struct Example02Segment {
    uint32_t from;
    uint32_t direction;
    uint32_t length;
    uint32_t start;
} Example02Segment;

AOC_ASSERT_SIZE(Example02Segment, 16);

/// Summary of the route written by `example02_route`.
typedef struct Example02Route {
    uint32_t count;      ///< Segments written.
    uint32_t loopStart;  ///< First segment of the loop, or EXAMPLE02_NONE if the guard leaves.
    uint32_t total;      ///< Cells walked until the route leaves or closes its loop.
    uint32_t padding;
} Example02Route;

AOC_ASSERT_SIZE(Example02Route, 16);

/// Constants for `example02_route`: walk from `startState` with an extra obstruction at `extra`.
typedef struct Example02RouteParams {
    AoCGridSize size;
    uint32_t startState;
    uint32_t extra;
    uint32_t stamp;  ///< Fresh per frame, so the `seen` table never needs clearing.
} Example02RouteParams;

AOC_ASSERT_SIZE(Example02RouteParams, 20);

/// `Example02VizCandidate.flags` bits.
#define EXAMPLE02_CANDIDATE_LOOPS (1u << 0)  ///< Obstruction traps the guard in a loop.

/// Guard pose and obstacle-bump state for one frame.
typedef struct Example02VizGuard {
    simd_float3 position;  ///< World position of the guard (computed on the CPU).
    uint32_t direction;
    uint32_t bumpCell;  ///< Obstacle the guard is turning at right now, or EXAMPLE02_NONE.
    float bumpAge;      ///< Ticks since that bump.
    uint32_t pad;
} Example02VizGuard;

AOC_ASSERT_SIZE(Example02VizGuard, 32);

/// Floating voxel score display state.
typedef struct Example02VizScore {
    simd_float3 anchor;  ///< World position the score is centered on.
    float voxel;         ///< Edge length of one score voxel.
    uint32_t value;
    float sinceIncrement;  ///< Ticks since the score last went up.
    float sinceRevisit;    ///< Ticks since the guard last stepped on an already visited tile.
    float sinceMilestone;  ///< Ticks since the score crossed a multiple of 100 (part 2: a loop).
    uint32_t pad[3];
} Example02VizScore;

AOC_ASSERT_SIZE(Example02VizScore, 48);

/// Common map and timeline state for one frame.
typedef struct Example02VizFrame {
    AoCGridSize size;
    uint32_t part;
    float time;  ///< Guard position on its original walk, in ticks (fraction = between ticks).
} Example02VizFrame;

AOC_ASSERT_SIZE(Example02VizFrame, 16);

/// Active revisit / loop-verdict ripple rings.
typedef struct Example02VizRipples {
    uint32_t cell[EXAMPLE02_RIPPLES];  ///< EXAMPLE02_NONE for an unused ripple.
    float age[EXAMPLE02_RIPPLES];      ///< In ticks; a ripple lives for kRippleLife ticks.
} Example02VizRipples;

AOC_ASSERT_SIZE(Example02VizRipples, 64);

/// Part 2 hypothetical obstruction currently being tested.
typedef struct Example02VizCandidate {
    uint32_t index;  ///< Index into the candidates (in the order the guard reaches them).
    uint32_t cell;
    uint32_t flags;  ///< EXAMPLE02_CANDIDATE_* bitmask.
    float progress;  ///< Progress through this candidate's step.
} Example02VizCandidate;

AOC_ASSERT_SIZE(Example02VizCandidate, 16);

/// Everything the instance kernel needs for one frame. Times are in ticks of the guard's
/// original walk (one tick = one move or one turn), so every effect is scrubbable.
typedef struct Example02VizParams {
    Example02VizGuard guard;
    Example02VizScore score;
    Example02VizFrame frame;
    Example02VizRipples ripples;
    Example02VizCandidate candidate;
} Example02VizParams;

AOC_ASSERT_SIZE(Example02VizParams, 176);

#endif  // EXAMPLE02_TYPES_H
