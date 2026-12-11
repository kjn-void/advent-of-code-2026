// Day 6 — structs shared between Day06.swift and Day06.metal.
#ifndef DAY06_TYPES_H
#define DAY06_TYPES_H

#include <simd/simd.h>

#include "AoCShared.h"

#define DAY06_CORNERS 4  // a square grid of lights has four corners, the only lights with two wires
#define DAY06_ANCHORS 3  // part 2: lights placed at given coordinates, which fix the orientation

typedef struct Day06Params {
    uint32_t lightCount;             ///< Lights in the grid (dense indices 0..<lightCount).
    uint32_t target;                 ///< Part 2: the ID of the light to locate.
    uint32_t anchor[DAY06_ANCHORS];  ///< Part 2: the anchor lights' IDs...
    int32_t anchorX[DAY06_ANCHORS];  ///< ...and where they go.
    int32_t anchorY[DAY06_ANCHORS];
} Day06Params;

AOC_ASSERT_SIZE(Day06Params, 44);

/// Part 1 solver output written by `day06_flood`.
typedef struct Day06Part1Result {
    uint32_t middle;                      ///< ID of the light the same distance from all four corners.
    uint32_t middleCount;                 ///< How many lights are (1 for a well-formed square grid).
    uint32_t cornerCount;                 ///< Lights with exactly two wires (4 for a well-formed square grid).
    uint32_t cornerLight[DAY06_CORNERS];  ///< Dense index of each corner, in search order.
} Day06Part1Result;

AOC_ASSERT_SIZE(Day06Part1Result, 28);

/// Part 2 solver output written by `day06_flood` and `day06_orient`.
typedef struct Day06Part2Result {
    uint32_t foundCount;                      ///< How many of the anchors and the target are in the grid (4).
    uint32_t anchorLight[DAY06_ANCHORS + 1];  ///< Dense index of each anchor, then the target.
    int32_t x;                                ///< Where the target goes.
    int32_t y;
    uint32_t fitCount;   ///< Orientations that put all anchors in place.
    uint32_t ambiguous;  ///< Whether two of them put the target in different places.
} Day06Part2Result;

AOC_ASSERT_SIZE(Day06Part2Result, 36);

/// Grid geometry recovered by `day06_orient` for the visualization.
typedef struct Day06GridGeometry {
    uint32_t side;            ///< Wires along one edge (the grid is side + 1 lights across).
    uint32_t neighborCorner;  ///< The corner sharing an edge with corner 0 (an index into cornerLight).
    uint32_t orientation;     ///< The orientation that fits: bit 0 swaps the axes, bits 1-2 mirror x, y.
    int32_t spacing;          ///< Coordinate units between wired lights.
    int32_t offsetX;          ///< Where grid (0, 0) goes.
    int32_t offsetY;
} Day06GridGeometry;

AOC_ASSERT_SIZE(Day06GridGeometry, 24);

/// What `day06_flood` and `day06_orient` leave for the CPU.
typedef struct Day06Result {
    Day06Part1Result part1;
    Day06Part2Result part2;
    Day06GridGeometry grid;
} Day06Result;

AOC_ASSERT_SIZE(Day06Result, 88);

// ---- Visualization (Day06Viz.metal) ----
//
// The board lies in the x-z plane, centered on the origin: grid (row, col) sits at x = row - c,
// z = col - c with c = side / 2. Part 2 keeps the board centered and draws the coordinate plane
// around it, shifted by where the board's center lands.
//
// Instances, in order:
//   pieces      one per light
//   knobs       one per wire, the tab between two pieces
//   DAY06_BOARD the table under the board (part 1), the beacon over the answer
//   label       DAY06_LABEL_CHARS x 35 pixels: the answer, floating over its piece
//   pegs        DAY06_ANCHORS: where part 2's anchor lights must land
//   lines       DAY06_MAX_LINES: part 2's coordinate grid, every 10 units
//   ticks       DAY06_MAX_LINES x DAY06_TICK_CHARS x 35 pixels: the lines' coordinates
#define DAY06_BOARD       2
#define DAY06_LABEL_CHARS 12
#define DAY06_MAX_LINES   24
#define DAY06_TICK_CHARS  4

// `Day06Piece.flags`
#define DAY06_MIDDLE   1u  // part 1's answer
#define DAY06_TARGET   2u  // part 2's answer
#define DAY06_ANCHOR_0 4u  // part 2's anchors: DAY06_ANCHOR_0 << k for anchor k

/// One light: where it lies in the pile and on the board, and when it moves from one to the other.
typedef struct Day06Piece {
    simd_float3 pile;   ///< Where it waits in the pile.
    simd_float2 board;  ///< (x, z) on the board, centered.
    float start;        ///< Part 1 timeline step its flight starts.
    float flight;       ///< Steps the flight takes.
    uint32_t ring;      ///< 0 for the frame, increasing inward.
    uint32_t flags;     ///< DAY06_MIDDLE, DAY06_TARGET, DAY06_ANCHOR_0 << k.
    uint32_t pad[2];
} Day06Piece;

AOC_ASSERT_SIZE(Day06Piece, 48);

/// A coordinate line of part 2's plane, at `at` along its axis (in board-centered units).
typedef struct Day06Line {
    simd_uint4 text;  ///< Its coordinate, up to DAY06_TICK_CHARS characters, one per component.
    float at;
    uint32_t alongZ;  ///< 1: the line runs along z (a constant x); 0: along x.
    uint32_t pad[2];
} Day06Line;

AOC_ASSERT_SIZE(Day06Line, 32);

/// `Day06VizTransform.flags` bits.
#define DAY06_TRANSFORM_FLIPPED (1u << 0)  ///< Board flips over its x axis before turning.

/// Packed answer labels drawn over part 1's middle light and part 2's target light.
typedef struct Day06VizLabels {
    simd_uint4 middleText;  ///< "1625": the label over part 1's answer, 0-padded.
    simd_uint4 targetText;  ///< "27,54": over part 2's.
} Day06VizLabels;

AOC_ASSERT_SIZE(Day06VizLabels, 32);

/// Part 2 board orientation transform and anchor peg targets (board-centered).
typedef struct Day06VizTransform {
    simd_float2 pegs[DAY06_ANCHORS];  ///< Where the anchors go (board-centered).
    uint32_t flags;                   ///< DAY06_TRANSFORM_* bitmask.
    float turn;
    float spacing;
    float pad;
} Day06VizTransform;

AOC_ASSERT_SIZE(Day06VizTransform, 40);

/// Board dimensions, counts, and answer light indices.
typedef struct Day06VizBoard {
    uint32_t part;
    uint32_t lights;
    uint32_t wires;
    uint32_t lines;
    uint32_t maxRing;
    uint32_t middle;  ///< Dense index of part 1's middle light.
    uint32_t target;  ///< Dense index of part 2's target light (lights when unknown).
    float halfSide;   ///< side / 2: the board spans [-halfSide, halfSide] in x and z.
} Day06VizBoard;

AOC_ASSERT_SIZE(Day06VizBoard, 32);

/// Playback clock and phase boundaries (in timeline steps).
typedef struct Day06VizTimeline {
    float time;  ///< Timeline position in steps (step + progress).
    float middleLands;
    float flipStart;
    float turnStart;
    float settleStart;
    float revealStart;
} Day06VizTimeline;

AOC_ASSERT_SIZE(Day06VizTimeline, 24);

typedef struct Day06VizParams {
    Day06VizLabels labels;
    Day06VizTransform transform;
    Day06VizBoard board;
    Day06VizTimeline timeline;
} Day06VizParams;

AOC_ASSERT_SIZE(Day06VizParams, 128);

#endif  // DAY06_TYPES_H
