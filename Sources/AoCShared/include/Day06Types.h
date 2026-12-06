// Day 6 — structs shared between Day06.swift and Day06.metal.
#ifndef DAY06_TYPES_H
#define DAY06_TYPES_H

#include <simd/simd.h>

#define DAY06_CORNERS 4  // a square grid of lights has four corners, the only lights with two wires
#define DAY06_ANCHORS 3  // part 2: lights placed at given coordinates, which fix the orientation

typedef struct Day06Params {
    uint32_t lights;                 ///< Lights in the grid (dense indices 0..<lights).
    uint32_t target;                 ///< Part 2: the ID of the light to locate.
    uint32_t anchor[DAY06_ANCHORS];  ///< Part 2: the anchor lights' IDs...
    int32_t anchorX[DAY06_ANCHORS];  ///< ...and where they go.
    int32_t anchorY[DAY06_ANCHORS];
} Day06Params;

/// What `day06_flood` and `day06_orient` leave for the CPU.
typedef struct Day06Result {
    uint32_t middle;                          ///< ID of the light the same distance from all four corners.
    uint32_t matches;                         ///< How many lights are (1 for a well-formed square grid).
    uint32_t corners;                         ///< Lights with exactly two wires (4 for a well-formed square grid).
    uint32_t found;                           ///< Part 2: how many of the anchors and the target are in the grid (4).
    uint32_t cornerLight[DAY06_CORNERS];      ///< Dense index of each corner, in search order.
    uint32_t anchorLight[DAY06_ANCHORS + 1];  ///< Dense index of each anchor, then the target.
    int32_t x;                                ///< Part 2: where the target goes.
    int32_t y;
    uint32_t fits;      ///< Part 2: orientations that put all anchors in place.
    uint32_t disagree;  ///< Part 2: whether two of them put the target in different places.
    // How `day06_orient` read the grid (for the visualization):
    uint32_t side;            ///< Wires along one edge (the grid is side + 1 lights across).
    uint32_t neighborCorner;  ///< The corner sharing an edge with corner 0 (an index into cornerLight).
    uint32_t orientation;     ///< The orientation that fits: bit 0 swaps the axes, bits 1-2 mirror x, y.
    int32_t spacing;          ///< Coordinate units between wired lights.
    int32_t offsetX;          ///< Where grid (0, 0) goes.
    int32_t offsetY;
} Day06Result;

// ---- Visualization (Day06Viz.metal) ----
//
// The board lies in the x-z plane, centred on the origin: grid (row, col) sits at x = row - c,
// z = col - c with c = side / 2. Part 2 keeps the board centred and draws the coordinate plane
// around it, shifted by where the board's centre lands.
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
    simd_float2 board;  ///< (x, z) on the board, centred.
    simd_float3 pile;   ///< Where it waits in the pile.
    float start;        ///< Part 1 timeline step its flight starts.
    float flight;       ///< Steps the flight takes.
    uint32_t ring;      ///< 0 for the frame, increasing inward.
    uint32_t flags;     ///< DAY06_MIDDLE, DAY06_TARGET, DAY06_ANCHOR_0 << k.
    uint32_t pad;
} Day06Piece;

/// A coordinate line of part 2's plane, at `at` along its axis (in board-centred units).
typedef struct Day06Line {
    float at;
    uint32_t alongZ;  ///< 1: the line runs along z (a constant x); 0: along x.
    simd_uint4 text;  ///< Its coordinate, up to DAY06_TICK_CHARS characters, one per component.
} Day06Line;

typedef struct Day06VizParams {
    float time;  ///< Timeline position in steps (step + progress).
    uint32_t part;
    uint32_t lights;
    uint32_t wires;
    uint32_t lines;
    uint32_t maxRing;
    uint32_t middle;  ///< Dense index of part 1's middle light.
    uint32_t target;  ///< Dense index of part 2's target light (lights when unknown).
    float halfSide;   ///< side / 2: the board spans [-halfSide, halfSide] in x and z.
    // Part 2: the board flips over its x axis when `flipped`, then turns by `turn` radians and
    // scales by `spacing`, which takes grid steps onto coordinates.
    uint32_t flipped;
    float turn;
    float spacing;
    simd_float2 pegs[DAY06_ANCHORS];  ///< Where the anchors go (board-centred).
    simd_uint4 middleText;            ///< "1625": the label over part 1's answer, 0-padded.
    simd_uint4 targetText;            ///< "27,54": over part 2's.
    // Part 1 timeline: when the middle piece lands; part 2: phase boundaries (steps).
    float middleLands;
    float flipStart;
    float turnStart;
    float settleStart;
    float revealStart;
} Day06VizParams;

#endif  // DAY06_TYPES_H
