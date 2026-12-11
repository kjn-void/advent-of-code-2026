// Day 8 — structs shared between Day08.swift and Day08.metal.
#ifndef DAY08_TYPES_H
#define DAY08_TYPES_H

#include <simd/simd.h>

#include "AoCShared.h"

typedef struct Day08Params {
    uint64_t start;       ///< 1-based position of the password's first letter.
    uint32_t length;      ///< Letters in the password.
    uint32_t seedLength;  ///< Letters in the seed.
} Day08Params;

AOC_ASSERT_SIZE(Day08Params, 16);

/// Boxes per tile: the plate, then the 5x7 pixels of its letter.
#define DAY08_TILE_BOXES 36
/// Boxes along one arc.
#define DAY08_ARC_BEADS 128

/// Tile flags.
#define DAY08_PLATE    1u   ///< Has a plate under its letter (captions do not).
#define DAY08_KNOWN    2u   ///< Shows its letter and color from the start, not from `revealAt`.
#define DAY08_POPS     4u   ///< Grows in place instead of flying in.
#define DAY08_ABSORBED 8u   ///< Disappears when it lands.
#define DAY08_FINAL    16u  ///< One of the big password letters: never dimmed.
/// `color` of tiles that are not a copy of a seed letter (captions, neighbors).
#define DAY08_NO_COLOR 0xFFFFFFFFu

/// Resting pose and flight trajectory of a tile (times in timeline steps).
typedef struct Day08TileFlight {
    simd_float4 home;  ///< Resting center; w is the tile's width.
    simd_float4 from;  ///< Where its flight starts; w is the width there.
    float start;       ///< When it appears.
    float duration;    ///< Length of its flight (or pop).
    float lift;        ///< Height of the flight's arc.
    float sway;        ///< How far it swings out sideways (along z) halfway.
} Day08TileFlight;

AOC_ASSERT_SIZE(Day08TileFlight, 48);

/// Trace timing and glyph identity of a tile.
typedef struct Day08TileMeta {
    float litAt;         ///< When a trace reaches it.
    float revealAt;      ///< When the answer passes through it on the way back from the seed.
    uint32_t character;  ///< ASCII.
    uint32_t color;      ///< Index of the seed letter it copies, or DAY08_NO_COLOR.
    uint32_t flags;
    uint32_t position;  ///< 1-based position in part 1's string, or 0.
} Day08TileMeta;

AOC_ASSERT_SIZE(Day08TileMeta, 24);

/// One letter: where it rests, and how and when it gets there (times in timeline steps).
typedef struct Day08Tile {
    Day08TileFlight flight;
    Day08TileMeta meta;
    uint32_t pad[2];
} Day08Tile;

AOC_ASSERT_SIZE(Day08Tile, 80);

/// One hop of one password letter, from a copy to the letter it was copied from.
typedef struct Day08Arc {
    simd_float3 from;
    simd_float3 to;
    float start;  ///< The trace runs from `from` to `to`...
    float duration;
    float revealStart;  ///< ... and the answer runs back.
    float revealEnd;
    float lift;
    float sway;
    uint32_t color;
    uint32_t pad;
} Day08Arc;

AOC_ASSERT_SIZE(Day08Arc, 64);

typedef struct Day08VizParams {
    float time;
    float dimAt;  ///< When everything the traces do not touch goes dark.
    uint32_t tileFirst;
    uint32_t tileCount;
    uint32_t arcFirst;
    uint32_t arcCount;
    uint32_t seedLength;
    uint32_t firstStep;  ///< The extension steps copying right now (none if first > last).
    uint32_t lastStep;
} Day08VizParams;

AOC_ASSERT_SIZE(Day08VizParams, 36);

#endif  // DAY08_TYPES_H
