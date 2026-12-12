// Day 12 — structs shared between Day12.swift and Day12.metal.
#ifndef DAY12_TYPES_H
#define DAY12_TYPES_H

#include <simd/simd.h>

#include "AoCShared.h"

/// Doors of a room, and the middle of each side of a block of rooms, in this order.
#define DAY12_NORTH 0u
#define DAY12_EAST  1u
#define DAY12_SOUTH 2u
#define DAY12_WEST  3u
#define DAY12_DOORS 4u

/// Largest recursive diagram. One level's graph has side * side * 4 doors, and `day12_expand`
/// keeps two step counts per door in threadgroup memory: 21 * 21 * 4 * 2 * 8 bytes = 28 KB.
#define DAY12_MAX_TEMPLATE_SIDE  21u
#define DAY12_MAX_TEMPLATE_DOORS (DAY12_MAX_TEMPLATE_SIDE * DAY12_MAX_TEMPLATE_SIDE * DAY12_DOORS)

/// Largest mundane diagram. `day12_rooms` needs 8 bytes of scratch per cell, type and door.
#define DAY12_MAX_ROOM_SIDE 63u

/// Most room types: names are single characters, and templates store them in one byte.
#define DAY12_MAX_TYPES 256u

/// `Day12Result.status` bits.
#define DAY12_SIDE_DOOR 1u  ///< A door off the middle of a block's side leads somewhere.
#define DAY12_NO_PATH   2u  ///< The front door does not reach the receiving department.

typedef struct Day12Params {
    uint32_t typeCount;     ///< Room types.
    uint32_t roomSide;      ///< Side of the mundane diagrams.
    uint32_t templateSide;  ///< Side of the recursive diagrams.
    uint32_t workshop;      ///< Type of the room the workshop is one recursive deployment of ("T").
} Day12Params;

AOC_ASSERT_SIZE(Day12Params, 16);

typedef struct Day12Result {
    uint64_t steps;   ///< Fewest steps from the leftmost to the rightmost column.
    uint32_t status;  ///< DAY12_* bits; the answer is only valid when 0.
    uint32_t pad;
} Day12Result;

AOC_ASSERT_SIZE(Day12Result, 16);

// MARK: - Visualization

/// Most depths a tile is looked up through: the workshop is depth 0, the cells of a room the last.
#define DAY12_MAX_DEPTHS 16u

/// A walk packed into 32 bits: which door the path comes in by, which it leaves by, and how many
/// cells of the same block it went through before this one. A cell can have two walks.
#define DAY12_WALK        0x80000000u  ///< Set if there is a walk.
#define DAY12_WALK_EXIT   2u           ///< Shift of the exit door; the entry door is in bits 0-1.
#define DAY12_WALK_ORDER  4u           ///< Shift of the order.
#define DAY12_WALK_ORDERS 0x00FFFFFFu  ///< Mask of the order, after shifting.
#define DAY12_NO_ROUTE    0xFFFFFFFFu  ///< In the route index: the path never takes this route.
#define DAY12_LABEL_CHARS 32u          ///< Characters one label can hold.
#define DAY12_GLYPH_BOXES 35u          ///< Boxes per character: the pixels of a 5x7 glyph.

/// One of the nested blocks the camera falls through.
typedef struct Day12Link {
    uint32_t type;     ///< Its room type.
    uint32_t side;     ///< Blocks (or cells, for the room at the bottom) along its side.
    simd_int2 cell;    ///< Column and row of the next link inside it.
    simd_uint2 walks;  ///< How the path goes through it: DAY12_WALK bits, the one followed first.
} Day12Link;

AOC_ASSERT_SIZE(Day12Link, 24);

/// How to draw the tiles of one depth: blocks, or the cells of the rooms. Tile (0, 0) is the first
/// one inside the link `root`, or the link of that depth itself when the depth isn't inside `root`.
typedef struct Day12LayerParams {
    simd_int2 first;     ///< Column and row of the first tile to draw.
    simd_uint2 count;    ///< Columns and rows to draw.
    simd_float2 origin;  ///< World x and z of the corner of tile (0, 0).
    uint32_t depth;
    uint32_t root;    ///< The link in view.
    uint32_t levels;  ///< Depth of the rooms; their cells are one deeper.
    uint32_t typeCount;
    float tile;       ///< World size of a tile.
    float childTile;  ///< World size of the tiles inside it.
    float appear;     ///< 0 when it still looks like its parent, 1 when it has its own look.
    float open;       ///< `appear` of the tiles inside it.
    simd_float2 lit;  ///< The stretch of the root's route that is lit, in tiles along it.
    float ahead;      ///< How brightly the rest of the path shows.
    float flood;      ///< Steps the search of the last room has come.
    float flooded;    ///< How strongly the searched cells show.
    float pad;
} Day12LayerParams;

AOC_ASSERT_SIZE(Day12LayerParams, 80);

/// One line of text, standing upright and centered on `center`.
typedef struct Day12Label {
    simd_float3 center;
    simd_float4 color;
    simd_uint4 head;  ///< The first 16 characters, packed.
    simd_uint4 tail;  ///< The next 16.
    uint32_t length;
    float pixel;  ///< Size of a glyph's pixel.
    uint32_t pad[2];
} Day12Label;

AOC_ASSERT_SIZE(Day12Label, 80);

#endif  // DAY12_TYPES_H
