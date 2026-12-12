// Day 12 — Unfathomable Workshop (visualization kernels)
//
// One camera move: down through nine levels of blocks to a single room, and back out again (the
// timeline is in Day12Scene.swift). The camera stays put and the workshop grows around it. Only the
// link in view is drawn, in a few depths at once: its own block, the blocks in it, and the blocks
// in those as soon as they are big enough to see.
//
//   * `day12_tiles`   one depth's blocks or cells, around the middle of the view
//   * `day12_boxes`   what the CPU places: the walker and the ladder of levels
//   * `day12_labels`  the text
#include "AoCKernels.h"
#include "Day12Types.h"

using namespace metal;

namespace {

constant float3 kBackground = float3(0.010f, 0.012f, 0.018f);  // as in Render.metal
constant float3 kPath = float3(1.0f, 0.62f, 0.10f);
constant float3 kSearched = float3(0.05f, 0.45f, 0.50f);
constant float3 kSearching = float3(0.45f, 1.0f, 0.95f);
constant float3 kFloor = float3(0.035f, 0.045f, 0.07f);
/// World distance from the middle of the view where tiles start to fade, and where they are gone.
constant float2 kFade = float2(14.0f, 21.0f);

AoCInstance hidden() {
    AoCInstance inst;

    inst.position = float3(0.0f);
    inst.scale = float3(0.0f);
    inst.color = float4(0.0f);
    return inst;
}

/// What the tiles are looked up in.
struct Workshop {
    const device uchar* layouts;
    const device uchar* floors;
    const device Day12Link* links;
    const device uint* routeIndex;
    const device uint2* routes;
    constant Day12LayerParams& layer;
};

/// One tile: what it is, what it is part of, and the path through both.
struct Tile {
    bool exists;
    bool isInLastRoom;  ///< Inside the room at the bottom.
    uint type;          ///< Room type, or 1 for empty space and 0 for wall.
    uint parentType;
    uint cell;  ///< Which cell of its parent it is.
    uint2 walks;
    uint2 parentWalks;
    float lit;  ///< How brightly the path shows here.
};

int2 floorDivide(int2 value, int side) {
    return select(value / side, (value - side + 1) / side, value < 0);
}

bool isOnPath(uint2 walks) {
    return any(walks != 0u);
}

/// How the path goes through `cell` of a block that it goes through like `parent`.
uint2 follow(uint2 parent, uint depth, uint type, uint cell, Workshop shop) {
    uint2 walks = 0u;

    for (uint k = 0; k < 2; ++k) {
        if (parent[k] == 0u) {
            continue;
        }

        const uint doors = parent[k] & 15u;
        const uint route = shop.routeIndex[(depth * shop.layer.typeCount + type) * 16u + doors];

        if (route == DAY12_NO_ROUTE) {
            continue;
        }

        const uint2 found = shop.routes[route + cell];

        if (walks.x == 0u) {
            walks = found;
        } else if (walks.y == 0u) {
            walks.y = found.x;
        }
    }

    return walks;
}

/// How brightly the root's route is lit at the cell the path goes through like `walks`.
float lightAlong(uint2 walks, constant Day12LayerParams& layer) {
    float lit = layer.ahead;

    for (uint k = 0; k < 2; ++k) {
        if (walks[k] != 0u) {
            const float order = float((walks[k] >> DAY12_WALK_ORDER) & DAY12_WALK_ORDERS);

            lit = max(lit, min(saturate(layer.lit.y - order), saturate(order + 1.0f - layer.lit.x)));
        }
    }

    return lit;
}

/// The way down to a tile from a link that it is inside.
struct Descent {
    bool exists;
    bool isInRoot;                 ///< It is inside the root, or is the root.
    uint link;                     ///< Depth of the link.
    int2 cells[DAY12_MAX_DEPTHS];  ///< The cell to enter at every depth from `link` on.
};

/// Goes up from the tile at `place`, first to the root's depth, then to a link it shares with the
/// camera's way down.
Descent climb(int2 place, Workshop shop) {
    constant Day12LayerParams& layer = shop.layer;
    Descent descent;

    descent.link = layer.depth;

    for (; descent.link > layer.root; --descent.link) {
        const int side = int(shop.links[descent.link - 1u].side);
        const int2 outer = floorDivide(place, side);

        descent.cells[descent.link - 1u] = place - outer * side;
        place = outer;
    }

    descent.isInRoot = layer.depth >= layer.root && all(place == 0);

    for (; any(place != 0) && descent.link > 0u; --descent.link) {
        const device Day12Link& outer = shop.links[descent.link - 1u];
        const int2 moved = outer.cell + place;

        place = floorDivide(moved, int(outer.side));
        descent.cells[descent.link - 1u] = moved - place * int(outer.side);
    }

    descent.exists = all(place == 0);
    return descent;
}

/// Looks up the tile at `place`: up to a link, then down again through the diagrams.
Tile find(int2 place, Workshop shop) {
    constant Day12LayerParams& layer = shop.layer;
    const Descent descent = climb(place, shop);
    Tile tile = {};

    if (!descent.exists) {
        return tile;
    }

    bool isLink = true;

    tile.exists = true;
    tile.type = shop.links[descent.link].type;
    tile.walks = shop.links[descent.link].walks;
    tile.parentType = tile.type;
    tile.parentWalks = tile.walks;
    tile.lit = descent.isInRoot ? 1.0f : layer.ahead;

    for (uint depth = descent.link; depth < layer.depth; ++depth) {
        const uint side = shop.links[depth].side;
        const uint cell = uint(descent.cells[depth].y) * side + uint(descent.cells[depth].x);
        const uint index = tile.type * side * side + cell;

        tile.isInLastRoom = isLink && depth == layer.levels;
        isLink = isLink && all(descent.cells[depth] == shop.links[depth].cell);
        tile.cell = cell;
        tile.parentType = tile.type;
        tile.parentWalks = tile.walks;
        tile.walks = follow(tile.walks, depth, tile.type, cell, shop);
        tile.type = depth < layer.levels ? shop.layouts[index] : shop.floors[index];

        if (descent.isInRoot && depth == layer.root) {
            tile.lit = lightAlong(tile.walks, layer);
        }
    }

    return tile;
}

/// A muted color for every room type, so that the path stands out.
float3 typeColor(uint type) {
    const uint h = aoc::hash(type + 12u);
    const float hue = float(h & 0xffffu) / 65535.0f;
    const float shade = float(h >> 16) / 65535.0f;
    const float3 cold = mix(float3(0.05f, 0.16f, 0.36f), float3(0.20f, 0.11f, 0.40f), hue);

    return mix(cold, float3(0.16f, 0.34f, 0.46f), 0.65f * shade * shade);
}

/// How tall blocks of a type stand, in tiles.
float typeHeight(uint type, bool isPath) {
    return isPath ? 0.45f : 0.08f + 0.55f * float(aoc::hash(type + 77u) & 0xffu) / 255.0f;
}

float3 withPath(float3 color, bool isPath, float lit) {
    return isPath ? mix(color, kPath, lit) : color;
}

/// The color of a room's cell, searched as far as the flood has come.
float3 cellColor(Tile tile, const device uint* roomSteps, constant Day12LayerParams& layer) {
    if (tile.type == 0u) {
        return typeColor(tile.parentType) * 1.5f + 0.03f;
    }

    float3 color = kFloor;

    if (tile.isInLastRoom) {
        const float behind = layer.flood - float(roomSteps[tile.cell]);

        if (behind >= 0.0f) {
            color = mix(color, mix(kSearched, kSearching, exp(-0.35f * behind)), layer.flooded);
        }
    }

    return color;
}

/// How tall a room's cells stand, in cells: walls, and the path a little above the floor.
float cellHeight(Tile tile) {
    if (tile.type == 0u) {
        return 0.75f;
    }

    return 0.02f + (isOnPath(tile.walks) ? 0.10f * tile.lit : 0.0f);
}

/// World height of the roof the tiles rise out of, while their parent sinks into the ground.
float parentRoof(Tile tile, const device Day12Link* links, constant Day12LayerParams& layer) {
    if (layer.depth == 0u) {
        return 0.0f;
    }

    const float parentTile = layer.tile * float(links[layer.depth - 1u].side);

    return parentTile * typeHeight(tile.parentType, isOnPath(tile.parentWalks)) * (1.0f - layer.appear);
}

}  // namespace

/// Draws the tiles of one depth.
///
/// Inputs (from `Day12Scene`):
///   layouts    [buffer(0)]  Every room type's recursive diagram, room types row by row.
///   floors     [buffer(1)]  Every room type's mundane diagram, 1 = empty space.
///   links      [buffer(2)]  The nested blocks the camera falls through, the workshop first.
///   routeIndex [buffer(3)]  Where in `routes` the way through a block is, by depth, room type and
///                           doors (entry + 4 * exit), or DAY12_NO_ROUTE.
///   routes     [buffer(4)]  Per route, the walks through every cell of the block (`Day12Link`).
///   roomSteps  [buffer(5)]  Steps to every cell of the room at the bottom, or ~0.
///   instances  [buffer(6)]  Boxes to draw.
///   layer      [buffer(7)]  Which tiles to draw, where, and how far they have come into view.
///
/// GPU computation: one thread per tile finds out what it is (`find`), and blends from its parent's
/// look to its own as it grows; its own blocks then take over the same way.
///
/// Output -> the renderer (`instances`).
[[kernel]] void day12_tiles(const device uchar* layouts [[buffer(0)]], const device uchar* floors [[buffer(1)]],
                            const device Day12Link* links [[buffer(2)]], const device uint* routeIndex [[buffer(3)]],
                            const device uint2* routes [[buffer(4)]], const device uint* roomSteps [[buffer(5)]],
                            device AoCInstance* instances [[buffer(6)]], constant Day12LayerParams& layer [[buffer(7)]],
                            uint i [[thread_position_in_grid]]) {
    if (i >= layer.count.x * layer.count.y) {
        return;
    }

    const int2 place = layer.first + int2(int(i % layer.count.x), int(i / layer.count.x));
    const float2 center = layer.origin + (float2(place) + 0.5f) * layer.tile;
    const float nearest = length(center) - 0.7f * layer.tile * (1.0f - layer.open);
    const float seen = 1.0f - smoothstep(kFade.x, kFade.y, nearest);

    instances[i] = hidden();

    if (seen <= 0.0f) {
        return;
    }

    const Workshop shop = {layouts, floors, links, routeIndex, routes, layer};
    const Tile tile = find(place, shop);

    if (!tile.exists) {
        return;
    }

    const bool isCell = layer.depth > layer.levels;
    const bool isPath = isOnPath(tile.walks);
    const float3 parentColor = withPath(typeColor(tile.parentType), isOnPath(tile.parentWalks), tile.lit);
    const float3 own = isCell ? cellColor(tile, roomSteps, layer) : typeColor(tile.type);
    const float ownHeight = isCell ? cellHeight(tile) : typeHeight(tile.type, isPath);
    const float ground = parentRoof(tile, links, layer) * seen;
    const float height = layer.tile * ownHeight * layer.appear * (1.0f - layer.open) * seen;
    const float sunk = 0.06f * layer.childTile * layer.open;
    const float thickness = max(height, 0.04f * layer.tile);
    const float gap = isCell ? 0.0f : 0.07f;

    float3 color = mix(parentColor, withPath(own, isPath, tile.lit), layer.appear);

    color = mix(color, kBackground, 0.985f * layer.open);
    AoCInstance inst;

    inst.position = float3(center.x, ground + height - sunk - 0.5f * thickness, center.y);
    inst.scale = float3((1.0f - gap) * layer.tile, thickness, (1.0f - gap) * layer.tile);
    inst.color = float4(mix(kBackground, color, seen), 1.0f);
    instances[i] = inst;
}

/// Draws the boxes the CPU placed.
///
/// Inputs (from `Day12Scene`):
///   boxes     [buffer(0)]  This frame's `count` boxes.
///   instances [buffer(1)]  Boxes to draw.
///   count     [buffer(2)]  How many there are; the rest of `instances` is hidden.
///
/// GPU computation: copies them.
///
/// Output -> the renderer (`instances`).
[[kernel]] void day12_boxes(const device AoCInstance* boxes [[buffer(0)]], device AoCInstance* instances [[buffer(1)]],
                            constant uint& count [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    instances[i] = i < count ? boxes[i] : hidden();
}

/// Draws the text.
///
/// Inputs (from `Day12Scene`):
///   labels    [buffer(0)]  This frame's `count` labels.
///   instances [buffer(1)]  Boxes to draw.
///   count     [buffer(2)]  How many labels there are; the rest of `instances` is hidden.
///
/// GPU computation: one thread per glyph pixel; unset pixels are hidden.
///
/// Output -> the renderer (`instances`).
[[kernel]] void day12_labels(const device Day12Label* labels [[buffer(0)]], device AoCInstance* instances [[buffer(1)]],
                             constant uint& count [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    const uint glyph = i / DAY12_GLYPH_BOXES;
    const uint labelIndex = glyph / DAY12_LABEL_CHARS;

    instances[i] = hidden();

    if (labelIndex >= count) {
        return;
    }

    const device Day12Label& label = labels[labelIndex];
    const uint place = glyph % DAY12_LABEL_CHARS;
    const uint column = (i % DAY12_GLYPH_BOXES) % 5;
    const uint row = (i % DAY12_GLYPH_BOXES) / 5;

    if (place >= label.length) {
        return;
    }

    const uint4 packed = place < 16 ? label.head : label.tail;
    const uchar character = uchar((packed[(place % 16) / 4] >> (8 * (place % 4))) & 0xffu);

    if (!aoc::glyphPixel(character, column, row)) {
        return;
    }

    const float columns = float(6 * label.length - 1);
    const float x = float(6 * place + column) + 0.5f - 0.5f * columns;
    const float y = 3.0f - float(row);
    AoCInstance inst;

    inst.position = label.center + float3(x, y, 0.0f) * label.pixel;
    inst.scale = float3(label.pixel, label.pixel, 0.01f);
    inst.color = label.color;
    instances[i] = inst;
}
