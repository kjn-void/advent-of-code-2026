// Day 10 — structs shared between Day10.swift and Day10.metal.
#ifndef DAY10_TYPES_H
#define DAY10_TYPES_H

#include <simd/simd.h>

#include "AoCShared.h"

/// Distance to a cell no BFS reached (and the DP's "no assignment yet").
#define DAY10_UNREACHED 0xFFFFFFFFu
/// Most shelters one region may have: the DP keeps one entry per subset of them.
#define DAY10_MAX_SHELTERS 20u
/// Most robots one region may have in part 2 (a search state holds one cell per robot).
#define DAY10_MAX_ROBOTS 32u

/// `map` bytes (AoC Day 10: crystals `#`, paths `.`, shelters `S`).
#define DAY10_CRYSTAL 0u
#define DAY10_PATH    1u
#define DAY10_SHELTER 2u

/// One region of the map: its cells are `width * height` bytes of `map` from `cellOffset`.
typedef struct Day10Region {
    uint32_t cellOffset;
    uint32_t width;
    uint32_t height;
    uint32_t robotOffset;  ///< First of its robots in `robots`.
    uint32_t robotCount;
    uint32_t shelterOffset;  ///< First of its shelters in `shelters`.
    uint32_t shelterCount;
    uint32_t subsetOffset;  ///< First of its 2^shelterCount entries in the DP table.
    uint32_t openCount;     ///< Cells a robot may stand on (upper bound on each compartment).
    uint32_t pairOffset;    ///< First entry of its pair tables, openCount^2 per pair of robots.
} Day10Region;

AOC_ASSERT_SIZE(Day10Region, 40);

/// Two robots of one region whose broadcast distance table `day10_pairs_*` fills.
typedef struct Day10Pair {
    uint32_t region;
    uint32_t first;  ///< Robot index (global); `first < second`.
    uint32_t second;
    uint32_t tableOffset;  ///< First of its openCount^2 reserved entries in `pairTable`.
} Day10Pair;

AOC_ASSERT_SIZE(Day10Pair, 16);

/// One robot: where it starts (a cell of its region) and where its distance map lives.
typedef struct Day10Robot {
    uint32_t region;
    uint32_t cell;
    uint32_t distanceOffset;  ///< First of its region's cells in `distance`, `compartmentIndex`, `queue`.
    uint32_t pad;
} Day10Robot;

AOC_ASSERT_SIZE(Day10Robot, 16);

typedef struct Day10Params {
    uint32_t regionCount;
    uint32_t robotCount;
    uint32_t pairCount;
    uint32_t stateStride;    ///< Cells per search state: the most robots in one region.
    uint32_t stateCapacity;  ///< Search states one layer may hold.
    uint32_t pad;
} Day10Params;

AOC_ASSERT_SIZE(Day10Params, 24);

/// Day10Result.status after `day10_product`.
#define DAY10_SOLVED             0u
#define DAY10_UNREACHABLE        1u  ///< Some region cannot put every robot in its own shelter.
#define DAY10_OVERFLOW           2u  ///< The product does not fit in 64 bits.
#define DAY10_SHARED_COMPARTMENT 3u  ///< Part 2: two robots share a compartment, so they could collide.
#define DAY10_LAYER_FULL         4u  ///< Part 2: a search layer outgrew `stateCapacity`.

typedef struct Day10Result {
    uint64_t product;
    uint32_t status;
    uint32_t pad;
} Day10Result;

AOC_ASSERT_SIZE(Day10Result, 16);

// ---- Visualization (Day10Scene.swift, Day10Viz.metal) ----
//
// Instances, in order:
//   cells          1 per cell of every region (time crystal, icy path, or shielded shelter)
//   slabs          DAY10_SLAB_BOXES per region (glacier slab + glowing frost rim)
//   pillars        1 per shelter (rising golden aurora / hearth beam once occupied)
//   robots         DAY10_ROBOT_BOXES per robot (chassis, cabin, visor, beacon stem, beacon marker)
//   tower          DAY10_TOWER_BOXES (Part 2 radio mast + 3D directional arrow + pulse ring)
//   sparks         DAY10_SPARKS (Part 2 crystal-stall ice shards)
//   regionCounters regionCount * DAY10_REGION_DIGITS * 35 pixels (live step count per region)
//   label          1 plate + DAY10_LABEL_CHARS * 35 pixels (finale 3D product banner)
#define DAY10_SLAB_BOXES    2u
#define DAY10_ROBOT_BOXES   5u
#define DAY10_TOWER_MAST    4u
#define DAY10_PULSE_CUBES   16u
#define DAY10_ARROW_PIXELS  49u
#define DAY10_TOWER_BOXES   69u  // DAY10_TOWER_MAST + DAY10_PULSE_CUBES + DAY10_ARROW_PIXELS
#define DAY10_SPARKS        48u
#define DAY10_REGION_DIGITS 4u
#define DAY10_LABEL_CHARS   16u

/// World placement and grid bounds of one region.
typedef struct Day10VizGrid {
    simd_float2 origin;  ///< World (x, z) of cell (0, 0).
    uint32_t width;
    uint32_t height;
    uint32_t cellOffset;
    uint32_t robotOffset;
    uint32_t robotCount;
    uint32_t maxDistance;  ///< Furthest reachable cell distance in this region (for Part 1 frost wave).
} Day10VizGrid;

AOC_ASSERT_SIZE(Day10VizGrid, 32);

/// Playback chapter timing and move range for one region.
typedef struct Day10VizChapter {
    float enterTime;      ///< When the camera arrives and Part 1's BFS frost wave begins.
    float runStart;       ///< When robots begin moving along their paths.
    float runEnd;         ///< When all robots finish and shelters ignite.
    uint32_t moveOffset;  ///< Offset into `moves` (Part 2 broadcast directions).
    uint32_t moveCount;   ///< Total broadcast moves (Part 2) or total instructions (Part 1).
    uint32_t maxPath;     ///< Longest robot path length in this region.
    uint32_t answer;      ///< Region's optimal step count for this part.
    float viewRadius;     ///< Camera radius while this region is in focus (sizes screen-constant marks).
} Day10VizChapter;

AOC_ASSERT_SIZE(Day10VizChapter, 32);

/// Combined region geometry and playback chapter for one region.
typedef struct Day10VizRegion {
    Day10VizGrid grid;
    Day10VizChapter chapter;
} Day10VizRegion;

AOC_ASSERT_SIZE(Day10VizRegion, 64);

/// One harvesting robot's recorded path slice for a part.
typedef struct Day10VizRobot {
    uint32_t region;
    uint32_t colorIndex;
    uint32_t pathOffset;  ///< First cell in `robotCells` (`pathLength + 1` entries).
    uint32_t pathLength;  ///< Steps recorded in `robotCells`.
    uint32_t startCell;
    uint32_t shelterCell;
    uint32_t pad[2];
} Day10VizRobot;

AOC_ASSERT_SIZE(Day10VizRobot, 32);

/// One shelter's world coordinates and arrival time (in timeline steps).
typedef struct Day10VizShelter {
    simd_float2 worldPos;
    float arriveTime;
    uint32_t region;
} Day10VizShelter;

AOC_ASSERT_SIZE(Day10VizShelter, 16);

/// 3D floating product banner text and placement.
typedef struct Day10VizLabel {
    simd_uint4 text;  ///< Packed ASCII answer (up to DAY10_LABEL_CHARS chars).
    float start;      ///< Timeline step when the answer plate pops up.
    float z;          ///< Z position in world space.
    float scale;      ///< Pixel size in world units.
    float pad;
} Day10VizLabel;

AOC_ASSERT_SIZE(Day10VizLabel, 32);

/// Per-frame scene counts, active broadcast pulse, and clock.
typedef struct Day10VizCounts {
    uint32_t part;
    uint32_t regionCount;
    uint32_t totalCells;
    uint32_t shelterCount;
    uint32_t totalRobots;
    uint32_t activeRegion;  ///< Spotlighted region index, or DAY10_UNREACHED in overview/finale.
    float time;             ///< Current timeline position in steps.
    float finale;           ///< [0, 1] archipelago celebration intensity.
} Day10VizCounts;

AOC_ASSERT_SIZE(Day10VizCounts, 32);

/// Per-frame parameters of `day10_instances`.
typedef struct Day10VizParams {
    Day10VizLabel label;
    Day10VizCounts counts;
} Day10VizParams;

AOC_ASSERT_SIZE(Day10VizParams, 64);

#endif  // DAY10_TYPES_H
