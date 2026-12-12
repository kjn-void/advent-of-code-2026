// Day 7 — structs shared between Day07.swift and Day07.metal.
#ifndef DAY07_TYPES_H
#define DAY07_TYPES_H

#include <simd/simd.h>

#include "AoCShared.h"

/// The virtual location every "is at" rule starts from: always known, at 0,0.
#define DAY07_ORIGIN 0u

/// `target` is at the midpoint of `a` and `b`, plus `offset`. One form for all three sentences:
///   "T is at x,y"          a = b = DAY07_ORIGIN, offset = (x, y)
///   "T is +x,+y from A"    a = b = A,            offset = (x, y)
///   "T is between A and B" a = A, b = B,         offset = (0, 0)
typedef struct Day07Rule {
    simd_int2 offset;
    uint32_t target;
    uint32_t a;
    uint32_t b;
    uint32_t padding;
} Day07Rule;

AOC_ASSERT_SIZE(Day07Rule, 24);

typedef struct Day07Params {
    uint32_t locationCount;  // including the origin
    uint32_t ruleCount;
    uint32_t goal;          // the location to report, or 0 to solve all pinned locations
    uint32_t poolCapacity;  // entry capacity of the sparse elimination pool
} Day07Params;

AOC_ASSERT_SIZE(Day07Params, 16);

/// A nonzero `(column, coefficient)` entry in a sparse linear equation (modulo 2^31 - 1).
typedef struct Day07Entry {
    uint32_t column;
    uint32_t coefficient;
} Day07Entry;

AOC_ASSERT_SIZE(Day07Entry, 8);

/// One sparse equation row during elimination: entries live at `pool[offset ..< offset + length]`.
typedef struct Day07Row {
    uint32_t offset;
    uint32_t length;
    uint32_t rhsX;
    uint32_t rhsY;
} Day07Row;

AOC_ASSERT_SIZE(Day07Row, 16);

typedef struct Day07Result {
    int32_t x;
    int32_t y;
    uint32_t found;      // 1 if the target's position could be worked out
    uint32_t conflicts;  // rules that disagree with the positions found
    uint32_t inexact;    // midpoints that are not whole numbers
    uint32_t overflow;   // Kernel capacity exceeded. The solver tries the large kernel, the replay grows its pool.
} Day07Result;

AOC_ASSERT_SIZE(Day07Result, 24);

// Visualization (Day07Scene.swift, Day07Viz.metal). Instances, in order:
//   ground cells, the part's nodes, the part's beads, the prize (shovel or barrel), the giant X,
//   the fountain, the beacon, the label's plate and its pixels, the part's name tags.
#define DAY07_GROUND_WIDTH 124
#define DAY07_GROUND_DEPTH 92
#define DAY07_PRIZE_BOXES  3
#define DAY07_CROSS_ARMS   4
#define DAY07_CROSS_BEADS  16
#define DAY07_FOUNTAIN     120
#define DAY07_LABEL_CHARS  12
#define DAY07_LETTER_BOXES 36  // a name tag's letter: the plate behind it, then 5 x 7 pixels
/// Length of a lava round after the first, in timeline steps.
#define DAY07_ROUND 1.15f
/// Exponent of the springs' easing: the first, biggest moves get more time.
#define DAY07_KEYFRAME_EASE 1.35f

#define DAY07_VENT     1u  // placed by an "is at" rule
#define DAY07_FLOATING 2u  // the lava never reaches it: hangs on springs in part 2
#define DAY07_LOOSE    4u  // the rules never pin it down

/// A location on the map (x, z in world units).
typedef struct Day07Node {
    simd_float2 home;  // where it belongs; where its springs leave it if it is loose
    float placed;      // when the lava reaches it, or when it appears in the air
    float hang;        // height it hangs at while floating
    uint32_t flags;
    uint32_t padding;
} Day07Node;

AOC_ASSERT_SIZE(Day07Node, 24);

/// The stretch of a rule from one source to its target: a lava stream or a spring.
typedef struct Day07Arm {
    simd_float2 offset;  // the rule's offset, in world units
    uint32_t a;
    uint32_t b;
    uint32_t target;
    uint32_t source;  // a or b
    float start;      // the stream leaves the source (lava) or the spring appears
    float arrive;     // the stream reaches the target (lava)
    uint32_t isSpring;
    uint32_t padding;
} Day07Arm;

AOC_ASSERT_SIZE(Day07Arm, 40);

typedef struct Day07Bead {
    uint32_t arm;
    float along;  // 0 at the source, 1 at the target
} Day07Bead;

AOC_ASSERT_SIZE(Day07Bead, 8);

/// A letter of the name that pops up when a location is added.
typedef struct Day07Letter {
    uint32_t node;
    uint32_t character;
    uint32_t index;   // place in the name
    uint32_t length;  // of the name
} Day07Letter;

AOC_ASSERT_SIZE(Day07Letter, 16);

/// `Day07VizGoal.flags` bits.
#define DAY07_VIZ_HAS_GOAL (1u << 0)  ///< Goal location exists and should be highlighted when found.

/// Part mode, goal node, packed answer label, and spring keyframe count.
typedef struct Day07VizGoal {
    simd_uint4 label;
    uint32_t goal;   // the node to find; only shown as found when DAY07_VIZ_HAS_GOAL is set
    uint32_t flags;  // DAY07_VIZ_* bitmask
    uint32_t part;
    uint32_t keyframes;  // rows of nodeCount positions while the springs pull, 0 if there are none
} Day07VizGoal;

AOC_ASSERT_SIZE(Day07VizGoal, 32);

/// Buffer slice offsets and counts for the active part's nodes, beads, and name-tag letters.
typedef struct Day07VizRanges {
    uint32_t nodeFirst;
    uint32_t nodeCount;
    uint32_t beadFirst;
    uint32_t beadCount;
    uint32_t letterFirst;
    uint32_t letterCount;
} Day07VizRanges;

AOC_ASSERT_SIZE(Day07VizRanges, 24);

/// Animation clock and phase boundaries (in timeline steps).
typedef struct Day07VizTimeline {
    float time;
    float springStart;
    float springEnd;
    float found;  // when the lava reaches the shovel, or X hits the ground
} Day07VizTimeline;

AOC_ASSERT_SIZE(Day07VizTimeline, 16);

typedef struct Day07VizParams {
    Day07VizGoal goal;
    Day07VizRanges ranges;
    Day07VizTimeline timeline;
    uint32_t pad[2];
} Day07VizParams;

AOC_ASSERT_SIZE(Day07VizParams, 80);

#endif  // DAY07_TYPES_H
