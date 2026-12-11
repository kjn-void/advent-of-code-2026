// Day 2 — structs shared between Day02.swift and Day02.metal.
#ifndef DAY02_TYPES_H
#define DAY02_TYPES_H

#include <simd/simd.h>

#include "AoCShared.h"

/// Number of waypoint colors (`r, o, y, g, b, v`); program entries are indices 0..<DAY02_COLORS.
#define DAY02_COLORS 6u

typedef struct Day02Params {
    uint32_t count;
} Day02Params;

AOC_ASSERT_SIZE(Day02Params, 4);

// Instance layout of day02_instances, in order. Swift doesn't import arithmetic macros, so the
// totals are spelled out (Day02Viz.metal static_asserts them against their parts).
#define DAY02_ROAD_SAMPLES   88   // road slabs: 11 waypoints x 8
#define DAY02_ROAD_ELEMENTS  352  // per sample: slab, two edge lines, center dash
#define DAY02_FLAG_SLOTS     11   // waypoints that can be in view at once
#define DAY02_CLOTH_COLS     5
#define DAY02_CLOTH_ROWS     3
#define DAY02_FLAG_ELEMENTS  18  // marker, pole, finial, 15 cloth voxels
#define DAY02_CROPS_PER_SLOT 24  // 4 along the road x 6 rows beside it
#define DAY02_RING           16  // target highlight ring
#define DAY02_ROBOT          13
#define DAY02_SPARKS         28
#define DAY02_GLYPH_PIXELS   35  // 5x7 font
#define DAY02_SCORE_DIGITS   8
#define DAY02_CONFETTI       96
#define DAY02_INSTANCE_COUNT 1318  // ground + road + flags + crops + ring + robot + sparks + "+d" + score + confetti

/// Robot drive state along the road and its most recent arrival pop.
typedef struct Day02VizRobot {
    /// Robot position along the road, in waypoints from the start (eased between targets).
    float position;
    /// Waypoint the robot is heading for (its next target); -1 once the program has ended.
    int32_t target;
    /// The last waypoint reached as a target, its distance and its age (pop durations).
    int32_t arrived;
    uint32_t arrivedDistance;
    float arrivedAge;
    /// Strength of the robot's pop on arrival (0...1): smaller when the next flag comes sooner than
    /// a pop takes, so fast playback doesn't jitter.
    float robotPop;
} Day02VizRobot;

AOC_ASSERT_SIZE(Day02VizRobot, 24);

/// Distance scoreboard, finale progress, and ambient clock.
typedef struct Day02VizHud {
    /// Score: distance traveled so far, and the ages (in pop durations) of its last milestone
    /// (every 100) and of its last increment.
    uint32_t score;
    float milestoneAge;
    float incrementAge;
    /// Finale progress in [0, 1] (0 until the program has ended).
    float finale;
    /// Seconds since the scene started, for the flags' flutter.
    float time;
    uint32_t part;
} Day02VizHud;

AOC_ASSERT_SIZE(Day02VizHud, 24);

typedef struct Day02VizParams {
    Day02VizRobot robot;
    Day02VizHud hud;
} Day02VizParams;

AOC_ASSERT_SIZE(Day02VizParams, 48);

#endif  // DAY02_TYPES_H
