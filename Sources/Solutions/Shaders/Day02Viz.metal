// Day 2 — Fulminating Farmland (visualization kernel)
//
// Draws the robot driving down a winding farm road past rainbow waypoint flags, crop rows,
// arrival sparks, floating "+d" popups, the distance counter, and finale confetti (`Day02Scene`).
// The road scrolls past a fixed camera: the robot stays at the origin and waypoint `s` sits
// `kSpacing * (s - robot)` up the road, swung sideways by the bends.
#include "AoCKernels.h"
#include "Day02Types.h"

using namespace metal;

static_assert(DAY02_ROAD_ELEMENTS == DAY02_ROAD_SAMPLES * 4, "DAY02_ROAD_ELEMENTS out of date");
static_assert(DAY02_FLAG_ELEMENTS == 3 + DAY02_CLOTH_COLS * DAY02_CLOTH_ROWS, "DAY02_FLAG_ELEMENTS out of date");
static_assert(DAY02_INSTANCE_COUNT == 1 + DAY02_ROAD_ELEMENTS + DAY02_FLAG_SLOTS * DAY02_FLAG_ELEMENTS +
                                          DAY02_FLAG_SLOTS * DAY02_CROPS_PER_SLOT + DAY02_RING + DAY02_ROBOT +
                                          DAY02_SPARKS + 2 * DAY02_GLYPH_PIXELS +
                                          DAY02_SCORE_DIGITS * DAY02_GLYPH_PIXELS + DAY02_CONFETTI,
              "DAY02_INSTANCE_COUNT out of date");

namespace {

constant float kPitch = 0.28f;    // camera pitch (Day02Scene.pitch); the counter faces it
constant float kSpacing = 8.0f;   // world units between waypoints
constant float kBehind = 1.6f;    // waypoints in view behind the robot ...
constant float kAhead = 7.4f;     // ... and ahead of it
constant float kRoadHalf = 2.8f;  // half the road's width
constant float kFlagSide = 3.9f;  // poles stand this far right of the road's center
constant float kPole = 7.0f;      // pole height
constant float3 kScoreAnchor = float3(0.0f, 15.0f, -60.0f);

constant float3 kWaypoint[DAY02_COLORS] = {
    float3(0.92f, 0.16f, 0.13f),  // red
    float3(1.00f, 0.52f, 0.08f),  // orange
    float3(1.00f, 0.86f, 0.16f),  // yellow
    float3(0.20f, 0.78f, 0.26f),  // green
    float3(0.16f, 0.42f, 0.98f),  // blue
    float3(0.62f, 0.26f, 0.92f),  // violet
};

constant float3 kWhite = float3(0.94f, 0.95f, 0.97f);
constant float3 kGold = float3(1.0f, 0.78f, 0.22f);
constant float3 kAsphalt = float3(0.11f, 0.11f, 0.13f);

struct Box {
    float3 position;
    float3 scale;
    float4 color;
};

Box hidden() {
    return Box{float3(0.0f), float3(0.0f), float4(0.0f)};
}

Box box(float3 position, float3 scale, float3 color, float alpha = 1.0f) {
    if (alpha <= 0.0f) {
        return hidden();
    }

    return Box{position, scale, float4(color, min(alpha, 1.0f))};
}

/// Sideways swing of the road at road position s (in waypoints), before re-centering on the robot.
float swing(float s) {
    return 5.5f * sin(0.5f * s) + 2.5f * sin(0.21f * s + 1.3f);
}

/// World position (y = 0) of road position s, with the robot at the origin.
float3 roadPoint(float s, constant Day02VizParams& p) {
    return float3(swing(s) - swing(p.robot.position), 0.0f, -(s - p.robot.position) * kSpacing);
}

/// Fades things in at the far end of the view and out just behind the robot.
float viewFade(float s, constant Day02VizParams& p) {
    const float u = s - p.robot.position;

    return saturate((u + kBehind) / 0.8f) * saturate((kAhead - u) / 1.6f);
}

/// Pop envelope over an age in effect durations: overshoot in, spring back, 0 from age 1 on.
float pop(float age) {
    if (age < 0.0f || age >= 1.0f) {
        return 0.0f;
    }

    return age < 0.2f ? aoc::easeOutBack(age / 0.2f) : aoc::springBack((age - 0.2f) / 0.8f);
}

float3 waypointColor(int k) {
    return kWaypoint[uint(k) % DAY02_COLORS];
}

/// The color a flag (or its road marker) is shown in: lit for the target, muted otherwise;
/// a flag just reached fades from lit to muted.
float3 flagColor(int k, constant Day02VizParams& p) {
    const float3 color = waypointColor(k);
    const float3 lit = mix(color, float3(1.0f), 0.12f) * 1.1f;
    const float3 muted = mix(color, float3(0.36f), 0.5f) * 0.72f;

    if (k == p.robot.target) {
        return lit;
    }

    if (k == p.robot.arrived && p.hud.finale <= 0.0f) {
        return mix(lit, muted, saturate(p.robot.arrivedAge));
    }

    return k == p.robot.arrived ? lit : muted;
}

/// Target flags grow in as the robot sets off toward them.
float flagScale(int k, constant Day02VizParams& p) {
    if (k == p.robot.target) {
        return 1.0f +
               0.3f * aoc::easeOutBack(saturate((p.robot.position - float(max(p.robot.arrived, 0))) * 2.0f + 0.25f));
    }

    if (k == p.robot.arrived) {
        return 1.0f + 0.3f * (1.0f - saturate(p.robot.arrivedAge));
    }

    return 1.0f;
}

Box roadPiece(uint i, constant Day02VizParams& p) {
    const uint sample = i / 4;
    const uint part = i % 4;
    // Anchored to the road, so the slabs and dashes scroll with it.
    const float s = floor(p.robot.position * 8.0f) / 8.0f - 1.75f + float(sample) / 8.0f;
    const float fade = viewFade(s, p);
    const float3 at = roadPoint(s, p);
    const float depth = kSpacing / 8.0f * 1.08f;

    switch (part) {
        case 0:
            return box(at + float3(0.0f, 0.05f, 0.0f), float3(2.0f * kRoadHalf, 0.1f, depth), kAsphalt, fade);
        case 1:
        case 2: {
            const float side = part == 1 ? -1.0f : 1.0f;

            return box(at + float3(side * kRoadHalf, 0.07f, 0.0f), float3(0.24f, 0.14f, depth),
                       float3(0.78f, 0.78f, 0.74f), fade);
        }
        default: {
            const bool dash = (int(floor(s * 8.0f + 0.5f)) & 3) < 2;

            return dash ? box(at + float3(0.0f, 0.07f, 0.0f), float3(0.22f, 0.13f, depth), float3(0.9f, 0.75f, 0.3f),
                              fade)
                        : hidden();
        }
    }
}

/// Waypoint in flag slot `slot`: slots cover the waypoints from two behind the robot onward.
int slotWaypoint(uint slot, constant Day02VizParams& p) {
    return int(floor(p.robot.position)) - 2 + int(slot);
}

Box flagPiece(uint slot, uint part, constant Day02VizParams& p) {
    const int k = slotWaypoint(slot, p);
    const float fade = k < 0 ? 0.0f : viewFade(float(k), p);

    if (fade <= 0.0f) {
        return hidden();
    }

    const float3 at = roadPoint(float(k), p);
    const float3 color = flagColor(k, p);
    const float size = flagScale(k, p);
    const float3 base = at + float3(kFlagSide, 0.0f, 0.0f);
    const float pole = kPole * size;

    if (part == 0) {  // marker across the road
        return box(at + float3(0.0f, 0.1f, 0.0f), float3(2.0f * kRoadHalf - 0.5f, 0.1f, 1.1f), color, fade);
    }

    if (part == 1) {
        return box(base + float3(0.0f, pole * 0.5f, 0.0f), float3(0.32f, pole, 0.32f) * float3(size, 1.0f, size),
                   kWhite, fade);
    }

    if (part == 2) {
        return box(base + float3(0.0f, pole + 0.25f * size, 0.0f), float3(0.55f * size), kGold, fade);
    }

    // Cloth: a grid of voxels off the pole's top, fluttering more toward its free end.
    const uint cell = part - 3;
    const float col = float(cell % DAY02_CLOTH_COLS);
    const float row = float(cell / DAY02_CLOTH_COLS);
    const float v = 0.72f * size;
    const float wave = sin(p.hud.time * 4.5f - col * 0.9f + float(k) * 1.7f);
    const float free = col / float(DAY02_CLOTH_COLS - 1);
    const float3 offset =
        float3(0.16f * size + (col + 0.5f) * v, pole - (row + 0.5f) * v - 0.25f * free * v, 0.55f * v * free * wave);
    const float shade = 0.88f + 0.12f * wave;

    return box(base + offset, float3(v * 1.02f, v * 1.02f, 0.22f * size), color * shade, fade);
}

Box crop(uint slot, uint part, constant Day02VizParams& p) {
    const int k = slotWaypoint(slot, p);
    const uint along = part % 4;
    const uint row = part / 4;
    const float s = float(k) + (float(along) + 0.5f) / 4.0f;
    const float fade = viewFade(s, p);

    if (fade <= 0.0f) {
        return hidden();
    }

    const float side = row < 3 ? -1.0f : 1.0f;
    const float lateral = 8.8f + float(row % 3) * 2.7f;
    const uint h = aoc::hash(uint(k * 4 + int(along)) * 8u + row);
    const float r = float(h & 0xffu) / 255.0f;
    const float height = 0.5f + 1.2f * r;
    const bool wheat = row % 3 == 1;
    const float3 color = wheat ? mix(float3(0.62f, 0.50f, 0.18f), float3(0.85f, 0.70f, 0.28f), r)
                               : mix(float3(0.12f, 0.36f, 0.12f), float3(0.30f, 0.58f, 0.16f), r);
    const float3 at = roadPoint(s, p) + float3(side * lateral, height * 0.5f, 0.0f);

    return box(at, float3(1.0f, height, 1.0f), color, fade);
}

/// Ring of glowing cubes circling the target's marker.
Box ringCube(uint i, constant Day02VizParams& p) {
    if (p.robot.target < 0) {
        return hidden();
    }

    const float3 at = roadPoint(float(p.robot.target), p);
    const float angle = 2.0f * M_PI_F * float(i) / float(DAY02_RING) + p.hud.time * 1.5f;
    const float radius = 2.3f + 0.25f * sin(p.hud.time * 5.0f);
    const float3 offset =
        float3(cos(angle) * radius, 0.4f + 0.2f * sin(p.hud.time * 6.0f + float(i)), sin(angle) * radius);

    return box(at + offset, float3(0.42f), flagColor(p.robot.target, p), viewFade(float(p.robot.target), p));
}

/// Robot body part `i` around its own center on the ground, before the pop.
Box robotChassisPart(uint i) {
    const float3 silver = float3(0.80f, 0.83f, 0.88f);

    if (i == 0u) {
        return box(float3(0.0f, 1.35f, 0.0f), float3(2.2f, 1.3f, 2.8f), silver);
    }

    if (i == 1u) {
        return box(float3(0.0f, 2.3f, 0.55f), float3(1.6f, 0.7f, 1.4f), float3(0.2f, 0.5f, 0.85f));
    }

    if (i == 2u) {
        return box(float3(0.0f, 2.45f, -0.75f), float3(1.2f, 0.9f, 1.0f), kWhite);
    }

    return box(float3(0.0f, 1.55f, 1.42f), float3(1.5f, 0.3f, 0.08f), float3(1.0f, 0.22f, 0.18f));
}

Box robotAccessoryPart(uint i, float3 tip) {
    if (i == 8u) {
        return box(float3(0.6f, 3.3f, -0.6f), float3(0.12f, 1.4f, 0.12f), float3(0.6f));
    }

    if (i == 9u) {
        return box(float3(0.6f, 4.1f, -0.6f), float3(0.48f), tip);
    }

    if (i == 10u) {
        return box(float3(0.0f, 0.85f, -1.65f), float3(2.6f, 0.18f, 0.3f), float3(0.55f));
    }

    if (i < 13u) {
        const float x = i == 11u ? -0.55f : 0.55f;

        return box(float3(x, 1.6f, -1.44f), float3(0.35f, 0.35f, 0.08f), float3(1.0f, 0.92f, 0.6f));
    }

    return hidden();
}

Box robotBodyPart(uint i, constant Day02VizParams& p) {
    if (i < 4u) {
        return robotChassisPart(i);
    }

    if (i < 8u) {
        const float x = (i & 1u) != 0 ? 1.25f : -1.25f;
        const float z = (i & 2u) != 0 ? 0.85f : -0.85f;

        return box(float3(x, 0.5f, z), float3(0.45f, 1.0f, 1.0f), float3(0.09f, 0.09f, 0.11f));
    }

    const float3 tip = p.robot.target >= 0 ? flagColor(p.robot.target, p) : kGold;

    return robotAccessoryPart(i, tip);
}

/// The farm robot: bobs while driving, pops on reaching a waypoint flag (stretches up, swells and
/// flashes in the waypoint's color, then springs back), hops for joy in the finale.
Box robotPart(uint i, constant Day02VizParams& p) {
    Box b = robotBodyPart(i, p);
    const float driving = p.robot.target >= 0 ? abs(sin(p.robot.position * 2.0f * M_PI_F)) : 0.0f;
    const float hop =
        p.hud.finale > 0.0f ? 2.2f * abs(sin(p.hud.finale * 3.0f * M_PI_F)) * (1.0f - p.hud.finale) : 0.0f;
    const float popped = p.robot.arrived >= 0 ? p.robot.robotPop * pop(p.robot.arrivedAge) : 0.0f;
    const float3 stretch = float3(1.0f + 0.25f * popped, 1.0f + 0.45f * popped, 1.0f + 0.25f * popped);

    b.position = b.position * stretch + float3(0.0f, 0.14f * driving + hop + 0.6f * max(popped, 0.0f), 0.0f);
    b.scale *= stretch;

    if (p.robot.arrived >= 0 && (i == 0 || i == 2)) {  // body and head flash in the flag's color
        const float3 flash = mix(waypointColor(p.robot.arrived), kWhite, 0.2f);

        b.color.rgb = mix(b.color.rgb, flash, 0.7f * saturate(popped));
    }

    return b;
}

/// Burst from the flag just reached.
Box spark(uint i, constant Day02VizParams& p) {
    const float age = p.robot.arrivedAge;

    if (p.robot.arrived < 0 || age < 0.0f || age >= 1.5f) {
        return hidden();
    }

    const float scale = flagScale(p.robot.arrived, p);
    const float3 origin =
        roadPoint(float(p.robot.arrived), p) + float3(kFlagSide + 1.8f * scale, kPole * scale - 1.0f, 0.0f);
    const uint h = aoc::hash(i * 7919u + uint(p.robot.arrived));
    const float angle = float(h & 0xffffu) / 65535.0f * 2.0f * M_PI_F;
    const float lift = float((h >> 16) & 0xffu) / 255.0f;
    const float3 direction = float3(cos(angle), 0.6f + lift, sin(angle) * 0.8f);
    const float3 position = origin + direction * age * 5.0f - float3(0.0f, 4.0f * age * age, 0.0f);
    const float size = 0.5f * (1.0f - age / 1.5f);

    return box(position, float3(size), mix(kWhite, waypointColor(p.robot.arrived), saturate(age * 1.5f)),
               viewFade(float(p.robot.arrived), p));
}

/// Plus sign in the 5x7 grid.
bool plusPixel(uint col, uint row) {
    return (col == 2 && row >= 1 && row <= 5) || (row == 3);
}

/// Camera-facing voxel at text position (x, y) around `anchor`.
float3 facing(float3 anchor, float x, float y, float voxel) {
    const float3 up = float3(0.0f, cos(kPitch), -sin(kPitch));

    return anchor + (float3(1.0f, 0.0f, 0.0f) * x + up * y) * voxel;
}

/// "+d" rising from the flag just reached.
Box plusLabel(uint glyph, uint pixel, constant Day02VizParams& p) {
    const float age = p.robot.arrivedAge;

    if (p.robot.arrived < 0 || p.robot.arrivedDistance == 0 || age < 0.0f || age >= 1.8f) {
        return hidden();
    }

    const uint col = pixel % 5;
    const uint row = pixel / 5;
    const bool set = glyph == 0 ? plusPixel(col, row) : aoc::glyphPixel(uchar('0' + p.robot.arrivedDistance), col, row);

    if (!set) {
        return hidden();
    }

    const float scale = flagScale(p.robot.arrived, p);
    const float3 anchor = roadPoint(float(p.robot.arrived), p) +
                          float3(kFlagSide + 1.8f, kPole * scale + 2.5f + 3.0f * aoc::easeOutCubic(age / 1.8f), 0.0f);
    const float voxel = 0.42f * aoc::easeOutBack(saturate(age / 0.35f));
    const float x = float(glyph * 6 + col) - 5.5f;
    const float y = 3.0f - float(row);
    const float alpha = (1.0f - saturate((age - 1.2f) / 0.6f)) * viewFade(float(p.robot.arrived), p);

    return box(facing(anchor, x, y, voxel), float3(voxel * 0.92f), mix(waypointColor(p.robot.arrived), kWhite, 0.25f),
               alpha);
}

/// The distance counter above the road.
Box scoreVoxel(uint slot, uint pixel, constant Day02VizParams& p) {
    uint digits = 1;

    for (uint v = p.hud.score; v >= 10; v /= 10) {
        ++digits;
    }

    if (slot >= digits) {
        return hidden();
    }

    uint power = 1;

    for (uint i = slot + 1; i < digits; ++i) {
        power *= 10;
    }

    const uint digit = (p.hud.score / power) % 10;
    const uint col = pixel % 5;
    const uint row = pixel / 5;

    if (!aoc::glyphPixel(uchar('0' + digit), col, row)) {
        return hidden();
    }

    const float arrival = pop(p.robot.arrivedAge);
    const float milestone = pop(p.hud.milestoneAge);
    const float finale = aoc::easeOutBack(saturate(p.hud.finale / 0.3f));
    const float zoom = 1.0f + 0.22f * arrival + 0.5f * milestone + 0.25f * finale;
    float y = 3.0f - float(row);

    // Digits that changed with the last waypoint passed hop.
    if (p.hud.score > 0 && ((p.hud.score - 1) / power) % 10 != digit && p.hud.incrementAge >= 0.0f &&
        p.hud.incrementAge < 1.0f) {
        y += 1.3f * sin(M_PI_F * p.hud.incrementAge);
    }

    const float x = float(slot * 6 + col) - (float(digits * 6) - 1.0f) * 0.5f + 0.5f;
    float3 color = kWhite;

    if (p.robot.arrived >= 0) {
        color = mix(color, waypointColor(p.robot.arrived), 0.75f * saturate(1.0f - p.robot.arrivedAge));
    }

    color = mix(color, float3(1.0f), 0.6f * saturate(milestone));
    color = mix(color, kGold, saturate(p.hud.finale / 0.2f));
    const float voxel = 1.5f * zoom;

    return box(facing(kScoreAnchor, x, y, voxel), float3(voxel * 0.92f), color);
}

/// Confetti in the waypoint colors, raining down in the finale.
Box confetti(uint i, constant Day02VizParams& p) {
    if (p.hud.finale <= 0.0f || p.hud.finale >= 1.0f) {
        return hidden();
    }

    const uint h = aoc::hash(i * 2654435761u + 17u);
    const float rx = float(h & 0x3ffu) / 1023.0f;
    const float rz = float((h >> 10) & 0x3ffu) / 1023.0f;
    const float speed = 0.7f + 0.6f * float((h >> 20) & 0xffu) / 255.0f;
    const float t = p.hud.finale;
    const float3 position =
        float3((rx - 0.5f) * 60.0f + 1.5f * sin(t * 9.0f + float(i)), 34.0f - 40.0f * t * speed, -14.0f - rz * 40.0f);
    const float flip = abs(sin(t * 14.0f + float(i)));

    return box(position, float3(0.9f, 0.9f * flip + 0.1f, 0.15f), kWaypoint[i % DAY02_COLORS],
               1.0f - saturate((t - 0.8f) / 0.2f));
}

Box day02HudBox(uint i, uint sparks, uint plus, uint score, uint party, constant Day02VizParams& p) {
    if (i < plus) {
        return spark(i - sparks, p);
    }

    if (i < score) {
        return plusLabel((i - plus) / DAY02_GLYPH_PIXELS, (i - plus) % DAY02_GLYPH_PIXELS, p);
    }

    if (i < party) {
        return scoreVoxel((i - score) / DAY02_GLYPH_PIXELS, (i - score) % DAY02_GLYPH_PIXELS, p);
    }

    return confetti(i - party, p);
}

}  // namespace

[[kernel]] void day02_instances(device AoCInstance* out [[buffer(0)]], constant Day02VizParams& p [[buffer(1)]],
                                uint i [[thread_position_in_grid]]) {
    constexpr uint road = 1;
    constexpr uint flags = road + DAY02_ROAD_ELEMENTS;
    constexpr uint crops = flags + DAY02_FLAG_SLOTS * DAY02_FLAG_ELEMENTS;
    constexpr uint ring = crops + DAY02_FLAG_SLOTS * DAY02_CROPS_PER_SLOT;
    constexpr uint robot = ring + DAY02_RING;
    constexpr uint sparks = robot + DAY02_ROBOT;
    constexpr uint plus = sparks + DAY02_SPARKS;
    constexpr uint score = plus + 2 * DAY02_GLYPH_PIXELS;
    constexpr uint party = score + DAY02_SCORE_DIGITS * DAY02_GLYPH_PIXELS;

    if (i >= DAY02_INSTANCE_COUNT) {
        return;
    }

    Box b;

    if (i < road) {
        b = box(float3(0.0f, -0.15f, -120.0f), float3(500.0f, 0.2f, 500.0f), float3(0.05f, 0.09f, 0.05f));
    } else if (i < flags) {
        b = roadPiece(i - road, p);
    } else if (i < crops) {
        b = flagPiece((i - flags) / DAY02_FLAG_ELEMENTS, (i - flags) % DAY02_FLAG_ELEMENTS, p);
    } else if (i < ring) {
        b = crop((i - crops) / DAY02_CROPS_PER_SLOT, (i - crops) % DAY02_CROPS_PER_SLOT, p);
    } else if (i < robot) {
        b = ringCube(i - ring, p);
    } else if (i < sparks) {
        b = robotPart(i - robot, p);
    } else {
        b = day02HudBox(i, sparks, plus, score, party, p);
    }

    AoCInstance instance;

    instance.position = b.position;
    instance.scale = b.scale;
    instance.color = b.color;
    out[i] = instance;
}
