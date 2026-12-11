// Day 8 — Word Pass (visualization kernel)
//
// Part 1, the triangle (timeline in steps, 1 step = 1 s at the default speed; see Day08Triangle):
//   lead-in        the seed pops up, one color per letter
//   step 1, 2, ... step N's letters light up, lift off, swing round and land reversed as row N
//   trace          everything else goes dark; the password's letters trace their copies to the seed
//   answer         the seed's colors run back along the traces, and the password comes out big
// Part 2, the dive (Day08Dive):
//   lead-in        a strip of blank tiles, 100000000000000 letters in
//   hops           the block drops to the letters it was copied from, mirrored every time
//   seed           the last hop lands in the seed; from there as in part 1
#include "AoCKernels.h"
#include "Day08Types.h"

using namespace metal;

namespace {

constant float3 kInk = float3(0.97f, 0.97f, 1.0f);
constant float3 kCaption = float3(0.45f, 0.62f, 0.85f);
constant float3 kBlank = float3(0.75f, 0.82f, 0.95f);
constant float3 kNeighbor = float3(0.045f, 0.055f, 0.085f);
constant float3 kTrace = float3(1.0f, 0.95f, 0.80f);

AoCInstance box(float3 position, float3 scale, float3 color) {
    AoCInstance inst;

    inst.position = position;
    inst.scale = scale;
    inst.color = float4(color, 1.0f);
    return inst;
}

AoCInstance hidden() {
    AoCInstance inst = box(float3(0.0f), float3(0.0f), float3(0.0f));

    inst.color.a = 0.0f;
    return inst;
}

/// An evenly spread, saturated color per seed letter.
float3 seedColor(uint index, uint count) {
    const float hue = float(index) / float(max(count, 1u));
    const float3 offsets = float3(1.0f, 2.0f / 3.0f, 1.0f / 3.0f);
    const float3 pure = saturate(abs(fract(float3(hue) + offsets) * 6.0f - 3.0f) - 1.0f);

    return mix(float3(0.10f), pure, 0.90f);
}

/// A point on the way from one letter to another. Moving along the line like a cosine while swaying
/// like a sine is half a turn, so a row of letters that lands reversed swings round as one piece.
float3 pathPoint(float3 from, float3 to, float lift, float sway, float t) {
    const float angle = M_PI_F * t;
    float3 point = mix(from, to, 0.5f - 0.5f * cos(angle));

    point.y += lift * sin(angle);
    point.z += sway * sin(angle);
    return point;
}

/// A flash that starts at `at` and dies down at `rate`.
float flash(float time, float at, float rate) {
    return time < at ? 0.0f : exp(-rate * (time - at));
}

/// Whether one of the steps under way is copying the letter at `position` (step N copies N...2N-1).
float copying(uint position, const device float2* steps, constant Day08VizParams& p) {
    constexpr float kGlow = 0.55f;  // share of the flight during which the originals stay lit
    float glow = 0.0f;

    for (uint step = p.firstStep; step <= p.lastStep; ++step) {
        if (position >= step && position <= 2 * step - 1) {
            const float2 span = steps[step - 1];  // start, duration
            const float t = (p.time - span.x) / (span.y * kGlow);

            glow = max(glow, t < 0.0f ? 0.0f : saturate(4.0f * (1.0f - t)));
        }
    }

    return glow;
}

float3 tilePlateColor(const device Day08Tile& tile, bool isKnown, float traced, float highlight, float dimmed,
                      uint seedLength) {
    if (tile.meta.color == DAY08_NO_COLOR) {
        return kNeighbor;
    }

    const float3 known = 0.62f * seedColor(tile.meta.color, seedLength);
    const float3 blank = kBlank * (0.28f + 0.72f * traced);
    const float3 base = isKnown ? known : blank;

    return mix(base, isKnown ? 1.6f * known + 0.25f : kBlank, highlight) * mix(1.0f, 0.10f, dimmed);
}

AoCInstance tileGlyphBox(const device Day08Tile& tile, uint part, float3 center, float width, bool hasPlate,
                         bool isKnown, float dimmed) {
    const bool hasColor = tile.meta.color != DAY08_NO_COLOR;
    const uint column = (part - 1) % 5;
    const uint row = (part - 1) / 5;

    if ((hasPlate && !(isKnown && hasColor)) || !aoc::glyphPixel(uchar(tile.meta.character), column, row)) {
        return hidden();
    }

    const float pixel = width / 9.0f;
    const float3 offset = float3((float(column) - 2.0f) * pixel, 0.14f * width, (float(row) - 3.0f) * pixel);
    const float3 ink = hasPlate ? kInk * mix(1.0f, 0.12f, dimmed) : kCaption * mix(1.0f, 0.25f, dimmed);

    return box(center + offset, float3(pixel, 0.08f * width, pixel), ink);
}

bool tileHidden(const device Day08Tile& tile, uint part, float age) {
    const bool hasPlate = (tile.meta.flags & DAY08_PLATE) != 0;
    const bool absorbed = age >= tile.flight.duration && (tile.meta.flags & DAY08_ABSORBED) != 0;

    return age < 0.0f || (part == 0 && !hasPlate) || absorbed;
}

/// One box of a tile: the plate (0) or a pixel of its letter.
AoCInstance tileBox(const device Day08Tile& tile, uint part, const device float2* steps, constant Day08VizParams& p) {
    const float age = p.time - tile.flight.start;

    if (tileHidden(tile, part, age)) {
        return hidden();
    }

    const bool hasPlate = (tile.meta.flags & DAY08_PLATE) != 0;
    const bool isPop = (tile.meta.flags & DAY08_POPS) != 0;
    const float traveled = saturate(age / tile.flight.duration);
    float3 center = tile.flight.home.xyz;
    float width = tile.flight.home.w;

    if (isPop) {
        width *= max(aoc::easeOutBack(traveled), 0.0f);
    } else {
        center = pathPoint(tile.flight.from.xyz, tile.flight.home.xyz, tile.flight.lift, tile.flight.sway, traveled);
        width = mix(tile.flight.from.w, tile.flight.home.w, smoothstep(0.0f, 1.0f, traveled));
    }

    const bool isKnown = (tile.meta.flags & DAY08_KNOWN) != 0 || p.time >= tile.meta.revealAt;
    const float copied = tile.meta.position > 0 ? copying(tile.meta.position, steps, p) : 0.0f;
    const float landing = isPop ? 0.0f : 0.45f * flash(p.time, tile.flight.start + tile.flight.duration, 5.0f);
    const float traced = flash(p.time, tile.meta.litAt, 2.0f);
    const float answered = flash(p.time, tile.meta.revealAt, 2.5f);
    const float highlight = saturate(max(max(copied, landing), max(0.7f * traced, 0.8f * answered)));
    const bool isOnTrace = p.time >= tile.meta.litAt || (tile.meta.flags & DAY08_FINAL) != 0;
    const float dimmed = isOnTrace ? 0.0f : aoc::phase(p.time, p.dimAt, p.dimAt + 1.0f);

    center.y += 0.35f * width * copied;

    if (part == 0) {
        return box(center, float3(0.92f, 0.22f, 0.92f) * width,
                   tilePlateColor(tile, isKnown, traced, highlight, dimmed, p.seedLength));
    }

    return tileGlyphBox(tile, part, center, width, hasPlate, isKnown, dimmed);
}

/// One bead of an arc. The trace draws the arc from the copy to the original; the answer then runs
/// back along it and leaves the seed letter's color behind.
AoCInstance arcBead(const device Day08Arc& arc, uint bead, constant Day08VizParams& p) {
    constexpr float kFrontLength = 0.10f;  // share of the arc the bright front covers
    const float along = (float(bead) + 0.5f) / float(DAY08_ARC_BEADS);
    const float traced = (p.time - arc.start) / arc.duration;

    if (along > traced) {
        return hidden();
    }

    const float answered = (p.time - arc.revealStart) / (arc.revealEnd - arc.revealStart);
    const float behindAnswer = answered - (1.0f - along);
    const bool isColored = answered > 0.0f && behindAnswer >= 0.0f;
    const float traceFront = traced < 1.0f + kFrontLength ? exp(-(traced - along) / kFrontLength) : 0.0f;
    const float answerFront = isColored ? exp(-behindAnswer / kFrontLength) : 0.0f;
    const float front = max(traceFront, answerFront);
    const float3 rest = isColored ? seedColor(arc.color, p.seedLength) : 0.30f * kTrace;

    // Thick enough for the beads to touch, whatever the arc's length.
    const float halfStep = 0.5f / float(DAY08_ARC_BEADS);
    const float3 position = pathPoint(arc.from, arc.to, arc.lift, arc.sway, along);
    const float3 before = pathPoint(arc.from, arc.to, arc.lift, arc.sway, along - halfStep);
    const float3 after = pathPoint(arc.from, arc.to, arc.lift, arc.sway, along + halfStep);
    const float3 size = max(abs(after - before), float3(0.13f)) + 0.15f * front;

    return box(position, size, mix(rest, kTrace, 0.8f * front));
}

}  // namespace

/// Draws either part: all its tiles, then all its arcs.
///
/// Inputs (from `Day08Scene`):
///   tiles     [buffer(0)]  Both parts' tiles; this part's are `tileFirst ..< tileFirst + tileCount`.
///   arcs      [buffer(1)]  Both parts' arcs, likewise.
///   steps     [buffer(2)]  Start and flight time of each of part 1's extension steps.
///   instances [buffer(3)]  Boxes to draw.
///   params    [buffer(4)]  The time, and which tiles, arcs and steps to show.
///
/// GPU computation: one thread per box finds its tile or arc, and where that is right now.
///
/// Output -> the renderer (`instances`).
[[kernel]] void day08_instances(const device Day08Tile* tiles [[buffer(0)]], const device Day08Arc* arcs [[buffer(1)]],
                                const device float2* steps [[buffer(2)]], device AoCInstance* instances [[buffer(3)]],
                                constant Day08VizParams& params [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    const uint tileBoxes = params.tileCount * DAY08_TILE_BOXES;

    if (i < tileBoxes) {
        const device Day08Tile& tile = tiles[params.tileFirst + i / DAY08_TILE_BOXES];

        instances[i] = tileBox(tile, i % DAY08_TILE_BOXES, steps, params);
        return;
    }

    const uint bead = i - tileBoxes;

    if (bead < params.arcCount * DAY08_ARC_BEADS) {
        instances[i] = arcBead(arcs[params.arcFirst + bead / DAY08_ARC_BEADS], bead % DAY08_ARC_BEADS, params);
        return;
    }

    instances[i] = hidden();
}
