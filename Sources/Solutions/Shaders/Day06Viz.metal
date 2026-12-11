// Day 6 — Obscured Airfield (visualization kernel)
//
// Part 1, a jigsaw puzzle (timeline in steps, 1 step = 1 s at the default speed):
//   0 .. leadIn        the lights lie in a pile right of the board
//   piece by piece     each flies to its place on an arc: the four corners slowly, then the rest
//                      of the frame, then ring after ring inward, faster and faster
//   middleLands        the last piece, the middle, drops in; the board lights up from it outward,
//                      and its ID floats over it
// Part 2, the finished board on the coordinate plane:
//   0 .. flipStart     anchors 1, 2, 3 light up red, green, blue; their pegs drop in
//   flip               the board flips over its x axis (only if the fit needs a mirror)
//   turn               it turns flat on the table (and scales, if wired lights are further apart)
//   settle             the anchors sit under their pegs, which light up
//   reveal             the target light rises and its coordinates float over it
#include "AoCKernels.h"
#include "Day06Types.h"

using namespace metal;

namespace {

constant float3 kTable = float3(0.045f, 0.05f, 0.065f);
constant float3 kPile = float3(0.30f, 0.31f, 0.36f);
constant float3 kCopper = float3(0.85f, 0.52f, 0.22f);
constant float3 kGold = float3(1.0f, 0.82f, 0.30f);
constant float3 kLine = float3(0.26f, 0.28f, 0.33f);
constant float3 kTick = float3(0.62f, 0.64f, 0.70f);
constant float3 kAnchorColor[DAY06_ANCHORS] = {float3(1.0f, 0.28f, 0.22f), float3(0.30f, 1.0f, 0.40f),
                                               float3(0.30f, 0.55f, 1.0f)};

constant float3 kPieceSize = float3(0.66f, 0.22f, 0.66f);
constant float kPieceY = 0.11f;  // resting on the table
constant float kKnobSize = 0.26f;
constant float kLabelPixel = 0.6f;
constant float kLabelHeight = 4.0f;
constant float kTickPixel = 0.26f;
constant float kPlaneY = -0.25f;

AoCInstance box(float3 position, float3 scale, float3 color, float alpha = 1.0f) {
    AoCInstance inst;

    inst.position = position;
    inst.scale = scale;
    inst.color = float4(color, alpha);
    return inst;
}

AoCInstance hidden() {
    return box(float3(0.0f), float3(0.0f), float3(0.0f), 0.0f);
}

/// Character `k` of up to 16 packed into `text` (four per component, the first in the lowest byte).
uchar charAt(uint4 text, uint k) {
    return uchar((text[k / 4] >> (8u * (k % 4))) & 0xFFu);
}

uint textLength(uint4 text) {
    uint length = 0;

    while (length < 16 && charAt(text, length) != 0) {
        ++length;
    }

    return length;
}

/// Pixel `k` (char k / 35, pixel k % 35) of `text`, lying flat and centered on `center`, its top
/// row furthest from the camera (-z).
AoCInstance flatText(uint4 text, uint k, float3 center, float pixel, float3 color) {
    const uint length = textLength(text);
    const uint c = k / 35u;
    const uint col = k % 5u;
    const uint row = (k % 35u) / 5u;

    if (c >= length || !aoc::glyphPixel(charAt(text, c), col, row)) {
        return hidden();
    }

    const float width = float(length * 6u - 1u);
    const float x = center.x + (float(c * 6u + col) - (width - 1.0f) * 0.5f) * pixel;
    const float z = center.z + (float(row) - 3.0f) * pixel;

    return box(float3(x, center.y, z), float3(pixel * 0.9f, 0.08f, pixel * 0.9f), color);
}

/// The ring's color once placed: blue at the frame to yellow in the middle.
float3 ringColor(uint ring, constant Day06VizParams& p) {
    return aoc::heatColor(float(ring) / float(p.board.maxRing));
}

/// Part 1: when a piece lands.
float landsAt(Day06Piece piece) {
    return piece.start + piece.flight;
}

/// Part 1: the light wave running outward from the middle once it lands, peaking at `ring`.
float wave(uint ring, constant Day06VizParams& p) {
    constexpr float kRingsPerStep = 10.0f;
    const float front = (p.timeline.time - p.timeline.middleLands) * kRingsPerStep;
    const float distance = float(p.board.maxRing - ring);

    return p.timeline.time < p.timeline.middleLands ? 0.0f : exp(-0.15f * (front - distance) * (front - distance));
}

/// Part 2: a point of the board (x, z, height y) after the flip and turn so far.
float3 posed(float2 board, float height, constant Day06VizParams& p) {
    const bool isFlipped = (p.transform.flags & DAY06_TRANSFORM_FLIPPED) != 0;
    const float flip =
        isFlipped ? aoc::phase(p.timeline.time, p.timeline.flipStart, p.timeline.turnStart) * M_PI_F : 0.0f;
    const float turn = aoc::phase(p.timeline.time, p.timeline.turnStart, p.timeline.settleStart);
    const float scale = mix(1.0f, p.transform.spacing, turn);

    // Flip over the x axis: z swings up through y and comes down mirrored.
    const float3 flipped =
        float3(board.x, height * cos(flip) + board.y * sin(flip), board.y * cos(flip) - height * sin(flip));
    const float angle = p.transform.turn * turn;
    const float2 turned =
        float2(cos(angle) * flipped.x - sin(angle) * flipped.z, sin(angle) * flipped.x + cos(angle) * flipped.z);

    return float3(turned.x * scale, flipped.y, turned.y * scale);
}

AoCInstance piece(Day06Piece piece, uint light, constant Day06VizParams& p) {
    const float3 placedColor = ringColor(piece.ring, p);

    if (p.board.part == 2) {
        const float3 at = posed(piece.board, kPieceY, p);
        float3 color = placedColor * 0.3f;
        float3 size = kPieceSize;
        float lift = 0.0f;

        for (uint k = 0; k < DAY06_ANCHORS; ++k) {
            if ((piece.flags & (DAY06_ANCHOR_0 << k)) != 0) {
                const float lit = aoc::phase(p.timeline.time, 0.2f, 1.2f);
                const float clicked =
                    aoc::linear(p.timeline.time, p.timeline.settleStart, p.timeline.settleStart + 0.4f);

                color = mix(color, kAnchorColor[k], lit) + (1.0f - clicked) * clicked * 2.0f;
                size = kPieceSize * float3(1.0f + 0.4f * lit, 1.0f + 1.5f * lit, 1.0f + 0.4f * lit);
            }
        }

        if (light == p.board.target) {
            const float reveal = aoc::linear(p.timeline.time, p.timeline.revealStart, p.timeline.revealStart + 0.8f);
            const float pulse = 0.5f + 0.5f * sin((p.timeline.time - p.timeline.revealStart) * 6.0f);

            color = mix(color, mix(kGold, float3(1.0f), 0.4f * pulse), reveal);
            lift = aoc::easeOutBack(reveal);
        }

        return box(at + float3(0.0f, lift * 0.35f, 0.0f), size * float3(1.0f, 1.0f + 2.5f * lift, 1.0f), color);
    }

    const float flight = aoc::linear(p.timeline.time, piece.start, landsAt(piece));
    const float glide = smoothstep(0.0f, 1.0f, flight);
    const float3 home = float3(piece.board.x, kPieceY, piece.board.y);
    const float arc = (1.2f + 0.06f * distance(piece.pile.xz, piece.board)) * sin(M_PI_F * flight);
    float3 at = mix(piece.pile, home, glide);

    at.y += arc;

    if (flight <= 0.0f) {
        const float3 tint = aoc::idColor(light);

        return box(piece.pile, kPieceSize, mix(kPile, tint, 0.18f));
    }

    if (flight < 1.0f) {
        return box(at, kPieceSize * 1.12f, mix(kPile, placedColor, glide));
    }

    // Placed: a flash on landing, then the ring's color; the wave lights it up at the end.
    const float flash = 1.0f - aoc::linear(p.timeline.time, landsAt(piece), landsAt(piece) + 0.35f);
    float3 color = mix(placedColor * 0.8f, float3(1.0f), 0.6f * flash);

    color += wave(piece.ring, p) * 0.6f;

    if ((piece.flags & DAY06_MIDDLE) != 0) {
        const float pulse = 0.5f + 0.5f * sin((p.timeline.time - p.timeline.middleLands) * 6.0f);

        const float rise =
            aoc::easeOutBack(aoc::linear(p.timeline.time, p.timeline.middleLands, p.timeline.middleLands + 0.6f));

        color = mix(kGold, float3(1.0f), 0.5f * pulse);
        return box(at + float3(0.0f, rise * 0.35f, 0.0f), kPieceSize * float3(1.15f, 1.0f + 2.5f * rise, 1.15f), color);
    }

    return box(at, kPieceSize, color);
}

/// The tab between two wired pieces: in once both have landed.
AoCInstance knob(uint2 wire, const device Day06Piece* pieces, constant Day06VizParams& p) {
    const Day06Piece a = pieces[wire.x];
    const Day06Piece b = pieces[wire.y];
    const float2 middle = (a.board + b.board) * 0.5f;

    if (p.board.part == 2) {
        return box(posed(middle, kPieceY * 0.6f, p), float3(kKnobSize, 0.12f, kKnobSize), kCopper * 0.35f);
    }

    const float joined = max(landsAt(a), landsAt(b));
    const float grow = aoc::easeOutBack(aoc::linear(p.timeline.time, joined, joined + 0.25f));

    if (grow <= 0.0f) {
        return hidden();
    }

    const float glow = wave(min(a.ring, b.ring), p);

    return box(float3(middle.x, kPieceY * 0.6f, middle.y), float3(kKnobSize, 0.12f, kKnobSize) * grow,
               kCopper + glow * 0.5f);
}

/// Where the answer sits: part 1's middle, or part 2's target once posed.
float3 answerAt(const device Day06Piece* pieces, constant Day06VizParams& p) {
    if (p.board.part == 1) {
        const float2 board = pieces[p.board.middle].board;

        return float3(board.x, kPieceY, board.y);
    }

    return posed(pieces[p.board.target].board, kPieceY, p);
}

/// How far the answer's beacon and label are in (0: not yet).
float answerShown(constant Day06VizParams& p) {
    if (p.board.part == 1) {
        return aoc::linear(p.timeline.time, p.timeline.middleLands, p.timeline.middleLands + 0.6f);
    }

    return p.board.target < p.board.lights
               ? aoc::linear(p.timeline.time, p.timeline.revealStart, p.timeline.revealStart + 0.6f)
               : 0.0f;
}

AoCInstance board(uint k, const device Day06Piece* pieces, constant Day06VizParams& p) {
    if (k == 0) {
        const float size = 2.0f * p.board.halfSide + 1.4f;

        return p.board.part == 1 ? box(float3(0.0f, -0.1f, 0.0f), float3(size, 0.2f, size), kTable) : hidden();
    }

    const float shown = answerShown(p);

    if (shown <= 0.0f) {
        return hidden();
    }

    const float3 at = answerAt(pieces, p);
    const float height = kLabelHeight * aoc::easeOutCubic(shown);

    return box(at + float3(0.0f, height * 0.5f, 0.0f), float3(0.3f, height, 0.3f), kGold, 0.5f);
}

AoCInstance label(uint k, const device Day06Piece* pieces, constant Day06VizParams& p) {
    const float shown = answerShown(p);

    if (shown <= 0.0f) {
        return hidden();
    }

    const float3 at = answerAt(pieces, p);
    const float3 center = float3(at.x, kLabelHeight + 0.4f, at.z - 2.5f);
    const uint4 text = p.board.part == 1 ? p.labels.middleText : p.labels.targetText;
    const float pixel = kLabelPixel * aoc::easeOutBack(shown);

    return flatText(text, k, center, pixel, float3(1.0f, 0.97f, 0.88f));
}

AoCInstance peg(uint k, constant Day06VizParams& p) {
    if (p.board.part != 2 || p.board.target >= p.board.lights) {
        return hidden();
    }

    constexpr float kHeight = 2.2f;
    const float drop =
        aoc::easeOutCubic(aoc::linear(p.timeline.time, 0.1f + 0.25f * float(k), 0.9f + 0.25f * float(k)));
    const float settled = aoc::linear(p.timeline.time, p.timeline.settleStart, p.timeline.settleStart + 0.4f);
    const float2 at = p.transform.pegs[k];
    const float bottom = kPieceY + 0.9f + (1.0f - drop) * 6.0f;  // clear of the anchor piece under it

    return box(float3(at.x, bottom + kHeight * 0.5f, at.y), float3(0.4f, kHeight, 0.4f),
               kAnchorColor[k] * (0.6f + 0.6f * settled), 0.75f + 0.25f * settled);
}

AoCInstance planeLine(Day06Line line, constant Day06VizParams& p) {
    const float reach = p.board.halfSide * p.transform.spacing + 6.0f;

    if (line.alongZ != 0) {
        return box(float3(line.at, kPlaneY, 0.0f), float3(0.05f, 0.02f, 2.0f * reach), kLine);
    }

    return box(float3(0.0f, kPlaneY, line.at), float3(2.0f * reach, 0.02f, 0.05f), kLine);
}

/// A line's coordinate, past the far end (lines along z) or the left end (lines along x).
AoCInstance tick(Day06Line line, uint k, constant Day06VizParams& p) {
    const float reach = p.board.halfSide * p.transform.spacing + 6.0f;
    const float3 center =
        line.alongZ != 0 ? float3(line.at, kPlaneY, -reach - 1.2f) : float3(-reach - 2.0f, kPlaneY, line.at);

    return flatText(line.text, k, center, kTickPixel, kTick);
}

}  // namespace

/// Writes every instance of the scene (layout in Day06Types.h).
///
/// Inputs (from `Day06Scene.update`):
///   pieces    [buffer(0)]  `Day06Piece` per light: pile and board places, flight timing, ring, flags.
///   wires     [buffer(1)]  Each wire's two lights (dense indices), once.
///   lines     [buffer(2)]  Part 2's coordinate lines.
///   instances [buffer(3)]  Output.
///   params    [buffer(4)]  `Day06VizParams`: the time, the part and the part 2 pose.
namespace {

AoCInstance part2OverlayBox(uint i, uint pegs, uint planeLines, uint ticks, const device Day06Line* lines,
                            constant Day06VizParams& p) {
    if (i < planeLines) {
        return peg(i - pegs, p);
    }

    if (p.board.part != 2) {
        return hidden();
    }

    if (i < ticks) {
        const uint line = i - planeLines;

        return line < p.board.lines ? planeLine(lines[line], p) : hidden();
    }

    const uint k = i - ticks;
    const uint line = k / (DAY06_TICK_CHARS * 35u);

    return line < p.board.lines ? tick(lines[line], k % (DAY06_TICK_CHARS * 35u), p) : hidden();
}

}  // namespace

[[kernel]] void day06_instances(const device Day06Piece* pieces [[buffer(0)]], const device uint2* wires [[buffer(1)]],
                                const device Day06Line* lines [[buffer(2)]],
                                device AoCInstance* instances [[buffer(3)]], constant Day06VizParams& p [[buffer(4)]],
                                uint i [[thread_position_in_grid]]) {
    const uint knobs = p.board.lights;
    const uint boardParts = knobs + p.board.wires;
    const uint labelPixels = boardParts + DAY06_BOARD;
    const uint pegs = labelPixels + DAY06_LABEL_CHARS * 35u;
    const uint planeLines = pegs + DAY06_ANCHORS;
    const uint ticks = planeLines + DAY06_MAX_LINES;
    const uint end = ticks + DAY06_MAX_LINES * DAY06_TICK_CHARS * 35u;

    if (i >= end) {
        return;
    }

    AoCInstance out;

    if (i < knobs) {
        out = piece(pieces[i], i, p);
    } else if (i < boardParts) {
        out = knob(wires[i - knobs], pieces, p);
    } else if (i < labelPixels) {
        out = board(i - boardParts, pieces, p);
    } else if (i < pegs) {
        out = label(i - labelPixels, pieces, p);
    } else {
        out = part2OverlayBox(i, pegs, planeLines, ticks, lines, p);
    }

    instances[i] = out;
}
