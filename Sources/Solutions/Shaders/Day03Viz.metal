// Day 3 — Foggy Forest (visualization kernel)
//
// One instance buffer, three views (see Day03Types.h for the layout):
//   * main view (left)    the forest up close: voxel trees, the square being marked drawn edge by
//                         edge in beads, and a trail of the last few squares fading out
//   * minimap (right)     the whole map from above with the same squares and the main view's frame
//   * score board (top)   squares counted so far, and the size being marked
//
// The sweep marks every square, one size per step, smallest first (side in part 1, area in part
// 2); all squares of the size draw at once. Per step (`progress`):
//   0    -> kCountAt  their four edges draw on, one after another
//   kCountAt          they count: the score jumps and their corner trees pop
//   kCountAt -> 1     the close-up flies on to a square of the next size (Swift side)
// The previous size fades out meanwhile. A tree's canopy warms from green to gold with the number
// of squares found on it so far. After the last size, the finale zooms out over the whole map and
// the found trees shimmer.
#include "AoCKernels.h"
#include "Day03Types.h"

using namespace metal;

constant float kCountAt = 0.6f;      // must match Day03Scene.countAt
constant float kBeadHeight = 1.05f;  // through the middle of the canopies, so corner trees show
constant float kMiniBeadHeight = 0.6f;
constant float kScoreX = 12.0f;  // right of center, clear of the size label on the left
constant uchar kWords[2][5] = {{'s', 'i', 'd', 'e', ' '}, {'a', 'r', 'e', 'a', ' '}};

static AoCInstance box(float3 position, float3 scale, float3 color, float alpha = 1.0f) {
    AoCInstance inst;

    inst.position = position;
    inst.scale = scale;
    inst.color = float4(color, alpha);
    return inst;
}

static AoCInstance hidden() {
    return box(float3(0.0f), float3(0.0f), float3(0.0f), 0.0f);
}

/// Saturated color for hue `h` in [0, 1), softened toward white.
static float3 hueColor(float h) {
    const float3 p = abs(fract(float3(h) + float3(1.0f, 2.0f / 3.0f, 1.0f / 3.0f)) * 6.0f - 3.0f);

    return mix(saturate(p - 1.0f), float3(1.0f), 0.2f);
}

/// Size key of square `s` (side in part 1, dx^2 + dy^2 in part 2) and its color.
static uint sizeOf(int4 s, uint part) {
    return part == 1 ? uint(s.z) : uint(s.z * s.z + s.w * s.w);
}

static float3 squareColor(int4 s, uint part) {
    return hueColor(fract(float(sizeOf(s, part)) * 0.1373f + 0.08f));
}

/// Corner `c` (0-3, in drawing order) of square `s` = (x, y, dx, dy): p, p + v, p + v + w, p + w.
static float2 corner(int4 s, uint c) {
    const int2 p = s.xy;
    const int2 v = s.zw;
    const int2 w = int2(v.y, -v.x);
    const int2 corners[4] = {p, p + v, p + v + w, p + w};

    return float2(corners[c & 3u]);
}

/// Squares among the first `counted` that tree `t` is a corner of (its squares are listed in order).
static uint foundOn(uint t, uint counted, const device uint* offsets, const device uint* corners) {
    uint count = 0;

    for (uint k = offsets[t]; k < offsets[t + 1] && corners[k] < counted; ++k) {
        ++count;
    }

    return count;
}

static float3 canopyColor(uint found, float finale, float time, uint t) {
    if (found == 0) {
        return float3(0.07f, 0.24f, 0.10f);
    }

    float3 color = mix(float3(0.24f, 0.62f, 0.22f), float3(1.0f, 0.76f, 0.20f), saturate(float(found - 1) / 5.0f));

    color *= 1.0f + 0.35f * finale * (0.5f + 0.5f * sin(time * 5.0f + float(aoc::hash(t) & 63u) * 0.1f));
    return color;
}

/// How much a corner tree of a square of the current size pops (0 when it isn't one or isn't popping).
static float cornerPop(uint t, const device uint* offsets, const device uint* corners, constant Day03VizParams& p) {
    if ((p.sweep.flags & DAY03_SWEEP_DRAWING) == 0 || p.sweep.progress < kCountAt) {
        return 0.0f;
    }

    bool corner = false;

    for (uint k = offsets[t]; k < offsets[t + 1] && corners[k] < p.sweep.groupEnd; ++k) {
        corner = corner || corners[k] >= p.sweep.groupStart;
    }

    if (!corner) {
        return 0.0f;
    }

    const float a = aoc::linear(p.sweep.progress, kCountAt, 1.0f);

    return sin(a * M_PI_F) * (1.0f - 0.5f * a);
}

/// Bead `b`: slot `b / (4 DAY03_BEADS)` is a square of the previous size (fading out) or of the
/// current one (drawing on).
static AoCInstance bead(uint b, bool minimap, const device int4* squares, constant Day03VizParams& p) {
    const uint index = p.sweep.previousStart + b / (4u * DAY03_BEADS);
    const uint edge = (b / DAY03_BEADS) % 4u;
    const float along = (float(b % DAY03_BEADS) + 0.5f) / float(DAY03_BEADS);

    if (index >= p.sweep.groupEnd) {
        return hidden();
    }

    const int4 s = squares[index];
    float alpha = 1.0f;
    float size = minimap ? 1.3f : 0.34f;
    float3 color = squareColor(s, p.hud.part);
    const bool drawing = (p.sweep.flags & DAY03_SWEEP_DRAWING) != 0;

    if (index >= p.sweep.groupStart && drawing) {
        // Edges draw on one after another until kCountAt, then the squares glow as they count.
        if (float(edge) + along > aoc::linear(p.sweep.progress, 0.0f, kCountAt) * 4.0f) {
            return hidden();
        }

        const float glow = aoc::phase(p.sweep.progress, kCountAt, kCountAt + 0.1f) *
                           (1.0f - aoc::linear(p.sweep.progress, kCountAt, 1.0f));

        color = mix(color, float3(1.0f), 0.5f * glow);
        size *= 1.0f + 0.35f * glow;
    } else {
        // The size before fades out over this step (the last one over the finale's first half).
        const float age = drawing ? p.sweep.progress : saturate(p.sweep.finale * 2.0f);

        alpha = 0.85f * (1.0f - age);

        if (alpha <= 0.01f) {
            return hidden();
        }

        size *= 0.85f;
    }

    const float2 from = corner(s, edge);
    const float2 to = corner(s, edge + 1u);
    const float2 at = mix(from, to, along);
    const float height = minimap ? kMiniBeadHeight : kBeadHeight;

    return box(float3(at.x, height, at.y), float3(size, minimap ? 0.3f : size, size), color, alpha);
}

static AoCInstance ground(constant Day03VizParams& p, float3 color) {
    const float2 size = float2(float(p.map.width), float(p.map.height));

    return box(float3(size.x * 0.5f - 0.5f, -0.1f, size.y * 0.5f - 0.5f), float3(size.x + 2.0f, 0.2f, size.y + 2.0f),
               color);
}

static uint digitCount(uint value) {
    uint digits = 1;

    for (; value >= 10u; value /= 10u) {
        ++digits;
    }

    return digits;
}

/// Digit `index` (0 = leftmost) of `value`, which has `digits` digits.
static uint digitAt(uint value, uint index, uint digits) {
    for (uint i = index + 1; i < digits; ++i) {
        value /= 10u;
    }

    return value % 10u;
}

/// Pixel `pixel` of the score's digit `slot`, centered at `kScoreX` on the board.
static AoCInstance scorePixel(uint slot, uint pixel, constant Day03VizParams& p) {
    const uint digits = digitCount(p.hud.score);
    const uint col = pixel % 5u;
    const uint row = pixel / 5u;

    if (slot >= digits || !aoc::glyphPixel(uchar('0' + digitAt(p.hud.score, slot, digits)), col, row)) {
        return hidden();
    }

    const float settle = saturate(1.0f - p.hud.scoreAge);
    const float pop =
        p.hud.scorePop * settle * settle * 0.22f + p.sweep.finale * 0.12f * (0.5f + 0.5f * sin(p.hud.time * 6.0f));
    const float pixelSize = 1.0f + pop;
    const float x = kScoreX + (float(slot * 6u + col) - (float(digits * 6u) - 1.0f) * 0.5f + 0.5f) * pixelSize;
    const float y = (3.0f - float(row)) * pixelSize;
    const float3 color = mix(float3(1.0f, 0.80f, 0.28f), float3(1.0f), saturate(0.6f * pop / 0.22f));

    return box(float3(x, y, 0.0f), float3(pixelSize * 0.92f, pixelSize * 0.92f, 0.6f), color);
}

/// Pixel `pixel` of character `index` of the size label ("side 12" / "area 13"), left-aligned.
static AoCInstance labelPixel(uint index, uint pixel, constant Day03VizParams& p) {
    if ((p.sweep.flags & DAY03_SWEEP_DRAWING) == 0) {
        return hidden();
    }

    const uint digits = digitCount(p.sweep.size);
    uchar c = ' ';

    if (index < 5u) {
        c = kWords[p.hud.part == 1 ? 0 : 1][index];
    } else if (index - 5u < digits) {
        c = uchar('0' + digitAt(p.sweep.size, index - 5u, digits));
    }

    const uint col = pixel % 5u;
    const uint row = pixel / 5u;

    if (!aoc::glyphPixel(c, col, row)) {
        return hidden();
    }

    const float flash = saturate(1.0f - p.sweep.sizeAge);
    const float pixelSize = 0.6f * (1.0f + 0.2f * flash * flash);
    const float x = -56.0f + float(index * 6u + col) * pixelSize;
    const float y = (3.0f - float(row)) * pixelSize;

    return box(float3(x, y, 0.0f), float3(pixelSize * 0.9f, pixelSize * 0.9f, 0.4f),
               mix(float3(0.62f, 0.74f, 0.80f), float3(1.0f, 0.92f, 0.55f), flash));
}

static AoCInstance mainViewBox(uint i, uint t, const device int2* trees, const device int4* squares,
                               const device uint* offsets, const device uint* corners, constant Day03VizParams& p) {
    if (i == 0) {
        return ground(p, float3(0.15f, 0.12f, 0.08f));
    }

    if (i >= 1u + 2u * t) {
        return bead(i - 1u - 2u * t, false, squares, p);
    }

    const uint tree = (i - 1u) / 2u;
    const int2 at = trees[tree];

    if ((i - 1u) % 2u == 0u) {
        return box(float3(float(at.x), 0.3f, float(at.y)), float3(0.22f, 0.6f, 0.22f), float3(0.33f, 0.22f, 0.12f));
    }

    const float pop = cornerPop(tree, offsets, corners, p);
    const uint found = foundOn(tree, p.hud.score, offsets, corners);
    const float3 color = mix(canopyColor(found, p.sweep.finale, p.hud.time, tree), float3(1.0f), 0.6f * pop);
    const float height = 0.9f * (1.0f + 0.6f * pop);

    return box(float3(float(at.x), 0.6f + height * 0.5f, float(at.y)),
               float3(0.8f, height, 0.8f) * float3(1.0f + 0.25f * pop, 1.0f, 1.0f + 0.25f * pop), color);
}

static AoCInstance minimapFrameBox(uint side, constant Day03VizParams& p) {
    const float2 limit = float2(float(p.map.width), float(p.map.height)) - 0.5f;
    const float2 lo = clamp(p.view.center - p.view.halfSize, float2(-0.5f), limit);
    const float2 hi = clamp(p.view.center + p.view.halfSize, float2(-0.5f), limit);
    const float2 c = (lo + hi) * 0.5f;
    const float2 h = (hi - lo) * 0.5f;
    const float thick = 0.7f;
    const float3 color = float3(0.95f, 0.97f, 1.0f);

    if (side < 2u) {
        return box(float3(c.x, 1.0f, c.y + (side == 0u ? -h.y : h.y)), float3(2.0f * h.x + thick, 0.3f, thick), color,
                   0.8f);
    }

    return box(float3(c.x + (side == 2u ? -h.x : h.x), 1.0f, c.y), float3(thick, 0.3f, 2.0f * h.y + thick), color,
               0.8f);
}

static AoCInstance minimapBox(uint j, uint t, uint beads, const device int2* trees, const device int4* squares,
                              const device uint* offsets, const device uint* corners, constant Day03VizParams& p) {
    if (j == 0) {
        return ground(p, float3(0.10f, 0.09f, 0.07f));
    }

    if (j < 1u + t) {
        const uint tree = j - 1u;
        const int2 at = trees[tree];
        const uint found = foundOn(tree, p.hud.score, offsets, corners);
        const float3 color =
            found == 0 ? float3(0.10f, 0.34f, 0.14f) : canopyColor(found, p.sweep.finale, p.hud.time, tree);

        return box(float3(float(at.x), 0.15f, float(at.y)), float3(0.95f, 0.3f, 0.95f), color);
    }

    if (j < 1u + t + beads) {
        return bead(j - 1u - t, true, squares, p);
    }

    return p.sweep.finale <= 0.0f ? minimapFrameBox(j - 1u - t - beads, p) : hidden();
}

[[kernel]] void day03_instances(const device int2* trees [[buffer(0)]], const device int4* squares [[buffer(1)]],
                                const device uint* offsets [[buffer(2)]], const device uint* corners [[buffer(3)]],
                                device AoCInstance* out [[buffer(4)]], constant Day03VizParams& p [[buffer(5)]],
                                uint i [[thread_position_in_grid]]) {
    const uint t = p.map.treeCount;
    const uint beads = p.map.beadSquares * 4u * DAY03_BEADS;
    const uint mainCount = 1u + 2u * t + beads;
    const uint miniCount = 1u + t + beads + 4u;

    if (i >= mainCount + miniCount + DAY03_BOARD_COUNT) {
        return;
    }

    if (i < mainCount) {
        out[i] = mainViewBox(i, t, trees, squares, offsets, corners, p);
    } else if (i < mainCount + miniCount) {
        out[i] = minimapBox(i - mainCount, t, beads, trees, squares, offsets, corners, p);
    } else {
        const uint j = i - mainCount - miniCount;
        const uint scorePixels = DAY03_SCORE_DIGITS * DAY03_GLYPH_PIXELS;

        out[i] = j < scorePixels
                     ? scorePixel(j / DAY03_GLYPH_PIXELS, j % DAY03_GLYPH_PIXELS, p)
                     : labelPixel((j - scorePixels) / DAY03_GLYPH_PIXELS, (j - scorePixels) % DAY03_GLYPH_PIXELS, p);
    }
}
