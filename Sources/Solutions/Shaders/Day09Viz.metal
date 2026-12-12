// Day 9 — Peaceful Parlor (visualization kernel)
//
// A 3D soft-serve machine mainboard:
//   * Midnight-emerald PCB with gold silkscreen rim and varied 3D components (IC chips with pins,
//     tall capacitors, copper inductors with pulsing status LEDs) for `#` obstructions.
//   * Part 1: damaged cells hover as 3D cyan uncertainty holograms whose height shrinks as candidate
//     shapes are ruled out (6 -> 4 -> 2 -> 1), slamming onto the PCB in glowing heat-map solder
//     waves (white-hot -> gold -> amber -> copper). At the finale, solved traces dim so the
//     still-undecided cyan cracks glow across the board and the 3D answer plate pops up.
//   * Part 2: every connected path component wears its own vivid rainbow hue. During hero-cut
//     close-ups, the board dims while the threatening snake lifts into 3D, a pulsing crimson
//     short-circuit arc bridges its open ends, and snaps in a spark burst. After the rainbow mosaic
//     fuses into one loop, glowing comets sweep it into a flowing rainbow Hamiltonian ribbon.
#include "AoCKernels.h"
#include "Day09Types.h"

using namespace metal;

namespace {

constant uchar kConnects[4] = {DAY09_CONNECTS_UP, DAY09_CONNECTS_RIGHT, DAY09_CONNECTS_DOWN, DAY09_CONNECTS_LEFT};

constant float3 kBoard = float3(0.008f, 0.038f, 0.024f);
constant float3 kBoardRim = float3(0.55f, 0.40f, 0.14f);
constant float3 kChipBody = float3(0.025f, 0.027f, 0.036f);
constant float3 kSilverPin = float3(0.58f, 0.62f, 0.68f);
constant float3 kCapBody = float3(0.04f, 0.05f, 0.075f);
constant float3 kCapTop = float3(0.68f, 0.72f, 0.78f);
constant float3 kGhost = float3(0.22f, 0.78f, 1.00f);
constant float3 kGold = float3(1.05f, 0.78f, 0.22f);
constant float3 kCopper = float3(0.52f, 0.16f, 0.06f);
constant float3 kAmber = float3(1.15f, 0.42f, 0.06f);
constant float3 kHot = float3(1.65f, 1.50f, 1.15f);
constant float3 kCrimson = float3(1.35f, 0.06f, 0.05f);
constant float3 kLabelPlate = float3(0.032f, 0.038f, 0.052f);
constant float3 kLabelInk = float3(1.0f, 0.96f, 0.86f);

AoCInstance box(float3 position, float3 scale, float4 color) {
    AoCInstance inst;

    inst.position = position;
    inst.scale = scale;
    inst.color = color;
    return inst;
}

AoCInstance hidden() {
    return box(float3(0.0f), float3(0.0f), float4(0.0f));
}

float random01(uint seed) {
    return float(aoc::hash(seed) >> 8) / float(1 << 24);
}

bool isSettled(uchar cell) {
    return popcount(uint(cell & DAY09_SHAPES)) == 1;
}

float weight(uchar cell, uint side) {
    const uint shapes = popcount(uint(cell & DAY09_SHAPES));

    if (side >= 4) {
        return shapes > 0 ? 1.0f : 0.0f;
    }

    return shapes > 0 ? float(popcount(uint(cell & kConnects[side]))) / float(shapes) : 0.0f;
}

/// Vivid saturated hue in linear RGB for rainbow components and the Hamiltonian ribbon.
float3 hueColor(float hue, float sat = 0.88f, float brightness = 0.85f) {
    const float3 offsets = float3(1.0f, 2.0f / 3.0f, 1.0f / 3.0f);
    const float3 pure = saturate(abs(fract(float3(hue) + offsets) * 6.0f - 3.0f) - 1.0f);
    const float3 rgb = mix(float3(0.20f), pure, sat);

    // Slight gamma shaping so linear RGB reads rich and saturated rather than pastel.
    return pow(rgb, float3(1.35f)) * brightness;
}

/// Stable, well-separated rainbow hue for a connected component root.
float3 pathColor(uint root) {
    if (root == 0xFFFFFFFFu) {
        return kGhost;
    }

    const float hue = fract(float(aoc::hash(root * 2654435761u + 17u) >> 8) / float(1 << 24));

    return hueColor(hue, 0.90f, 0.95f);
}

float2 cellWorld(uint cell, constant Day09VizParams& p) {
    const float2 boardSize = float2(p.board.width, p.board.height);

    return float2(cell % p.board.width, cell / p.board.width) + 0.5f - 0.5f * boardSize;
}

AoCInstance pcbChip(uint piece, float2 tile, float dim) {
    if (piece == 0u) {
        return box(float3(tile.x, 0.22f, tile.y), float3(0.76f, 0.44f, 0.76f), float4(kChipBody * dim, 1.0f));
    }

    const float2 dirs[4] = {float2(0.0f, -1.0f), float2(1.0f, 0.0f), float2(0.0f, 1.0f), float2(-1.0f, 0.0f)};
    const float2 dir = dirs[piece - 1u];
    const float2 pos = tile + dir * 0.42f;
    const float2 ext = abs(dir) * 0.12f + (1.0f - abs(dir)) * 0.52f;

    return box(float3(pos.x, 0.08f, pos.y), float3(ext.x, 0.10f, ext.y), float4(kSilverPin * dim, 1.0f));
}

AoCInstance pcbCapacitor(uint cell, uint piece, float2 tile, float dim) {
    const float tall = 0.68f + 0.28f * random01(cell + 131u);

    if (piece == 0u) {
        return box(float3(tile.x, 0.5f * tall, tile.y), float3(0.58f, tall, 0.58f), float4(kCapBody * dim, 1.0f));
    }

    if (piece == 1u) {
        return box(float3(tile.x, tall + 0.03f, tile.y), float3(0.52f, 0.07f, 0.52f), float4(kCapTop * dim, 1.0f));
    }

    if (piece == 2u) {
        const float3 band = (cell & 1u) != 0 ? float3(0.08f, 0.55f, 0.65f) : float3(0.65f, 0.35f, 0.08f);

        return box(float3(tile.x, tall * 0.72f, tile.y), float3(0.61f, 0.11f, 0.61f), float4(band * dim, 1.0f));
    }

    return hidden();
}

AoCInstance pcbInductor(uint cell, uint piece, float2 tile, float dim, float time) {
    if (piece == 0u) {
        return box(float3(tile.x, 0.14f, tile.y), float3(0.74f, 0.28f, 0.74f), float4(kChipBody * dim, 1.0f));
    }

    if (piece == 1u) {
        return box(float3(tile.x, 0.36f, tile.y), float3(0.46f, 0.34f, 0.46f), float4(kCopper * 1.1f * dim, 1.0f));
    }

    if (piece == 2u) {
        const float blink = 0.45f + 0.55f * sin(time * 3.5f + 6.28f * random01(cell));
        const float3 led = (cell & 2u) != 0 ? float3(0.10f, 1.05f, 0.45f) : float3(1.10f, 0.65f, 0.10f);

        return box(float3(tile.x, 0.58f, tile.y), float3(0.16f, 0.10f, 0.16f), float4(led * blink * dim, 1.0f));
    }

    return hidden();
}

/// Varied 3D PCB component for an obstruction cell using its 5 allocated boxes.
AoCInstance pcbComponent(uint cell, uint piece, float2 tile, float dimFactor, constant Day09VizParams& p) {
    const uint kind = aoc::hash(cell * 7919u + 31u) % 10u;
    const float dim = mix(1.0f, 0.22f, dimFactor);

    if (kind < 5u) {
        return pcbChip(piece, tile, dim);
    }

    if (kind < 8u) {
        return pcbCapacitor(cell, piece, tile, dim);
    }

    return pcbInductor(cell, piece, tile, dim, p.playback.time);
}

/// Main PCB slab (0) and 4 thin gold silkscreen border rims (1..4).
AoCInstance boardBox(uint k, constant Day09VizParams& p) {
    constexpr float kBoardDepth = 0.26f;
    const float2 size = float2(p.board.width, p.board.height);
    const float rim = 0.24f;

    if (k == 0u) {
        return box(float3(0.0f, -0.5f * kBoardDepth, 0.0f), float3(size.x + 1.4f, kBoardDepth, size.y + 1.4f),
                   float4(kBoard, 1.0f));
    }

    if (k == 1u || k == 2u) {
        const float z = (k == 1u ? -0.5f : 0.5f) * (size.y + 0.9f);

        return box(float3(0.0f, 0.02f, z), float3(size.x + 1.1f, 0.05f, rim), float4(kBoardRim, 1.0f));
    }

    const float x = (k == 3u ? -0.5f : 0.5f) * (size.x + 0.9f);

    return box(float3(x, 0.02f, 0.0f), float3(rim, 0.05f, size.y + 1.1f), float4(kBoardRim, 1.0f));
}

/// Part 2 finale: leading comet illuminates the Hamiltonian rainbow ribbon; 5 extra comets orbit.
/// Returns (illuminated [0 or 1], cometHeat [0..1]).
float2 loopRunState(uint place, constant Day09VizParams& p) {
    if (p.board.loopLength == 0u || p.playback.time < p.playback.pulseStart) {
        return float2(0.0f);
    }

    const float elapsed = p.playback.time - p.playback.pulseStart;
    const float headFrac = elapsed / max(p.playback.pulseSteps, 0.1f);
    const float placeFrac = float(place) / float(p.board.loopLength);
    const bool lit = headFrac >= placeFrac;
    float heat = 0.0f;

    if (headFrac <= 1.05f) {
        const float behind = headFrac - placeFrac;

        if (behind >= 0.0f) {
            heat = max(heat, exp(-behind / 0.009f));
        }
    }

    // Once the ribbon is sweeping or complete, 6 bright comets race around the closed loop.
    if (lit) {
        constexpr uint kComets = 6u;
        const float orbit = fract(headFrac * 1.15f);

        for (uint c = 0u; c < kComets; ++c) {
            const float cometPos = fract(orbit - float(c) / float(kComets));
            const float dist = fract(cometPos - placeFrac);

            heat = max(heat, exp(-dist / 0.008f));
        }
    }

    return float2(lit ? 1.0f : 0.0f, heat);
}

/// Pulsing crimson 3D short-circuit danger arc over the active hero cut.
AoCInstance heroArcBead(uint bead, constant Day09VizParams& p) {
    if (p.board.part != 2u || p.hero.arc <= 0.001f || p.hero.cellA == 0xFFFFFFFFu || p.hero.cellB == 0xFFFFFFFFu) {
        return hidden();
    }

    const float2 a = cellWorld(p.hero.cellA, p);
    const float2 b = cellWorld(p.hero.cellB, p);
    const float along = (float(bead) + 0.5f) / float(DAY09_ARC_BEADS);
    const float angle = M_PI_F * along;
    const float2 xz = mix(a, b, along);
    const float lift = 0.65f + 1.35f * sin(angle);
    const float pulse = 0.5f + 0.5f * sin(p.playback.time * 18.0f - along * 6.0f);
    const float size = (0.12f + 0.07f * pulse) * p.hero.arc;
    const float3 color = mix(kCrimson, kHot, 0.35f * pulse);

    return box(float3(xz.x, lift, xz.y), float3(size), float4(color, p.hero.arc));
}

/// 3D spark bursts: dramatic crimson explosion on hero snips, plus board-wide cut flashes.
AoCInstance sparkBox(uint k, const device Day09Cut* cuts, constant Day09VizParams& p) {
    if (p.board.part != 2u) {
        return hidden();
    }

    // Hero cut snip: all 64 sparks erupt from the snipped join midpoint.
    if (p.hero.cellA != 0xFFFFFFFFu && p.hero.snipAge >= 0.0f && p.hero.snipAge < 1.35f) {
        const float flight = p.hero.snipAge / 1.35f;
        const float2 mid = 0.5f * (cellWorld(p.hero.cellA, p) + cellWorld(p.hero.cellB, p));
        const float angle = 6.28318f * random01(k * 73u + 11u);
        const float speed = 1.6f + 4.2f * random01(k * 197u + 5u);
        const float peak = 1.8f + 3.4f * random01(k * 313u + 19u);
        const float2 xz = mid + float2(cos(angle), sin(angle)) * speed * flight;
        const float y = 0.7f + peak * 4.0f * flight * (1.0f - flight);
        const float size = (0.20f + 0.14f * random01(k + 503u)) * (1.0f - flight);
        const float3 color = mix(kHot, kCrimson, saturate(flight * 1.4f));

        return box(float3(xz.x, max(y, 0.08f), xz.y), float3(size), float4(color, 1.0f - flight));
    }

    // Board-wide rounds: each spark slot lights up on cuts firing around `p.playback.time`.
    if (p.board.cutCount == 0u || p.playback.time >= p.playback.pulseStart) {
        return hidden();
    }

    // Pick a cut assigned to this spark lane that is currently active.
    for (uint idx = k; idx < p.board.cutCount; idx += DAY09_SPARKS) {
        const Day09Cut cut = cuts[idx];
        const float age = p.playback.time - cut.cutTime;

        if (age >= 0.0f && age < 0.75f) {
            const float flight = age / 0.75f;
            const float2 mid = 0.5f * (cellWorld(cut.cellA, p) + cellWorld(cut.cellB, p));
            const float y = 0.4f + 2.8f * flight * (1.0f - flight);
            const float size = (0.45f + 0.35f * (1.0f - flight)) * max(float(p.board.width) / 90.0f, 0.45f);
            const float3 color = mix(kHot, kCrimson, flight);

            return box(float3(mid.x, y, mid.y), float3(size), float4(color, 1.0f - flight));
        }
    }

    return hidden();
}

uint labelLength(constant Day09VizParams& p) {
    uint length = 0u;

    while (length < DAY09_LABEL_CHARS && ((p.label.text[length / 4u] >> (8u * (length % 4u))) & 0xFFu) != 0u) {
        ++length;
    }

    return length;
}

AoCInstance labelBox(uint k, constant Day09VizParams& p) {
    const float shown = saturate((p.playback.time - p.label.start) / 0.55f);
    const uint length = labelLength(p);

    if (shown <= 0.0f || length == 0u) {
        return hidden();
    }

    const float pixel = p.label.scale * aoc::easeOutBack(shown);
    const float3 center = float3(0.0f, 1.4f * p.label.scale + 0.5f, p.label.z);

    if (k == 0u) {
        const float3 size =
            float3((float(length) * 6.0f + 3.0f) * p.label.scale, 0.25f * p.label.scale + 0.1f, 10.5f * p.label.scale);
        const float stretch = 1.08f * saturate(2.5f * shown) - 0.08f * shown;

        return box(center - float3(0.0f, 0.35f * p.label.scale + 0.12f, 0.0f), size * float3(stretch, 1.0f, 1.0f),
                   float4(kLabelPlate, 0.96f));
    }

    const uint pixelIndex = k - 1u;
    const uint c = pixelIndex / 35u;
    const uint col = pixelIndex % 5u;
    const uint row = (pixelIndex % 35u) / 5u;

    if (c >= length) {
        return hidden();
    }

    const uchar ch = uchar((p.label.text[c / 4u] >> (8u * (c % 4u))) & 0xFFu);

    if (!aoc::glyphPixel(ch, col, row)) {
        return hidden();
    }

    const float totalW = float(length * 6u - 1u);
    const float3 offset = float3(float(c * 6u + col) - (totalW - 1.0f) * 0.5f, 0.0f, float(row) - 3.0f);

    return box(center + offset * pixel, float3(pixel * 0.92f, 0.35f * pixel + 0.08f, pixel * 0.92f),
               float4(kLabelInk, 1.0f));
}

struct TraceStyle {
    float3 color;
    float lift;
    float dim;
    float widthBoost;
};

TraceStyle stylePart1Trace(uint cell, uchar printed, uchar after, float uncertainty, const device float* settledTimes,
                           constant Day09VizParams& p) {
    TraceStyle s = {kCopper, 0.0f, 1.0f, 1.0f};
    const float age = p.playback.time - settledTimes[cell];

    if (popcount(uint(printed)) == 1) {
        s.color = kGold;
        s.dim = mix(1.0f, 0.32f, p.playback.part1Dim);
    } else if (isSettled(after) && age >= 0.0f) {
        const float heat = exp(-0.30f * age);
        const float3 warm = mix(kCopper, kAmber, smoothstep(0.0f, 0.42f, heat));

        s.color = mix(warm, kHot, smoothstep(0.42f, 1.0f, heat));
        s.lift = 0.65f * exp(-1.4f * age);
        s.widthBoost = 1.0f + 0.45f * exp(-1.8f * age);
        s.dim = mix(1.0f, 0.22f, p.playback.part1Dim);
    } else {
        const float shimmer = 0.85f + 0.15f * sin(p.playback.time * 4.5f + 6.28f * random01(cell));

        s.color = kGhost * (1.0f + 1.15f * p.playback.part1Dim * shimmer);
        s.lift = (0.18f + 0.75f * uncertainty) + 0.18f * p.playback.part1Dim * shimmer;
        s.widthBoost = 1.0f + 0.35f * p.playback.part1Dim;
    }

    return s;
}

void applyHeroSpotlight(uint cell, uint previousPath, uint nextPath, constant Day09VizParams& p, thread TraceStyle& s) {
    if (p.hero.focus <= 0.001f || p.hero.pathRoot == 0xFFFFFFFFu) {
        return;
    }

    if (previousPath == p.hero.pathRoot || nextPath == p.hero.pathRoot) {
        s.lift += 0.55f * p.hero.focus;
        s.widthBoost = 1.0f + 0.28f * p.hero.focus;
        const bool isEndpoint = cell == p.hero.cellA || cell == p.hero.cellB;

        if (isEndpoint && p.hero.arc > 0.0f) {
            const float warn = 0.5f + 0.5f * sin(p.playback.time * 18.0f);

            s.color = mix(s.color, kCrimson, 0.65f * warn * p.hero.arc);
        }
    } else {
        s.dim = mix(1.0f, 0.14f, p.hero.focus);
    }
}

void applyLoopFinale(uint cell, const device uint* order, constant Day09VizParams& p, thread TraceStyle& s) {
    if (p.board.loopLength == 0u || p.playback.time < p.playback.pulseStart) {
        return;
    }

    const uint place = order[cell];
    const float2 ham = loopRunState(place, p);
    const float loopHue = fract(float(place) / float(p.board.loopLength));
    const float3 ribbon = hueColor(loopHue, 0.92f, 1.05f);
    const float wave = 0.16f * sin(loopHue * 18.8495f - p.playback.time * 3.0f);

    if (ham.x > 0.0f) {
        s.color = mix(ribbon, kHot, 0.85f * ham.y);
        s.lift = max(s.lift, 0.10f + 0.12f * (0.5f + 0.5f * wave) + 0.55f * ham.y);
        s.widthBoost = 1.15f + 0.45f * ham.y;
        s.dim = 1.0f;
    } else {
        s.dim = min(s.dim, 0.20f);
    }
}

TraceStyle stylePart2Trace(uint cell, uint cellCount, uint prevIdx, uint nextIdx, float blend, float solid,
                           float uncertainty, const device uint* pathRoots, const device uint* order,
                           constant Day09VizParams& p) {
    const uint previousPath = pathRoots[prevIdx * cellCount + cell];
    const uint nextPath = pathRoots[nextIdx * cellCount + cell];
    TraceStyle s = {mix(pathColor(previousPath), pathColor(nextPath), blend), 0.55f * uncertainty * (1.0f - solid),
                    1.0f, 1.0f};

    if (previousPath != nextPath && blend > 0.0f) {
        const float mergeFlash = sin(M_PI_F * blend);

        s.color = mix(s.color, kHot, 0.55f * mergeFlash);
        s.lift += 0.25f * mergeFlash;
    }

    applyHeroSpotlight(cell, previousPath, nextPath, p, s);
    applyLoopFinale(cell, order, p, s);
    return s;
}

AoCInstance overlayBox(uint i, uint boardStart, uint arcStart, uint sparkStart, uint labelStart, uint labelEnd,
                       const device Day09Cut* cuts, constant Day09VizParams& p) {
    if (i < arcStart) {
        return boardBox(i - boardStart, p);
    }

    if (i < sparkStart) {
        return heroArcBead(i - arcStart, p);
    }

    if (i < labelStart) {
        return sparkBox(i - sparkStart, cuts, p);
    }

    return i < labelEnd ? labelBox(i - labelStart, p) : hidden();
}

AoCInstance traceGeometry(uint piece, uint side, float2 tile, float share, float solid, TraceStyle s,
                          constant Day09VizParams& p) {
    const float3 finalColor =
        (p.board.part == 1u ? mix(kGhost, s.color, max(solid, p.playback.part1Dim * 0.5f)) : s.color) * s.dim;
    const float alpha = mix(0.22f + 0.58f * share, 1.0f, solid) * saturate(share / 0.22f);
    const float traceH = mix(0.06f, 0.15f, solid);
    const float traceW = 0.32f * mix(mix(0.62f, 1.0f, share), 1.0f, solid) * s.widthBoost;
    const float y = 0.5f * traceH + s.lift;

    if (piece == 0u) {
        return box(float3(tile.x, y, tile.y), float3(traceW, traceH, traceW), float4(finalColor, alpha));
    }

    const float2 directions[4] = {float2(0.0f, -1.0f), float2(1.0f, 0.0f), float2(0.0f, 1.0f), float2(-1.0f, 0.0f)};
    const float2 direction = directions[side];
    const float length = max(0.5f - 0.5f * traceW, 0.05f);
    const float2 center = tile + direction * (0.5f * traceW + 0.5f * length);
    const float2 extent = abs(direction) * length + (1.0f - abs(direction)) * traceW;

    return box(float3(center.x, y, center.y), float3(extent.x, traceH, extent.y), float4(finalColor, alpha));
}

}  // namespace

[[kernel]] void day09_instances(const device uchar* board [[buffer(0)]], const device uchar* frames [[buffer(1)]],
                                const device float* settledTimes [[buffer(2)]],
                                const device uint* pathRoots [[buffer(3)]], const device uint* order [[buffer(4)]],
                                const device Day09Cut* cuts [[buffer(5)]], device AoCInstance* out [[buffer(6)]],
                                constant Day09VizParams& params [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    const uint cellCount = params.board.width * params.board.height;
    const uint boardStart = cellCount * DAY09_CELL_BOXES;
    const uint arcStart = boardStart + DAY09_BOARD_BOXES;
    const uint sparkStart = arcStart + DAY09_ARC_BEADS;
    const uint labelStart = sparkStart + DAY09_SPARKS;
    const uint labelEnd = labelStart + 1u + DAY09_LABEL_CHARS * 35u;

    if (i >= boardStart) {
        out[i] = overlayBox(i, boardStart, arcStart, sparkStart, labelStart, labelEnd, cuts, params);
        return;
    }

    const uint cell = i / DAY09_CELL_BOXES;
    const uint piece = i % DAY09_CELL_BOXES;
    const float2 tile = cellWorld(cell, params);
    const uchar printed = board[cell];

    if ((printed & DAY09_OBSTRUCTION) != 0) {
        const float obsDim =
            params.board.part == 2u ? max(params.hero.focus * 0.7f, 0.0f) : params.playback.part1Dim * 0.35f;

        out[i] = pcbComponent(cell, piece, tile, obsDim, params);
        return;
    }

    const uint side = piece == 0u ? 4u : piece - 1u;
    const uint prevIdx = min(uint(floor(params.playback.framePos)), params.board.lastFrame);
    const uint nextIdx = min(prevIdx + 1u, params.board.lastFrame);
    const float blend = smoothstep(0.0f, 0.85f, params.playback.framePos - float(prevIdx));
    const device uchar* partFrames = frames + params.board.firstFrame * cellCount;
    const uchar before = partFrames[prevIdx * cellCount + cell];
    const uchar after = partFrames[nextIdx * cellCount + cell];
    const float share = mix(weight(before, side), weight(after, side), blend);

    if (share <= 0.0f) {
        out[i] = hidden();
        return;
    }

    const float solid = isSettled(after) ? (isSettled(before) ? 1.0f : blend) : 0.0f;
    const float shapeCount =
        mix(float(popcount(uint(before & DAY09_SHAPES))), float(popcount(uint(after & DAY09_SHAPES))), blend);
    const float uncertainty = saturate((shapeCount - 1.0f) / 5.0f);
    const TraceStyle style =
        params.board.part == 1u
            ? stylePart1Trace(cell, printed, after, uncertainty, settledTimes, params)
            : stylePart2Trace(cell, cellCount, prevIdx, nextIdx, blend, solid, uncertainty, pathRoots, order, params);

    out[i] = traceGeometry(piece, side, tile, share, solid, style, params);
}
