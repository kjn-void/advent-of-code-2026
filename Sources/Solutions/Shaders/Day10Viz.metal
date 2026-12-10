// Day 10 — Icy Expanse visualization ("Glacier Expedition & Radio Broadcast").
//
// Timeline (in steps, 1 step = 1 second):
//   [0, leadIn)                     archipelago overview
//   per region chapter:
//     Part 1 [enterTime, runStart)  cyan BFS frost wave ripples outward from each rover
//     Part 1 [runStart, runEnd)     rovers race optimal paths, leaving icy trails
//     Part 2 [enterTime, runStart)  3D radio broadcast mast powers up beside the island
//     Part 2 [runStart, runEnd)     radio ring + directional arrow pulse on each broadcast;
//                                   wall-stalled rovers bounce with wall flashes & ice shards
//     [runEnd, nextEnter)           shelters ignite tall golden aurora pillars; counter pops gold
//   [finaleStart, endTime]          full archipelago celebration + 3D floating answer banner
#include "AoCKernels.h"
#include "Day10Types.h"

using namespace metal;

namespace {

// Arctic twilight palette: frosted time crystals, glacial slate, warm shelters, vibrant robots.
constant float3 kCrystalDark = float3(0.32f, 0.56f, 0.78f);
constant float3 kCrystalLight = float3(0.76f, 0.90f, 1.00f);
constant float3 kPathFloorA = float3(0.06f, 0.11f, 0.17f);
constant float3 kPathFloorB = float3(0.08f, 0.14f, 0.21f);
constant float3 kSlabBody = float3(0.035f, 0.065f, 0.11f);
constant float3 kSlabRim = float3(0.22f, 0.58f, 0.85f);
constant float3 kFrostCyan = float3(0.18f, 0.85f, 1.00f);
constant float3 kTrailP2 = float3(0.35f, 0.72f, 1.00f);
constant float3 kSparkWhite = float3(0.95f, 0.99f, 1.00f);
constant float3 kShelterWarm = float3(1.00f, 0.58f, 0.14f);
constant float3 kGold = float3(1.00f, 0.84f, 0.24f);
constant float3 kAurora = float3(0.32f, 1.00f, 0.68f);
constant float3 kTreads = float3(0.10f, 0.12f, 0.15f);
constant float3 kLabelPlate = float3(0.025f, 0.045f, 0.08f);
constant float3 kLabelInk = float3(1.00f, 0.97f, 0.86f);

constant float3 kRobotColors[12] = {
    float3(1.00f, 0.36f, 0.26f),  // coral
    float3(1.00f, 0.76f, 0.18f),  // amber
    float3(0.38f, 0.95f, 0.42f),  // lime
    float3(0.22f, 0.88f, 1.00f),  // cyan
    float3(0.74f, 0.42f, 1.00f),  // violet
    float3(1.00f, 0.36f, 0.78f),  // magenta
    float3(1.00f, 0.54f, 0.36f),  // tangerine
    float3(0.24f, 0.96f, 0.78f),  // mint
    float3(0.42f, 0.62f, 1.00f),  // cobalt
    float3(0.95f, 0.92f, 0.32f),  // lemon
    float3(1.00f, 0.48f, 0.60f),  // rose
    float3(0.58f, 0.95f, 0.28f),  // chartreuse
};

// 7x7 arrow bitmaps (rows 0..6 run away from the camera to towards it; bit 6 = col 0 .. bit 0 =
// col 6) matching aoc::kDirs4: R, D, L, U. A one-pixel shaft and a wide head read at any distance.
constexpr constant uint kArrowSide = 7;
constant uchar kArrowGlyph[4][kArrowSide] = {
    {0x08, 0x04, 0x02, 0x7F, 0x02, 0x04, 0x08},  // right
    {0x08, 0x08, 0x08, 0x49, 0x2A, 0x1C, 0x08},  // down (towards the camera)
    {0x08, 0x10, 0x20, 0x7F, 0x20, 0x10, 0x08},  // left
    {0x08, 0x1C, 0x2A, 0x49, 0x08, 0x08, 0x08},  // up (away from the camera)
};

AoCInstance hidden() {
    return {float3(0.0f), float3(0.0f), float4(0.0f)};
}

AoCInstance box(float3 position, float3 scale, float4 color) {
    return {position, scale, color};
}

float random01(uint seed) {
    return float(aoc::hash(seed) & 0xFFFFu) / 65535.0f;
}

float2 cellWorld(Day10VizIsland island, uint localCell) {
    return island.origin + float2(float(localCell % island.width) + 0.5f, float(localCell / island.width) + 0.5f);
}

/// Continuous step progress in [0, count] for a chapter, with a slower intro ramp on Part 2 so
/// early broadcasts and wall bounces read clearly before cruising to full speed.
float regionStepProgress(Day10VizChapter ch, uint part, float time) {
    const uint total = part == 1u ? ch.maxPath : ch.moveCount;

    if (total == 0u || time <= ch.runStart) {
        return 0.0f;
    }

    const float u = saturate((time - ch.runStart) / max(ch.runEnd - ch.runStart, 0.001f));

    if (part == 1u || total <= 6u) {
        return u * float(total);
    }

    const float slow = min(float(total), 4.0f);
    constexpr float kSplit = 0.22f;

    if (u < kSplit) {
        return (u / kSplit) * slow;
    }
    return slow + ((u - kSplit) / (1.0f - kSplit)) * (float(total) - slow);
}

/// Evaluates whether any robot in `region` is slamming into crystal `(col, row)` right now (Part 2).
float crystalBumpStrength(uint col, uint row, Day10VizRegion region, const device Day10VizRobot* robots,
                          const device ushort* robotCells, const device uchar* moves, float stepPos) {
    const uint totalMoves = region.chapter.moveCount;
    if (totalMoves == 0u || stepPos <= 0.0f || stepPos >= float(totalMoves)) {
        return 0.0f;
    }

    const uint step = min(uint(floor(stepPos)), totalMoves - 1u);
    const float frac = stepPos - float(step);
    const uint dir = uint(moves[region.chapter.moveOffset + step]);
    const int2 delta = aoc::kDirs4[dir & 3u];
    const uint width = region.island.width;
    const uint rStart = region.island.robotOffset;
    const uint rCount = region.island.robotCount;

    for (uint k = 0; k < rCount; ++k) {
        const Day10VizRobot rb = robots[rStart + k];
        const uint fromCell = uint(robotCells[rb.pathOffset + step]);
        const uint toCell = uint(robotCells[rb.pathOffset + step + 1u]);
        if (fromCell != toCell) {
            continue;
        }
        const int2 hit = int2(int(fromCell % width), int(fromCell / width)) + delta;
        if (hit.x == int(col) && hit.y == int(row)) {
            return sin(M_PI_F * saturate(frac));
        }
    }
    return 0.0f;
}

AoCInstance crystalCellBox(uint cellIdx, uint rIdx, uint col, uint row, float2 pos, float dim, float stepPos,
                           Day10VizRegion reg, const device Day10VizRobot* robots, const device ushort* robotCells,
                           const device uchar* moves, constant Day10VizParams& p) {
    float height = 1.05f + 0.55f * random01(cellIdx * 7919u + 17u);
    float3 color = mix(kCrystalDark, kCrystalLight, 0.30f + 0.55f * random01(cellIdx * 2971u + 53u));
    const bool runningP2 = p.counts.part == 2u && p.counts.activeRegion == rIdx &&
                           p.counts.time >= reg.chapter.runStart && p.counts.time <= reg.chapter.runEnd;
    if (runningP2) {
        const float bump = crystalBumpStrength(col, row, reg, robots, robotCells, moves, stepPos);
        if (bump > 0.0f) {
            color = mix(color, kSparkWhite, 0.85f * bump);
            height += 0.35f * bump;
        }
    }
    return box(float3(pos.x, height * 0.5f, pos.y), float3(0.95f, height, 0.95f), float4(color * dim, 0.92f));
}

AoCInstance pathCellBox(uint cellIdx, uint col, uint row, float2 pos, float dim, float stepPos, Day10VizRegion reg,
                        const device ushort* bfsDist, const device ushort* firstVisit, constant Day10VizParams& p) {
    float3 color = ((col + row) & 1u) == 0u ? kPathFloorA : kPathFloorB;
    float h = 0.08f;

    const uint d = uint(bfsDist[cellIdx]);
    if (p.counts.part == 1u && p.counts.time >= reg.chapter.enterTime && d < 0xFFFFu) {
        const float waveU =
            saturate((p.counts.time - reg.chapter.enterTime) / max(reg.chapter.runStart - reg.chapter.enterTime, 0.1f));
        const float diff = waveU * float(reg.island.maxBfs + 2u) - float(d);
        if (diff >= 0.0f) {
            const float ring = exp(-0.45f * diff * diff);
            const float fadeOut = 1.0f - saturate((p.counts.time - reg.chapter.runStart) * 0.8f);
            color = mix(color, kFrostCyan, (0.14f + 0.65f * ring) * fadeOut);
            h += 0.12f * ring * fadeOut;
        }
    }

    const uint visit = uint(firstVisit[cellIdx]);
    if (visit < 0xFFFFu && p.counts.time >= reg.chapter.runStart && stepPos >= float(visit)) {
        const float fresh = exp(-0.14f * (stepPos - float(visit)));
        color = mix(color, p.counts.part == 1u ? kFrostCyan : kTrailP2, 0.44f + 0.52f * fresh);
        h += 0.10f + 0.14f * fresh;
    }
    return box(float3(pos.x, h * 0.5f, pos.y), float3(0.96f, h, 0.96f), float4(color * dim, 1.0f));
}

/// One cell of the frozen region: time crystal, icy path with BFS/trail glow, or shielded shelter.
AoCInstance cellBox(uint cellIdx, const device uchar* map, const device ushort* cellRegions,
                    const device ushort* bfsDist, const device ushort* firstVisit, const device Day10VizRegion* regions,
                    const device Day10VizRobot* robots, const device ushort* robotCells, const device uchar* moves,
                    constant Day10VizParams& p) {
    const uint rIdx = uint(cellRegions[cellIdx]);
    const Day10VizRegion reg = regions[rIdx];
    const uint localCell = cellIdx - reg.island.cellOffset;
    const uint col = localCell % reg.island.width;
    const uint row = localCell / reg.island.width;
    const float2 pos = reg.island.origin + float2(float(col) + 0.5f, float(row) + 0.5f);
    const uchar kind = map[cellIdx];
    const float dim = (p.counts.activeRegion == rIdx || p.counts.activeRegion == DAY10_UNREACHED) ? 1.0f : 0.42f;
    const float stepPos = regionStepProgress(reg.chapter, p.counts.part, p.counts.time);

    if (kind == DAY10_CRYSTAL) {
        return crystalCellBox(cellIdx, rIdx, col, row, pos, dim, stepPos, reg, robots, robotCells, moves, p);
    }
    if (kind == DAY10_SHELTER) {
        const bool done = p.counts.time >= reg.chapter.runEnd;
        const float pulse = 0.5f + 0.5f * sin(p.counts.time * 4.5f + float(cellIdx) * 0.7f);
        const float3 color = done ? mix(kGold, kSparkWhite, 0.30f * pulse) : mix(kShelterWarm, kGold, 0.45f * pulse);
        const float h = done ? 0.52f : 0.34f;
        return box(float3(pos.x, h * 0.5f, pos.y), float3(0.92f, h, 0.92f), float4(color * dim, 1.0f));
    }
    return pathCellBox(cellIdx, col, row, pos, dim, stepPos, reg, bfsDist, firstVisit, p);
}

/// Glacier base slab + glowing frost rim beneath island `rIdx`.
AoCInstance islandBox(uint rIdx, uint piece, const device Day10VizRegion* regions, constant Day10VizParams& p) {
    const Day10VizRegion reg = regions[rIdx];
    const float w = float(reg.island.width);
    const float h = float(reg.island.height);
    const float2 center = reg.island.origin + float2(w * 0.5f, h * 0.5f);
    const bool isActive = p.counts.activeRegion == rIdx || p.counts.activeRegion == DAY10_UNREACHED;
    const bool done = p.counts.time >= reg.chapter.runEnd;

    if (piece == 0u) {
        return box(float3(center.x, -0.35f, center.y), float3(w + 1.6f, 0.70f, h + 1.6f),
                   float4(kSlabBody * (isActive ? 1.0f : 0.65f), 1.0f));
    }
    const float3 rimCol = done ? mix(kSlabRim, kGold, 0.65f) : kSlabRim;

    return box(float3(center.x, -0.03f, center.y), float3(w + 2.0f, 0.08f, h + 2.0f),
               float4(rimCol * (isActive ? 0.9f : 0.35f), 0.75f));
}

/// Rising golden-aurora heat pillar above a shelter once its rover locks in.
AoCInstance pillarBox(uint sIdx, const device Day10VizShelter* shelters, constant Day10VizParams& p) {
    const Day10VizShelter s = shelters[sIdx];
    const float age = p.counts.time - s.arriveTime;

    if (age <= 0.0f) {
        return hidden();
    }

    const float rise = aoc::easeOutCubic(saturate(age / 0.55f));
    const float shimmer = 0.5f + 0.5f * sin(p.counts.time * 4.0f + float(sIdx) * 1.3f);
    const float height = (3.8f + 1.4f * shimmer) * rise;
    const float3 color = mix(kGold, kAurora, 0.30f + 0.35f * shimmer);

    return box(float3(s.worldPos.x, height * 0.5f + 0.25f, s.worldPos.y), float3(0.46f, height, 0.46f),
               float4(color, 0.42f * rise));
}

/// A pin above a rover of the active region: a thin stem (3) and a marker in the rover's colour (4).
/// In a big maze the rover is a cell wide on screen; the pin is what the eye follows. Its sizes are
/// fractions of the camera radius used for the region, so every region's pins look the same size on
/// screen (perspective still makes near ones a little bigger than far ones).
AoCInstance beaconBox(uint piece, float2 xz, float hop, float hScale, float3 color, Day10VizRegion reg,
                      uint regionIndex, constant Day10VizParams& p) {
    constexpr float kStemHeight = 0.20f;
    constexpr float kStemWidth = 0.013f;
    constexpr float kMarkerSize = 0.075f;
    constexpr float kFadeIn = 0.45f;

    const float scale = reg.chapter.viewRadius;

    if (scale <= 0.0f || p.counts.activeRegion != regionIndex) {
        return hidden();
    }

    const float grow = aoc::easeOutCubic(saturate((p.counts.time - reg.chapter.enterTime) / kFadeIn));

    if (grow <= 0.0f) {
        return hidden();
    }

    const float base = 0.9f * hScale + hop;
    const float stem = kStemHeight * scale * grow;

    if (piece == 3u) {
        return box(float3(xz.x, base + stem * 0.5f, xz.y), float3(kStemWidth * scale, stem, kStemWidth * scale),
                   float4(mix(color, kSparkWhite, 0.35f), 0.80f));
    }

    const float marker = kMarkerSize * scale * grow;

    return box(float3(xz.x, base + stem + marker * 0.5f, xz.y), float3(marker), float4(color, 1.0f));
}

struct RobotPose {
    float2 xz;
    float2 facing;
    float squash;
    float hop;
    bool stalled;
};

RobotPose computeRobotPose(Day10VizRobot rb, Day10VizRegion reg, float stepPos, const device ushort* robotCells,
                           const device uchar* moves, uint part) {
    RobotPose pose = {cellWorld(reg.island, rb.startCell), float2(1.0f, 0.0f), 0.0f, 0.0f, false};
    if (rb.pathLength == 0u || stepPos <= 0.0f) {
        return pose;
    }
    const float clamped = min(stepPos, float(rb.pathLength));
    const uint step = min(uint(floor(clamped)), rb.pathLength - 1u);
    const float frac = clamped - float(step);
    const uint fromCell = uint(robotCells[rb.pathOffset + step]);
    const uint toCell = uint(robotCells[rb.pathOffset + step + 1u]);
    const float2 fromW = cellWorld(reg.island, fromCell);
    const float2 toW = cellWorld(reg.island, toCell);

    if (fromCell != toCell) {
        pose.xz = mix(fromW, toW, smoothstep(0.0f, 1.0f, frac));
        pose.facing = normalize(toW - fromW);
        pose.hop = 0.10f * sin(M_PI_F * frac);
    } else if (part == 2u && step < reg.chapter.moveCount) {
        const int2 d = aoc::kDirs4[uint(moves[reg.chapter.moveOffset + step]) & 3u];
        const float lunge = sin(M_PI_F * frac);
        pose.facing = float2(float(d.x), float(d.y));
        pose.xz = fromW + pose.facing * (0.28f * lunge);
        pose.squash = 0.28f * lunge;
        pose.stalled = true;
    } else {
        pose.xz = toW;
    }
    return pose;
}

float3 robotBodyColor(Day10VizRobot rb, Day10VizRegion reg, float stepPos, RobotPose pose, constant Day10VizParams& p) {
    const bool home = p.counts.time >= reg.chapter.runEnd || (p.counts.part == 1u && stepPos >= float(rb.pathLength));
    const float3 baseColor = kRobotColors[rb.colorIndex % 12u];
    if (home) {
        return mix(baseColor, kGold, 0.40f);
    }
    return pose.stalled ? mix(baseColor, kSparkWhite, 0.55f * pose.squash * 3.0f) : baseColor;
}

AoCInstance robotVisorBox(RobotPose pose, float rScale, float hScale, float dim, uint part) {
    const float3 visorPos = float3(pose.xz.x + pose.facing.x * 0.30f * rScale, 0.72f * hScale + pose.hop,
                                   pose.xz.y + pose.facing.y * 0.30f * rScale);
    const float3 visorSize = abs(pose.facing.x) > 0.5f ? float3(0.18f * rScale, 0.22f * hScale, 0.44f * rScale)
                                                       : float3(0.44f * rScale, 0.22f * hScale, 0.18f * rScale);
    const float3 visorColor = pose.stalled ? kSparkWhite : (part == 2u ? kFrostCyan : kLabelInk);
    return box(visorPos, visorSize, float4(visorColor * dim, 1.0f));
}

/// 5-box harvesting robot: treads (0), cabin (1), directional visor (2), beacon stem (3), marker (4).
AoCInstance robotBox(uint rIdx, uint piece, const device Day10VizRegion* regions, const device Day10VizRobot* robots,
                     const device ushort* robotCells, const device uchar* moves, constant Day10VizParams& p) {
    const Day10VizRobot rb = robots[rIdx];
    const Day10VizRegion reg = regions[rb.region];
    const float stepPos = regionStepProgress(reg.chapter, p.counts.part, p.counts.time);
    const float dim = (p.counts.activeRegion == rb.region || p.counts.activeRegion == DAY10_UNREACHED) ? 1.0f : 0.45f;
    const RobotPose pose = computeRobotPose(rb, reg, stepPos, robotCells, moves, p.counts.part);
    const float3 bodyColor = robotBodyColor(rb, reg, stepPos, pose, p);
    const float islandSpan = max(float(reg.island.width), float(reg.island.height));
    const float rScale = clamp(islandSpan / 56.0f, 1.0f, 1.75f);
    const float hScale = clamp(islandSpan / 48.0f, 1.0f, 2.2f);
    const float3 stretch = float3(1.0f + 0.45f * pose.squash, 1.0f - 0.35f * pose.squash, 1.0f + 0.45f * pose.squash);

    if (piece == 0u) {
        return box(float3(pose.xz.x, 0.22f * hScale + pose.hop, pose.xz.y),
                   float3(0.76f * rScale, 0.30f * hScale, 0.76f * rScale) * stretch, float4(kTreads * dim, 1.0f));
    }
    if (piece == 1u) {
        return box(float3(pose.xz.x, 0.62f * hScale + pose.hop, pose.xz.y),
                   float3(0.62f * rScale, 0.52f * hScale, 0.62f * rScale) * stretch, float4(bodyColor * dim, 1.0f));
    }
    if (piece >= 3u) {
        return beaconBox(piece, pose.xz, pose.hop, hScale, bodyColor, reg, rb.region, p);
    }
    return robotVisorBox(pose, rScale, hScale, dim, p.counts.part);
}

AoCInstance towerMastBox(uint k, float2 baseXZ, float ts, float grow, bool broadcasting, float frac) {
    if (k == 0u) {
        return box(float3(baseXZ.x, 0.35f * ts * grow, baseXZ.y), float3(1.5f * ts, 0.7f * ts * grow, 1.5f * ts),
                   float4(kSlabBody * 2.0f, 1.0f));
    }
    if (k == 1u) {
        return box(float3(baseXZ.x, 2.8f * ts * grow, baseXZ.y), float3(0.32f * ts, 4.6f * ts * grow, 0.32f * ts),
                   float4(float3(0.65f, 0.78f, 0.90f), 1.0f));
    }
    if (k == 2u) {
        return box(float3(baseXZ.x, 4.2f * ts * grow, baseXZ.y), float3(1.4f * ts * grow, 0.18f * ts, 0.18f * ts),
                   float4(float3(0.65f, 0.78f, 0.90f), 1.0f));
    }
    const float pulse = broadcasting ? (1.0f - frac) : 0.3f;
    const float orb = (0.55f + 0.35f * pulse) * ts * grow;
    return box(float3(baseXZ.x, 5.2f * ts * grow, baseXZ.y), float3(orb),
               float4(mix(kFrostCyan, kSparkWhite, 0.6f * pulse), 1.0f));
}

AoCInstance towerArrowBox(uint pix, uint dir, float2 baseXZ, float ts, float frac) {
    const uint col = pix % kArrowSide;
    const uint row = pix / kArrowSide;
    if (((kArrowGlyph[dir & 3u][row] >> (kArrowSide - 1u - col)) & 1u) == 0u) {
        return hidden();
    }
    constexpr float kPixelSize = 0.62f;
    constexpr float kHeight = 6.6f;
    const float middle = float(kArrowSide - 1u) * 0.5f;
    const float ps = kPixelSize * ts * (1.0f + 0.18f * sin(M_PI_F * saturate(frac * 2.0f)));
    const float3 center = float3(baseXZ.x, kHeight * ts, baseXZ.y);
    const float3 offset = float3((float(col) - middle) * ps, 0.0f, (float(row) - middle) * ps);
    return box(center + offset, float3(ps * 0.94f, 0.36f * ts, ps * 0.94f),
               float4(mix(kGold, kSparkWhite, 0.45f * (1.0f - frac)), 1.0f));
}

bool isTowerBroadcasting(Day10VizChapter ch, float time, thread uint& step, thread float& frac) {
    if (ch.moveCount == 0u || time < ch.runStart || time >= ch.runEnd) {
        step = 0u;
        frac = 0.0f;
        return false;
    }
    const float stepPos = regionStepProgress(ch, 2u, time);
    step = min(uint(floor(stepPos)), ch.moveCount - 1u);
    frac = stepPos - float(step);
    return true;
}

/// Part 2 Radio Broadcast Tower: mast (0..3), expanding pulse ring (4..19), 3D arrow (20..68).
AoCInstance towerBox(uint k, const device Day10VizRegion* regions, const device uchar* moves,
                     constant Day10VizParams& p) {
    if (p.counts.part != 2u || p.counts.activeRegion >= p.counts.regionCount) {
        return hidden();
    }
    const Day10VizRegion reg = regions[p.counts.activeRegion];
    const float enterAge = p.counts.time - reg.chapter.enterTime;
    if (enterAge <= 0.0f) {
        return hidden();
    }

    const float grow = aoc::easeOutBack(saturate(enterAge / 0.55f));
    const float ts = clamp(max(float(reg.island.width), float(reg.island.height)) / 38.0f, 1.0f, 2.25f);
    const float2 baseXZ =
        float2(reg.island.origin.x - 2.6f * ts, reg.island.origin.y + float(reg.island.height) * 0.5f);
    uint step = 0u;
    float frac = 0.0f;
    const bool broadcasting = isTowerBroadcasting(reg.chapter, p.counts.time, step, frac);

    if (k < DAY10_TOWER_MAST) {
        return towerMastBox(k, baseXZ, ts, grow, broadcasting, frac);
    }
    if (!broadcasting) {
        return hidden();
    }
    if (k < DAY10_TOWER_MAST + DAY10_PULSE_CUBES) {
        const float angle = 2.0f * M_PI_F * float(k - DAY10_TOWER_MAST) / float(DAY10_PULSE_CUBES);
        const float radius = (0.8f + 7.5f * aoc::easeOutCubic(frac)) * ts;
        return box(float3(baseXZ.x + cos(angle) * radius, 5.2f * ts, baseXZ.y + sin(angle) * radius),
                   float3(0.34f * ts * (1.0f - 0.5f * frac)), float4(kFrostCyan, 0.88f * (1.0f - frac)));
    }
    return towerArrowBox(k - DAY10_TOWER_MAST - DAY10_PULSE_CUBES, uint(moves[reg.chapter.moveOffset + step]), baseXZ,
                         ts, frac);
}

/// Part 2 crystal-stall spark bursts from stalled robots in the active region.
AoCInstance sparkBox(uint k, const device Day10VizRegion* regions, const device Day10VizRobot* robots,
                     const device ushort* robotCells, const device uchar* moves, constant Day10VizParams& p) {
    if (p.counts.part != 2u || p.counts.activeRegion >= p.counts.regionCount) {
        return hidden();
    }

    const Day10VizRegion reg = regions[p.counts.activeRegion];
    const uint rCount = reg.island.robotCount;

    if (rCount == 0u || reg.chapter.moveCount == 0u || p.counts.time < reg.chapter.runStart ||
        p.counts.time >= reg.chapter.runEnd) {
        return hidden();
    }

    const float stepPos = regionStepProgress(reg.chapter, 2u, p.counts.time);
    const uint step = min(uint(floor(stepPos)), reg.chapter.moveCount - 1u);
    const float frac = stepPos - float(step);
    const Day10VizRobot rb = robots[reg.island.robotOffset + (k % rCount)];
    const uint fromCell = uint(robotCells[rb.pathOffset + step]);
    const uint toCell = uint(robotCells[rb.pathOffset + step + 1u]);

    if (fromCell != toCell) {
        return hidden();
    }

    const uint dir = uint(moves[reg.chapter.moveOffset + step]);
    const int2 d = aoc::kDirs4[dir & 3u];
    const float2 impact = cellWorld(reg.island, fromCell) + float2(float(d.x), float(d.y)) * 0.45f;
    const float angle = 6.28318f * random01(k * 97u + step * 31u);
    const float speed = 0.8f + 1.8f * random01(k * 193u + step * 17u);
    const float peak = 0.9f + 1.6f * random01(k * 311u + step * 13u);
    const float2 xz = impact + float2(cos(angle), sin(angle)) * speed * frac;
    const float y = 0.55f + peak * 4.0f * frac * (1.0f - frac);
    const float size = 0.22f * (1.0f - frac);

    return box(float3(xz.x, max(y, 0.08f), xz.y), float3(size),
               float4(mix(kSparkWhite, kFrostCyan, frac), 1.0f - frac));
}

uint digitCount(uint value) {
    uint digits = 1;

    for (; value >= 10u; value /= 10u) {
        ++digits;
    }
    return digits;
}

uint digitAt(uint value, uint slot, uint digits) {
    for (uint i = slot + 1u; i < digits; ++i) {
        value /= 10u;
    }
    return value % 10u;
}

uint regionDisplayedSteps(Day10VizRegion reg, const device Day10VizRobot* robots, constant Day10VizParams& p) {
    if (p.counts.time >= reg.chapter.runEnd) {
        return reg.chapter.answer;
    }
    if (p.counts.time < reg.chapter.runStart) {
        return 0u;
    }
    const float stepPos = regionStepProgress(reg.chapter, p.counts.part, p.counts.time);
    if (p.counts.part != 1u) {
        return min(uint(floor(stepPos)), reg.chapter.moveCount);
    }
    uint shown = 0u;
    for (uint i = 0; i < reg.island.robotCount; ++i) {
        shown += min(uint(floor(stepPos)), robots[reg.island.robotOffset + i].pathLength);
    }
    return shown;
}

/// Live 3D step counter floating along the front edge of each glacial island.
AoCInstance regionCounterBox(uint k, const device Day10VizRegion* regions, const device Day10VizRobot* robots,
                             constant Day10VizParams& p) {
    const uint perRegion = DAY10_REGION_DIGITS * 35u;
    const uint rIdx = k / perRegion;
    if (rIdx >= p.counts.regionCount) {
        return hidden();
    }
    const Day10VizRegion reg = regions[rIdx];
    if (p.counts.time < reg.chapter.enterTime) {
        return hidden();
    }

    const uint shown = regionDisplayedSteps(reg, robots, p);
    const uint digits = digitCount(shown);
    const uint local = k % perRegion;
    const uint slot = local / 35u;
    if (slot >= digits) {
        return hidden();
    }

    const uint pix = local % 35u;
    const uint col = pix % 5u;
    const uint row = pix / 5u;
    if (!aoc::glyphPixel(uchar('0' + digitAt(shown, slot, digits)), col, row)) {
        return hidden();
    }

    const bool done = p.counts.time >= reg.chapter.runEnd;
    const float pop =
        done ? (1.0f + 0.25f * aoc::springBack(saturate((p.counts.time - reg.chapter.runEnd) / 0.8f))) : 1.0f;
    const float ps = 0.36f * pop;
    const float2 centerXZ = float2(reg.island.origin.x + float(reg.island.width) * 0.5f,
                                   reg.island.origin.y + float(reg.island.height) + 2.2f);
    const float totalW = float(digits * 6u - 1u);
    const float3 offset = float3(float(slot * 6u + col) - (totalW - 1.0f) * 0.5f, 0.0f, float(row) - 3.0f);
    return box(float3(centerXZ.x, 0.35f, centerXZ.y) + offset * ps, float3(ps * 0.90f, 0.28f, ps * 0.90f),
               float4(done ? kGold : kFrostCyan, 1.0f));
}

uint labelLength(constant Day10VizParams& p) {
    uint length = 0u;

    while (length < DAY10_LABEL_CHARS && ((p.label.text[length / 4u] >> (8u * (length % 4u))) & 0xFFu) != 0u) {
        ++length;
    }
    return length;
}

/// Grand 3D finale product banner floating in front of the archipelago.
AoCInstance labelBox(uint k, constant Day10VizParams& p) {
    const float shown = saturate((p.counts.time - p.label.start) / 0.55f);
    const uint length = labelLength(p);

    if (shown <= 0.0f || length == 0u) {
        return hidden();
    }

    const float pixel = p.label.scale * aoc::easeOutBack(shown);
    const float3 center = float3(0.0f, 1.6f * p.label.scale + 0.6f, p.label.z);

    if (k == 0u) {
        const float3 size =
            float3((float(length) * 6.0f + 3.0f) * p.label.scale, 0.28f * p.label.scale + 0.12f, 10.5f * p.label.scale);
        const float stretch = 1.08f * saturate(2.5f * shown) - 0.08f * shown;

        return box(center - float3(0.0f, 0.35f * p.label.scale + 0.14f, 0.0f), size * float3(stretch, 1.0f, 1.0f),
                   float4(kLabelPlate, 0.95f));
    }

    const uint pixIdx = k - 1u;
    const uint c = pixIdx / 35u;
    const uint col = pixIdx % 5u;
    const uint row = (pixIdx % 35u) / 5u;

    if (c >= length) {
        return hidden();
    }

    const uchar ch = uchar((p.label.text[c / 4u] >> (8u * (c % 4u))) & 0xFFu);

    if (!aoc::glyphPixel(ch, col, row)) {
        return hidden();
    }

    const float totalW = float(length * 6u - 1u);
    const float3 offset = float3(float(c * 6u + col) - (totalW - 1.0f) * 0.5f, 0.0f, float(row) - 3.0f);

    return box(center + offset * pixel, float3(pixel * 0.92f, 0.38f * pixel + 0.10f, pixel * 0.92f),
               float4(mix(kLabelInk, kGold, 0.35f * p.counts.finale), 1.0f));
}

}  // namespace

[[kernel]] void day10_instances(const device uchar* map [[buffer(0)]], const device ushort* cellRegions [[buffer(1)]],
                                const device ushort* bfsDist [[buffer(2)]],
                                const device ushort* firstVisit [[buffer(3)]],
                                const device Day10VizRegion* regions [[buffer(4)]],
                                const device Day10VizRobot* robots [[buffer(5)]],
                                const device ushort* robotCells [[buffer(6)]], const device uchar* moves [[buffer(7)]],
                                const device Day10VizShelter* shelters [[buffer(8)]],
                                device AoCInstance* out [[buffer(9)]], constant Day10VizParams& p [[buffer(10)]],
                                uint i [[thread_position_in_grid]]) {
    const uint islandsStart = p.counts.totalCells;
    const uint pillarsStart = islandsStart + p.counts.regionCount * DAY10_ISLAND_BOXES;
    const uint robotsStart = pillarsStart + p.counts.shelterCount;
    const uint towerStart = robotsStart + p.counts.totalRobots * DAY10_ROBOT_BOXES;
    const uint sparksStart = towerStart + DAY10_TOWER_BOXES;
    const uint countersStart = sparksStart + DAY10_SPARKS;
    const uint labelStart = countersStart + p.counts.regionCount * DAY10_REGION_DIGITS * 35u;
    const uint labelEnd = labelStart + 1u + DAY10_LABEL_CHARS * 35u;

    if (i < islandsStart) {
        out[i] = cellBox(i, map, cellRegions, bfsDist, firstVisit, regions, robots, robotCells, moves, p);
    } else if (i < pillarsStart) {
        const uint k = i - islandsStart;
        out[i] = islandBox(k / DAY10_ISLAND_BOXES, k % DAY10_ISLAND_BOXES, regions, p);
    } else if (i < robotsStart) {
        out[i] = pillarBox(i - pillarsStart, shelters, p);
    } else if (i < towerStart) {
        const uint k = i - robotsStart;
        out[i] = robotBox(k / DAY10_ROBOT_BOXES, k % DAY10_ROBOT_BOXES, regions, robots, robotCells, moves, p);
    } else if (i < sparksStart) {
        out[i] = towerBox(i - towerStart, regions, moves, p);
    } else if (i < countersStart) {
        out[i] = sparkBox(i - sparksStart, regions, robots, robotCells, moves, p);
    } else if (i < labelStart) {
        out[i] = regionCounterBox(i - countersStart, regions, robots, p);
    } else if (i < labelEnd) {
        out[i] = labelBox(i - labelStart, p);
    } else {
        out[i] = hidden();
    }
}
