// Day 9 — Peaceful Parlor (visualization kernel)
//
// Every cell is a centre and four arms lying on a green board; obstructions are black chips. An
// arm's weight is the share of the cell's remaining shapes that connect across it, so a damaged
// trace starts as a faint cross of ghost arms (each side is used by three of the six shapes) and
// hardens into two solid arms once one shape is left. Intact traces are gold from the start.
//
// Part 1 (timeline in steps; frames come from Day09Replay):
//   step 0         the board as printed
//   step N         sweep N: ghosts fade toward frame N, and traces that settle flash and turn copper
//   end            the sweeps have stopped; the traces still undecided keep their ghosts
// Part 2:
//   step 0         part 1's board
//   step N         round N of the loop rules; traces they settle flash and turn silver
//   pulse          a current runs once round the closed loop, lighting it as it goes
#include "AoCKernels.h"
#include "Day09Types.h"

using namespace metal;

namespace {

// The shapes that connect up, right, down and left (| - F 7 L J), as in Day09.metal.
constant uchar kConnects[4] = {0x31, 0x16, 0x0D, 0x2A};

constant float3 kBoard = float3(0.015f, 0.075f, 0.040f);
constant float3 kChip = float3(0.035f, 0.035f, 0.045f);
constant float3 kGhost = float3(0.40f, 0.70f, 1.00f);
constant float3 kGold = float3(1.10f, 0.88f, 0.30f);
constant float3 kCopper = float3(0.62f, 0.20f, 0.08f);
constant float3 kSilver = float3(0.72f, 0.76f, 0.84f);
constant float3 kHot = float3(1.60f, 1.45f, 1.10f);
constant float3 kCurrent = float3(1.25f, 0.90f, 0.30f);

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

bool isSettled(uchar cell) {
    return popcount(uint(cell & DAY09_SHAPES)) == 1;
}

/// The share of `cell`'s shapes that connect across `side`; 1 for the centre (side 4).
float weight(uchar cell, uint side) {
    const uint shapes = popcount(uint(cell & DAY09_SHAPES));

    if (side >= 4) {
        return shapes > 0 ? 1.0f : 0.0f;
    }
    return shapes > 0 ? float(popcount(uint(cell & kConnects[side]))) / float(shapes) : 0.0f;
}

/// Where the current is relative to the trace at `place` along the loop: x is 1 once it has
/// passed, y is the heat of its head, 1 right at the head and dying away behind it.
float2 currentAt(uint place, constant Day09VizParams& p) {
    constexpr float kHeadShare = 0.004f;  // share of the loop the hot head spans

    if (p.loopLength == 0 || p.time < p.pulseStart) {
        return float2(0.0f);
    }

    const float head = saturate((p.time - p.pulseStart) / p.pulseSteps) * float(p.loopLength);
    const float behind = head - float(place);

    if (behind < 0.0f) {
        return float2(0.0f);
    }

    const float headLength = max(kHeadShare * float(p.loopLength), 1.0f);

    return float2(1.0f, exp(-behind / headLength));
}

}  // namespace

/// Writes the boxes of the frame at `params.time`.
///
/// Inputs (from `Day09Scene`):
///   board  [buffer(0)]  The solution's board (`Day09.init`): which traces are intact, which cells
///                       are obstructions.
///   frames [buffer(1)]  Every frame of both parts, one byte per cell each (`Day09Replay`).
///   order  [buffer(2)]  Each trace's place along the loop (part 2), `UINT_MAX` for obstructions.
///   out    [buffer(3)]  `DAY09_CELL_BOXES` instances per cell, then the board.
///   params [buffer(4)]  `Day09VizParams`.
///
/// GPU computation (one thread per box): the step picks the two frames to blend, the box's arm
/// weight and settled state follow from them, and a trace that settles in this step flashes.
///
/// Output -> `out`, drawn by the renderer.
[[kernel]] void day09_instances(const device uchar* board [[buffer(0)]], const device uchar* frames [[buffer(1)]],
                                const device uint* order [[buffer(2)]], device AoCInstance* out [[buffer(3)]],
                                constant Day09VizParams& params [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    constexpr float kPitch = 1.0f;
    constexpr float kTraceWidth = 0.30f;
    constexpr float kTraceHeight = 0.12f;
    constexpr float kGhostHeight = 0.04f;
    constexpr float kBoardDepth = 0.20f;
    constexpr float3 kChipSize = float3(0.72f, 0.30f, 0.72f);
    constexpr float kBlendTime = 0.6f;            // share of a step the ghosts take to fade
    constexpr float kGhostAlpha = 0.10f;          // a ghost arm nobody's shapes use, before it vanishes
    constexpr float kGhostAlphaPerShare = 0.50f;  // how much more solid each share of shapes makes it
    constexpr float kGhostFadeShare = 0.25f;      // below this share a ghost arm fades out instead of popping
    constexpr float kGhostNarrowest = 0.6f;       // a fading ghost arm's width, as a share of a trace's
    constexpr float kFlashLift = 0.25f;
    constexpr float kHeadLift = 0.30f;

    const uint cellCount = params.width * params.height;
    const float2 boardSize = float2(params.width, params.height) * kPitch;

    if (i == cellCount * DAY09_CELL_BOXES) {
        out[i] = box(float3(0.0f, -0.5f * kBoardDepth, 0.0f),
                     float3(boardSize.x + 1.0f, kBoardDepth, boardSize.y + 1.0f), float4(kBoard, 1.0f));
        return;
    }
    if (i > cellCount * DAY09_CELL_BOXES) {
        return;
    }

    const uint cell = i / DAY09_CELL_BOXES;
    const uint piece = i % DAY09_CELL_BOXES;  // 0 the centre, 1-4 the arm up, right, down, left
    const uint side = piece == 0 ? 4u : piece - 1;
    const float2 tile = (float2(cell % params.width, cell / params.width) + 0.5f) * kPitch - 0.5f * boardSize;
    const uchar printed = board[cell];

    if ((printed & DAY09_OBSTRUCTION) != 0) {
        out[i] =
            piece == 0 ? box(float3(tile.x, 0.5f * kChipSize.y, tile.y), kChipSize, float4(kChip, 1.0f)) : hidden();
        return;
    }

    // Step N blends frame N - 1 into frame N; outside the sweeps the frame holds still.
    const float step = floor(params.time);
    const float progress = params.time - step;
    const uint current = uint(clamp(step, 0.0f, float(params.lastFrame)));
    const uint previous = current > 0 ? current - 1 : 0;
    const bool isBlending = step >= 1.0f && step <= float(params.lastFrame);
    const float blend = isBlending ? smoothstep(0.0f, kBlendTime, progress) : 1.0f;

    const device uchar* partFrames = frames + params.firstFrame * cellCount;
    const uchar before = partFrames[previous * cellCount + cell];
    const uchar after = partFrames[current * cellCount + cell];
    const bool settlesNow = isSettled(after) && !isSettled(before);
    const float solid = isSettled(after) ? (settlesNow ? blend : 1.0f) : 0.0f;
    const float share = mix(weight(before, side), weight(after, side), blend);

    if (share <= 0.0f) {
        out[i] = hidden();
        return;
    }

    // Gold if printed intact, copper if part 1 settled it, silver if only the loop rules could.
    const bool wasIntact = popcount(uint(printed)) == 1;
    const bool settledByLoop = params.part == 2 && !isSettled(partFrames[cell]);
    float3 color = wasIntact ? kGold : (settledByLoop ? kSilver : kCopper);

    // Once the current starts, the loop ahead of it dims and the loop behind it glows.
    constexpr float kAheadDimming = 0.30f;

    const float flash = settlesNow && isBlending ? sin(M_PI_F * progress) : 0.0f;
    const bool isOnLoop = params.part == 2 && params.time >= params.pulseStart;
    const float2 pulse = isOnLoop ? currentAt(order[cell], params) : float2(0.0f);
    const float heat = pulse.y;

    if (isOnLoop) {
        color = pulse.x > 0.0f ? mix(kCurrent, kHot, heat) : kAheadDimming * color;
    }
    color = mix(color, kHot, flash);

    const float3 shade = mix(kGhost, color, solid);
    const float alpha = mix(kGhostAlpha + kGhostAlphaPerShare * share, 1.0f, solid) * saturate(share / kGhostFadeShare);
    const float height = mix(kGhostHeight, kTraceHeight, solid);
    const float width = kTraceWidth * mix(mix(kGhostNarrowest, 1.0f, share), 1.0f, solid);
    const float lift = kFlashLift * flash + kHeadLift * heat;
    const float y = 0.5f * height + lift;

    if (piece == 0) {
        out[i] = box(float3(tile.x, y, tile.y), float3(width, height, width), float4(shade, alpha));
        return;
    }

    // The arm runs from the centre's edge to the tile's edge, so neighbouring arms meet.
    const float2 directions[4] = {float2(0.0f, -1.0f), float2(1.0f, 0.0f), float2(0.0f, 1.0f), float2(-1.0f, 0.0f)};
    const float2 direction = directions[side];
    const float length = 0.5f * kPitch - 0.5f * width;
    const float2 center = tile + direction * (0.5f * width + 0.5f * length);
    const float2 extent = abs(direction) * length + (1.0f - abs(direction)) * width;

    out[i] = box(float3(center.x, y, center.y), float3(extent.x, height, extent.y), float4(shade, alpha));
}
