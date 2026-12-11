// Day 11 — Sprawling Warehouse (visualization kernels)
//
// Timeline: 2 steps of lead-in, then one step per line of the program, then the ending (see
// Day11Scene.swift). Within a line's step:
//   0.00 - 0.16   the condition's half of the aisle lights up
//   0.16 - 0.70   the crate (part 1) or the paper (part 2) moves
//   0.70 - 1.00   it has landed; the view pans and zooms to the next line
//
//   * `day11_strip`   part 2's paper strip, one box per piece
//   * `day11_boxes`   everything the CPU places: floor, ticks, crate, progress bar
//   * `day11_labels`  the text
#include "AoCKernels.h"
#include "Day11Types.h"

using namespace metal;

namespace {

constant float kStripDepth = 2.6f;
constant float kFarthest = 24.0f;  // world x beyond which nothing is visible

AoCInstance hidden() {
    AoCInstance inst;

    inst.position = float3(0.0f);
    inst.scale = float3(0.0f);
    inst.color = float4(0.0f);
    return inst;
}

/// A page as it turns: how high the paper `distance` from the fold gets. Far ends curl.
float pageHeight(float distance) {
    return 7.0f * distance / (distance + 8.0f);
}

/// Turns a piece over the pivot by `angle`, like a page: up, over, and down on the other side.
void fold(thread AoCInstance& inst, float angle, float pivot) {
    const float distance = inst.position.x - pivot;
    const float upright = sin(angle);
    const float length = inst.scale.x;
    const float thickness = inst.scale.y * (1.0f - 0.7f * upright);
    const float lift = pageHeight(abs(distance)) * upright;

    inst.position.x = pivot + distance * cos(angle);
    inst.scale.x = max(length * abs(cos(angle)), 0.05f);
    inst.scale.y = max(thickness, length * upright);
    inst.position.y = lift + 0.5f * inst.scale.y;
}

/// Turns a piece round the middle of the strip, flat on the floor; far ends stay clear of the camera.
void spin(thread AoCInstance& inst, float angle, float pivot) {
    constexpr float kSquash = 0.2f;
    const float fromMiddle = inst.position.x;
    const float length = inst.scale.x;
    const float across = abs(sin(angle));
    const float along = abs(cos(angle));

    if (abs(fromMiddle) > kFarthest) {
        inst.color.a = 0.0f;
    }

    inst.position.x = pivot + (fromMiddle - pivot) * cos(angle);
    inst.position.z = kSquash * fromMiddle * sin(angle);
    inst.scale.x = max(length * along, 0.035f) + 0.4f * kStripDepth * across;
    inst.scale.z = kStripDepth * along + max(kSquash * length, 0.05f) * across;
}

float3 pieceColor(const device Day11Piece& piece, constant Day11StripParams& params) {
    const float3 dead = float3(0.07f, 0.09f, 0.13f) * (1.0f + 1.5f * piece.heat);
    const float3 alive = aoc::heatColor(0.12f + 0.88f * piece.heat);
    const float3 rest = piece.live != 0 ? alive : dead;
    const float3 moving = mix(rest, float3(0.55f, 0.85f, 1.0f), piece.moves != 0 ? 0.45f * params.highlight : 0.0f);

    return mix(moving, float3(1.0f), piece.live != 0 ? 0.5f * params.flash : 0.0f);
}

/// Moves a piece as far as the instruction has come.
void move(thread AoCInstance& inst, constant Day11StripParams& params) {
    switch (params.motion) {
        case DAY11_FOLD:
            fold(inst, params.angle, params.pivot);
            break;
        case DAY11_SPIN:
            spin(inst, params.angle, params.pivot);
            break;
        default:
            inst.position.x += params.shift;
            inst.position.y += params.lift;
            break;
    }
}

/// The character of a label at `index`. Only '<' is missing from the font.
uchar labelCharacter(const device Day11Label& label, uint index) {
    const uint4 packed = index < 16 ? label.head : label.tail;
    const uint place = index % 16;

    return uchar((packed[place / 4] >> (8 * (place % 4))) & 0xffu);
}

bool glyphPixel(uchar character, uint column, uint row) {
    if (character == '<') {
        return aoc::glyphPixel('>', 4 - column, row);
    }

    return aoc::glyphPixel(character, column, row);
}

}  // namespace

/// Draws part 2's paper strip.
///
/// Inputs (from `Day11Scene`):
///   pieces    [buffer(0)]  Every state's pieces; this one's are `firstPiece ..< firstPiece + pieceCount`.
///   instances [buffer(1)]  Boxes to draw.
///   params    [buffer(2)]  Which pieces to draw, the view, and how far the instruction has come.
///
/// GPU computation: one thread per box places its piece, and moves it if the instruction does.
///
/// Output -> the renderer (`instances`).
[[kernel]] void day11_strip(const device Day11Piece* pieces [[buffer(0)]], device AoCInstance* instances [[buffer(1)]],
                            constant Day11StripParams& params [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= params.pieceCount) {
        instances[i] = hidden();
        return;
    }

    const device Day11Piece& piece = pieces[params.firstPiece + i];
    const float left = float(piece.first - params.anchor) * params.scale;
    const float right = float(piece.end - params.anchor) * params.scale;
    const float height = piece.height * params.grown;
    AoCInstance inst;

    inst.position = float3(0.5f * (left + right), 0.5f * height, 0.0f);
    inst.scale = float3(max(right - left, 0.035f), height, kStripDepth);
    inst.color = float4(pieceColor(piece, params), 1.0f);

    if (piece.moves != 0) {
        inst.scale.z *= 1.04f;  // In front where it overlaps what stays.
        move(inst, params);
    }

    inst.position.x -= params.viewX;
    instances[i] = abs(inst.position.x) - 0.5f * inst.scale.x > kFarthest ? hidden() : inst;
}

/// Draws the boxes the CPU placed.
///
/// Inputs (from `Day11Scene`):
///   boxes     [buffer(0)]  This frame's `count` boxes.
///   instances [buffer(1)]  Boxes to draw.
///   count     [buffer(2)]  How many there are; the rest of `instances` is hidden.
///
/// GPU computation: copies them.
///
/// Output -> the renderer (`instances`).
[[kernel]] void day11_boxes(const device AoCInstance* boxes [[buffer(0)]], device AoCInstance* instances [[buffer(1)]],
                            constant uint& count [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    instances[i] = i < count ? boxes[i] : hidden();
}

/// Draws the text.
///
/// Inputs (from `Day11Scene`):
///   labels    [buffer(0)]  This frame's `count` labels.
///   instances [buffer(1)]  Boxes to draw.
///   count     [buffer(2)]  How many labels there are; the rest of `instances` is hidden.
///
/// GPU computation: one thread per glyph pixel; unset pixels are hidden.
///
/// Output -> the renderer (`instances`).
[[kernel]] void day11_labels(const device Day11Label* labels [[buffer(0)]], device AoCInstance* instances [[buffer(1)]],
                             constant uint& count [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    const uint glyph = i / DAY11_GLYPH_BOXES;
    const uint labelIndex = glyph / DAY11_LABEL_CHARS;

    instances[i] = hidden();

    if (labelIndex >= count) {
        return;
    }

    const device Day11Label& label = labels[labelIndex];
    const uint place = glyph % DAY11_LABEL_CHARS;
    const uint column = (i % DAY11_GLYPH_BOXES) % 5;
    const uint row = (i % DAY11_GLYPH_BOXES) / 5;

    if (place >= label.length || !glyphPixel(labelCharacter(label, place), column, row)) {
        return;
    }

    const float columns = float(6 * label.length - 1);
    const float x = float(6 * place + column) + 0.5f - 0.5f * columns;
    const float y = 3.0f - float(row);
    AoCInstance inst;

    inst.position = label.center + float3(x, y, 0.0f) * label.pixel;
    inst.scale = float3(label.pixel);
    inst.color = label.color;
    instances[i] = inst;
}
