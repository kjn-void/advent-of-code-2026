// Day 11 — structs shared between Day11.swift and Day11.metal.
#ifndef DAY11_TYPES_H
#define DAY11_TYPES_H

#include <simd/simd.h>

#include "AoCShared.h"

/// `Day11Instruction.condition`
#define DAY11_ALWAYS  0u  ///< Unconditional.
#define DAY11_IF_LESS 1u  ///< Runs only if acc < limit.
#define DAY11_IF_MORE 2u  ///< Runs only if acc > limit.

/// One line of the logistics software: acc = sign * acc + operand, if the condition holds.
typedef struct Day11Instruction {
    int64_t operand;
    int64_t limit;       ///< The Y of `if acc < Y` / `if acc > Y`.
    int32_t sign;        ///< +1 for `acc + X`, -1 for `X - acc`.
    uint32_t condition;  ///< DAY11_ALWAYS, DAY11_IF_LESS or DAY11_IF_MORE.
} Day11Instruction;

AOC_ASSERT_SIZE(Day11Instruction, 24);

/// One step of part 2's count: it changes by `delta` between accumulator `position - 1` and
/// `position`.
typedef struct Day11Step {
    int64_t position;
    int64_t delta;
} Day11Step;

AOC_ASSERT_SIZE(Day11Step, 16);

typedef struct Day11Params {
    int64_t item;               ///< The item number, 2026: what part 1 starts from and part 2 looks for.
    uint32_t instructionCount;  ///< Instructions in the program.
    uint32_t pad;
} Day11Params;

AOC_ASSERT_SIZE(Day11Params, 16);

// MARK: - Visualization

/// Characters one label can hold.
#define DAY11_LABEL_CHARS 32u
/// Boxes per character: the pixels of a 5x7 glyph.
#define DAY11_GLYPH_BOXES 35u

/// `Day11StripParams.motion`: what happens to the pieces that move.
#define DAY11_SLIDE 0u  ///< They move sideways.
#define DAY11_FOLD  1u  ///< They turn over the pivot like a page.
#define DAY11_SPIN  2u  ///< The whole strip turns round like a turntable.

/// A stretch of part 2's paper strip with the same number of location IDs at every accumulator value.
typedef struct Day11Piece {
    int64_t first;   ///< First accumulator value.
    int64_t end;     ///< One past the last.
    float height;    ///< World units.
    float heat;      ///< 0 for one location ID, 1 for as many as the answer.
    uint32_t moves;  ///< 1 if the next instruction moves it.
    uint32_t live;   ///< 1 if it may still end up at the item number.
} Day11Piece;

AOC_ASSERT_SIZE(Day11Piece, 32);

/// How to draw one state's pieces. World x = (accumulator - anchor) * scale - viewX, plus the motion.
typedef struct Day11StripParams {
    int64_t anchor;
    float scale;
    float viewX;
    float shift;  ///< DAY11_SLIDE: how far the moving pieces have slid.
    float lift;   ///< DAY11_SLIDE: how high they are.
    float pivot;  ///< DAY11_FOLD and DAY11_SPIN: what they turn around, before subtracting viewX.
    float angle;  ///< DAY11_FOLD and DAY11_SPIN: how far they have turned, in radians.
    float highlight;
    float flash;
    float grown;  ///< 0...1: how far the strip has risen from the floor.
    uint32_t motion;
    uint32_t firstPiece;
    uint32_t pieceCount;
} Day11StripParams;

AOC_ASSERT_SIZE(Day11StripParams, 56);

/// One line of text, standing upright and centered on `center`.
typedef struct Day11Label {
    simd_float3 center;
    simd_float4 color;
    simd_uint4 head;  ///< The first 16 characters, packed.
    simd_uint4 tail;  ///< The next 16.
    uint32_t length;
    float pixel;  ///< Size of a glyph's pixel.
    uint32_t pad[2];
} Day11Label;

AOC_ASSERT_SIZE(Day11Label, 80);

#endif  // DAY11_TYPES_H
