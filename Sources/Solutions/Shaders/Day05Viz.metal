// Day 5 — Rhythmic Factory (visualization kernels)
//
// The microwave's front panel, playing one press sequence per number found:
//   * the LED: seven-segment digits showing the display, starting from 0 for every sequence
//   * the keypad: each key goes down as it is pressed
//   * the receipt: one row per press so far, the key's label and the display after it
//   * the running sum (green) and how many numbers were found (amber)
// The minimap is every display 0...9999, lit as it is found (colored by how many presses it took).
//
// Timeline (Day05Scene): one item per number, in the order the search finds it (part 1: shortest
// sequence first; part 2: breadth-first rounds). Within an item, the screen resets to 0, the keys
// are pressed one by one (`presses`), and the number is added to the sum. A slow start, then faster.
#include "AoCKernels.h"
#include "AoCShared.h"
#include "Day05Types.h"

using namespace metal;

namespace {

constant float3 kBody = float3(0.15f, 0.15f, 0.17f);
constant float3 kWindow = float3(0.015f, 0.015f, 0.02f);
constant float3 kPaper = float3(0.86f, 0.84f, 0.78f);
constant float3 kInk = float3(0.12f, 0.12f, 0.14f);
constant float3 kRedInk = float3(0.72f, 0.10f, 0.08f);
constant float3 kLedOn = float3(1.0f, 0.16f, 0.10f);
constant float3 kSumOn = float3(0.30f, 1.0f, 0.40f);
constant float3 kCountOn = float3(1.0f, 0.68f, 0.15f);
constant float3 kKey = float3(0.24f, 0.25f, 0.28f);
constant float3 kKeyLit = float3(1.0f, 0.78f, 0.30f);
constant float3 kLabel = float3(0.92f, 0.92f, 0.95f);

constant float kKeyHeight = 1.5f;
constant float kKeyPitchY = 2.0f;
constant float kKeyGap = 0.5f;
constant float kKeyPixel = 0.15f;

/// The words beside the sum and the count.
constant uchar kWords[10] = {'s', 'u', 'm', ' ', ' ', 'f', 'o', 'u', 'n', 'd'};

/// Segment centers a, b, c, d, e, f, g of a digit of height 2, before the slant.
constant float2 kSegmentAt[7] = {float2(0.0f, 1.0f),   float2(0.5f, 0.5f),  float2(0.5f, -0.5f), float2(0.0f, -1.0f),
                                 float2(-0.5f, -0.5f), float2(-0.5f, 0.5f), float2(0.0f, 0.0f)};

/// Segments a..g (bits 0...6) lit for each digit.
constant uchar kSegments[10] = {0x3f, 0x06, 0x5b, 0x4f, 0x66, 0x6d, 0x7d, 0x07, 0x7f, 0x6f};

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

ulong power10(uint n) {
    ulong p = 1;

    for (uint k = 0; k < n; ++k) {
        p *= 10;
    }

    return p;
}

/// Digit `slot` (0 = leftmost) of `value` right-aligned in `slots` places, or -1 for a leading blank.
int digitAt(ulong value, uint slot, uint slots) {
    const uint place = slots - 1u - slot;

    if (place >= 20u) {
        return -1;
    }

    const ulong p = power10(place);

    if (place > 0u && value < p) {
        return -1;
    }

    return int((value / p) % 10);
}

/// Segment `seg` of a seven-segment digit centered at `center` (height 2·size), slanted like an LED.
AoCInstance segment(int digit, uint seg, float3 center, float size, float3 on, float glow) {
    const bool horizontal = seg == 0u || seg == 3u || seg == 6u;
    const float2 offset = kSegmentAt[seg] * size;
    const float3 position = center + float3(offset.x + offset.y * 0.12f, offset.y, 0.0f);
    const float3 scale =
        horizontal ? float3(0.78f * size, 0.17f * size, 0.12f) : float3(0.17f * size, 0.80f * size, 0.12f);
    const bool lit = digit >= 0 && ((kSegments[digit] >> seg) & 1u) != 0;
    const float3 color = lit ? mix(on, float3(1.0f, 0.95f, 0.85f), glow) : on * 0.06f;

    return box(position, scale, color);
}

/// A 5x7 glyph pixel at text position (`column` characters from `origin`, `col`, `row`).
AoCInstance glyph(uchar c, uint pixel, float3 origin, float column, float size, float3 color) {
    const uint col = pixel % 5u;
    const uint row = pixel / 5u;

    if (!aoc::glyphPixel(c, col, row)) {
        return hidden();
    }

    const float x = origin.x + (column * 6.0f + float(col)) * size;
    const float y = origin.y + (3.0f - float(row)) * size;

    return box(float3(x, y, origin.z), float3(size * 0.9f, size * 0.9f, 0.06f), color);
}

uint labelLength(const device uchar* labels, uint button) {
    uint length = 0;

    while (length < DAY05_LABEL_CHARS && labels[button * DAY05_LABEL_CHARS + length] != 0) {
        ++length;
    }

    return length;
}

// ---- What the item being played shows ----

/// Presses of the current item whose result the LED shows.
uint shownPresses(const device Day05Item* items, constant Day05VizParams& p) {
    if (p.state.item == DAY05_NONE) {
        return 0;
    }

    return min(uint(p.state.presses + 0.5f), items[p.state.item].presses);
}

ulong displayed(const device Day05Item* items, const device Day05Step* steps, constant Day05VizParams& p) {
    if (p.state.item == DAY05_NONE) {
        return 0;
    }

    const uint shown = shownPresses(items, p);

    return shown == 0u ? 0ul : steps[items[p.state.item].first + shown - 1u].value;
}

/// How far `button` is pushed down (0...1): the key of the press under way bobs down and up.
float keyDepth(uint button, const device Day05Item* items, const device Day05Step* steps, constant Day05VizParams& p) {
    if (p.state.item == DAY05_NONE) {
        return 0.0f;
    }

    const Day05Item item = items[p.state.item];
    const uint next = uint(p.state.presses);

    if (next >= item.presses || steps[item.first + next].button != button) {
        return 0.0f;
    }

    return sin(M_PI_F * fract(p.state.presses));
}

// ---- Instances ----

AoCInstance panelBox(uint k, constant Day05VizParams& p) {
    const float3 lo = float3(p.panel.bounds.xy, 0.0f);
    const float3 hi = float3(p.panel.bounds.zw, 0.0f);
    const float leftWidth = 2.0f * (p.panel.centerX - lo.x);

    switch (k) {
        case 0:
            return box(float3((lo.xy + hi.xy) * 0.5f, -0.4f), float3(hi.xy - lo.xy, 0.8f), kBody);
        case 1:  // LED window
            return box(float3(p.panel.centerX, p.metrics.ledY, 0.02f),
                       float3(float(p.panel.digits) * 1.9f + 1.2f, 3.4f, 0.06f), kWindow);
        case 2: {  // sum and count window
            const float top = p.metrics.sumY + 1.0f;
            const float bottom = p.metrics.countY - 1.0f;

            return box(float3(p.panel.centerX, (top + bottom) * 0.5f, 0.02f),
                       float3(leftWidth - 1.0f, top - bottom, 0.06f), kWindow);
        }
        case 3: {  // receipt paper
            const float width = float(DAY05_TAPE_CHARS) * 6.0f * p.metrics.tapePitch * 0.11f + 0.8f;
            const float top = p.metrics.tapeTop + 0.4f;
            const float bottom = lo.y + 0.6f;

            return box(float3(p.metrics.tapeLeft - 0.4f + width * 0.5f, (top + bottom) * 0.5f, 0.03f),
                       float3(width, top - bottom, 0.04f), kPaper);
        }
        default:  // keypad well
        {
            const uint rows = (p.panel.buttonCount + p.panel.columns - 1u) / p.panel.columns;
            const float width = float(p.panel.columns) * (p.panel.keyWidth + kKeyGap) + 0.5f;
            const float height = float(rows) * kKeyPitchY + 0.5f;

            return box(float3(p.panel.centerX, p.metrics.keyTop - height * 0.5f + 0.5f, 0.01f),
                       float3(width, height, 0.04f), kWindow * 3.0f);
        }
    }
}

AoCInstance ledSegment(uint k, const device Day05Item* items, const device Day05Step* steps,
                       constant Day05VizParams& p) {
    const uint slot = k / 7u;
    const ulong value = displayed(items, steps, p);
    const float pitch = 1.9f;
    const float x = p.panel.centerX + (float(slot) - float(p.panel.digits - 1u) * 0.5f) * pitch;
    // A flash on each new display: brightest right after the press lands.
    const float since = p.state.presses + 0.5f - floor(p.state.presses + 0.5f);
    const float glow =
        p.state.item == DAY05_NONE || shownPresses(items, p) == 0u ? 0.0f : 0.5f * saturate(1.0f - since * 2.5f);

    return segment(digitAt(value, slot, p.panel.digits), k % 7u, float3(x, p.metrics.ledY, 0.08f), 1.15f, kLedOn, glow);
}

AoCInstance key(uint k, const device uchar* labels, const device Day05Item* items, const device Day05Step* steps,
                constant Day05VizParams& p) {
    const uint button = k / DAY05_KEY;
    const uint part = k % DAY05_KEY;
    const uint row = button / p.panel.columns;
    const uint column = button % p.panel.columns;
    const uint inRow = min(p.panel.columns, p.panel.buttonCount - row * p.panel.columns);
    const float x = p.panel.centerX + (float(column) - float(inRow - 1u) * 0.5f) * (p.panel.keyWidth + kKeyGap);
    const float y = p.metrics.keyTop - kKeyHeight * 0.5f - float(row) * kKeyPitchY;
    const float depth = keyDepth(button, items, steps, p);
    const float front = 0.55f - 0.35f * depth;

    if (part == 0u) {
        return box(float3(x, y, front - 0.25f), float3(p.panel.keyWidth, kKeyHeight, 0.5f), mix(kKey, kKeyLit, depth));
    }

    const uint length = labelLength(labels, button);
    const uint c = (part - 1u) / 35u;

    if (c >= length) {
        return hidden();
    }

    const float3 origin =
        float3(x - (float(length) * 6.0f - 1.0f) * 0.5f * kKeyPixel + 0.5f * kKeyPixel, y, front + 0.03f);

    return glyph(labels[button * DAY05_LABEL_CHARS + c], (part - 1u) % 35u, origin, float(c), kKeyPixel,
                 mix(kLabel, kInk, depth));
}

AoCInstance receipt(uint k, const device uchar* labels, const device Day05Item* items, const device Day05Step* steps,
                    constant Day05VizParams& p) {
    const uint row = k / DAY05_TAPE_ROW;
    const uint part = k % DAY05_TAPE_ROW;

    if (p.state.item == DAY05_NONE || row >= shownPresses(items, p)) {
        return hidden();
    }

    const Day05Step step = steps[items[p.state.item].first + row];
    const float pixel = p.metrics.tapePitch * 0.11f;
    const float y = p.metrics.tapeTop - (float(row) + 0.5f) * p.metrics.tapePitch;
    const bool newest = row + 1u == shownPresses(items, p);

    if (part == 0u) {
        if (!newest) {
            return hidden();
        }

        const float width = float(DAY05_TAPE_CHARS) * 6.0f * pixel + 0.4f;

        return box(float3(p.metrics.tapeLeft - 0.2f + width * 0.5f, y, 0.06f),
                   float3(width, p.metrics.tapePitch * 0.92f, 0.02f), float3(1.0f, 0.93f, 0.55f));
    }

    const uint c = (part - 1u) / 35u;
    const float3 origin = float3(p.metrics.tapeLeft, y, 0.08f);

    if (c < DAY05_LABEL_CHARS) {
        if (c >= labelLength(labels, step.button)) {
            return hidden();
        }

        return glyph(labels[step.button * DAY05_LABEL_CHARS + c], (part - 1u) % 35u, origin, float(c), pixel, kInk);
    }

    // The display after this press, right-aligned in the last 7 characters.
    const uint slot = c - (DAY05_TAPE_CHARS - 7u);

    if (c < DAY05_TAPE_CHARS - 7u) {
        return hidden();
    }

    const int digit = digitAt(step.value, slot, 7u);

    if (digit < 0) {
        return hidden();
    }

    return glyph(uchar('0' + digit), (part - 1u) % 35u, origin, float(c), pixel, kRedInk);
}

AoCInstance counter(uint k, ulong value, uint slots, float y, float3 on, float glow, constant Day05VizParams& p) {
    const uint slot = k / 7u;
    const float size = 0.62f;
    const float pitch = 1.1f;
    const float x = p.panel.rightX - (float(slots - 1u - slot) + 0.5f) * pitch;

    return segment(digitAt(value, slot, slots), k % 7u, float3(x, y, 0.08f), size, on, glow);
}

AoCInstance word(uint k, constant Day05VizParams& p) {
    const uint c = k / 35u;
    const float y = c < 5u ? p.metrics.sumY : p.metrics.countY;
    const float left = p.panel.centerX - (p.panel.rightX - p.panel.centerX) + 0.3f;

    return glyph(kWords[c], k % 35u, float3(left, y, 0.08f), float(c % 5u), 0.16f, float3(0.6f, 0.62f, 0.66f));
}

AoCInstance cell(uint v, const device Day05Item* items, const device uint* order, constant Day05VizParams& p) {
    const float3 position = float3(float(v % 100u), 0.0f, float(v / 100u));
    const uint item = order[v];

    if (item != DAY05_NONE && item == p.state.item) {
        return box(position + float3(0.0f, 0.6f, 0.0f), float3(1.6f, 1.2f, 1.6f), float3(1.0f));
    }

    if (item == DAY05_NONE || item >= p.state.found) {
        return box(position, float3(0.9f, 0.1f, 0.9f), float3(0.07f, 0.07f, 0.08f));
    }

    const float t = float(items[item].presses) / float(max(p.state.maxPresses, 1u));
    const float lift = 0.15f + 0.5f * t;

    return box(position + float3(0.0f, lift * 0.5f, 0.0f), float3(0.9f, lift, 0.9f), aoc::heatColor(t));
}

}  // namespace

/// Writes every box of the panel and the minimap for the current frame.
///
/// Inputs (from `Day05Scene`):
///   items     [buffer(0)]  numbers in the order they are found, each with its press sequence.
///   steps     [buffer(1)]  the presses: button and display after it.
///   order     [buffer(2)]  DAY05_SCREEN entries: which item each display 0...9999 is, or DAY05_NONE.
///   labels    [buffer(3)]  DAY05_LABEL_CHARS characters per button, 0-padded.
///   instances [buffer(4)]  `params.mainCount + DAY05_MINI` boxes.
///   params    [buffer(5)]  `Day05VizParams`.
///
/// GPU computation: one thread per box, laid out as in Day05Types.h.
///
/// Output -> the renderer draws `instances`.
namespace {

AoCInstance hudOrMiniBox(uint i, uint sum, uint count, uint text, const device Day05Item* items,
                         const device uint* order, constant Day05VizParams& p) {
    const float settle = saturate(1.0f - p.state.sumAge);
    const float pulse = p.state.finale * (0.5f + 0.5f * sin(p.state.time * 5.0f));

    if (i < count) {
        const uint k = i - sum;

        return k / 7u >= p.panel.sumDigits ? hidden()
                                           : counter(k, p.state.sum, p.panel.sumDigits, p.metrics.sumY, kSumOn,
                                                     max(settle * settle * 0.6f, pulse * 0.5f), p);
    }

    if (i < text) {
        return counter(i - count, ulong(p.state.found), DAY05_COUNT_DIGITS, p.metrics.countY, kCountOn,
                       settle * settle * 0.4f, p);
    }

    if (i < p.panel.mainCount) {
        return word(i - text, p);
    }

    if (i == p.panel.mainCount) {
        return box(float3(49.5f, -0.15f, 49.5f), float3(102.0f, 0.2f, 102.0f), float3(0.03f, 0.03f, 0.035f));
    }

    return cell(i - p.panel.mainCount - 1u, items, order, p);
}

}  // namespace

[[kernel]] void day05_instances(const device Day05Item* items [[buffer(0)]],
                                const device Day05Step* steps [[buffer(1)]], const device uint* order [[buffer(2)]],
                                const device uchar* labels [[buffer(3)]], device AoCInstance* instances [[buffer(4)]],
                                constant Day05VizParams& p [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    const uint led = DAY05_PANEL;
    const uint keys = led + p.panel.digits * 7u;
    const uint tape = keys + p.panel.buttonCount * DAY05_KEY;
    const uint sum = tape + DAY05_TAPE * DAY05_TAPE_ROW;
    const uint count = sum + DAY05_SUM_DIGITS * 7u;
    const uint text = count + DAY05_COUNT_DIGITS * 7u;

    if (i >= p.panel.mainCount + DAY05_MINI) {
        return;
    }

    AoCInstance out;

    if (i < led) {
        out = panelBox(i, p);
    } else if (i < keys) {
        out = ledSegment(i - led, items, steps, p);
    } else if (i < tape) {
        out = key(i - keys, labels, items, steps, p);
    } else if (i < sum) {
        out = receipt(i - tape, labels, items, steps, p);
    } else {
        out = hudOrMiniBox(i, sum, count, text, items, order, p);
    }

    instances[i] = out;
}
