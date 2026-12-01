// Day 1 — Dusty Shed
#include "AoCKernels.h"
#include "Day01Types.h"

using namespace metal;

/// One atomic increment per ID: counts[id] += 1.
[[kernel]] void day01_histogram(const device uint* ids [[buffer(0)]], device atomic_uint* counts [[buffer(1)]],
                                constant Day01Params& params [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= params.count) {
        return;
    }
    atomic_fetch_add_explicit(&counts[ids[i]], 1u, memory_order_relaxed);
}

// ---------------------------------------------------------------------------------------------
// Visualisation: the leaderboard race (see Day01Scene). One thread per instance: first
// DAY01_MAX_ROWS rows of DAY01_ROW_ELEMENTS each, then a place label per board row.
// ---------------------------------------------------------------------------------------------

static_assert(DAY01_ROW_ELEMENTS ==
                  (DAY01_ID_DIGITS + 2 * DAY01_COUNT_DIGITS + DAY01_PLACE_DIGITS) * DAY01_GLYPH_PIXELS + 1 +
                      DAY01_SPARKS,
              "DAY01_ROW_ELEMENTS out of date");
static_assert(DAY01_RANK_LABEL_ELEMENTS == DAY01_PLACE_DIGITS * DAY01_GLYPH_PIXELS,
              "DAY01_RANK_LABEL_ELEMENTS out of date");

namespace {

constant float kRowHeight = 12.0f;  // keep in step with Day01Scene.rowHeight
constant float kAdvance = 6.0f;     // glyph advance (5 px + 1 gap)
constant float kBarMax = 48.0f;     // bar length of the final top count
constant float3 kWhite = float3(0.95f, 0.96f, 1.0f);
constant float3 kGold = float3(1.0f, 0.78f, 0.22f);
constant float3 kSilver = float3(0.80f, 0.83f, 0.90f);
constant float3 kBronze = float3(0.80f, 0.48f, 0.22f);
constant float3 kField = float3(0.16f, 0.36f, 0.66f);
constant float3 kDarkGrey = float3(0.24f, 0.25f, 0.28f);  // part 2's last three

/// Bar colour by medal position (0 = gold, 1 = silver, 2 = bronze, 3+ = the field), blended
/// between neighbours so an overtake changes colour as it happens.
float3 medalColor(float position) {
    const float3 colors[4] = {kGold, kSilver, kBronze, kField};
    const float x = clamp(position, 0.0f, 3.0f);
    const uint lo = min(uint(x), 2u);
    return mix(colors[lo], colors[lo + 1], x - float(lo));
}

/// Colour of the bar at `place` (0 = first): medals for the front three, the field colour after;
/// in part 2 the last three, its answer, are dark grey.
float3 standingsColor(float place, uint part, uint racers) {
    if (part == 2 && place > float(racers) - 3.5f) {
        return kDarkGrey;
    }
    return medalColor(place);
}

constant uint kIDEnd = DAY01_ID_DIGITS * DAY01_GLYPH_PIXELS;
constant uint kCountEnd = kIDEnd + DAY01_COUNT_DIGITS * DAY01_GLYPH_PIXELS;
constant uint kOldCountEnd = kCountEnd + DAY01_COUNT_DIGITS * DAY01_GLYPH_PIXELS;
constant uint kBar = kOldCountEnd;
constant uint kSparksEnd = kBar + 1 + DAY01_SPARKS;

uint digitCount(uint value) {
    uint digits = 1;
    for (; value >= 10; value /= 10) {
        ++digits;
    }
    return digits;
}

/// Digit `index` (0 = leftmost) of `value`, which has `digits` digits.
uint digitAt(uint value, uint index, uint digits) {
    for (uint i = index + 1; i < digits; ++i) {
        value /= 10;
    }
    return value % 10;
}

/// Ball dropped onto the floor: three ever smaller bounces, at rest at x = 1.
float bounceOut(float x) {
    const float n = 7.5625f;
    const float d = 2.75f;
    if (x < 1.0f / d) {
        return n * x * x;
    }
    if (x < 2.0f / d) {
        x -= 1.5f / d;
        return n * x * x + 0.75f;
    }
    if (x < 2.5f / d) {
        x -= 2.25f / d;
        return n * x * x + 0.9375f;
    }
    x -= 2.625f / d;
    return n * x * x + 0.984375f;
}

/// Pseudo-random unit-ish direction for burst particles, biased upwards.
float3 burstDirection(uint seed) {
    const uint h = aoc::hash(seed);
    const float angle = float(h & 0xffffu) / 65535.0f * 2.0f * M_PI_F;
    const float lift = float((h >> 16) & 0xffu) / 255.0f;
    return float3(cos(angle), 0.4f + abs(sin(angle)) + lift, 0.6f + lift);
}

bool glyph(uint digit, uint pixel) {
    return aoc::glyphPixel(uchar('0' + digit), pixel % 5, pixel / 5);
}

float3 glyphOffset(uint pixel) {
    return float3(float(pixel % 5), float(6 - pixel / 5), 0.0f);
}

/// Pixel `pixel` of digit `d` (0 = ones) of a place number, right-aligned to end just left of the
/// IDs. False when that pixel is blank.
bool placePixel(uint place, uint d, uint pixel, thread float3& offset) {
    const uint digits = digitCount(place);
    if (place == 0 || d >= digits || !glyph(digitAt(place, digits - 1 - d, digits), pixel)) {
        return false;
    }
    offset = float3(-4.0f - float(d + 1) * kAdvance, 0.0f, 0.0f) + glyphOffset(pixel);
    return true;
}

}  // namespace

[[kernel]] void day01_instances(constant Day01Row* rows [[buffer(0)]], device AoCInstance* out [[buffer(1)]],
                                constant Day01VizParams& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    const uint rowElements = DAY01_MAX_ROWS * DAY01_ROW_ELEMENTS;
    if (i >= rowElements + p.boardSize * DAY01_RANK_LABEL_ELEMENTS) {
        return;
    }
    AoCInstance hidden;
    hidden.position = float3(0.0f);
    hidden.scale = float3(0.0f);
    hidden.color = float4(0.0f);

    // ---- part 1: fixed place labels 1..boardSize, the rows swap places beside them ----
    if (i >= rowElements) {
        const uint li = i - rowElements;
        const uint k = li / DAY01_RANK_LABEL_ELEMENTS;
        const uint d = (li % DAY01_RANK_LABEL_ELEMENTS) / DAY01_GLYPH_PIXELS;  // 0 = ones
        float3 offset;
        if (p.part != 1 || k >= p.places || !placePixel(p.firstPlace + k, d, li % DAY01_GLYPH_PIXELS, offset)) {
            out[i] = hidden;
            return;
        }
        AoCInstance inst;
        inst.position = float3(0.0f, -float(k) * kRowHeight, 0.0f) + offset;
        inst.scale = float3(0.92f, 0.92f, 1.0f);
        inst.color = float4(float3(0.42f), 1.0f);
        out[i] = inst;
        return;
    }

    const uint r = i / DAY01_ROW_ELEMENTS;
    const uint e = i % DAY01_ROW_ELEMENTS;
    if (r >= p.rowCount) {
        out[i] = hidden;
        return;
    }
    const Day01Row row = rows[r];
    const float h = p.highlight;
    const bool winner = row.winner != 0;
    // Fade out within half a row past either edge of the board; losers step back once the result
    // is in.
    // Rows are placed relative to the view's top place (0 in part 1; part 2 pans down the field).
    const float rel = row.rank - p.viewTop;
    float alpha = saturate(1.0f + 2.0f * rel) * saturate(2.0f * (float(p.boardSize) - 0.5f - rel));
    alpha *= winner ? 1.0f : mix(1.0f, 0.22f, h);

    // Climbing rows swing towards the viewer (and pass in front), sinking rows step back.
    const float z = clamp(-row.velocity * 3.0f, -4.0f, 9.0f);
    const float3 base = float3(0.0f, -rel * kRowHeight, z);  // part 2 scrolls the standings past the view
    const float grow = 1.0f + 0.03f * max(z, 0.0f);

    // The latest count increment: old number bursts, bar grows, new number drops in and bounces.
    const float x = row.pop;
    const bool popping = x >= 0.0f && x < 1.0f;
    const float unit = kBarMax / float(max(p.maxCount, 1u));
    const float barCount =
        popping ? float(row.count - 1) + aoc::easeOutBack(aoc::linear(x, 0.1f, 0.6f)) : float(row.count);
    const float barStart = float(p.idDigits) * kAdvance + 2.0f;
    const float barLength = 1.0f + barCount * unit;
    const float countX = barStart + barLength + 3.0f;

    AoCInstance inst;
    float3 pos;
    float size = grow;
    float3 color;

    if (e < kIDEnd) {
        // ---- the ID, right-aligned so the digits line up ----
        const uint d = e / DAY01_GLYPH_PIXELS;
        const uint pixel = e % DAY01_GLYPH_PIXELS;
        const uint digits = digitCount(row.id);
        const uint lead = p.idDigits - min(digits, p.idDigits);
        // Once the finale lifts the answer IDs off their rows, it draws them.
        if ((winner && p.liftOff != 0) || d >= p.idDigits || d < lead ||
            !glyph(digitAt(row.id, d - lead, digits), pixel)) {
            out[i] = hidden;
            return;
        }
        pos = base + float3(float(d) * kAdvance, 0.0f, 0.0f) + glyphOffset(pixel);
        color = kWhite;
    } else if (e < kCountEnd) {
        // ---- the count: drops in from above and bounces, then squashes and flashes ----
        const uint d = (e - kIDEnd) / DAY01_GLYPH_PIXELS;
        const uint pixel = e % DAY01_GLYPH_PIXELS;
        const uint digits = digitCount(row.count);
        if (d >= digits || (popping && x < 0.15f) || !glyph(digitAt(row.count, d, digits), pixel)) {
            out[i] = hidden;
            return;
        }
        float drop = 0.0f;
        float squash = 0.0f;
        float flash = 0.0f;
        if (popping) {
            drop = 1.0f - bounceOut(aoc::linear(x, 0.15f, 0.6f));
            squash = aoc::springBack(aoc::linear(x, 0.45f, 1.0f));
            flash = 1.0f - aoc::linear(x, 0.45f, 0.9f);
        }
        pos = base + float3(countX + float(d) * kAdvance, 16.0f * drop, 0.0f) + glyphOffset(pixel);
        size *= 1.0f + 0.45f * squash;
        color = mix(kWhite, kGold, flash);
    } else if (e < kOldCountEnd) {
        // ---- the previous count bursts into candy-coloured bits ----
        const uint d = (e - kCountEnd) / DAY01_GLYPH_PIXELS;
        const uint pixel = e % DAY01_GLYPH_PIXELS;
        const uint old = row.count - 1;
        const uint digits = digitCount(old);
        if (!popping || old == 0 || x >= 0.4f || d >= digits || !glyph(digitAt(old, d, digits), pixel)) {
            out[i] = hidden;
            return;
        }
        const float b = aoc::linear(x, 0.0f, 0.4f);
        const float oldX = barStart + 1.0f + float(old) * unit + 3.0f;
        pos = base + float3(oldX + float(d) * kAdvance, 0.0f, 0.0f) + glyphOffset(pixel);
        pos += burstDirection(i * 7919u + row.id) * aoc::easeOutCubic(b) * 9.0f;
        pos.y -= 10.0f * b * b;
        size *= 1.0f - b;
        color = mix(kGold, aoc::idColor(i), b);
    } else if (e == kBar) {
        // ---- the bar: medal colours for the answer places (the front three in part 1, the last
        // three counted from the back in part 2), the field colour elsewhere; flashes on a tick ----
        pos = base + float3(barStart + barLength * 0.5f, 3.0f, -1.2f);
        color = standingsColor(row.rank, p.part, p.racers) * 0.85f;
        if (popping) {
            color = mix(color, float3(1.0f), 0.55f * (1.0f - aoc::linear(x, 0.0f, 0.35f)));
        }
        inst.position = pos;
        inst.scale = float3(barLength, 8.6f, 1.0f) * float3(1.0f, grow, 1.0f);
        inst.color = float4(color, alpha);
        out[i] = inst;
        return;
    } else if (e >= kSparksEnd) {
        // ---- part 2: the place travels with the row (the whole tail scrolls as newcomers join) ----
        const uint li = e - kSparksEnd;
        float3 offset;
        if (p.part != 2 || !placePixel(row.place, li / DAY01_GLYPH_PIXELS, li % DAY01_GLYPH_PIXELS, offset)) {
            out[i] = hidden;
            return;
        }
        pos = base + offset;
        color = float3(0.42f);
    } else {
        // ---- confetti when the new count lands ----
        const uint k = e - kBar - 1;
        if (!popping || x < 0.55f) {
            out[i] = hidden;
            return;
        }
        const float t = aoc::linear(x, 0.55f, 1.0f);
        const uint digits = digitCount(row.count);
        const float3 origin = base + float3(countX + float(digits) * kAdvance * 0.5f, 3.5f, 1.0f);
        const float angle =
            (float(k) + 0.5f * float(aoc::hash(k + row.id) & 0xffu) / 255.0f) / float(DAY01_SPARKS) * 2.0f * M_PI_F;
        pos = origin + float3(cos(angle), sin(angle), 0.3f) * aoc::easeOutCubic(t) * 10.0f;
        pos.y -= 5.0f * t * t;
        size = 1.1f * (1.0f - t);
        color = aoc::idColor(k * 31u + row.id * 7u);
    }

    inst.position = pos;
    inst.scale = float3(0.92f, 0.92f, 1.4f) * size;
    inst.color = float4(color, alpha);
    out[i] = inst;
}

// ---------------------------------------------------------------------------------------------
// Mini-map: the whole field, one thread per racer (slot = order of first draw), plus one for the
// bracket around the places the board shows. Places come from the precomputed standings table
// and ease exactly like the board's rows.
// ---------------------------------------------------------------------------------------------

namespace {

/// Place of `slot` after `line`; before its first draw, the place it enters at.
float placeAfter(int line, uint slot, uint firstDraw, const device uint* places, const device uint* placeStart,
                 const device uint* field) {
    const uint at = uint(max(line, int(firstDraw)));
    return slot < field[at] ? float(places[placeStart[at] + slot]) : 0.0f;
}

}  // namespace

[[kernel]] void day01_minimap(const device uint* places [[buffer(0)]], const device uint* placeStart [[buffer(1)]],
                              const device uint* field [[buffer(2)]], const device uint* draws [[buffer(3)]],
                              const device uint* drawStart [[buffer(4)]], device AoCInstance* out [[buffer(5)]],
                              constant Day01MinimapParams& p [[buffer(6)]], uint slot [[thread_position_in_grid]]) {
    if (slot > p.maxField + 1) {
        return;
    }
    const float rowHeight = p.size.y / float(max(p.maxField, 1u));
    AoCInstance inst;

    if (slot >= p.maxField) {
        // ---- the places shown on the board: a band behind the bars and a marker down the left
        // edge (at least 3 units tall, so it stays visible when the field is hundreds deep) ----
        const float rows = float(min(p.boardSize, p.racers));
        const float top = p.origin.y - p.windowTop * rowHeight;
        const float height = rows * rowHeight;
        const float fade = p.racers == 0 ? 0.0f : 1.0f - 0.6f * p.highlight;
        if (slot == p.maxField) {
            inst.position = float3(p.origin.x + p.size.x * 0.5f, top - height * 0.5f, -0.6f);
            inst.scale = float3(p.size.x + 3.0f, height + 0.6f, 0.2f);
            inst.color = float4(1.0f, 1.0f, 1.0f, 0.12f * fade);
        } else {
            const float marker = max(height, 3.0f);
            // Keep the marker inside the map when the window is at its top or bottom edge.
            const float centre =
                clamp(top - height * 0.5f, p.origin.y - p.size.y + marker * 0.5f, p.origin.y - marker * 0.5f);
            inst.position = float3(p.origin.x - 2.2f, centre, 0.0f);
            inst.scale = float3(1.2f, marker, 1.0f);
            inst.color = float4(kWhite, 0.85f * fade);
        }
        out[slot] = inst;
        return;
    }
    if (slot >= p.racers) {
        inst.position = float3(0.0f);
        inst.scale = float3(0.0f);
        inst.color = float4(0.0f);
        out[slot] = inst;
        return;
    }

    // Draws so far: binary search for the first draw after `line`.
    const uint begin = drawStart[slot];
    uint lo = begin;
    uint hi = drawStart[slot + 1];
    while (lo < hi) {
        const uint mid = (lo + hi) / 2;
        if (draws[mid] <= p.line) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    const uint count = lo - begin;
    const uint firstDraw = draws[begin];
    const float x = (p.time - float(draws[lo - 1])) / p.popSteps;  // latest draw's flash
    const bool flashing = x >= 0.0f && x < 1.0f;

    // Eased place: each change at line j eases in over overtakeSteps from time j (as on the board).
    const int window = int(ceil(p.overtakeSteps));
    const int first = int(p.line) - window;
    float place = placeAfter(first - 1, slot, firstDraw, places, placeStart, field);
    float previous = place;
    for (int j = max(first, 0); j <= int(p.line); ++j) {
        const float next = placeAfter(j, slot, firstDraw, places, placeStart, field);
        place += (next - previous) * smoothstep(0.0f, 1.0f, (p.time - float(j)) / p.overtakeSteps);
        previous = next;
    }

    const float unit = p.size.x / float(max(p.maxCount, 1u));
    const float grow = flashing ? aoc::easeOutBack(aoc::linear(x, 0.0f, 0.5f)) : 1.0f;
    const float length = max((float(count - 1) + grow) * unit, 0.4f);
    const bool onBoard = place > p.windowTop - 0.5f && place < p.windowTop + float(p.boardSize) - 0.5f;
    const bool answer = p.part == 1 ? place < 3.0f : place > float(p.racers) - 3.5f;
    float3 color = answer || place < 3.0f ? standingsColor(place, p.part, p.racers) : kField * (onBoard ? 1.0f : 0.6f);
    color *= mix(1.0f, answer ? 1.0f : 0.35f, p.highlight);
    float z = 0.0f;
    if (flashing) {
        const float f = (1.0f - x) * (1.0f - x);
        color = mix(color, float3(1.0f), f);
        z = 2.0f * f;
    }
    inst.position = float3(p.origin.x + length * 0.5f, p.origin.y - (place + 0.5f) * rowHeight, z);
    // A flash thickens the bar by a fixed amount: visible in a field of hundreds, not bloated in a
    // field of six.
    const float thickness = max(rowHeight * 0.85f, 0.06f) + (flashing ? 1.2f * (1.0f - x) : 0.0f);
    inst.scale = float3(length, thickness, 0.6f);
    inst.color = float4(color, 1.0f);
    out[slot] = inst;
}

// ---------------------------------------------------------------------------------------------
// Finale: the three answer IDs lift off their rows and fly to the top as "a x b x c"; the "x"
// signs pop in; the numbers accelerate into each other, squash, and burst; out of the flash the
// product drops in, overshoots and wobbles. Phases are fractions of `progress`.
// ---------------------------------------------------------------------------------------------

static_assert(DAY01_FINALE_ELEMENTS ==
                  (3 * DAY01_ID_DIGITS + 2 + DAY01_PRODUCT_DIGITS) * DAY01_GLYPH_PIXELS + 1 + DAY01_FINALE_SPARKS,
              "DAY01_FINALE_ELEMENTS out of date");

namespace {

constant float kLiftOff = 0.12f;    // IDs leave their rows (staggered)
constant float kArrived = 0.44f;    // all three in the equation
constant float kTimesIn = 0.40f;    // "x" signs pop in until kTimesIn + 0.1
constant float kSmash = 0.56f;      // numbers start accelerating into each other
constant float kImpact = 0.70f;     // they hit: burst, flash, product appears
constant float kProductIn = 0.80f;  // product has popped in
constant float kEquationScale = 1.6f;
constant float kProductScale = 2.6f;

uint digitCount64(ulong value) {
    uint digits = 1;
    for (; value >= 10; value /= 10) {
        ++digits;
    }
    return digits;
}

uint digitAt64(ulong value, uint index, uint digits) {
    for (uint i = index + 1; i < digits; ++i) {
        value /= 10;
    }
    return uint(value % 10);
}

}  // namespace

[[kernel]] void day01_finale(device AoCInstance* out [[buffer(0)]], constant Day01FinaleParams& p [[buffer(1)]],
                             uint i [[thread_position_in_grid]]) {
    if (i >= DAY01_FINALE_ELEMENTS) {
        return;
    }
    AoCInstance inst;
    inst.position = float3(0.0f);
    inst.scale = float3(0.0f);
    inst.color = float4(0.0f);
    const float f = p.progress;
    if (f < kLiftOff) {
        out[i] = inst;
        return;
    }

    // Equation layout in characters: a _ x _ b _ x _ c.
    uint digits[3];
    for (uint k = 0; k < 3; ++k) {
        digits[k] = digitCount(p.ids[k]);
    }
    const uint start[5] = {0, digits[0] + 1, digits[0] + 3, digits[0] + digits[1] + 4, digits[0] + digits[1] + 6};
    const float advance = kAdvance * kEquationScale;
    const float chars = float(digits[0] + digits[1] + digits[2] + 6);
    const float left = p.centerX - (chars * advance - kEquationScale) * 0.5f;
    // Smash: each number moves as a block towards the centre, faster and faster, and squashes
    // sideways (stretching up) just before impact.
    const float squeeze = 1.0f - pow(aoc::linear(f, kSmash, kImpact), 3.0f);
    const float squash = aoc::linear(f, kImpact - 0.035f, kImpact);
    const float squashX = 1.0f - 0.5f * squash;
    const float stretch = 1.0f + 0.4f * squash;
    const float burst = aoc::linear(f, kImpact, 0.9f);

    const uint tokenEnd = 3 * DAY01_ID_DIGITS * DAY01_GLYPH_PIXELS;
    const uint timesEnd = tokenEnd + 2 * DAY01_GLYPH_PIXELS;
    const uint productEnd = timesEnd + DAY01_PRODUCT_DIGITS * DAY01_GLYPH_PIXELS;
    const uint pixel = i % DAY01_GLYPH_PIXELS;

    float3 pos;
    float size;
    float3 color;
    float alpha = 1.0f;

    if (i < timesEnd) {
        uint glyphChar;
        uint slot;
        float span;  // characters in this token, to find its centre
        float appear;
        float3 from = float3(0.0f);
        bool isToken = i < tokenEnd;
        uint k = 0;
        if (isToken) {
            k = i / (DAY01_ID_DIGITS * DAY01_GLYPH_PIXELS);
            const uint d = (i / DAY01_GLYPH_PIXELS) % DAY01_ID_DIGITS;
            if (d >= digits[k] || f >= 0.9f) {
                out[i] = inst;
                return;
            }
            glyphChar = '0' + digitAt(p.ids[k], d, digits[k]);
            slot = start[2 * k] + d;
            span = float(digits[k]);
            // Exactly where the board drew this digit (right-aligned in idDigits slots).
            from = float3(float(p.idDigits - digits[k] + d) * kAdvance, -p.rows[k] * p.rowHeight, 0.0f) +
                   glyphOffset(pixel);
            appear = 1.0f;
        } else {
            const uint x = (i - tokenEnd) / DAY01_GLYPH_PIXELS;
            glyphChar = 'x';
            slot = start[2 * x + 1];
            span = 1.0f;
            appear = aoc::easeOutBack(aoc::linear(f, kTimesIn, kTimesIn + 0.1f)) *
                     (1.0f - aoc::linear(f, kSmash, kSmash + 0.08f));
        }
        if (!aoc::glyphPixel(uchar(glyphChar), pixel % 5, pixel / 5) || appear <= 0.0f) {
            out[i] = inst;
            return;
        }
        float3 to = float3(left + float(slot) * advance, p.topY, 0.0f) + glyphOffset(pixel) * kEquationScale;
        const float first = float(isToken ? start[2 * k] : slot);
        const float centre = left + (first + span * 0.5f) * advance - kEquationScale * 0.5f;
        to.x = p.centerX + (centre - p.centerX) * squeeze + (to.x - centre) * squashX;
        to.y = p.topY + (to.y - p.topY) * stretch;
        if (isToken) {
            // Staggered flight with an arc towards the viewer.
            const float lift = kLiftOff + 0.05f * float(k);
            const float fly = aoc::phase(f, lift, kArrived - 0.1f + 0.05f * float(k));
            pos = mix(from, to, fly);
            pos.z += 10.0f * sin(M_PI_F * fly);
            pos.y += 6.0f * sin(M_PI_F * fly);
            size = mix(1.0f, kEquationScale, fly);
            color = p.part == 1 ? mix(kWhite, medalColor(p.medals[k]), 0.75f) : mix(kWhite, kDarkGrey, 0.45f);
        } else {
            pos = to;
            size = kEquationScale * appear;
            color = kWhite;
        }
        // Impact: every pixel flies apart and falls.
        if (burst > 0.0f) {
            pos += burstDirection(i * 2654435761u) * aoc::easeOutCubic(burst) * 34.0f;
            pos.y -= 18.0f * burst * burst;
            size *= 1.0f - burst;
            color = mix(color, aoc::idColor(i), burst);
        }
    } else if (i < productEnd) {
        // ---- the product: drops in out of the flash, overshoots, wobbles, digit wave ----
        const ulong product = (ulong(p.productHi) << 32) | ulong(p.productLo);
        const uint total = digitCount64(product);
        const uint d = (i - timesEnd) / DAY01_GLYPH_PIXELS;
        if (f < kImpact || d >= total || !glyph(digitAt64(product, d, total), pixel)) {
            out[i] = inst;
            return;
        }
        const float grow = aoc::easeOutBack(aoc::linear(f, kImpact, kProductIn));
        const float wobble = aoc::springBack(aoc::linear(f, kProductIn, 1.0f));
        const float scale = kProductScale * grow * (1.0f + 0.18f * wobble);
        const float hopAt = kProductIn + 0.012f * float(d);
        const float hop = sin(M_PI_F * aoc::linear(f, hopAt, hopAt + 0.06f));
        const float width = float(total) * kAdvance * scale;
        pos = float3(p.centerX - width * 0.5f + float(d) * kAdvance * scale, p.topY - 3.0f + 3.0f * hop, 0.0f) +
              glyphOffset(pixel) * scale;
        pos.z += 6.0f * (1.0f - aoc::linear(f, kImpact, 0.9f));
        size = scale;
        color = mix(float3(1.0f), kGold, aoc::linear(f, kImpact, kProductIn));
    } else if (i == productEnd) {
        // ---- impact flash ----
        const float t = aoc::linear(f, kImpact - 0.02f, 0.86f);
        if (t <= 0.0f || t >= 1.0f) {
            out[i] = inst;
            return;
        }
        const float grow = aoc::easeOutCubic(t);
        inst.position = float3(p.centerX, p.topY + 4.0f, 2.0f);
        inst.scale = float3(10.0f + 90.0f * grow, 6.0f + 30.0f * grow, 0.5f);
        inst.color = float4(1.0f, 0.95f, 0.8f, 0.55f * (1.0f - t));
        out[i] = inst;
        return;
    } else {
        // ---- confetti from the impact ----
        const uint k = i - productEnd - 1;
        const float t = aoc::linear(f, kImpact, 1.0f);
        if (t <= 0.0f || t >= 1.0f) {
            out[i] = inst;
            return;
        }
        const uint h = aoc::hash(k * 977u + 11u);
        const float angle = (float(k) + float(h & 0xffu) / 255.0f) / float(DAY01_FINALE_SPARKS) * 2.0f * M_PI_F;
        const float reach = 26.0f + 14.0f * float((h >> 8) & 0xffu) / 255.0f;
        pos = float3(p.centerX, p.topY + 4.0f, 3.0f) +
              float3(cos(angle), 0.6f * sin(angle), 0.4f) * aoc::easeOutCubic(t) * reach;
        pos.y -= 14.0f * t * t;
        size = 1.6f * (1.0f - t);
        color = aoc::idColor(k * 13u + 5u);
    }

    inst.position = pos;
    inst.scale = float3(0.92f, 0.92f, 1.4f) * size;
    inst.color = float4(color, alpha);
    out[i] = inst;
}
