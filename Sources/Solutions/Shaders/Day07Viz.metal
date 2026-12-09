// Day 7 — Lava Flows (visualization kernel)
//
// Part 1, lava (timeline in steps, 1 step = 1 s at the default speed; see Day07Timeline):
//   0 .. leadIn       bare ash
//   round 1           the locations with coordinates erupt as vents
//   round 2, 3, ...   streams run from known locations to the ones they place; where a rule says
//                     "between", two streams meet
//   found             the last stream reaches the shovel, which rises out of the ground
//   Every location's name pops up as it is added and fades away again; only the shovel's stays.
// Part 2, springs, on X's side of the map:
//   rounds            the same, but the lava soon has nowhere to go
//   stall             the locations it cannot reach appear in the air, tied together by their rules
//   springStart ..    the springs pull everything into place (keyframes from SpringNetwork);
//   springEnd         locations sink to the ground as they near their place
//   found             X hits the ground, a giant X splits the ash and the barrel comes up
#include "AoCKernels.h"
#include "Day07Types.h"

using namespace metal;

namespace {

constant float3 kAsh = float3(0.026f, 0.023f, 0.026f);
constant float3 kCrust = float3(0.30f, 0.055f, 0.025f);
constant float3 kLava = float3(1.0f, 0.30f, 0.03f);
constant float3 kWhiteHot = float3(1.0f, 0.90f, 0.50f);
constant float3 kGold = float3(1.0f, 0.82f, 0.30f);
constant float3 kRelaxed = float3(0.10f, 0.50f, 0.55f);
constant float3 kStrained = float3(0.95f, 0.25f, 0.85f);
constant float3 kFloating = float3(0.45f, 0.80f, 1.0f);
constant float3 kLoose = float3(0.30f, 0.32f, 0.40f);

constant float kGroundCell = 1.5f;
constant float kLavaY = 0.55f;
constant float kLabelPixel = 0.95f;
constant float kCrossSpacing = 1.1f;
constant float kNamePixel = 0.30f;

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

/// A stable pseudo-random number in [0, 1).
float random(uint seed) {
    return float(aoc::hash(seed) >> 8) / float(1 << 24);
}

/// From black crust (0) through orange to white hot (1).
float3 lavaColor(float heat) {
    return heat < 0.5f ? mix(kCrust, kLava, heat * 2.0f) : mix(kLava, kWhiteHot, saturate(heat * 2.0f - 1.0f));
}

/// The heat left `age` after the lava arrived; it never quite goes out.
float heatAfter(float age) {
    return 0.24f + 0.76f * exp(-0.55f * max(age, 0.0f));
}

/// Smooth noise in [0, 1) for the ash.
float groundNoise(float2 at) {
    const float2 cell = floor(at);
    const float2 blend = smoothstep(0.0f, 1.0f, at - cell);
    float corner[4];

    for (uint k = 0; k < 4; ++k) {
        const int2 c = int2(cell) + int2(int(k & 1u), int(k >> 1));

        corner[k] = random(uint(c.x + 4096) * 8192u + uint(c.y + 4096));
    }
    return mix(mix(corner[0], corner[1], blend.x), mix(corner[2], corner[3], blend.x), blend.y);
}

/// The buffers every drawing helper needs.
struct Map {
    const device Day07Node* nodes;
    const device Day07Arm* arms;
    const device float2* frames;
    constant Day07VizParams& p;

    bool isFloating(uint node) const thread { return (nodes[node].flags & DAY07_FLOATING) != 0; }

    bool isLoose(uint node) const thread { return (nodes[node].flags & DAY07_LOOSE) != 0; }

    bool hasGoal() const thread { return (p.goal.flags & DAY07_VIZ_HAS_GOAL) != 0; }

    /// How far through the springs' pull the timeline is.
    float pull() const thread { return aoc::linear(p.timeline.time, p.timeline.springStart, p.timeline.springEnd); }

    /// Where a node is right now, seen from above.
    float2 flat(uint node) const thread {
        if (!isFloating(node) || p.goal.keyframes == 0) {
            return nodes[node].home;
        }

        const float position = pow(pull(), DAY07_KEYFRAME_EASE) * float(p.goal.keyframes);
        const uint frame = min(uint(position), p.goal.keyframes - 1);
        const uint column = node - p.ranges.nodeFirst;

        return mix(frames[frame * p.ranges.nodeCount + column], frames[(frame + 1) * p.ranges.nodeCount + column],
                   saturate(position - float(frame)));
    }

    /// Where a node is right now. Floating ones sink as they near their place, except X, which waits.
    float3 at(uint node) const thread {
        const float2 xz = flat(node);

        if (!isFloating(node)) {
            return float3(xz.x, kLavaY, xz.y);
        }

        const float hang = nodes[node].hang;
        const float bob = 0.5f * sin(p.timeline.time * 1.7f + 6.28f * random(node));
        float height = hang + bob;

        if (node == p.goal.goal && hasGoal()) {
            const float fall = aoc::linear(p.timeline.time, p.timeline.springEnd, p.timeline.found);

            height = mix(height, kLavaY, fall * fall);
        } else if (!isLoose(node)) {
            constexpr float kSinkFrom = 9.0f;  // world units from its place
            const float settled = aoc::phase(pull(), 0.9f, 1.0f);
            const float away = smoothstep(0.0f, kSinkFrom, distance(xz, nodes[node].home)) * (1.0f - settled);

            height = mix(kLavaY, height, away);
        }
        return float3(xz.x, height, xz.y);
    }

    /// Loose nodes and their springs shrink away once everything else is in place.
    float fade(uint node) const thread { return isLoose(node) ? 1.0f - 0.75f * aoc::phase(pull(), 0.8f, 1.0f) : 1.0f; }

    /// How strongly a rule is violated right now, 0 (satisfied) to 1.
    float strain(Day07Arm arm) const thread {
        const float2 wanted = (flat(arm.a) + flat(arm.b)) * 0.5f + arm.offset;

        return 1.0f - exp(-0.22f * distance(flat(arm.target), wanted));
    }

    float sinceFound() const thread { return hasGoal() ? p.timeline.time - p.timeline.found : -1.0f; }

    float2 goalAt() const thread { return nodes[p.goal.goal].home; }

    /// The heat left in lava that arrived `age` ago. In part 1 it shows how many rounds ago that was:
    /// each round halves it, down to dull embers, so the new streams stand out. In part 2 it stays
    /// hotter until the goal is found.
    float heat(float age) const thread {
        if (p.goal.part == 1) {
            constexpr float kEmber = 0.07f;
            const float rounds = max(age, 0.0f) / DAY07_ROUND;

            return kEmber + (1.0f - kEmber) * exp2(-rounds);
        }
        return heatAfter(age) * (1.0f - 0.55f * aoc::phase(sinceFound(), 0.0f, 1.5f));
    }

    /// The color of lava with `heat` left. Part 1 darkens it over the first few rounds, as a heat map
    /// of how recently every location was found.
    float3 lava(float heat) const thread {
        constexpr float kColdest = 0.3f;
        constexpr float kFullyLit = 0.5f;
        const float lit = p.goal.part == 1 ? mix(kColdest, 1.0f, smoothstep(0.0f, kFullyLit, heat)) : 1.0f;

        return lavaColor(heat) * lit;
    }
};

/// A cell of ash: bumpy, lit by the lava around it, with a shock wave once the goal is found.
AoCInstance ground(uint i, thread const Map& map) {
    const uint2 cell = uint2(i % DAY07_GROUND_WIDTH, i / DAY07_GROUND_WIDTH);
    const float2 xz = (float2(cell) - 0.5f * float2(DAY07_GROUND_WIDTH - 1, DAY07_GROUND_DEPTH - 1)) * kGroundCell;
    const float bump = groundNoise(xz * 0.11f) * 0.7f + groundNoise(xz * 0.45f + 37.0f) * 0.3f;
    float glow = 0.0f;

    for (uint k = 0; k < map.p.ranges.nodeCount; ++k) {
        const uint node = map.p.ranges.nodeFirst + k;
        const float age = map.p.timeline.time - map.nodes[node].placed;

        if (map.isFloating(node) || age < 0.0f) {
            continue;
        }

        const float2 away = xz - map.nodes[node].home;

        glow += map.heat(age) * exp(-0.10f * dot(away, away));
    }

    const float since = map.sinceFound();
    float ring = 0.0f;

    if (since > 0.0f) {
        const float front = distance(xz, map.goalAt()) - 38.0f * since;

        ring = exp(-0.06f * front * front) * exp(-0.9f * since);
    }

    const float height = 0.35f + 0.75f * bump + 1.6f * ring;
    const float3 color = kAsh * (0.65f + 0.8f * bump) + kLava * (0.34f * (1.0f - exp(-glow))) + kGold * (0.7f * ring);

    return box(float3(xz.x, height * 0.5f - 0.8f, xz.y), float3(kGroundCell, height, kGroundCell), color);
}

AoCInstance location(uint node, thread const Map& map) {
    const Day07Node info = map.nodes[node];
    const float age = map.p.timeline.time - info.placed;

    if (age <= 0.0f) {
        return hidden();
    }

    const float pop = aoc::easeOutBack(saturate(age / 0.45f));
    const float3 at = map.at(node);

    if (map.isFloating(node)) {
        const float grounded = 1.0f - smoothstep(kLavaY, kLavaY + 3.0f, at.y);
        const float3 resting = map.isLoose(node) ? kLoose : mix(kFloating, float3(0.35f, 1.0f, 0.75f), grounded);

        if (node == map.p.goal.goal && map.hasGoal()) {
            const bool homing =
                map.p.timeline.time >= map.p.timeline.springStart && map.p.timeline.time < map.p.timeline.found;

            if (homing) {
                constexpr float3 kFlashLow = float3(0.95f, 0.12f, 0.08f);
                constexpr float3 kFlashHigh = float3(1.0f, 0.98f, 0.88f);
                const float flash = smoothstep(-0.25f, 0.35f, sin(map.p.timeline.time * 16.0f));

                return box(at, float3(2.4f + 0.8f * flash) * pop, mix(kFlashLow, kFlashHigh, flash));
            }

            const float pulse = 0.5f + 0.5f * sin(map.p.timeline.time * 5.0f);

            return box(at, float3(2.4f) * pop, mix(kGold, float3(1.0f), 0.5f * pulse));
        }
        return box(at, float3(1.15f) * pop * map.fade(node), resting * map.fade(node));
    }

    const bool isVent = (info.flags & DAY07_VENT) != 0;
    const float flicker = 0.06f * sin(map.p.timeline.time * 4.0f + 6.28f * random(node));
    const float spurt = isVent ? 2.2f * exp(-2.5f * age) : 0.0f;
    const float3 size = isVent ? float3(1.7f, 1.5f + spurt, 1.7f) : float3(1.35f, 1.1f, 1.35f);

    return box(at + float3(0.0f, size.y * 0.25f, 0.0f), size * pop, map.lava(map.heat(age) * 1.4f + flicker));
}

/// A drop of a lava stream, once the stream has got that far.
AoCInstance lavaBead(Day07Bead bead, Day07Arm arm, uint seed, thread const Map& map) {
    const float reached = mix(arm.start, arm.arrive, bead.along);
    const float age = map.p.timeline.time - reached;

    if (age <= 0.0f) {
        return hidden();
    }

    const float2 from = map.nodes[arm.source].home;
    const float2 path = map.nodes[arm.target].home - from;
    const float length = max(metal::length(path), 0.001f);
    const float2 across = float2(-path.y, path.x) / length;
    const float bend = min(0.07f * length, 1.3f) * sin(M_PI_F * bead.along);
    const float meander = bend * sin(bead.along * length * 0.4f + 6.28f * random(bead.arm));
    const float2 xz = from + path * bead.along + across * meander;

    const float heat = map.heat(age);
    const float ripple = map.p.goal.part == 1 ? 0.10f * saturate(2.0f * heat) : 0.10f;
    const float surge = ripple * sin(bead.along * length * 0.9f - map.p.timeline.time * 4.0f);
    const float width = (0.50f + 0.23f * random(seed)) * aoc::easeOutCubic(saturate(age / 0.25f));

    return box(float3(xz.x, kLavaY - 0.1f, xz.y), float3(width, 0.5f, width), map.lava(heat + surge));
}

/// A bead of a coiled spring between two locations, wherever they are.
AoCInstance springBead(Day07Bead bead, Day07Arm arm, thread const Map& map) {
    const float age = map.p.timeline.time - arm.start;

    if (age <= 0.0f) {
        return hidden();
    }

    const float3 from = map.at(arm.source);
    const float3 to = map.at(arm.target);
    const float strain = map.strain(arm);
    const float coil = bead.along * 25.0f + map.p.timeline.time * 2.0f * strain;
    const float radius = 0.10f + 0.35f * strain;
    const float3 at = mix(from, to, bead.along) + radius * float3(cos(coil), sin(coil), -cos(coil));
    const float fade = min(min(map.fade(arm.a), map.fade(arm.b)), map.fade(arm.target));
    const float size = (0.30f + 0.10f * strain) * saturate(age / 0.6f) * fade;

    return box(at, float3(size), mix(kRelaxed, kStrained, strain) * fade);
}

/// What was buried here: the shovel (part 1) or the barrel of quantum uncertainty (part 2).
AoCInstance prize(uint k, thread const Map& map) {
    const float since = map.sinceFound();

    if (since <= 0.15f) {
        return hidden();
    }

    const float rise = aoc::easeOutBack(saturate((since - 0.15f) / 0.7f));
    const float2 xz = map.goalAt();

    if (map.p.goal.part == 1) {
        constexpr float3 kWood = float3(0.62f, 0.38f, 0.17f);
        constexpr float3 kSteel = float3(0.72f, 0.77f, 0.85f);
        const float3 sizes[DAY07_PRIZE_BOXES] = {float3(5.4f, 6.4f, 0.9f), float3(1.2f, 12.0f, 1.2f),
                                                 float3(5.4f, 1.4f, 1.4f)};
        const float heights[DAY07_PRIZE_BOXES] = {3.4f, 12.4f, 18.8f};

        return box(float3(xz.x, heights[k] - 20.0f * (1.0f - rise), xz.y), sizes[k], k == 0 ? kSteel : kWood);
    }

    // Uncertain: it never quite decides where it is.
    const float tick = floor(map.p.timeline.time * 9.0f);
    const float2 jitter = 0.3f * float2(random(uint(tick)) - 0.5f, random(uint(tick) + 977u) - 0.5f);
    const float shimmer = 0.5f + 0.5f * sin(map.p.timeline.time * 7.0f);
    const float lift = -9.0f * (1.0f - rise);

    if (k == 0) {
        return box(float3(xz.x + jitter.x, 4.2f + lift, xz.y + jitter.y), float3(5.6f, 8.4f, 5.6f),
                   mix(float3(0.45f, 0.20f, 0.95f), float3(0.15f, 0.95f, 0.85f), shimmer));
    }
    return box(float3(xz.x + jitter.x, (k == 1 ? 2.2f : 6.2f) + lift, xz.y + jitter.y), float3(6.1f, 0.9f, 6.1f),
               float3(0.20f, 0.19f, 0.22f));
}

/// The giant X, splitting the ash outward from where it landed.
AoCInstance cross(uint k, thread const Map& map) {
    const float since = map.sinceFound();
    const uint step = k % DAY07_CROSS_BEADS;
    const uint arm = k / DAY07_CROSS_BEADS;
    const float age = since - 0.05f * float(step);

    if (map.p.goal.part != 2 || age <= 0.0f) {
        return hidden();
    }

    const float2 direction = float2((arm & 1u) != 0 ? 1.0f : -1.0f, (arm & 2u) != 0 ? 1.0f : -1.0f);
    const float2 xz = map.goalAt() + direction * kCrossSpacing * (float(step) + 0.5f);
    constexpr float3 kDeepRed = float3(0.28f, 0.006f, 0.010f);
    constexpr float3 kCrimson = float3(0.72f, 0.022f, 0.018f);
    constexpr float3 kScarlet = float3(1.0f, 0.12f, 0.05f);
    const float pop = aoc::easeOutBack(saturate(age / 0.3f));
    const float pulse = 0.5f + 0.5f * sin(float(step) * 0.8f - map.p.timeline.time * 5.0f);
    const float3 color = mix(mix(kDeepRed, kCrimson, pulse), kScarlet, 0.65f * exp(-age));

    return box(float3(xz.x, 0.9f, xz.y), float3(2.2f, 1.2f, 2.2f) * pop, color);
}

/// Sparks thrown up from the goal, over and over, dying down.
AoCInstance spark(uint k, thread const Map& map) {
    constexpr float kFlight = 1.5f;
    const float since = map.sinceFound() - 0.9f * random(k);

    if (since <= 0.0f) {
        return hidden();
    }

    const float flight = fract(since / kFlight);
    const uint throwIndex = uint(since / kFlight);
    const uint seed = k + throwIndex * DAY07_FOUNTAIN;
    const float angle = 6.28f * random(seed);
    const float reach = 4.0f + (4.0f + 16.0f * random(seed + 7919u)) * flight;
    const float height = (14.0f + 14.0f * random(seed + 104729u)) * 4.0f * flight * (1.0f - flight) * 0.8f;
    const float2 xz = map.goalAt() + reach * float2(cos(angle), sin(angle));
    const float size = 0.85f * (1.0f - 0.6f * flight) * exp(-0.8f * float(throwIndex));

    return box(float3(xz.x, 0.5f + height, xz.y), float3(size), lavaColor(1.0f - 0.75f * flight));
}

AoCInstance beacon(thread const Map& map) {
    const float shown = aoc::linear(map.sinceFound(), 0.0f, 0.5f);

    if (shown <= 0.0f) {
        return hidden();
    }

    constexpr float kHeight = 40.0f;
    const float2 xz = map.goalAt();
    const float height = kHeight * aoc::easeOutCubic(shown);

    return box(float3(xz.x, height * 0.5f, xz.y), float3(0.7f, height, 0.7f), kGold, 0.28f);
}

/// Characters in the label.
uint labelLength(thread const Map& map) {
    uint length = 0;

    while (length < DAY07_LABEL_CHARS && ((map.p.goal.label[length / 4] >> (8u * (length % 4))) & 0xFFu) != 0) {
        ++length;
    }
    return length;
}

/// Middle of the label: in front of the goal, clear of the giant X, and inside the view.
float3 labelCenter(uint length, thread const Map& map) {
    constexpr float kHalfMap = 50.0f;
    constexpr float kClearance = 25.0f;
    constexpr float kFront = 38.0f;
    const float2 goal = map.goalAt();
    const float room = max(kHalfMap - 3.0f * float(length) * kLabelPixel, 0.0f);

    return float3(clamp(goal.x, -room, room), 4.0f, min(goal.y + kClearance, kFront));
}

float labelShown(thread const Map& map) {
    return saturate((map.sinceFound() - 0.5f) / 0.5f);
}

/// The dark plate behind the coordinates.
AoCInstance labelPlate(thread const Map& map) {
    const uint length = labelLength(map);
    const float shown = labelShown(map);

    if (shown <= 0.0f || length == 0) {
        return hidden();
    }

    const float3 size = float3(float(length) * 6.0f + 3.0f, 0.2f, 11.0f) * float3(kLabelPixel, 1.0f, kLabelPixel);

    return box(labelCenter(length, map) - float3(0.0f, 0.6f, 0.0f),
               size * float3(1.1f * saturate(3.0f * shown) - 0.1f * shown, 1.0f, 1.0f), float3(0.015f, 0.015f, 0.02f));
}

/// Pixel `k` (char k / 35, pixel k % 35) of the coordinates, lying flat on the plate.
AoCInstance label(uint k, thread const Map& map) {
    const uint length = labelLength(map);
    const float shown = labelShown(map);
    const uint c = k / 35u;
    const uint col = k % 5u;
    const uint row = (k % 35u) / 5u;

    if (shown <= 0.0f || c >= length) {
        return hidden();
    }

    const uchar character = uchar((map.p.goal.label[c / 4] >> (8u * (c % 4))) & 0xFFu);

    if (!aoc::glyphPixel(character, col, row)) {
        return hidden();
    }

    const float pixel = kLabelPixel * aoc::easeOutBack(shown);
    const float width = float(length * 6u - 1u);
    const float3 offset = float3(float(c * 6u + col) - (width - 1.0f) * 0.5f, 0.0f, float(row) - 3.0f);

    return box(labelCenter(length, map) + offset * pixel, float3(pixel * 0.92f, 0.3f, pixel * 0.92f),
               float3(1.0f, 0.97f, 0.88f));
}

/// Box `k` of a letter in the name that pops up over a location as it is added: the letter's share of
/// the dark plate, then 35 pixels (translucent boxes are drawn in order, so the plate goes first).
/// The floating locations come in their hundreds, so theirs are small and quick and have no plate.
AoCInstance nameTag(uint k, Day07Letter letter, thread const Map& map) {
    constexpr float kGrow = 0.10f;
    constexpr float kSettle = 0.65f;
    constexpr float kFade = 0.35f;
    constexpr float kOvershoot = 0.8f;
    const bool isGoal = letter.node == map.p.goal.goal;
    const bool isMinor = map.isFloating(letter.node) && !isGoal;
    const bool stays = isGoal && map.p.goal.part == 1;
    const float leave = isMinor ? 0.35f : 1.0f;
    const float age = map.p.timeline.time - map.nodes[letter.node].placed;

    if (age <= 0.0f || (!stays && age >= leave + kFade)) {
        return hidden();
    }

    const bool isPlate = k == 0;
    const uint pixelIndex = isPlate ? 0 : k - 1;
    const uint col = pixelIndex % 5u;
    const uint row = pixelIndex / 5u;

    if (isPlate ? isMinor : !aoc::glyphPixel(uchar(letter.character), col, row)) {
        return hidden();
    }

    // Bursts out too big, springs back to size, fades away.
    const float bounce = 1.0f + kOvershoot * aoc::springBack(aoc::linear(age, kGrow, kSettle));
    const float alpha = stays ? 1.0f : 1.0f - aoc::phase(age, leave, leave + kFade);
    const float pixel = (isMinor ? 0.5f : 1.0f) * kNamePixel * bounce * aoc::linear(age, 0.0f, kGrow);

    // Every tag has its own height, so that one covers another instead of mixing with it. The goal's
    // is in front, clear of what comes up there.
    const float lift = 2.4f + 1.2f * aoc::easeOutCubic(saturate(age / kSettle)) + 2.5f * random(letter.node);
    const float3 center = map.at(letter.node) + float3(0.0f, lift, isGoal ? 6.0f : -1.2f);
    const float left = float(letter.index * 6u) - float(letter.length * 6u - 2u) * 0.5f;

    if (isPlate) {
        const float3 offset = float3(left + 2.0f, -0.8f, 0.0f);

        return box(center + offset * pixel, float3(6.0f, 0.4f, 9.0f) * pixel, float3(0.015f, 0.015f, 0.02f), alpha);
    }

    const float3 offset = float3(left + float(col), 0.0f, float(row) - 3.0f);
    const float3 color = mix(float3(1.0f, 0.97f, 0.88f), kGold, aoc::phase(age, kGrow, kSettle));

    return box(center + offset * pixel, float3(0.95f, 0.8f, 0.95f) * pixel, color, alpha);
}

}  // namespace

/// Writes every instance of the scene (layout in Day07Types.h).
///
/// Inputs (from `Day07Scene.update`):
///   nodes     [buffer(0)]  Both parts' locations: place, timing and flags.
///   arms      [buffer(1)]  Both parts' rules, one entry per source: streams and springs.
///   beads     [buffer(2)]  The drops and coils along every arm.
///   frames    [buffer(3)]  Part 2's keyframes: `p.keyframes + 1` rows of `p.nodeCount` positions.
///   instances [buffer(4)]  Output.
///   p         [buffer(5)]  `Day07VizParams`: the time, and which nodes, beads and letters the part uses.
///   letters   [buffer(6)]  The letters of both parts' name tags.
[[kernel]] void day07_instances(const device Day07Node* nodes [[buffer(0)]], const device Day07Arm* arms [[buffer(1)]],
                                const device Day07Bead* beads [[buffer(2)]], const device float2* frames [[buffer(3)]],
                                device AoCInstance* instances [[buffer(4)]], constant Day07VizParams& p [[buffer(5)]],
                                const device Day07Letter* letters [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    const uint locations = DAY07_GROUND_WIDTH * DAY07_GROUND_DEPTH;
    const uint firstBead = locations + p.ranges.nodeCount;
    const uint prizes = firstBead + p.ranges.beadCount;
    const uint crosses = prizes + DAY07_PRIZE_BOXES;
    const uint sparks = crosses + DAY07_CROSS_ARMS * DAY07_CROSS_BEADS;
    const uint beacons = sparks + DAY07_FOUNTAIN;
    const uint plates = beacons + 1;
    const uint labels = plates + 1;
    const uint tags = labels + DAY07_LABEL_CHARS * 35u;
    const uint end = tags + p.ranges.letterCount * DAY07_LETTER_BOXES;
    const Map map = {nodes, arms, frames, p};
    AoCInstance out = hidden();

    if (i < locations) {
        out = ground(i, map);
    } else if (i < firstBead) {
        out = location(p.ranges.nodeFirst + i - locations, map);
    } else if (i < prizes) {
        const Day07Bead bead = beads[p.ranges.beadFirst + i - firstBead];
        const Day07Arm arm = arms[bead.arm];

        out = arm.isSpring != 0 ? springBead(bead, arm, map) : lavaBead(bead, arm, i, map);
    } else if (i < crosses) {
        out = prize(i - prizes, map);
    } else if (i < sparks) {
        out = cross(i - crosses, map);
    } else if (i < beacons) {
        out = spark(i - sparks, map);
    } else if (i < plates) {
        out = beacon(map);
    } else if (i < labels) {
        out = labelPlate(map);
    } else if (i < tags) {
        out = label(i - labels, map);
    } else if (i < end) {
        const uint k = i - tags;

        out = nameTag(k % DAY07_LETTER_BOXES, letters[p.ranges.letterFirst + k / DAY07_LETTER_BOXES], map);
    }

    instances[i] = out;
}
