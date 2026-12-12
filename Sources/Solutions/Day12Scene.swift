import AoCKit
import AoCRender
import AoCShared
import Foundation
import Metal
import simd

// Day 12's visualization (Day12Viz.metal): one zoom, from the whole workshop down the shortest path
// to a single room, and back out while the steps add up to the answer.
//
// Nothing has coordinates in the workshop as a whole, which would need far more digits than a Float
// has. Everything is placed relative to the link in view: the block that fills the screen when the
// zoom passes it.

extension Day12: Visualizable {
    public static func makeScene(input: Input, gpu: GPU) throws -> any VisualizationScene {
        try Day12Scene(input: input, gpu: gpu)
    }
}

/// Where the timeline is. One step is one second at the default speed.
struct Day12Moment {
    static let intro: Float = 3.5
    static let levelTime: Float = 1.5
    static let room: Float = 8
    static let ending: Float = 4

    enum Phase {
        case intro, dive, room, climb, ending
    }

    let phase: Phase
    /// The link in view: the zoom is between it and the next one.
    let root: Int
    /// Seconds since the phase began; in the dive and the climb, how far through the level, 0...1.
    let progress: Float

    init(time: Float, levels: Int) {
        let diving = Self.levelTime * Float(levels)
        let landed = Self.intro + diving
        let leaves = landed + Self.room

        switch time {
        case ..<Self.intro:
            (phase, root, progress) = (.intro, 0, max(time, 0))

        case ..<landed:
            let level = (time - Self.intro) / Self.levelTime
            let passed = min(Int(level), levels - 1)

            (phase, root, progress) = (.dive, passed, min(level - Float(passed), 1))

        case ..<leaves:
            (phase, root, progress) = (.room, levels, time - landed)

        case ..<(leaves + diving):
            let level = (time - leaves) / Self.levelTime
            let passed = min(Int(level), levels - 1)

            (phase, root, progress) = (.climb, levels - 1 - passed, min(level - Float(passed), 1))

        default:
            (phase, root, progress) = (.ending, 0, time - leaves - diving)
        }
    }

    static func length(levels: Int) -> Int {
        Int((intro + room + ending + 2 * levelTime * Float(levels)).rounded(.up))
    }

    /// How far the zoom is from the root to the next link. It slows down at every link.
    var zoom: Float {
        switch phase {
        case .dive:
            return simd_mix(progress, simd_smoothstep(0, 1, progress), 0.75)

        case .climb:
            return 1 - simd_smoothstep(0, 0.6, progress)

        default:
            return 0
        }
    }

    /// How far the steps through the root have been added up, from the next link outward.
    var added: Float { phase == .climb ? simd_smoothstep(0.42, 0.94, progress) : 1 }

    // MARK: The room

    /// The search of the room, then the walk along the way it found.
    var searched: Float { phase == .room ? simd_smoothstep(0.4, 3.0, progress) : 0 }
    var walked: Float { phase == .room ? simd_clamp((progress - 3.6) / 3.6, 0, 1) : 0 }
    /// How strongly the searched cells show.
    var flooded: Float { phase == .room ? 1 - 0.75 * simd_smoothstep(3.2, 4.4, progress) : 0.25 }
}

@MainActor
final class Day12Scene: VisualizationScene {
    /// World size of the block that fills the view.
    nonisolated private static let blockSize = 10.0
    /// Tiles start to show at this fraction of that, and have their own look at the next.
    nonisolated private static let visible = (from: 1.0 / 105, to: 1.0 / 30)
    /// World distance around the middle that is drawn (`kFade` in Day12Viz.metal).
    nonisolated private static let reach = 21.0
    nonisolated private static let tileCapacity = 240_000
    nonisolated private static let boxCapacity = 48
    nonisolated private static let labelCapacity = 3
    nonisolated private static let path = SIMD4<Float>(1.0, 0.72, 0.22, 1)
    nonisolated private static let ink = SIMD4<Float>(0.80, 0.88, 1, 1)

    let instances: GPUBuffer<AoCInstance>
    private(set) var instanceCount = 0
    let bounds = SceneBounds(min: SIMD3(-5, -0.5, -4.3), max: SIMD3(5, 0.5, 5.7))
    var preferredView: CameraView { CameraView(yaw: 0.10, pitch: 1.0, distanceScale: 0.76) }
    var stepCount: Int { Day12Moment.length(levels: replay.levels) }
    let mainRect = ViewRect(x: 0, y: 0.12, width: 1, height: 0.88)

    /// The numbers and the ladder of levels, above the main view.
    var sideViews: [SideView] {
        let first = Self.boxCapacity + Self.tileCapacity

        return [
            SideView(
                rect: ViewRect(x: 0, y: 0, width: 1, height: 0.12),
                bounds: SceneBounds(min: SIMD3(-20, -1.1, -0.1), max: SIMD3(20, 1.1, 0.1)),
                view: CameraView(yaw: 0, pitch: 0, distanceScale: 1),
                range: first..<instances.count
            )
        ]
    }

    private let gpu: GPU
    private let answer: String
    private let replay: Day12Replay
    private let layouts: GPUBuffer<UInt8>
    private let floors: GPUBuffer<UInt8>
    private let links: GPUBuffer<Day12Link>
    private let routeIndex: GPUBuffer<UInt32>
    private let routes: GPUBuffer<SIMD2<UInt32>>
    private let roomSteps: GPUBuffer<UInt32>
    private let drawTiles: any MTLComputePipelineState
    private let drawBoxes: any MTLComputePipelineState
    private let drawLabels: any MTLComputePipelineState

    nonisolated init(input: Input, gpu: GPU) throws {
        // Solving it first also makes sure that only the middle doors matter.
        answer = try Day12(input: input, gpu: gpu).part1()
        self.gpu = gpu
        let schematic = try Day12Schematic(input.text)

        replay = try Day12Replay(schematic: schematic, gpu: gpu)
        layouts = gpu.buffer(schematic.layouts, label: "layouts")
        floors = gpu.buffer(schematic.floors, label: "floors")
        links = gpu.buffer(replay.packedLinks, label: "links")
        let packed = replay.packedRoutes

        routeIndex = gpu.buffer(packed.index, label: "route index")
        routes = gpu.buffer(packed.routes, label: "routes")
        roomSteps = gpu.buffer(replay.roomSteps.map { $0.map(UInt32.init) ?? .max })

        let glyphs = Self.labelCapacity * Int(DAY12_LABEL_CHARS) * Int(DAY12_GLYPH_BOXES)

        instances = gpu.buffer(
            count: 2 * Self.boxCapacity + Self.tileCapacity + glyphs,
            of: AoCInstance.self,
            label: "instances"
        )

        drawTiles = try gpu.kernel("day12_tiles")
        drawBoxes = try gpu.kernel("day12_boxes")
        drawLabels = try gpu.kernel("day12_labels")
    }

    private func moment(at time: Float) -> Day12Moment {
        Day12Moment(time: time, levels: replay.levels)
    }

    // MARK: Drawing

    func update(_ frame: FrameContext) throws {
        let moment = moment(at: Float(frame.step) + frame.progress)
        let layers = layers(at: moment)
        let stride = MemoryLayout<AoCInstance>.stride
        let firstSign = Self.boxCapacity + Self.tileCapacity
        let firstLabel = firstSign + Self.boxCapacity

        try gpu.encode(into: frame.commandBuffer) { encoder in
            var first = Self.boxCapacity

            for layer in layers {
                let count = Int(layer.count.x * layer.count.y)

                encoder.dispatch(
                    drawTiles,
                    count: count,
                    .buffer(layouts),
                    .buffer(floors),
                    .buffer(links),
                    .buffer(routeIndex),
                    .buffer(routes),
                    .buffer(roomSteps),
                    .buffer(instances.raw, offset: first * stride),
                    .value(layer)
                )

                first += count
            }

            instanceCount = first
            encode(walker(at: moment), at: 0, with: encoder)
            encode(ladder(at: moment), at: firstSign, with: encoder)
            let labels = labels(at: moment)

            encoder.dispatch(
                drawLabels,
                count: instances.count - firstLabel,
                .buffer(gpu.buffer(labels)),
                .buffer(instances.raw, offset: firstLabel * stride),
                .value(UInt32(labels.count))
            )
        }
    }

    private func encode(_ boxes: [AoCInstance], at first: Int, with encoder: ComputeEncoder) {
        encoder.dispatch(
            drawBoxes,
            count: Self.boxCapacity,
            .buffer(gpu.buffer(boxes)),
            .buffer(instances.raw, offset: first * MemoryLayout<AoCInstance>.stride),
            .value(UInt32(min(boxes.count, Self.boxCapacity)))
        )
    }

    // MARK: Tiles

    /// The root's corner (world x and z) and size while the zoom is on its way to the next link.
    private func placement(at moment: Day12Moment) -> (corner: SIMD2<Double>, size: Double) {
        let side = Double(replay.side(depth: moment.root))
        let grown = pow(side, Double(moment.zoom))
        let size = Self.blockSize * grown

        guard moment.root < replay.levels, side > 1 else {
            return (SIMD2(repeating: -0.5 * size), size)
        }

        // Scaling around one fixed point keeps the zoom straight.
        let middle = SIMD2(repeating: 0.5)
        let cell = SIMD2<Double>(replay.cell(of: moment.root))
        let next = (cell + middle) / side
        let traveled = (1 - 1 / grown) / (1 - 1 / side)

        return (-size * (middle + (next - middle) * traveled), size)
    }

    /// How much tiles of world size `tile` look like themselves rather than their parent. Cells of
    /// big rooms get there at whatever size they have when the zoom ends.
    private func appearance(_ tile: Double, depth: Int) -> Float {
        let side = depth == 0 ? 1 : Double(replay.side(depth: depth - 1))
        let scale = min(1, 25 / side)
        let size = log(tile / Self.blockSize / scale)
        let range = (log(Self.visible.from), log(Self.visible.to))

        return simd_smoothstep(0, 1, Float((size - range.0) / (range.1 - range.0)))
    }

    /// The depths in view, outermost first.
    private func layers(at moment: Day12Moment) -> [Day12LayerParams] {
        let (corner, size) = placement(at: moment)
        var layers: [Day12LayerParams] = []
        var room = Self.tileCapacity

        // The parent's neighbors show behind the root.
        let outermost = max(moment.root - 1, 0)
        var tile = size
        var origin = corner

        if outermost < moment.root {
            tile *= Double(replay.side(depth: outermost))
            origin -= SIMD2<Double>(replay.cell(of: outermost)) * size
        }

        for depth in outermost...(replay.levels + 1) {
            let childTile = depth > replay.levels ? 0 : tile / Double(replay.side(depth: depth))

            let appear = depth == outermost ? 1 : appearance(tile, depth: depth)

            guard appear > 0 else {
                break
            }

            let first = ((-Self.reach - origin) / tile).rounded(.down)
            let last = ((Self.reach - origin) / tile).rounded(.down)
            let count = SIMD2<Int>(last - first) &+ 1

            guard count.x * count.y <= room else {
                break
            }

            room -= count.x * count.y

            var layer = Day12LayerParams()

            layer.first = SIMD2<Int32>(first)
            layer.count = SIMD2<UInt32>(truncatingIfNeeded: count)
            layer.origin = SIMD2<Float>(origin)
            layer.depth = UInt32(depth)
            layer.tile = Float(tile)
            layer.childTile = Float(childTile)
            layer.appear = appear
            layer.open = depth > replay.levels ? 0 : appearance(childTile, depth: depth + 1)
            layers.append(light(layer, at: moment))

            // Until the root, the next depth's tiles are counted from the next link.
            origin = depth < moment.root ? corner : origin
            tile = childTile
        }

        return layers
    }

    /// Fills in what is lit, which is the same for every depth.
    private func light(_ layer: Day12LayerParams, at moment: Day12Moment) -> Day12LayerParams {
        let link = replay.links[moment.root]
        var layer = layer

        layer.root = UInt32(moment.root)
        layer.levels = UInt32(replay.levels)
        layer.typeCount = UInt32(replay.schematic.typeCount)
        layer.lit = lit(at: moment)
        layer.ahead = ahead(at: moment)
        layer.flood =
            moment.phase == .room ? moment.searched * Float(link.steps + 8) - 1 : .infinity
        layer.flooded = moment.flooded

        if moment.phase == .intro || moment.phase == .dive {
            layer.flood = -1
        }

        return layer
    }

    /// The stretch of the root's route that is lit, in cells along it.
    private func lit(at moment: Day12Moment) -> SIMD2<Float> {
        let link = replay.links[moment.root]
        let count = Float(link.route.count)
        let next = Float(link.next)

        switch moment.phase {
        case .intro:
            return SIMD2(0, count * simd_smoothstep(0.8, 3.2, moment.progress))

        case .room:
            return SIMD2(0, count * moment.walked)

        case .climb:
            return SIMD2(
                next * (1 - moment.added),
                next + 1 + (count - next - 1) * moment.added
            )

        case .dive:
            return .zero  // `ahead` lights all of it.

        case .ending:
            return SIMD2(0, count)
        }
    }

    /// How brightly the path shows where it isn't lit: not before it has been found, fully on the
    /// way down, and faintly on the way back, where it hasn't been added up yet.
    private func ahead(at moment: Day12Moment) -> Float {
        switch moment.phase {
        case .intro:
            return simd_smoothstep(3.0, 3.5, moment.progress)

        case .dive:
            let isLast = moment.root == replay.levels - 1

            return isLast ? 1 - simd_smoothstep(0.5, 0.95, moment.progress) : 1

        case .room:
            return 0.25 * simd_smoothstep(7.2, 8, moment.progress)

        case .climb, .ending:
            return 0.25
        }
    }

    private static func box(
        at center: SIMD3<Float>,
        size: SIMD3<Float>,
        color: SIMD4<Float>
    ) -> AoCInstance {
        var box = AoCInstance()

        box.position = center
        box.scale = size
        box.color = color
        return box
    }

    // MARK: The walker

    private func walker(at moment: Day12Moment) -> [AoCInstance] {
        guard moment.phase == .room, moment.progress > 3 else {
            return []
        }

        let route = replay.links[moment.root].route
        let side = replay.schematic.roomSide
        let cellSize = Float(Self.blockSize) / Float(side)
        let along = moment.walked * Float(route.count - 1)
        let index = min(Int(along), route.count - 1)
        let next = min(index + 1, route.count - 1)

        let place = { (cell: Int) -> SIMD3<Float> in
            let (row, column) = cell.quotientAndRemainder(dividingBy: side)
            let middle = SIMD3(Float(column) + 0.5, 0, Float(row) + 0.5)

            return middle * cellSize - SIMD3(1, 0, 1) * Float(Self.blockSize) / 2
        }

        let progress = along - Float(index)

        let feet = simd_mix(
            place(route[index].cell),
            place(route[next].cell),
            SIMD3(repeating: progress)
        )

        let hop =
            0.25 * abs(sin(.pi * progress)) + 12 * (1 - simd_smoothstep(3, 3.5, moment.progress))
        let suit = SIMD4<Float>(0.92, 0.16, 0.14, 1)
        let skin = SIMD4<Float>(1.0, 0.80, 0.62, 1)

        let parts: [(height: Float, size: SIMD3<Float>, color: SIMD4<Float>)] = [
            (0.45, SIMD3(0.55, 0.70, 0.45), suit),
            (1.02, SIMD3(0.44, 0.40, 0.42), skin),
            (1.30, SIMD3(0.52, 0.16, 0.50), suit),
            (1.46, SIMD3(0.26, 0.20, 0.26), suit),
            (1.62, SIMD3(0.18, 0.14, 0.18), SIMD4(0.95, 0.95, 1, 1)),
        ]

        return parts.map { part in
            Self.box(
                at: feet + SIMD3(0, part.height + hop, 0) * cellSize,
                size: part.size * cellSize,
                color: part.color
            )
        }
    }

    // MARK: The signs

    /// A rung for every level from the workshop to the rooms, and a marker at the zoom.
    private func ladder(at moment: Day12Moment) -> [AoCInstance] {
        let spacing: Float = 0.75
        let depth = Float(moment.root) + moment.zoom

        return (0...replay.levels)
            .map { level in
                let nearness = max(1 - abs(Float(level) - depth), 0)
                let size = 0.34 + 0.34 * nearness
                let dim = SIMD4<Float>(0.10, 0.16, 0.26, 1)

                return Self.box(
                    at: SIMD3((Float(level) - Float(replay.levels) / 2) * spacing, 0, 0),
                    size: SIMD3(size, size, 0.1),
                    color: simd_mix(dim, Self.path, SIMD4(repeating: nearness))
                )
            }
    }

    private func labels(at moment: Day12Moment) -> [Day12Label] {
        let width = Day08Scene.grouped(shownWidth(at: moment)) + " cells wide"
        let steps = steps(at: moment).map { Day08Scene.grouped(Int($0)) + " steps" }

        return [
            Self.label(width, at: -12, color: Self.ink),
            Self.label(
                steps ?? "how many steps",
                at: 12,
                color: steps == nil ? 0.4 * Self.ink + SIMD4(0, 0, 0, 0.6) : Self.path
            ),
        ]
    }

    private static func label(_ text: String, at x: Float, color: SIMD4<Float>) -> Day12Label {
        var label = Day12Label()

        label.center = SIMD3(x, 0, 0)
        label.color = color
        label.head = SceneUtil.pack(text)
        label.tail = SceneUtil.pack(text.dropFirst(16))
        label.length = UInt32(min(text.utf8.count, Int(DAY12_LABEL_CHARS)))
        label.pixel = 0.092
        return label
    }

    /// Cells across the part of the workshop in view: exact at every link, and in between as far
    /// as the zoom has come.
    private func shownWidth(at moment: Day12Moment) -> Int {
        let width = replay.width(depth: moment.root)
        let side = Double(replay.side(depth: moment.root))

        return moment.zoom == 0
            ? width : Int((Double(width) / pow(side, Double(moment.zoom))).rounded())
    }

    /// The steps that have been added up, or nil while nobody knows.
    private func steps(at moment: Day12Moment) -> UInt64? {
        let link = replay.links[moment.root]

        switch moment.phase {
        case .intro, .dive:
            return nil

        case .room:
            return UInt64((moment.walked * Float(link.steps)).rounded())

        case .climb, .ending:
            return link.steps(between: lit(at: moment))
        }
    }

    // MARK: Captions

    func caption(step: Int, part _: PuzzlePart) -> String {
        let moment = moment(at: Float(step) + 0.5)
        let link = replay.links[moment.root]
        let type = String(replay.schematic.names[link.type])
        let side = replay.side(depth: moment.root)
        let steps = Day08Scene.grouped(Int(link.steps))

        switch moment.phase {
        case .intro:
            return
                "The workshop: \(side) x \(side) blocks, each made of \(side) x \(side) blocks, and so on"

        case .dive:
            return
                "Level \(replay.levels - moment.root): a block of type \(type), \(side) x \(side) smaller blocks"

        case .room:
            return moment.progress < 3.3
                ? "One room of type \(type): search it from the door"
                : "\(steps) steps from door to door"

        case .climb:
            return
                "Level \(replay.levels - moment.root): \(steps) steps through a block of type \(type)"

        case .ending:
            return "\(Day08Scene.grouped(Int(link.steps))) steps to the receiving department"
        }
    }
}

extension Day12Replay.Link {
    /// Steps along the stretch of the route between two places on it, in cells from its start.
    func steps(between places: SIMD2<Float>) -> UInt64 {
        let first = min(Int(places.x), route.count - 1)
        let last = min(max(Int(places.y.rounded(.up)) - 1, first), route.count - 1)
        let from = route[first].steps
        let to = route[last].steps
        let skipped = Double(from.upperBound - from.lowerBound) * Double(places.x - Float(first))
        let missing = Double(to.upperBound - to.lowerBound) * Double(Float(last + 1) - places.y)

        return to.upperBound - from.lowerBound - UInt64(max(skipped, 0)) - UInt64(max(missing, 0))
    }
}

extension Day12Replay {
    /// Column and row of the next link inside the one at `depth`.
    func cell(of depth: Int) -> SIMD2<Int> {
        let side = side(depth: depth)
        let cell = links[depth].route[links[depth].next].cell

        return SIMD2(cell % side, cell / side)
    }

    /// The links as the kernels read them.
    var packedLinks: [Day12Link] {
        links.indices.map { depth in
            let walks = links[depth].walks.map { $0.packed(order: 0) } + [0]

            return Day12Link(
                type: UInt32(links[depth].type),
                side: UInt32(side(depth: depth)),
                cell: SIMD2<Int32>(truncatingIfNeeded: cell(of: depth)),
                walks: SIMD2(walks[0], walks[1])
            )
        }
    }

    /// Every route as a map of its block, and where each starts, by depth, room type and doors.
    var packedRoutes: (index: [UInt32], routes: [SIMD2<UInt32>]) {
        let typeCount = schematic.typeCount
        var index = [UInt32](repeating: DAY12_NO_ROUTE, count: (levels + 1) * typeCount * 16)
        var cells: [SIMD2<UInt32>] = []

        for (block, route) in routes {
            let side = side(depth: block.depth)
            let first = cells.count
            let place = (block.depth * typeCount + block.type) * 16 + block.walk.doors

            index[place] = UInt32(first)
            cells += repeatElement(.zero, count: side * side)

            for (order, passage) in route.enumerated() {
                let walk = passage.walk.packed(order: order)
                let cell = first + passage.cell

                if cells[cell].x == 0 {
                    cells[cell].x = walk
                } else {
                    cells[cell].y = walk
                }
            }
        }

        return (index, cells)
    }
}

extension Day12Replay.Walk {
    /// The two doors in four bits.
    var doors: Int { entry | exit << Int(DAY12_WALK_EXIT) }

    func packed(order: Int) -> UInt32 {
        DAY12_WALK | UInt32(order) << DAY12_WALK_ORDER | UInt32(doors)
    }
}
