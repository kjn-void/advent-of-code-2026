import AoCKit
import AoCShared
import Metal
import Observation
import simd

/// A solution that can show itself in the visualizer. Add the conformance in DayNNScene.swift:
///
/// ```swift
/// extension Day03: Visualizable {
///     static func makeScene(input: Input, gpu: GPU) throws -> any VisualizationScene {
///         try Day03Scene(solution: Day03(input: input, gpu: gpu))
///     }
/// }
///
/// @MainActor final class Day03Scene: VisualizationScene {
///     nonisolated init(solution: Day03) throws { ... }
/// }
/// ```
public protocol Visualizable: Solution {
    /// Builds the scene, including whatever it precomputes (often a full simulation of the puzzle).
    /// The visualizer calls this off the main actor so the window stays responsive meanwhile: give
    /// the scene a `nonisolated init` that only sets up data and buffers.
    static func makeScene(input: Input, gpu: GPU) throws -> any VisualizationScene
}

/// 2.5D/3D illustration of a solution, drawn as instanced boxes (`AoCInstance`).
///
/// The intended pattern is GPU-driven: the scene owns an instance buffer and, in `update`,
/// encodes compute kernels into the frame's command buffer that write instances directly
/// from the solution's own buffers. The renderer then draws `instanceCount` boxes from it,
/// so nothing is copied through the CPU.
///
/// Time is a continuous timeline: `step` (an integer in `0..<stepCount`, e.g. "line 12") plus
/// `progress` in [0, 1) within that step, so animations stay deterministic while scrubbing.
@MainActor
public protocol VisualizationScene: AnyObject, Sendable {
    /// Boxes to draw. Only the first `instanceCount` are rendered.
    var instances: GPUBuffer<AoCInstance> { get }
    var instanceCount: Int { get }
    /// Region the camera frames when the scene loads (and on "reset view").
    var bounds: SceneBounds { get }
    /// Initial camera orientation.
    var preferredView: CameraView { get }
    /// Length of the timeline.
    var stepCount: Int { get }
    /// Default playback speed.
    var preferredStepsPerSecond: Double { get }

    /// Timeline length for `part` (1 or 2), for scenes whose parts animate different things.
    /// Defaults to `stepCount`.
    func stepCount(part: PuzzlePart) -> Int
    /// Default playback speed for `part`. Defaults to `preferredStepsPerSecond`.
    func preferredStepsPerSecond(part: PuzzlePart) -> Double
    /// The chapters of `part`'s timeline (intro, main, ending), each with its own suggested speed,
    /// first one starting at step 0. Playback only switches speed at chapters when asked to
    /// (`Playback.speedOverrides`, `Playback.followsChapterSpeeds`); otherwise it keeps the speed
    /// that is set. Defaults to a single main chapter at `preferredStepsPerSecond(part:)`.
    func chapters(part: PuzzlePart) -> [Chapter]
    /// World point the camera should keep centered (e.g. a character walking around a big map), or
    /// nil for a fixed camera. The renderer glides toward it until the user pans by hand.
    func cameraFocus(step: Int, progress: Float, part: PuzzlePart) -> SIMD3<Float>?
    /// How far around `cameraFocus` the camera should keep in view, or nil to keep the distance it
    /// has. While following, scrolling scales this distance instead of replacing it.
    func cameraRadius(step: Int, progress: Float, part: PuzzlePart) -> Float?
    /// Time constant (seconds) of the camera's glide toward `cameraFocus` and `cameraRadius`.
    /// Shorter keeps up with fast moves; scenes whose focus already moves smoothly can go low.
    var cameraGlideSeconds: Double { get }
    /// Part of the frame the main (interactive) view draws into. Defaults to all of it.
    var mainRect: ViewRect { get }
    /// Fixed views beside the main one (a minimap, a score board), each drawing a range of
    /// `instances` with its own camera. They share the frame's depth buffer, so they should not
    /// overlap the main view or each other.
    var sideViews: [SideView] { get }

    /// Called every frame before drawing. Encode compute work into `frame.commandBuffer`
    /// (via `frame.gpu.encode(into:)`).
    func update(_ frame: FrameContext) throws

    /// One-line description of what the current step shows (overlaid in the UI).
    func caption(step: Int, part: PuzzlePart) -> String
}

public extension VisualizationScene {
    var preferredView: CameraView { CameraView() }
    var preferredStepsPerSecond: Double { 1 }

    func stepCount(part _: PuzzlePart) -> Int { stepCount }
    func preferredStepsPerSecond(part _: PuzzlePart) -> Double { preferredStepsPerSecond }

    func chapters(part: PuzzlePart) -> [Chapter] {
        [Chapter(.main, start: 0, stepsPerSecond: preferredStepsPerSecond(part: part))]
    }

    func cameraFocus(step _: Int, progress _: Float, part _: PuzzlePart) -> SIMD3<Float>? { nil }
    func cameraRadius(step _: Int, progress _: Float, part _: PuzzlePart) -> Float? { nil }
    var cameraGlideSeconds: Double { 0.2 }
    var mainRect: ViewRect { .full }
    var sideViews: [SideView] { [] }

    func caption(step _: Int, part _: PuzzlePart) -> String { "" }
}

/// A stretch of a part's timeline with its own default playback speed, e.g. a slow intro, a fast
/// main stretch and a slow ending.
public struct Chapter: Sendable, Equatable {
    public enum Name: String, Sendable, CaseIterable {
        case intro, main, ending
    }

    public var name: Name
    /// First step of the chapter; it runs until the next chapter starts.
    public var start: Int
    public var stepsPerSecond: Double

    public init(_ name: Name, start: Int, stepsPerSecond: Double) {
        self.name = name
        self.start = start
        self.stepsPerSecond = stepsPerSecond
    }
}

/// Everything a scene needs to encode one frame.
public struct FrameContext {
    public let gpu: GPU
    public let commandBuffer: any MTLCommandBuffer
    /// Timeline position, `0..<stepCount`.
    public let step: Int
    /// Position within the step, [0, 1).
    public let progress: Float
    /// Which part the user is looking at: 1 or 2.
    public let part: PuzzlePart
    /// Seconds since the scene was created (for idle animation that need not be scrubbable).
    public let time: Float
    /// Playback speed, e.g. to give an effect a fixed length in seconds whatever the speed.
    public let stepsPerSecond: Double
}

/// Initial orbit angles; `distanceScale` < 1 frames tighter than the bounding sphere.
public struct CameraView: Sendable {
    public var yaw: Float
    public var pitch: Float
    public var distanceScale: Float

    public init(yaw: Float = .pi * 0.25, pitch: Float = 0.75, distanceScale: Float = 1) {
        self.yaw = yaw
        self.pitch = pitch
        self.distanceScale = distanceScale
    }
}

/// A region of the frame, in fractions of its width and height from the top-left corner.
public struct ViewRect: Sendable, Equatable {
    public var x: Float
    public var y: Float
    public var width: Float
    public var height: Float

    public init(x: Float, y: Float, width: Float, height: Float) {
        self.x = x
        self.y = y
        self.width = width
        self.height = height
    }

    public static let full = Self(x: 0, y: 0, width: 1, height: 1)
}

/// A fixed view drawn beside the scene's main view: `instances[range]` through a camera that fits
/// the corners of `bounds` as seen from `view` (not its bounding sphere) and ignores the mouse.
public struct SideView: Sendable {
    public var rect: ViewRect
    public var bounds: SceneBounds
    public var view: CameraView
    /// Range of the scene's `instances` this view draws.
    public var range: Range<Int>

    public init(rect: ViewRect, bounds: SceneBounds, view: CameraView, range: Range<Int>) {
        self.rect = rect
        self.bounds = bounds
        self.view = view
        self.range = range
    }
}

/// Axis-aligned bounds used for camera framing.
public struct SceneBounds: Sendable {
    public var min: SIMD3<Float>
    public var max: SIMD3<Float>

    public init(min: SIMD3<Float>, max: SIMD3<Float>) {
        self.min = min
        self.max = max
    }

    public var center: SIMD3<Float> { (min + max) * 0.5 }
    public var radius: Float { simd_length(max - min) * 0.5 }
}

/// Timeline state shared by the UI (slider, play button) and the renderer (advances it).
@MainActor @Observable
public final class Playback {
    /// Continuous position in steps: `Int(position)` is the step, the fraction its progress.
    public var position: Double = 0
    public var isPlaying = false
    /// Current speed. A new scene (or part) starts at its preferred speed, or at the speed it was
    /// left at earlier in the session, which then holds (whatever the chapter) until the user changes
    /// it, unless chapter cues are switched on below.
    public var stepsPerSecond: Double = 1
    public var stepCount = 0
    /// Chapter cues: entering a named chapter sets this speed (e.g. from `--speed main=200`).
    public var speedOverrides: [Chapter.Name: Double] = [:]
    /// Chapter cues: entering a chapter without an override sets the scene's own speed for it
    /// (`--speed scene`).
    public var followsChapterSpeeds = false

    /// Switching parts switches timelines when the scene's parts differ in length; the position
    /// then restarts at 0 (a step of one part means nothing in the other).
    public var part: PuzzlePart {
        get { selectedPart }

        set {
            guard newValue != selectedPart else {
                return
            }

            if timelines.isEmpty {
                selectedPart = newValue
                return
            }

            guard let timeline = timelines[newValue] else {
                return
            }

            rememberSpeed()
            selectedPart = newValue

            if timeline.steps != stepCount {
                stepCount = timeline.steps
                position = 0
            }

            stepsPerSecond = rememberedSpeed ?? timeline.speed
            enterChapter(at: position)
        }
    }

    /// The chapter the position is in (nil when the scene has none).
    public var chapter: Chapter? {
        chapters.indices.contains(chapterIndex) ? chapters[chapterIndex] : nil
    }

    /// The current part's preferred speed (the middle of the speed slider).
    public var preferredStepsPerSecond: Double {
        timelines[part]?.speed ?? stepsPerSecond
    }

    private struct Timeline {
        let steps: Int
        let speed: Double
        let chapters: [Chapter]

        @MainActor init(scene: any VisualizationScene, part: PuzzlePart) {
            steps = scene.stepCount(part: part)
            speed = scene.preferredStepsPerSecond(part: part)
            chapters = scene.chapters(part: part)
        }
    }

    private var selectedPart = PuzzlePart.one
    private var timelines: [PuzzlePart: Timeline] = [:]
    /// Which scene the timelines belong to (e.g. "2026-03"), for remembering speeds; nil forgets.
    private var sceneKey: String?
    /// The speed each scene and part was left at this session.
    private var rememberedSpeeds: [String: [PuzzlePart: Double]] = [:]
    private var chapterIndex = 0

    private var chapters: [Chapter] { timelines[part]?.chapters ?? [] }

    public init() {}

    public var step: Int { min(Int(position), max(stepCount - 1, 0)) }

    public var progress: Float {
        position >= Double(stepCount) ? 0.9999 : Float(position - position.rounded(.down))
    }

    /// Advances by `seconds` of wall time; stops at the end of the timeline.
    public func advance(by seconds: Double) {
        guard isPlaying, stepCount > 0 else {
            return
        }

        position = min(position + seconds * stepsPerSecond, Double(stepCount))

        if position >= Double(stepCount) {
            isPlaying = false
        }

        if index(at: position) != chapterIndex {
            enterChapter(at: position)
        }
    }

    private func index(at position: Double) -> Int {
        chapters.lastIndex { Double($0.start) <= position } ?? 0
    }

    /// Takes on the speed cued for the chapter at `position`, if any.
    private func enterChapter(at position: Double) {
        chapterIndex = index(at: position)

        guard let chapter else {
            return
        }

        if let speed = speedOverrides[chapter.name]
            ?? (followsChapterSpeeds ? chapter.stepsPerSecond : nil)
        {
            stepsPerSecond = speed
        }
    }

    private func rememberSpeed() {
        if let sceneKey, !timelines.isEmpty {
            rememberedSpeeds[sceneKey, default: [:]][part] = stepsPerSecond
        }
    }

    private var rememberedSpeed: Double? {
        sceneKey.flatMap { rememberedSpeeds[$0]?[part] }
    }

    public func reset(stepCount: Int, stepsPerSecond: Double) {
        rememberSpeed()
        sceneKey = nil
        timelines = [:]
        self.stepCount = stepCount
        self.stepsPerSecond = stepsPerSecond
        position = 0
        isPlaying = true
    }

    /// Loads the scene's timelines and starts playing the requested or current part when available.
    /// A named scene resumes at the last speed used for that part, subject to chapter cues.
    public func reset(
        for scene: any VisualizationScene,
        key: String? = nil,
        parts: [PuzzlePart] = PuzzlePart.allCases,
        startingPart: PuzzlePart? = nil
    ) {
        rememberSpeed()
        sceneKey = key
        let first = Timeline(scene: scene, part: .one)

        timelines = [.one: first]

        if parts.contains(.two) {
            timelines[.two] = Timeline(scene: scene, part: .two)
        }

        let requestedPart = startingPart ?? part

        selectedPart = timelines[requestedPart] == nil ? .one : requestedPart

        let timeline = timelines[part] ?? first

        stepCount = timeline.steps
        position = 0
        stepsPerSecond = rememberedSpeed ?? timeline.speed
        enterChapter(at: 0)
        isPlaying = true
    }
}

public extension AoCInstance {
    init(position: SIMD3<Float>, scale: SIMD3<Float>, color: SIMD4<Float>) {
        self.init()
        self.position = position
        self.scale = scale
        self.color = color
    }
}

/// Small encoding and hashing helpers shared across visualization scenes.
public enum SceneUtil {
    /// Packs up to 16 ASCII characters into four 32-bit lanes, first character in the lowest byte.
    public static func pack(_ text: some StringProtocol) -> SIMD4<UInt32> {
        var packed = SIMD4<UInt32>(repeating: 0)

        for (k, byte) in text.utf8.prefix(16).enumerated() {
            packed[k / 4] |= UInt32(byte) << UInt32(8 * (k % 4))
        }

        return packed
    }

    /// A stable pseudo-random number in [0, 1) for `index`'s `channel` (lowbias32).
    public static func random(_ index: Int, _ channel: UInt32) -> Float {
        var x = UInt32(truncatingIfNeeded: index) &* 4 &+ channel &+ 0x9E37_79B9

        x ^= x >> 16
        x &*= 0x7FEB_352D
        x ^= x >> 15
        x &*= 0x846C_A68B
        x ^= x >> 16
        return Float(x >> 8) / Float(1 << 24)
    }
}
