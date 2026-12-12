import AoCKit
import AoCRender
import AppKit
import Foundation
import ImageIO
import Solutions
import SwiftUI
import UniformTypeIdentifiers

/// Visualizer entry point.
///
///     swift run aoc2026-viz [puzzle] [options]       open the window (optionally preselecting e.g. e1)
///         --example         start on the puzzle's worked example input
///         --part <1|2>      part to show first
///         --speed <spec>    chapter cues: switch speed as the scene enters its chapters (intro,
///                           main, ending). "200" for all, "intro=30,main=200,ending=30", "scene"
///                           for the scene's own speeds, or "scene,main=300". Without --speed the
///                           speed set in the window holds for the whole scene.
///         --window <WxH>    window size in points, title bar included (e.g. 1280x720)
///         --hold <seconds>  show the first frame this long before playing (e.g. for recording)
///         --quit-at-end     quit once the scene has played to the end
///     swift run aoc2026-viz --snapshot e1 [options]   render one frame offscreen to a PNG and exit
///         --at <position>   timeline position in steps, e.g. 3.45 = line 4 at 45 % (default 0.5)
///         --part <1|2>      default 1
///         --size <WxH>      default 1600x900
///         --out <file.png>  default snapshot.png
///         --input <file>    use this input instead of input/<year>/dayNN.txt
///         --example         use the puzzle's worked example as input
///     swift run aoc2026-viz --icon icon.png [--size N]  write the app icon as an N x N PNG (default 1024)
struct AoCVizApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate
    @State private var model = AppModel(launch: .current)

    var body: some Scene {
        WindowGroup("Advent of Code — Metal") {
            ContentView(model: model)
                .frame(minWidth: 900, minHeight: 600)
        }
        .defaultSize(width: 1400, height: 900)
    }
}

/// A bare SwiftPM executable is not an .app bundle, so AppKit does not give it a regular
/// activation policy. Set it in `willFinishLaunching`: by `didFinishLaunching` SwiftUI has already
/// skipped opening the WindowGroup, leaving a process with a menu bar and no window.
@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationWillFinishLaunching(_: Notification) {
        NSApp.setActivationPolicy(.regular)
        // No bundle, no asset catalog: draw the Dock icon ourselves.
        NSApp.applicationIconImage = AppIcon.image()
    }

    func applicationDidFinishLaunching(_: Notification) {
        NSApp.activate()

        guard LaunchOptions.current.windowSize != nil else {
            return
        }

        // SwiftUI creates (and may restore the frame of) its window after launch: size the window
        // once it first becomes key.
        NotificationCenter.default.addObserver(
            forName: NSWindow.didBecomeKeyNotification,
            object: nil,
            queue: .main
        ) { [weak self] notification in
            let window = notification.object as? NSWindow

            MainActor.assumeIsolated { self?.sizeOnce(window) }
        }
    }

    private var isSized = false

    private func sizeOnce(_ window: NSWindow?) {
        guard !isSized, let window, let size = LaunchOptions.current.windowSize else {
            return
        }

        isSized = true
        window.setFrame(NSRect(origin: window.frame.origin, size: size), display: true)
        window.center()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_: NSApplication) -> Bool { true }
}

struct SnapshotOptions {
    var puzzle: String?
    var position = 0.5
    var part = PuzzlePart.one
    var size = (1600, 900)
    var out = "snapshot.png"
    var inputFile: String?
    var example = false

    init(_ arguments: [String]) throws {
        var iterator = arguments.makeIterator()

        while let argument = iterator.next() {
            try apply(argument, iterator: &iterator)
        }
    }

    private mutating func apply(
        _ argument: String,
        iterator: inout IndexingIterator<[String]>
    ) throws {
        switch argument {
        case "--at": position = try Self.parsePosition(iterator.next())

        case "--part": part = try LaunchOptions.parsePart(iterator.next())

        case "--out": out = try Self.requireValue(iterator.next(), flag: "--out")

        case "--input": inputFile = try Self.requireValue(iterator.next(), flag: "--input")

        case "--example": example = true

        case "--size": size = try Self.parseSize(iterator.next())

        case let option where option.hasPrefix("-"):
            throw VizError.usage("unknown option \(option)")

        default:
            guard puzzle == nil else {
                throw VizError.usage("more than one puzzle given (\(argument))")
            }

            puzzle = argument
        }
    }

    private static func requireValue(_ raw: String?, flag: String) throws -> String {
        guard let raw else {
            throw VizError.usage("\(flag) requires a path")
        }

        return raw
    }

    private static func parsePosition(_ raw: String?) throws -> Double {
        guard let raw, let parsed = Double(raw), parsed.isFinite, parsed >= 0 else {
            throw VizError.usage("--at requires a non-negative number")
        }

        return parsed
    }

    private static func parseSize(_ raw: String?) throws -> (Int, Int) {
        let rawParts = (raw ?? "").split(separator: "x", omittingEmptySubsequences: false)

        guard rawParts.count == 2, let w = Int(rawParts[0]), w > 0, let h = Int(rawParts[1]), h > 0
        else {
            throw VizError.usage("--size must be WxH with positive integers")
        }

        return (w, h)
    }
}

func loadSnapshotInput(
    for type: any Solution.Type,
    options: SnapshotOptions,
    store: InputStore
) async throws -> Input {
    if options.example {
        guard let text = type.exampleInput else {
            throw VizError.usage("\(type.id) has no example input")
        }

        return Input(text)
    }

    if let inputFile = options.inputFile {
        return try store.load(file: inputFile)
    }

    return try await store.load(type.id)
}

@MainActor
func snapshot(_ arguments: [String]) async throws {
    let options = try SnapshotOptions(arguments)

    guard let name = options.puzzle, let type = Registry.solution(named: name) else {
        throw VizError.usage(
            "usage: aoc2026-viz --snapshot <puzzle> [--at N] [--part N] [--example] [--out f.png]"
        )
    }

    guard let visual = type as? any Visualizable.Type else {
        throw VizError.usage("\(type.id) is not Visualizable")
    }

    guard type.supportedParts.contains(options.part) else {
        throw VizError.usage("\(type.id) has no part \(options.part.rawValue)")
    }

    let gpu = GPU.shared
    let input = try await loadSnapshotInput(for: type, options: options, store: InputStore())
    let renderer = try Renderer(gpu: gpu)
    let scene = try visual.makeScene(input: input, gpu: gpu)

    renderer.scene = scene
    renderer.playback.reset(for: scene, parts: type.supportedParts, startingPart: options.part)
    renderer.playback.isPlaying = false
    renderer.playback.position = options.position

    try writePNG(
        try renderer.snapshot(width: options.size.0, height: options.size.1),
        to: options.out
    )

    print("\(options.out): \(scene.caption(step: renderer.playback.step, part: options.part))")
}

/// Errors from the command-line modes (`--snapshot`, `--icon`).
enum VizError: Error, CustomStringConvertible {
    case usage(String)
    case cannotWrite(String)
    case iconRendering

    var description: String {
        switch self {
        case .usage(let message): message
        case .cannotWrite(let path): "cannot write \(path)"
        case .iconRendering: "rendering the icon failed"
        }
    }
}

/// Writes `cgImage` as a PNG to `path`.
func writePNG(_ cgImage: CGImage, to path: String) throws {
    let url = URL(filePath: path) as CFURL

    guard
        let destination = CGImageDestinationCreateWithURL(
            url,
            UTType.png.identifier as CFString,
            1,
            nil
        )
    else {
        throw VizError.cannotWrite(path)
    }

    CGImageDestinationAddImage(destination, cgImage, nil)

    guard CGImageDestinationFinalize(destination) else {
        throw VizError.cannotWrite(path)
    }
}

@MainActor
func exportIcon(_ arguments: [String]) throws {
    var out: String?
    var size = AppIcon.canvas
    var iterator = arguments.makeIterator()

    while let argument = iterator.next() {
        switch argument {
        case "--size":
            guard let raw = iterator.next(), let parsed = Double(raw), parsed.isFinite, parsed > 0
            else {
                throw VizError.usage("--size must be a positive number of pixels")
            }

            size = CGFloat(parsed)

        case let option where option.hasPrefix("-"):
            throw VizError.usage("unknown option \(option)")

        default:
            guard out == nil else {
                throw VizError.usage("more than one output path given (\(argument))")
            }

            out = argument
        }
    }

    let path = out ?? "icon.png"

    guard let image = AppIcon.render(size: size) else {
        throw VizError.iconRendering
    }

    try writePNG(image, to: path)
    print("\(path): \(image.width)x\(image.height)")
}

// Keep this top-level code synchronous: a top-level `await` turns it into an async main, and
// SwiftUI's App.main() then never connects to the window server.
let arguments = Array(CommandLine.arguments.dropFirst())

if let index = arguments.firstIndex(of: "--icon") {
    do {
        try MainActor.assumeIsolated { try exportIcon(Array(arguments[(index + 1)...])) }
        exit(0)
    } catch {
        FileHandle.standardError.write(Data("error: \(error)\n".utf8))
        exit(1)
    }
}

if let index = arguments.firstIndex(of: "--snapshot") {
    var rest = arguments

    rest.remove(at: index)

    Task { @MainActor in
        do {
            try await snapshot(rest)
            exit(0)
        } catch {
            FileHandle.standardError.write(Data("error: \(error)\n".utf8))
            exit(1)
        }
    }

    dispatchMain()
}

do {
    let launch = try LaunchOptions(arguments)

    if let name = launch.puzzle, let type = Registry.solution(named: name),
        !type.supportedParts.contains(launch.part)
    {
        throw VizError.usage("\(type.id) has no part \(launch.part.rawValue)")
    }
} catch {
    FileHandle.standardError.write(Data("error: \(error)\n".utf8))
    exit(2)
}

// AppKit treats bare arguments ("e1") as files to open; that "open" fails silently and SwiftUI
// then skips the default WindowGroup window, leaving a running app with no window at all.
UserDefaults.standard.register(defaults: ["NSTreatUnknownArgumentsAsOpen": "NO"])
AoCVizApp.main()
