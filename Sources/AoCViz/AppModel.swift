import AoCKit
import AoCRender
import AppKit
import Foundation
import Observation
import Solutions

/// Visualizer state: which puzzle is selected, its answers, and the scene being shown.
@MainActor @Observable
final class AppModel {
    struct PuzzleState {
        var report: SolveReport?
        var isSolving = false
        var error: String?
    }

    let gpu = GPU.shared
    let store = InputStore()
    /// In-app adventofcode.com login (the puzzle browser).
    let login = AoCLogin()
    /// Session cookie from that login. Memory only: never written to disk.
    private(set) var loginSession: String?
    var hasLoginSession: Bool { loginSession != nil }
    /// What the login is doing ("Downloading input 2/5…", then a summary), for the puzzle window.
    private(set) var loginStatus: String?
    let renderer: Renderer?
    let rendererError: String?

    /// Which input to visualize: the puzzle's worked example or the real (downloaded) input.
    enum InputSource: Hashable {
        case example, puzzle
    }

    private(set) var states: [PuzzleID: PuzzleState] = [:]
    /// Per puzzle, so switching puzzles keeps each one's choice.
    private var sources: [PuzzleID: InputSource] = [:]
    /// Source used when a puzzle has no choice yet (`--example` on the command line).
    private let defaultSource: InputSource
    private(set) var sceneError: String?
    private(set) var hasScene = false
    /// Whether the in-app puzzle browser sheet is currently open (pauses timeline key capture).
    var isShowingPuzzleBrowser = false
    private var loadGeneration: UInt64 = 0
    private var puzzleLoadGeneration: [PuzzleID: UInt64] = [:]

    var selection: PuzzleID? {
        didSet {
            if selection != oldValue {
                Task { await load() }
            }
        }
    }

    var playback: Playback { renderer?.playback ?? fallbackPlayback }
    private let fallbackPlayback = Playback()

    /// Command-line options; part, hold and quit-at-end apply to the first scene only.
    private let launch: LaunchOptions
    private var isFirstScene = true

    init(launch: LaunchOptions) {
        self.launch = launch
        defaultSource = launch.example ? .example : .puzzle

        do {
            renderer = try Renderer(gpu: gpu)
            rendererError = nil
        } catch {
            renderer = nil
            rendererError = "Renderer unavailable: \(error)"
        }

        let initial = launch.puzzle.flatMap(Registry.solution(named:)) ?? Registry.all.first

        selection = initial?.id
        login.onSession = { [weak self] cookie in self?.sessionFound(cookie) }
        Task { await load() }
    }

    /// A login in the puzzle browser produced a session cookie: fetch every input still missing.
    private func sessionFound(_ cookie: String) {
        guard cookie != loginSession else {
            return
        }

        loginSession = cookie
        Task { await fetchMissingInputs() }
    }

    /// Downloads, one at a time, the input of every registered puzzle that has unlocked but is not
    /// cached yet. Inputs never change, so after this the cookie is only needed for new days.
    func fetchMissingInputs() async {
        let missing = uncachedUnlockedPuzzles()

        guard !missing.isEmpty else {
            loginStatus = "Logged in. All unlocked inputs are already downloaded."
            return
        }

        var failures: [String] = []

        for (index, type) in missing.enumerated() {
            loginStatus = "Logged in. Downloading input \(index + 1)/\(missing.count) (\(type.id))…"

            do {
                _ = try await store.load(type.id, session: loginSession)
            } catch {
                failures.append("\(type.id): \(error)")
            }
        }

        let fetched = missing.count - failures.count

        loginStatus =
            "Logged in. Downloaded \(fetched) input\(fetched == 1 ? "" : "s")."
            + (failures.isEmpty ? "" : " Failed: " + failures.joined(separator: "; "))

        // Show the selected puzzle's real input if it was waiting for one.
        if let id = selection, states[id]?.error != nil || !hasScene {
            await load()
        }
    }

    private func uncachedUnlockedPuzzles() -> [any Solution.Type] {
        var seen = Set<String>()

        return Registry.all.filter { type in
            let id = type.id

            return seen.insert("\(id.year)/\(id.aocDay)").inserted && !store.hasCachedInput(for: id)
                && Date.now >= AoCClient.unlockDate(day: id.aocDay, year: id.year)
        }
    }

    var selectedType: (any Solution.Type)? {
        Registry.all.first { $0.id == selection }
    }

    func state(for id: PuzzleID) -> PuzzleState { states[id] ?? PuzzleState() }

    /// The input source in effect for `type`: the example only if the solution has one.
    func source(for type: any Solution.Type) -> InputSource {
        type.exampleInput == nil ? .puzzle : sources[type.id] ?? defaultSource
    }

    func setSource(_ source: InputSource, for type: any Solution.Type) {
        guard source != self.source(for: type) else {
            return
        }

        sources[type.id] = source
        states[type.id] = nil
        Task { await load() }
    }

    func caption() -> String {
        guard let scene = renderer?.scene else {
            return ""
        }

        return scene.caption(step: playback.step, part: playback.part)
    }

    /// Loads input (downloading if needed), builds the scene and solves its available parts.
    func load(refresh: Bool = false) async {
        guard let type = selectedType else {
            return
        }

        let id = type.id

        loadGeneration &+= 1
        let generation = loadGeneration

        puzzleLoadGeneration[id] = generation

        states[id, default: PuzzleState()].isSolving = true
        states[id, default: PuzzleState()].error = nil
        sceneError = nil

        guard let input = await loadInput(for: type, generation: generation, refresh: refresh)
        else {
            return
        }

        guard isCurrentLoad(generation, for: id) else {
            return
        }

        await buildScene(type, input: input)

        guard isCurrentLoad(generation, for: id) else {
            return
        }

        await solveInBackground(type, input: input, generation: generation)
    }

    private func loadInput(
        for type: any Solution.Type,
        generation: UInt64,
        refresh: Bool
    ) async -> Input? {
        do {
            if source(for: type) == .example, let example = type.exampleInput {
                return Input(example)
            }

            return try await store.load(type.id, refresh: refresh, session: loginSession)
        } catch {
            handleInputError(error, for: type.id, generation: generation, refresh: refresh)
            return nil
        }
    }

    private func handleInputError(
        _ error: any Error,
        for id: PuzzleID,
        generation: UInt64,
        refresh: Bool
    ) {
        if puzzleLoadGeneration[id] == generation {
            states[id, default: PuzzleState()].isSolving = false
        }

        guard loadGeneration == generation else {
            return
        }

        // A failed re-download leaves the cached input as it was: keep showing it.
        if refresh, hasScene {
            sceneError = "Re-download failed: \(error). Still showing the cached input."
            return
        }

        states[id, default: PuzzleState()].error =
            if case AoCClient.FetchError.missingSession = error {
                "No puzzle input yet. Press the Puzzle button (compass) and log in to Advent of Code, "
                    + "or switch to Example."
            } else {
                "Input: \(error)"
            }

        clearScene()
    }

    private func isCurrentLoad(_ generation: UInt64, for id: PuzzleID) -> Bool {
        if loadGeneration == generation {
            return true
        }

        if puzzleLoadGeneration[id] == generation {
            states[id, default: PuzzleState()].isSolving = false
        }

        return false
    }

    private func solveInBackground(
        _ type: any Solution.Type,
        input: Input,
        generation: UInt64
    ) async {
        let id = type.id
        let gpu = gpu

        let result =
            await Task.detached { () -> Result<SolveReport, SolveFailure> in
                Result {
                    try Runner.solve(type, input: input, gpu: gpu, stableBelow: .milliseconds(100))
                }
                .mapError(SolveFailure.init)
            }
            .value

        guard puzzleLoadGeneration[id] == generation else {
            return
        }

        switch result {
        case .success(let report): states[id, default: PuzzleState()].report = report

        case .failure(let error): states[id, default: PuzzleState()].error = error.description
        }

        states[id, default: PuzzleState()].isSolving = false
    }

    /// Builds the scene off the main actor (it may simulate the whole puzzle) and shows it, unless
    /// another load started meanwhile.
    private func buildScene(_ type: any Solution.Type, input: Input) async {
        guard let renderer else {
            return
        }

        guard let visual = type as? any Visualizable.Type else {
            sceneError = "\(type.id) has no visualization yet (conform it to Visualizable)."
            clearScene()
            return
        }

        let generation = loadGeneration
        let gpu = gpu

        let built =
            await Task.detached { () -> Result<any VisualizationScene, SolveFailure> in
                Result { try visual.makeScene(input: input, gpu: gpu) }.mapError(SolveFailure.init)
            }
            .value

        guard loadGeneration == generation else {
            return
        }

        do {
            let scene = try built.get()

            renderer.scene = scene
            renderer.onError = { [weak self] error in self?.sceneError = "\(error)" }
            renderer.playback.speedOverrides = launch.speeds
            renderer.playback.followsChapterSpeeds = launch.sceneSpeeds

            renderer.playback.reset(
                for: scene,
                key: "\(type.id)",
                parts: type.supportedParts,
                startingPart: isFirstScene ? launch.part : nil
            )

            hasScene = true

            if isFirstScene {
                isFirstScene = false
                startFirstScene(renderer.playback)
            }
        } catch {
            sceneError = "Scene: \(error)"
            clearScene()
        }
    }

    /// Applies `--hold` and `--quit-at-end` to the first scene.
    private func startFirstScene(_ playback: Playback) {
        guard launch.hold > 0 || launch.quitAtEnd else {
            return
        }

        playback.isPlaying = launch.hold == 0
        let hold = launch.hold
        let quitAtEnd = launch.quitAtEnd

        Task {
            if hold > 0 {
                try? await Task.sleep(for: .seconds(hold))
                playback.isPlaying = true
            }

            guard quitAtEnd else {
                return
            }

            while playback.isPlaying || playback.position < Double(playback.stepCount) {
                try? await Task.sleep(for: .milliseconds(50))
            }

            try? await Task.sleep(for: .seconds(1))  // let the last frame be seen (and recorded)
            NSApp.terminate(nil)
        }
    }

    private func clearScene() {
        renderer?.scene = nil
        renderer?.playback.reset(stepCount: 0, stepsPerSecond: 1)
        renderer?.playback.isPlaying = false
        hasScene = false
    }
}
