import AoCKit
import AoCRender
import AoCShared
import Testing

@Suite("Playback chapters")
@MainActor
struct PlaybackChapterTests {
    final class ChapterScene: VisualizationScene {
        let instances = GPU.shared.buffer(count: 1, of: AoCInstance.self)
        let instanceCount = 0
        let bounds = SceneBounds(min: .zero, max: SIMD3(1, 1, 1))
        let stepCount = 100
        let preferredStepsPerSecond = 7.0
        func chapters(part _: Int) -> [Chapter] {
            [
                Chapter(.intro, start: 0, stepsPerSecond: 10),
                Chapter(.main, start: 20, stepsPerSecond: 100),
                Chapter(.ending, start: 90, stepsPerSecond: 5),
            ]
        }
        func update(_: FrameContext) throws {}
    }

    @Test func speedHoldsThroughChaptersByDefault() {
        guard GPU.isAvailable else { return }
        let playback = Playback()
        playback.reset(for: ChapterScene())
        #expect(playback.chapter?.name == .intro)
        #expect(playback.stepsPerSecond == 7)  // the scene's preferred speed, not the intro's 10
        playback.stepsPerSecond = 20
        playback.advance(by: 2)  // 40 steps: into the main chapter
        #expect(playback.chapter?.name == .main)
        #expect(playback.stepsPerSecond == 20)
        playback.advance(by: 4)  // into the ending
        #expect(playback.chapter?.name == .ending)
        #expect(playback.stepsPerSecond == 20)
    }

    @Test func chapterCuesWhenAskedFor() {
        guard GPU.isAvailable else { return }
        let playback = Playback()
        playback.speedOverrides = [.intro: 30, .main: 200]
        playback.reset(for: ChapterScene())
        #expect(playback.stepsPerSecond == 30)
        playback.advance(by: 1)
        #expect(playback.chapter?.name == .main)
        #expect(playback.stepsPerSecond == 200)
        playback.advance(by: 1)
        #expect(playback.chapter?.name == .ending)
        #expect(playback.stepsPerSecond == 200)  // no cue for the ending: the speed holds

        playback.followsChapterSpeeds = true  // the scene's own speeds where there is no override
        playback.reset(for: ChapterScene())
        #expect(playback.stepsPerSecond == 30)
        playback.advance(by: 1)
        playback.stepsPerSecond = 50  // the user's own speed holds until the next chapter
        playback.advance(by: 0.1)
        #expect(playback.stepsPerSecond == 50)
        playback.advance(by: 2)
        #expect(playback.chapter?.name == .ending)
        #expect(playback.stepsPerSecond == 5)
    }
}
