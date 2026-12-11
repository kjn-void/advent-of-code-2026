import AoCKit
import AoCShared
import Foundation
import MetalKit
import simd

/// Draws a `VisualizationScene` into an `MTKView`: lets the scene encode its compute work,
/// then renders its instance buffer as lit boxes, all in one command buffer per frame.
@MainActor
public final class Renderer: NSObject, MTKViewDelegate {
    public let gpu: GPU
    public var camera = OrbitCamera()
    /// Timeline driven by the UI; the renderer advances it while playing.
    public var playback = Playback()
    /// Called with errors thrown by the scene's `update` (rendering continues).
    public var onError: ((any Error) -> Void)?

    public var scene: (any VisualizationScene)? {
        didSet {
            if let scene {
                camera.frame(scene.bounds, view: scene.preferredView)
            }

            snapCamera = true
            needsFrame = true
            startTime = CACurrentMediaTime()
            lastFrame = startTime
        }
    }

    private let opaquePipeline: any MTLRenderPipelineState
    private let translucentPipeline: any MTLRenderPipelineState
    private let opaqueDepthState: any MTLDepthStencilState
    private let translucentDepthState: any MTLDepthStencilState
    private var startTime = CACurrentMediaTime()
    private var lastFrame = CACurrentMediaTime()
    /// Jump straight to the scene's camera focus on the next frame instead of gliding.
    private var snapCamera = true
    /// Reframe the camera with the true viewport aspect ratio on the next valid-sized frame.
    private var needsFrame = false
    private static let sampleCount = 4

    public init(gpu: GPU) throws {
        self.gpu = gpu
        let library = try gpu.library(named: "AoCRender", in: .module)

        func makePipeline(translucent: Bool) throws -> any MTLRenderPipelineState {
            var flag = translucent
            let constants = MTLFunctionConstantValues()

            constants.setConstantValue(&flag, type: .bool, index: 0)
            let descriptor = MTLRenderPipelineDescriptor()

            descriptor.label = translucent ? "Boxes (translucent)" : "Boxes (opaque)"

            descriptor.vertexFunction = try library.makeFunction(
                name: "box_vertex",
                constantValues: constants
            )

            descriptor.fragmentFunction = library.makeFunction(name: "box_fragment")
            descriptor.rasterSampleCount = Self.sampleCount
            descriptor.depthAttachmentPixelFormat = .depth32Float
            let color = descriptor.colorAttachments[0]!

            color.pixelFormat = .bgra8Unorm_srgb
            color.isBlendingEnabled = translucent

            if translucent {
                color.sourceRGBBlendFactor = .sourceAlpha
                color.destinationRGBBlendFactor = .oneMinusSourceAlpha
                color.sourceAlphaBlendFactor = .one
                color.destinationAlphaBlendFactor = .oneMinusSourceAlpha
            }

            return try gpu.device.makeRenderPipelineState(descriptor: descriptor)
        }

        opaquePipeline = try makePipeline(translucent: false)
        translucentPipeline = try makePipeline(translucent: true)

        func makeDepthState(write: Bool) -> any MTLDepthStencilState {
            let depth = MTLDepthStencilDescriptor()

            depth.depthCompareFunction = .less
            depth.isDepthWriteEnabled = write
            return gpu.device.makeDepthStencilState(descriptor: depth)!
        }

        opaqueDepthState = makeDepthState(write: true)
        translucentDepthState = makeDepthState(write: false)
        super.init()
    }

    /// Applies the renderer's required formats to `view`.
    public func configure(_ view: MTKView) {
        view.device = gpu.device
        view.colorPixelFormat = .bgra8Unorm_srgb
        view.depthStencilPixelFormat = .depth32Float
        view.sampleCount = Self.sampleCount
        view.clearColor = Self.clearColor
        view.preferredFramesPerSecond = 60
        view.delegate = self
    }

    public func resetCamera() {
        if let scene {
            camera.frame(scene.bounds, view: scene.preferredView)
        }

        snapCamera = true
        needsFrame = true
    }

    public func mtkView(_: MTKView, drawableSizeWillChange _: CGSize) {}

    public func draw(in view: MTKView) {
        guard let commandBuffer = gpu.queue.makeCommandBuffer() else {
            return
        }

        commandBuffer.label = "Frame"

        let now = CACurrentMediaTime()
        let elapsed = min(now - lastFrame, 0.1)

        playback.advance(by: elapsed)
        lastFrame = now

        guard let pass = view.currentRenderPassDescriptor, let drawable = view.currentDrawable
        else {
            commandBuffer.commit()
            return
        }

        // Glide toward the scene's focus (time constant `cameraGlideSeconds`); jump there right
        // after a scene change or camera reset.
        guard view.drawableSize.width >= 1, view.drawableSize.height >= 1 else {
            commandBuffer.present(drawable)
            commandBuffer.commit()
            return
        }

        let glide = max(scene?.cameraGlideSeconds ?? 0.2, 0.001)
        let follow: Float = snapCamera ? 1 : 1 - exp(-Float(elapsed / glide))

        snapCamera = false

        encodeFrame(
            commandBuffer,
            pass: pass,
            size: view.drawableSize,
            time: Float(now - startTime),
            follow: follow
        )

        commandBuffer.present(drawable)
        commandBuffer.commit()
    }

    /// Renders one frame offscreen at the current playback position, e.g. for `--snapshot`.
    public func snapshot(width: Int, height: Int) throws -> CGImage {
        let msaa = try makeTexture(
            .bgra8Unorm_srgb,
            width: width,
            height: height,
            samples: Self.sampleCount,
            usage: .renderTarget
        )

        let resolved = try makeTexture(
            .bgra8Unorm_srgb,
            width: width,
            height: height,
            samples: 1,
            usage: [.renderTarget, .shaderRead]
        )

        let depth = try makeTexture(
            .depth32Float,
            width: width,
            height: height,
            samples: Self.sampleCount,
            usage: .renderTarget
        )

        let pass = Self.snapshotPass(msaa: msaa, resolved: resolved, depth: depth)

        guard let commandBuffer = gpu.queue.makeCommandBuffer() else {
            throw GPUError.noCommandBuffer
        }

        encodeFrame(
            commandBuffer,
            pass: pass,
            size: CGSize(width: width, height: height),
            time: 0,
            follow: 1
        )

        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()

        if let error = commandBuffer.error {
            throw GPUError.execution(error)
        }

        return try Self.makeCGImage(from: resolved, width: width, height: height)
    }

    private func makeTexture(
        _ format: MTLPixelFormat,
        width: Int,
        height: Int,
        samples: Int,
        usage: MTLTextureUsage
    ) throws -> any MTLTexture {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: format,
            width: width,
            height: height,
            mipmapped: false
        )

        descriptor.textureType = samples > 1 ? .type2DMultisample : .type2D
        descriptor.sampleCount = samples
        descriptor.usage = usage
        descriptor.storageMode = samples > 1 || format == .depth32Float ? .private : .shared

        guard let texture = gpu.device.makeTexture(descriptor: descriptor) else {
            throw RenderError.textureAllocation(width: width, height: height)
        }

        return texture
    }

    private static func snapshotPass(
        msaa: any MTLTexture,
        resolved: any MTLTexture,
        depth: any MTLTexture
    ) -> MTLRenderPassDescriptor {
        let pass = MTLRenderPassDescriptor()

        pass.colorAttachments[0].texture = msaa
        pass.colorAttachments[0].resolveTexture = resolved
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].storeAction = .multisampleResolve
        pass.colorAttachments[0].clearColor = Self.clearColor
        pass.depthAttachment.texture = depth
        pass.depthAttachment.clearDepth = 1
        pass.depthAttachment.storeAction = .dontCare
        return pass
    }

    private static func makeCGImage(
        from texture: any MTLTexture,
        width: Int,
        height: Int
    ) throws -> CGImage {
        var pixels = [UInt8](repeating: 0, count: width * height * 4)

        texture.getBytes(
            &pixels,
            bytesPerRow: width * 4,
            from: MTLRegionMake2D(0, 0, width, height),
            mipmapLevel: 0
        )

        let info = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedFirst.rawValue)
            .union(.byteOrder32Little)

        guard let provider = CGDataProvider(data: Data(pixels) as CFData),
            let image = CGImage(
                width: width,
                height: height,
                bitsPerComponent: 8,
                bitsPerPixel: 32,
                bytesPerRow: width * 4,
                space: CGColorSpace(name: CGColorSpace.sRGB)!,
                bitmapInfo: info,
                provider: provider,
                decode: nil,
                shouldInterpolate: false,
                intent: .defaultIntent
            )
        else {
            throw RenderError.imageCreation(width: width, height: height)
        }

        return image
    }

    /// Linear RGB (the drawable is sRGB); must match `kBackground` in Render.metal.
    static let clearColor = MTLClearColor(red: 0.010, green: 0.012, blue: 0.018, alpha: 1)

    /// Lets the scene encode its compute work, then draws its instances (main view, then side
    /// views), into `commandBuffer`.
    private func encodeFrame(
        _ commandBuffer: any MTLCommandBuffer,
        pass: MTLRenderPassDescriptor,
        size: CGSize,
        time: Float,
        follow: Float
    ) {
        let mainRect = scene?.mainRect ?? .full

        if let scene {
            updateScene(
                scene,
                commandBuffer: commandBuffer,
                aspect: Self.aspect(of: mainRect, in: size),
                time: time,
                follow: follow
            )
        }

        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: pass) else {
            return
        }

        defer {
            encoder.endEncoding()
        }

        guard let scene, scene.instanceCount > 0 || !scene.sideViews.isEmpty else {
            return
        }

        encoder.label = "Boxes"
        encoder.setCullMode(.back)
        encoder.setFrontFacing(.counterClockwise)

        let available = scene.instances.count
        let main = 0..<min(scene.instanceCount, available)

        drawBoxes(
            encoder,
            scene.instances.raw,
            range: main,
            through: (camera, viewport(mainRect, in: size)),
            time: time
        )

        for side in scene.sideViews {
            var fixed = OrbitCamera()

            fixed.fit(side.bounds, view: side.view, aspect: Self.aspect(of: side.rect, in: size))
            let range = side.range.clamped(to: 0..<available)

            drawBoxes(
                encoder,
                scene.instances.raw,
                range: range,
                through: (fixed, viewport(side.rect, in: size)),
                time: time
            )
        }
    }

    private func updateScene(
        _ scene: any VisualizationScene,
        commandBuffer: any MTLCommandBuffer,
        aspect: Float,
        time: Float,
        follow: Float
    ) {
        if needsFrame {
            camera.frame(scene.bounds, view: scene.preferredView, aspect: aspect)
            needsFrame = false
        }

        let (step, progress, part) = (playback.step, playback.progress, playback.part)

        if let focus = scene.cameraFocus(step: step, progress: progress, part: part) {
            let radius = scene.cameraRadius(step: step, progress: progress, part: part)

            camera.follow(focus, radius: radius, aspect: aspect, amount: follow)
        }

        let frame = FrameContext(
            gpu: gpu,
            commandBuffer: commandBuffer,
            step: step,
            progress: progress,
            part: part,
            time: time,
            stepsPerSecond: playback.stepsPerSecond
        )

        do {
            try scene.update(frame)
        } catch {
            onError?(error)
        }
    }

    /// `rect` in pixels of a frame of `size`, or nil when it covers less than a pixel.
    private func viewport(_ rect: ViewRect, in size: CGSize) -> MTLViewport? {
        let (width, height) = (Double(size.width), Double(size.height))
        let x = (Double(rect.x) * width).rounded()
        let y = (Double(rect.y) * height).rounded()
        let w = min((Double(rect.x + rect.width) * width).rounded(), width) - x
        let h = min((Double(rect.y + rect.height) * height).rounded(), height) - y

        guard w >= 1, h >= 1 else {
            return nil
        }

        return MTLViewport(originX: x, originY: y, width: w, height: h, znear: 0, zfar: 1)
    }

    /// Width / height of `rect` in a frame of `size` pixels.
    private static func aspect(of rect: ViewRect, in size: CGSize) -> Float {
        max(Float(size.width) * rect.width, 1) / max(Float(size.height) * rect.height, 1)
    }

    /// Draws the boxes `instances[range]` through `view`'s camera into its viewport.
    private func drawBoxes(
        _ encoder: any MTLRenderCommandEncoder,
        _ instances: any MTLBuffer,
        range: Range<Int>,
        through view: (camera: OrbitCamera, viewport: MTLViewport?),
        time: Float
    ) {
        guard !range.isEmpty, let viewport = view.viewport else {
            return
        }

        let camera = view.camera

        encoder.setViewport(viewport)

        encoder.setScissorRect(
            MTLScissorRect(
                x: Int(viewport.originX),
                y: Int(viewport.originY),
                width: Int(viewport.width),
                height: Int(viewport.height)
            )
        )

        var uniforms = AoCFrameUniforms()

        uniforms.viewProjection = camera.viewProjection(
            aspect: Float(viewport.width / viewport.height)
        )

        uniforms.cameraPosition = camera.position
        uniforms.lightDirection = simd_normalize(SIMD3<Float>(0.45, 0.85, 0.3))
        uniforms.time = time
        uniforms.fogDensity = 0.35 / max(camera.distance * 2.5, 1)

        let stride = MemoryLayout<AoCInstance>.stride

        encoder.setVertexBuffer(instances, offset: range.lowerBound * stride, index: 0)
        encoder.setVertexBytes(&uniforms, length: MemoryLayout<AoCFrameUniforms>.stride, index: 1)
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<AoCFrameUniforms>.stride, index: 1)

        // Draw opaque boxes first with depth writes, then translucent boxes without depth writes
        // so transparent geometry does not punch holes through objects behind it.
        encoder.setRenderPipelineState(opaquePipeline)
        encoder.setDepthStencilState(opaqueDepthState)

        encoder.drawPrimitives(
            type: .triangle,
            vertexStart: 0,
            vertexCount: 36,
            instanceCount: range.count
        )

        encoder.setRenderPipelineState(translucentPipeline)
        encoder.setDepthStencilState(translucentDepthState)

        encoder.drawPrimitives(
            type: .triangle,
            vertexStart: 0,
            vertexCount: 36,
            instanceCount: range.count
        )
    }
}

public enum RenderError: Error, CustomStringConvertible {
    case textureAllocation(width: Int, height: Int)
    case imageCreation(width: Int, height: Int)

    public var description: String {
        switch self {
        case .textureAllocation(let width, let height):
            "could not allocate a \(width)x\(height) render target"

        case .imageCreation(let width, let height):
            "could not turn the \(width)x\(height) frame into an image"
        }
    }
}
