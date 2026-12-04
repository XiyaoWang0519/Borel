// Stream the specified window as length-prefixed JPEGs on stdout.
import AppKit
import CoreImage
import CoreMedia
import Foundation
import ScreenCaptureKit

final class Frames: NSObject, SCStreamOutput, SCStreamDelegate {
    let context = CIContext(options: [.cacheIntermediates: false])
    let color = CGColorSpaceCreateDeviceRGB()

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        FileHandle.standardError.write(Data("\(error)\n".utf8))
        exit(1)
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer sample: CMSampleBuffer,
                of type: SCStreamOutputType) {
        guard type == .screen, sample.isValid,
              let pixel = sample.imageBuffer else { return }
        autoreleasepool {
            guard let data = context.jpegRepresentation(of: CIImage(cvPixelBuffer: pixel),
                    colorSpace: color, options: [kCGImageDestinationLossyCompressionQuality as CIImageRepresentationOption: 0.90]) else { return }
            var size = UInt32(data.count).bigEndian
            withUnsafeBytes(of: &size) { FileHandle.standardOutput.write(Data($0)) }
            FileHandle.standardOutput.write(data)
        }
    }
}

@main struct Capture {
    @MainActor static func main() async throws {
        _ = NSApplication.shared
        guard CommandLine.arguments.count == 2, let id = UInt32(CommandLine.arguments[1]) else { exit(2) }
        let content = try await SCShareableContent.excludingDesktopWindows(true, onScreenWindowsOnly: true)
        guard let window = content.windows.first(where: { $0.windowID == id }) else { exit(3) }
        let filter = SCContentFilter(desktopIndependentWindow: window)
        let config = SCStreamConfiguration()
        config.width = 2102
        config.height = 1640
        config.ignoreShadowsSingleWindow = true
        config.showsCursor = false
        config.minimumFrameInterval = CMTime(value: 1, timescale: 30)
        config.queueDepth = 5
        let output = Frames()
        let stream = SCStream(filter: filter, configuration: config, delegate: output)
        try stream.addStreamOutput(output, type: .screen, sampleHandlerQueue: DispatchQueue(label: "window-frames"))
        try await stream.startCapture()
        while true {
            try await Task.sleep(nanoseconds: 1_000_000_000)
            withExtendedLifetime((stream, output)) {}
        }
    }
}
