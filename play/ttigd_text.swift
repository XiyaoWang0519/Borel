// Recognize a cropped TTIGD prompt. Coordinates are normalized from top left.
import Foundation
import Vision

let data = FileHandle.standardInput.readDataToEndOfFile()
let request = VNRecognizeTextRequest()
request.recognitionLevel = .accurate
request.recognitionLanguages = ["zh-Hans", "en-US"]
request.usesLanguageCorrection = false
do {
    try VNImageRequestHandler(data: data).perform([request])
} catch {
    FileHandle.standardError.write(Data("Text recognition failed: \(error)\n".utf8))
    exit(1)
}
let rows: [[String: Any]] = (request.results ?? []).compactMap { item in
    guard let candidate = item.topCandidates(1).first else { return nil }
    let box = item.boundingBox
    return ["text": candidate.string, "x": box.midX, "y": 1 - box.midY]
}
FileHandle.standardOutput.write(try JSONSerialization.data(withJSONObject: rows))
