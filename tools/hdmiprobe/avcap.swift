// avcap: capture raw frames from an AVFoundation device in its native format (macOS).
//
//   avcap <fourcc> <width> <height> <fps> <frames> <skip> [device name]
//
// Selects the device format whose media subtype is <fourcc> (e.g. yuvs = YUYV 4:2:2,
// 420v = NV12 video range, which is what macOS delivers for MJPEG-only UVC modes),
// asks for the same pixel format on output so no conversion happens, discards <skip>
// warm-up frames, and writes <frames> tightly packed frames to stdout. On stderr it
// prints one JSON line with presentation timestamps so the caller can measure the
// real frame rate and spot duplicated or dropped frames.
//
// Build: swiftc -O avcap.swift -o avcap
import AVFoundation
import Foundation

let args = CommandLine.arguments
guard args.count >= 7 else {
    fputs("usage: avcap <fourcc> <width> <height> <fps> <frames> <skip> [device]\n", stderr)
    exit(64)
}
let fourcc = args[1]
let width = Int32(args[2])!, height = Int32(args[3])!
let fps = Double(args[4])!
let frames = Int(args[5])!, skip = Int(args[6])!
let deviceName = args.count > 7 ? args[7] : "USB Video"

func code(_ s: String) -> FourCharCode { s.utf8.reduce(0) { ($0 << 8) | FourCharCode($1) } }
let wanted = code(fourcc)

let devices = AVCaptureDevice.DiscoverySession(
    deviceTypes: [.external], mediaType: .video, position: .unspecified).devices
guard let device = devices.first(where: { $0.localizedName == deviceName }) else {
    fputs("device \(deviceName) not found\n", stderr); exit(2)
}
guard let format = device.formats.first(where: { f in
    let d = CMVideoFormatDescriptionGetDimensions(f.formatDescription)
    return CMFormatDescriptionGetMediaSubType(f.formatDescription) == wanted
        && d.width == width && d.height == height
        && f.videoSupportedFrameRateRanges.contains { abs($0.maxFrameRate - fps) < 0.5 }
}) else {
    fputs("no \(fourcc) \(width)x\(height)@\(fps) format\n", stderr); exit(3)
}

final class Sink: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    var seen = 0
    var stamps: [Double] = []
    let done = DispatchSemaphore(value: 0)

    func captureOutput(_ output: AVCaptureOutput, didOutput sb: CMSampleBuffer, from c: AVCaptureConnection) {
        seen += 1
        if seen <= skip || seen > skip + frames { return }
        stamps.append(CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sb)))
        guard let pb = CMSampleBufferGetImageBuffer(sb) else { return }
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        var out = Data()
        if CVPixelBufferIsPlanar(pb) {
            for p in 0..<CVPixelBufferGetPlaneCount(pb) {
                let base = CVPixelBufferGetBaseAddressOfPlane(pb, p)!.assumingMemoryBound(to: UInt8.self)
                let stride = CVPixelBufferGetBytesPerRowOfPlane(pb, p)
                let rowBytes = CVPixelBufferGetWidthOfPlane(pb, p) * (p == 0 ? 1 : 2)
                for r in 0..<CVPixelBufferGetHeightOfPlane(pb, p) { out.append(base + r * stride, count: rowBytes) }
            }
        } else {
            let base = CVPixelBufferGetBaseAddress(pb)!.assumingMemoryBound(to: UInt8.self)
            let stride = CVPixelBufferGetBytesPerRow(pb)
            let rowBytes = CVPixelBufferGetWidth(pb) * 2
            for r in 0..<CVPixelBufferGetHeight(pb) { out.append(base + r * stride, count: rowBytes) }
        }
        CVPixelBufferUnlockBaseAddress(pb, .readOnly)
        FileHandle.standardOutput.write(out)
        if seen == skip + frames { done.signal() }
    }
}

let session = AVCaptureSession()
let input = try AVCaptureDeviceInput(device: device)
session.addInput(input)
let output = AVCaptureVideoDataOutput()
output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: wanted]
output.alwaysDiscardsLateVideoFrames = false
let sink = Sink()
output.setSampleBufferDelegate(sink, queue: DispatchQueue(label: "avcap"))
session.addOutput(output)
try device.lockForConfiguration()
device.activeFormat = format
// use the format's own frame-rate range (e.g. 30.00003 fps), not a rounded value
let range = format.videoSupportedFrameRateRanges.first { abs($0.maxFrameRate - fps) < 0.5 }!
device.activeVideoMinFrameDuration = range.minFrameDuration
device.activeVideoMaxFrameDuration = range.minFrameDuration
device.unlockForConfiguration()
session.startRunning()
// startRunning can renegotiate the format; apply it again and report what is active
try device.lockForConfiguration()
if device.activeFormat != format { device.activeFormat = format }
device.activeVideoMinFrameDuration = range.minFrameDuration
device.activeVideoMaxFrameDuration = range.minFrameDuration
device.unlockForConfiguration()
let active = device.activeFormat.formatDescription
let activeDims = CMVideoFormatDescriptionGetDimensions(active)
let st = CMFormatDescriptionGetMediaSubType(active)
let activeCode = String(bytes: [24, 16, 8, 0].map { UInt8((st >> $0) & 255) }, encoding: .ascii) ?? "?"
let activeDesc = "\(activeCode) \(activeDims.width)x\(activeDims.height) min_dur \(CMTimeGetSeconds(device.activeVideoMinFrameDuration))"
let ok = sink.done.wait(timeout: .now() + 60) == .success
session.stopRunning()
let info: [String: Any] = ["ok": ok, "fourcc": fourcc, "active": activeDesc, "pts": sink.stamps, "seen": sink.seen]
let json = try JSONSerialization.data(withJSONObject: info)
FileHandle.standardError.write(json + Data("\n".utf8))
exit(ok ? 0 : 1)
