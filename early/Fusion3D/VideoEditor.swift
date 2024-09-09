//
//  VideoEditor.swift
//  Fusion3D
//
//  Created by Aditya Dudeja on 02/01/25.
//

import Foundation
import SwiftUI
import AVFoundation
import CoreGraphics


//struct VideoEditor: View {
//    @State var videoModel: VideoModel = VideoModel()
//    var body: some View {
//        Image(nsImage: NSImage(cgImage: videoModel.frames.toCGImage()!, size: NSSize(width: 500, height: 500)))
//    }
//}
//
//#Preview {
//    VideoEditor()
//}

class VideoModel {
    @Published var frames: Frame
    init () async {
        var frame = Frame.fromImage(name: "AppIcon")!
        let Vido = try! await Video.fromVideoURL(URL(fileURLWithPath: "WhatsApp Video 2025-01-01 at 14.49.11.mp4"))
        var frame2 = 255 - frame
        for i in 0..<frame.width {
            frame[0, i, 0] = 255
            frame[0, i, 1] = 255
            frame[0, i, 2] = 255
            print(frame[0, i, 0])
        }
        self.frames = frame + frame2
    }
    
}

struct Frame {
    var width: Int
    var height: Int
    var channels: Int
    var data: [uint8]
    
    init(width: Int, height: Int, channels: Int, data: [UInt8]) {
        assert(data.count == width * height * channels, "Data size does not match width, height, and channels.")
        self.width = width
        self.height = height
        self.channels = channels
        self.data = data
    }
    
    func toCGImage() -> CGImage? {
        // Ensure the frame data matches the expected size
        guard data.count == width * height * channels else { return nil }

        // Define the color space (assume RGB for this example)
        let colorSpace = CGColorSpaceCreateDeviceRGB()

        // Define the bitmap info
        let bitmapInfo = CGBitmapInfo.byteOrder32Big.union(.init(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue))

        // Create a CGContext
        guard let context = CGContext(
            data: UnsafeMutableRawPointer(mutating: data),
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: channels * width,
            space: colorSpace,
            bitmapInfo: bitmapInfo.rawValue
        ) else {
            return nil
        }

        // Create and return a CGImage from the context
        return context.makeImage()
    }
    
    static func fromImageURL(url: URL) -> Frame? {
        guard let nsImage = NSImage(contentsOf: url),
              let cgImage = nsImage.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
            return nil
        }

        let width = cgImage.width
        let height = cgImage.height
        let channels = 4 // Assuming RGBA format

        var pixelData = [UInt8](repeating: 0, count: width * height * channels)

        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo.byteOrder32Big.union(.init(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue))

        guard let context = CGContext(
            data: &pixelData,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * channels,
            space: colorSpace,
            bitmapInfo: bitmapInfo.rawValue
        ) else {
            return nil
        }

        context.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))

        return Frame(width: width, height: height, channels: channels, data: pixelData)
    }
    
    static func fromImage(name: String) -> Frame? {
        guard let nsImage = NSImage(named: name),
              let cgImage = nsImage.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
            return nil
        }

        let width = cgImage.width
        let height = cgImage.height
        let channels = 4 // Assuming RGBA format

        var pixelData = [UInt8](repeating: 0, count: width * height * channels)

        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo.byteOrder32Big.union(.init(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue))

        guard let context = CGContext(
            data: &pixelData,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * channels,
            space: colorSpace,
            bitmapInfo: bitmapInfo.rawValue
        ) else {
            return nil
        }

        context.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))

        return Frame(width: width, height: height, channels: channels, data: pixelData)
    }
    
    
    subscript(row: Int, col: Int, channel: Int) -> UInt8 {
        get {
            assert(row >= 0 && row < height, "Row index out of bounds.")
            assert(col >= 0 && col < width, "Column index out of bounds.")
            assert(channel >= 0 && channel < channels, "Channel index out of bounds.")
            return data[(row * width + col) * channels + channel]
        }
        set {
            assert(row >= 0 && row < height, "Row index out of bounds.")
            assert(col >= 0 && col < width, "Column index out of bounds.")
            assert(channel >= 0 && channel < channels, "Channel index out of bounds.")
            data[(row * width + col) * channels + channel] = newValue
        }
    }
    
    static func +(lhs: Frame, constant: UInt8) -> Frame {
        let newData = lhs.data.map { UInt8(min(255, Int($0) + Int(constant))) }
        return Frame(width: lhs.width, height: lhs.height, channels: lhs.channels, data: newData)
    }
    
    static func +(constant: UInt8, lhs: Frame) -> Frame {
        let newData = lhs.data.map { UInt8(min(255, Int($0) + Int(constant))) }
        return Frame(width: lhs.width, height: lhs.height, channels: lhs.channels, data: newData)
    }
    
    static func +(lhs: Frame, rhs: Frame) -> Frame {
        precondition(lhs.width == rhs.width && lhs.height == rhs.height && lhs.channels == rhs.channels, "Frame dimensions must match")
        let newData = zip(lhs.data, rhs.data).map { UInt8(min(255, Int($0) + Int($1))) }
        return Frame(width: lhs.width, height: lhs.height, channels: lhs.channels, data: newData)
    }

    // Subtraction with constant
    static func -(lhs: Frame, constant: UInt8) -> Frame {
        let newData = lhs.data.map { UInt8(max(0, Int($0) - Int(constant))) }
        return Frame(width: lhs.width, height: lhs.height, channels: lhs.channels, data: newData)
    }
    
    static func -(constant: UInt8, lhs: Frame) -> Frame {
        let newData = lhs.data.map { UInt8(max(0, Int(constant) - Int($0))) }
        return Frame(width: lhs.width, height: lhs.height, channels: lhs.channels, data: newData)
    }
}


struct Video {
    var width: Int
    var height: Int
    var channels: Int
    var frames: Int
    var data: [uint8]
    var fps: Int
    
    init(width: Int, height: Int, channels: Int, data: [UInt8], frames: Int, fps: Int) {
        assert(data.count == frames * width * height * channels, "Data size does not match width, height, and channels.")
        self.width = width
        self.height = height
        self.channels = channels
        self.data = data
        self.frames = frames
        self.fps = fps
    }
    
    func toCGImage() -> CGImage? {
        // Ensure the frame data matches the expected size
        guard data.count == width * height * channels else { return nil }

        // Define the color space (assume RGB for this example)
        let colorSpace = CGColorSpaceCreateDeviceRGB()

        // Define the bitmap info
        let bitmapInfo = CGBitmapInfo.byteOrder32Big.union(.init(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue))

        // Create a CGContext
        guard let context = CGContext(
            data: UnsafeMutableRawPointer(mutating: data),
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: channels * width,
            space: colorSpace,
            bitmapInfo: bitmapInfo.rawValue
        ) else {
            return nil
        }

        // Create and return a CGImage from the context
        return context.makeImage()
    }
    
    static func fromImageURL(url: URL) -> Frame? {
        guard let nsImage = NSImage(contentsOf: url),
              let cgImage = nsImage.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
            return nil
        }

        let width = cgImage.width
        let height = cgImage.height
        let channels = 4 // Assuming RGBA format

        var pixelData = [UInt8](repeating: 0, count: width * height * channels)

        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo.byteOrder32Big.union(.init(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue))

        guard let context = CGContext(
            data: &pixelData,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * channels,
            space: colorSpace,
            bitmapInfo: bitmapInfo.rawValue
        ) else {
            return nil
        }

        context.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))

        return Frame(width: width, height: height, channels: channels, data: pixelData)
    }
    
    static func fromImage(name: String) -> Frame? {
        guard let nsImage = NSImage(named: name),
              let cgImage = nsImage.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
            return nil
        }

        let width = cgImage.width
        let height = cgImage.height
        let channels = 4 // Assuming RGBA format

        var pixelData = [UInt8](repeating: 0, count: width * height * channels)

        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo.byteOrder32Big.union(.init(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue))

        guard let context = CGContext(
            data: &pixelData,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * channels,
            space: colorSpace,
            bitmapInfo: bitmapInfo.rawValue
        ) else {
            return nil
        }

        context.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))

        return Frame(width: width, height: height, channels: channels, data: pixelData)
    }
    
    
    subscript(frame: Int, row: Int, col: Int, channel: Int) -> UInt8 {
        get {
            assert(row >= 0 && row < height, "Row index out of bounds.")
            assert(col >= 0 && col < width, "Column index out of bounds.")
            assert(channel >= 0 && channel < channels, "Channel index out of bounds.")
            return data[((frame * height + row) * width + col) * channels + channel]
        }
        set {
            assert(row >= 0 && row < height, "Row index out of bounds.")
            assert(col >= 0 && col < width, "Column index out of bounds.")
            assert(channel >= 0 && channel < channels, "Channel index out of bounds.")
            data[((frame * height + row) * width + col) * channels + channel]
        }
    }
    
    static func fromVideoURL(_ url: URL) async throws -> Video {
        let asset = AVAsset(url: url)
        let reader = try AVAssetReader(asset: asset)
        
        guard let videoTrack = try await asset.loadTracks(withMediaType: .video).first else {
            throw NSError(domain: "VideoError", code: 0, userInfo: [NSLocalizedDescriptionKey: "No video track found"])
        }
        
        let outputSettings: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
        ]
        let trackOutput = AVAssetReaderTrackOutput(track: videoTrack, outputSettings: outputSettings)
        reader.add(trackOutput)
        
        reader.startReading()
        
        var frames = [UInt8]()
        var width = 0
        var height = 0
        var channels = 4 // BGRA has 4 channels
        var fps = Int(videoTrack.nominalFrameRate)
        
        while reader.status == .reading {
            if let sampleBuffer = trackOutput.copyNextSampleBuffer(),
               let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) {
                CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
                
                let bufferWidth = CVPixelBufferGetWidth(pixelBuffer)
                let bufferHeight = CVPixelBufferGetHeight(pixelBuffer)
                let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
                
                if width == 0 || height == 0 {
                    width = bufferWidth
                    height = bufferHeight
                }
                
                guard let baseAddress = CVPixelBufferGetBaseAddress(pixelBuffer) else {
                    throw NSError(domain: "VideoError", code: 0, userInfo: [NSLocalizedDescriptionKey: "Unable to get pixel buffer base address"])
                }
                
                // Copy pixel data into frames array
                let bufferPointer = baseAddress.assumingMemoryBound(to: UInt8.self)
                for row in 0..<bufferHeight {
                    let rowPointer = bufferPointer + row * bytesPerRow
                    frames.append(contentsOf: UnsafeBufferPointer(start: rowPointer, count: bufferWidth * channels))
                }
                
                CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly)
            }
        }
        
        guard reader.status == .completed else {
            throw NSError(domain: "VideoError", code: 0, userInfo: [NSLocalizedDescriptionKey: "Failed to read video frames"])
        }
        
        return Video(width: width, height: height, channels: channels, data: frames, frames: frames.count / (width * height * channels), fps: fps)
    }
    
}


extension Video {
    
}
