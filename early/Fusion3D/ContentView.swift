//
//  ContentView.swift
//  Fusion3D
//
//  Created by Aditya Dudeja on 09/09/24.
//

import SwiftUI
import UniformTypeIdentifiers
import simd
import Combine
import Accelerate


struct ContentView: View {
    @EnvironmentObject var Model: SceneModel
    @State var height: Float = 0.5
    @State var oldDrag: CGSize = .zero
    @State var panDrag: CGSize = .zero
    @State var scrollEvent: Any?
    @State var keyMonitor: Any?
    var body: some View {
        NavigationSplitView(sidebar: {
//            Sidebar(viewModel: Model)
//                .frame(minWidth: 150)
        }, detail: {
            GeometryReader { geo in
                MetalView(scene: Model)
                    .onAppear {
//                        Draw(Model: Model)
                        scrollEvent = NSEvent.addLocalMonitorForEvents(matching: .scrollWheel ) { scroll in
                            Model.Cameras.gestureMode = .Pan
                            Model.Cameras.update(value: simd_float2(x: Float((scroll.scrollingDeltaX) / geo.size.width), y: Float((scroll.scrollingDeltaY) / geo.size.height)))
                            return scroll
                        }
                        
                        keyMonitor = NSEvent.addLocalMonitorForEvents(matching: [.keyDown]) { nsevent in
                                if nsevent.keyCode == 48 { // arrow right
                                    Model.Cameras.ortho()
                                    return nil
                                }
                            
                            return nsevent
                        }
                    }
                    .gesture(
                        DragGesture()
                            .onChanged { value in
                                Model.Cameras.gestureMode = .Orbit
                                Model.Cameras.update(value: simd_float2(x: Float((value.translation.width - oldDrag.width) / geo.size.width), y: Float((value.translation.height - oldDrag.height) / geo.size.height)))
                                oldDrag = value.translation
                            }
                            .onEnded { _ in
                                oldDrag = .zero
                                Model.Cameras.updateOLD()
                            }
                    )
                    .gesture(
                        MagnifyGesture()
                            .onChanged { value in
                                Model.Cameras.gestureMode = .Zoom
                                Model.Cameras.update(value: simd_float2(x: Float(value.magnification.magnitude), y: Float(value.magnification.magnitude)))
                            }
                            .onEnded { _ in
                                Model.Cameras.gestureMode = .Pan
                                Model.Cameras.updateOLD()
                            }
                    )
                    

            }
        })
        .inspector(isPresented: .constant(true)) {
//            InspecterView(Item: $Model.Objects[Model.selectedItemIndex])
        }
        
        .toolbar {
            ToolbarItem(placement: .primaryAction) {
                Picker("Mode", selection: $Model.Cameras.gestureMode) {
                    ForEach(GestureMode.allCases, id: \.self) { mode in
                        Text(mode.rawValue.capitalized)
                    }
                }.pickerStyle(.segmented)
            }
            
        }
    }
}

#Preview {
    MetalView(scene: SceneModel())
        .frame(width: 600, height: 600)
}

func createCheckerboardTexture(device: MTLDevice, size: Int, divisions: Int) -> MTLTexture {
    
    let textureDescriptor = MTLTextureDescriptor()
    textureDescriptor.pixelFormat = .rgba8Unorm
    textureDescriptor.width = size
    textureDescriptor.height = size
    textureDescriptor.usage = [.shaderRead]

    guard let texture = device.makeTexture(descriptor: textureDescriptor) else {
        fatalError("Failed to create texture")
    }

    let bytesPerPixel = 4 // RGBA
    let bytesPerRow = bytesPerPixel * size
    var pixelData = [UInt8](repeating: 0, count: size * size * bytesPerPixel)

    let squareSize = size / divisions
    for y in 0..<size {
        for x in 0..<size {
            let isWhite = ((x / squareSize) + (y / squareSize)) % 2 == 0
            let color: UInt8 = isWhite ? 255 : 0
            let pixelIndex = (y * size + x) * bytesPerPixel
            pixelData[pixelIndex] = color      // Red
            pixelData[pixelIndex + 1] = color // Green
            pixelData[pixelIndex + 2] = color // Blue
            pixelData[pixelIndex + 3] = 255   // Alpha
        }
    }

    texture.replace(region: MTLRegionMake2D(0, 0, size, size),
                    mipmapLevel: 0,
                    withBytes: pixelData,
                    bytesPerRow: bytesPerRow)

    return texture
}

func fractionalPart(of number: Float) -> Float {
    return number - floor(number)
}

func createGridTexture(device: MTLDevice, size: Int, divisions: Int, Linewidth: Float) -> MTLTexture {
    let textureDescriptor = MTLTextureDescriptor()
    textureDescriptor.pixelFormat = .rgba8Unorm
    textureDescriptor.width = size
    textureDescriptor.height = size
    textureDescriptor.usage = [.shaderRead]

    guard let texture = device.makeTexture(descriptor: textureDescriptor) else {
        fatalError("Failed to create texture")
    }

    let bytesPerPixel = 4 // RGBA
    let bytesPerRow = bytesPerPixel * size
    var pixelData = [UInt8](repeating: 255, count: size * size * bytesPerPixel)
    let squareSize = size / divisions
    
    for i in 0..<size {
        for j in 0..<Int(Linewidth*Float(size)) {
            var pixelIndex = ((size/2 + j) * size + i) * bytesPerPixel
            pixelData[pixelIndex] = 0      // Red
            pixelData[pixelIndex + 1] = 0 // Green
            pixelData[pixelIndex + 2] = 0 // Blue
            pixelData[pixelIndex + 3] = 255
            
            pixelIndex = (i * size + (size/2 + j)) * bytesPerPixel
            pixelData[pixelIndex] = 0      // Red
            pixelData[pixelIndex + 1] = 0 // Green
            pixelData[pixelIndex + 2] = 0 // Blue
            pixelData[pixelIndex + 3] = 255
        }
    }
    for div in 1..<divisions/2 {
        for i in 0..<size {
            for j in 0..<Int(Linewidth*Float(size/2)) {
                var pixelIndex = ((size/2 + (div * squareSize) + j) * size + i) * bytesPerPixel
                pixelData[pixelIndex] = 40      // Red
                pixelData[pixelIndex + 1] = 40 // Green
                pixelData[pixelIndex + 2] = 40 // Blue
                pixelData[pixelIndex + 3] = 255
                
                pixelIndex = ((size/2 - (div * squareSize) + j) * size + i) * bytesPerPixel
                pixelData[pixelIndex] = 40      // Red
                pixelData[pixelIndex + 1] = 40 // Green
                pixelData[pixelIndex + 2] = 40 // Blue
                pixelData[pixelIndex + 3] = 255
                
                pixelIndex = (i * size + (size/2 + (div * squareSize) + j)) * bytesPerPixel
                pixelData[pixelIndex] = 40      // Red
                pixelData[pixelIndex + 1] = 40 // Green
                pixelData[pixelIndex + 2] = 40 // Blue
                pixelData[pixelIndex + 3] = 255
                
                pixelIndex = (i * size + (size/2 - (div * squareSize) + j)) * bytesPerPixel
                pixelData[pixelIndex] = 40      // Red
                pixelData[pixelIndex + 1] = 40 // Green
                pixelData[pixelIndex + 2] = 40 // Blue
                pixelData[pixelIndex + 3] = 255
            }
        }
    }

    texture.replace(region: MTLRegionMake2D(0, 0, size, size),
                    mipmapLevel: 0,
                    withBytes: pixelData,
                    bytesPerRow: bytesPerRow)

    return texture
}

import CoreGraphics
#if os(macOS)
func createTextTexture(text: String, font: NSFont, textureSize: CGSize, device: MTLDevice) -> MTLTexture? {
    let scale = NSScreen.main?.backingScaleFactor ?? 1
    print("scale: \(scale)")
    let width = Int(textureSize.width * scale)
    let height = Int(textureSize.height * scale)

    let colorSpace = CGColorSpaceCreateDeviceRGB()
    let bitmapInfo = CGImageAlphaInfo.premultipliedLast.rawValue
    guard let context = CGContext(
        data: nil,
        width: width,
        height: height,
        bitsPerComponent: 8,
        bytesPerRow: width * 4,
        space: colorSpace,
        bitmapInfo: bitmapInfo
    ) else {
        return nil
    }

//    context.clear(CGRect(x: 0, y: 0, width: width, height: height))
    context.setFillColor(NSColor.white.cgColor)
    context.fill(CGRect(x: 0, y: 0, width: width / 2, height: height / 2))
    
    context.setFillColor(NSColor.red.cgColor)
    
    let graphicsContext = NSGraphicsContext(cgContext: context, flipped: false)
    NSGraphicsContext.current = graphicsContext
    
    let attributes: [NSAttributedString.Key: Any] = [
        .font: font,
        .foregroundColor: NSColor.white
    ]
    let attributedText = NSAttributedString(string: text, attributes: attributes)
    let textRect = CGRect(x: 0, y: 0, width: width, height: height)
    attributedText.draw(in: textRect)
//    context.fill(textRect)
//    context.fillEllipse(in: CGRect(x: 0, y: 0, width: 1000, height: 1000))
    
    guard let image = context.makeImage() else { return nil }
    
    
    let descriptor = MTLTextureDescriptor.texture2DDescriptor(
        pixelFormat: .rgba8Unorm,
        width: width,
        height: height,
        mipmapped: false
    )
    guard let texture = device.makeTexture(descriptor: descriptor) else { return nil }
    
    let region = MTLRegionMake2D(0, 0, width, height)
    texture.replace(region: region, mipmapLevel: 0, withBytes: context.data!, bytesPerRow: width * 4)
    
    return texture
}

func createImageTexture(from image: NSImage, device: MTLDevice) -> MTLTexture? {
    guard let cgImage = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
        print("Failed to get CGImage from NSImage.")
        return nil
    }

    let width = cgImage.width
    let height = cgImage.height

    // Configure the texture descriptor
    let textureDescriptor = MTLTextureDescriptor.texture2DDescriptor(
        pixelFormat: .rgba8Unorm_srgb,
        width: width,
        height: height,
        mipmapped: false
    )
    guard let texture = device.makeTexture(descriptor: textureDescriptor) else {
        print("Failed to create Metal texture.")
        return nil
    }

    // Get the raw image data
    let colorSpace = CGColorSpaceCreateDeviceRGB()
    let bytesPerPixel = 4
    let bytesPerRow = bytesPerPixel * width
    let imageData = UnsafeMutablePointer<UInt8>.allocate(capacity: height * bytesPerRow)
    defer { imageData.deallocate() }

    let context = CGContext(
        data: imageData,
        width: width,
        height: height,
        bitsPerComponent: 8,
        bytesPerRow: bytesPerRow,
        space: colorSpace,
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    )

    guard let ctx = context else {
        print("Failed to create CGContext.")
        return nil
    }
//    var transform: CGAffineTransform = .identity
//    if let orientation = image.representations.first?.va(forProperty: .imageOrientation) as? Int {
//        switch orientation {
//        case 3: // 180 degrees
//            transform = CGAffineTransform(rotationAngle: .pi)
//        case 6: // 90 degrees clockwise
//            transform = CGAffineTransform(rotationAngle: .pi / 2)
//        case 8: // 90 degrees counterclockwise
//            transform = CGAffineTransform(rotationAngle: -(.pi / 2))
//        default:
//            break
//        }
//    }
    
    // Apply the transformation and draw the image
//    ctx.concatenate(transform)
    ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))

    // Copy image data to the texture
    let region = MTLRegionMake2D(0, 0, width, height)
    texture.replace(
        region: region,
        mipmapLevel: 0,
        withBytes: imageData,
        bytesPerRow: bytesPerRow
    )

    return texture
}
#endif
func buildAxis(Model: SceneModel) {
    let quadY = Quadrilateral()
    quadY.length = 0.01
    quadY.width = 2
    quadY.colour = .white
    
    let quadX = Quadrilateral()
    quadX.length = 2
    quadX.width = 0.01
    quadX.colour = .white
    
    let quadZ = Quadrilateral()
    quadZ.length = 2
    quadZ.width = 0.01
    quadZ.rotation = [0, .pi / 2, 0]
    quadZ.colour = .white
    
    let arrowY = Triange(EqSide: 0.1)
    arrowY.position = [0, 1, 0]
    
    let arrowX = Triange(EqSide: 0.1)
    arrowX.position = [1, 0, 0]
    arrowX.rotation = [0, 0, .pi / 2]
    
    let arrowZ = Triange(EqSide: 0.1)
    arrowZ.position = [0, 0, 1]
    arrowZ.rotation = [0, -.pi/2, .pi / 2]
    
    quadX.scalable = false
    quadY.scalable = false
    arrowX.scalable = false
    arrowY.scalable = false
    
    Model.Objects.append(quadX)
    Model.Objects.append(quadY)
    Model.Objects.append(quadZ)
    Model.Objects.append(arrowY)
    Model.Objects.append(arrowX)
    Model.Objects.append(arrowZ)
}

func buildMesh(Model: SceneModel, width: Float, height: Float) {
    var line: Quadrilateral
    for i in -10..<11 {
        line = Quadrilateral()
        if i % 5 == 0 {
            line.length = 0.01
        }
        else {
            line.length = 0.002
        }
        
        line.width = 2
        line.colour = .white
        line.position = [0.1 * Float(i), 0, 0]
        Model.Objects.append(line)
        
        line = Quadrilateral()
        line.length = 2
        if i % 5 == 0 {
            line.width = 0.01
        }
        else {
            line.width = 0.002
        }
        line.colour = .white
        line.position = [0, 0.1 * Float(i), 0]
        Model.Objects.append(line)
    }
}

func Draw(Model: SceneModel) {
    var cancellables = Set<AnyCancellable>()
//    let Grid = buildGrid()
//    Grid.length = 10
//    Grid.width = 10
//    Grid.texture = createGridTexture(device: MTLCreateSystemDefaultDevice()!, size: 2000, divisions: 16, Linewidth: 0.001)
//    Grid.applyTexture = true
//    buildAxis(Model: Model)
//    buildMesh(Model: Model, width: 2.0, height: 2.0)
    var X = NumpyArrange(-20, 20, 1600)
    var Y = X.map { 0.3 * sin(2 * .pi * 1 * $0) }
//    let Y2 = X.map { FourierTransform(Y, X, freq: $0) }
    let Plot1 = Plot(X: X, Y: Y, colour: .white, lineWidth: 0.01)
    Plot1.rotation = [0, 0, 0]
    var time: Float = 0.0
    
    var X2 = NumpyArrange(-20, 20, 1600)
    var Y2 = X2.map { 0.3 * 2 * sin(2 * .pi * 1 * $0) * cos(time) }
////    let Y2 = X.map { FourierTransform(Y, X, freq: $0) }
    let Plot2 = Plot(X: X2, Y: Y2, colour: .blue, lineWidth: 0.01)
//    Plot2.rotation = [0, .pi / 2, 0]
    Plot2.position = [0.3, 0, 0]
    
    
    var WavingTimer: Timer?
    WavingTimer  = Timer.scheduledTimer(withTimeInterval: 0.01, repeats: true) { timer in
        time += 0.01
        X2 = NumpyArrange(-20, 20, 1600)
        Y2 = X2.map { 0.3 * 2 * sin(2 * .pi * 1 * $0) * cos(time) }
        Plot2.updateVertices(X: X2, Y: Y2, colour: .red, lineWidth: 0.01)
    }
    
    var X3 = NumpyArrange(-2, 2, 1600)
    var Y3 = NumpyArrange(-2, 2, 1600)
//    var Z3: [[Float]] = []
    
//    for i in 0..<X3.count {
//        Z3.append([])
//        for j in 0..<Y3.count {
//            Z3[i].append( 0.3 *  (cos( 3 * X3[i]) + cos(3 * Y3[j])))
//        }
//     }
//    var Z3 = [Float](repeating: 0.0, count: X3.count * Y3.count)
//    for (i, x) in X3.enumerated() {
//        // Precompute cos(3 * x) for the row
//        var cosX = cos( 3 * x)
//        
//        // Precompute cos(3 * Y) for all y
//        var scaledY = Y3.map { 3 * $0  }
//        var cosY = [Float](repeating: 0.0, count: Y3.count)
//        vForce.cos(scaledY, result: &cosY)
//        
//        // Fill the row of Z3
//        for (j, cy) in cosY.enumerated() {
//            Z3[i * Y3.count + j] =   (cosX + cy)
//        }
//    }
    
//    let Z3 = [Float](unsafeUninitializedCapacity: X3.count * Y3.count) { buffer, initializedCount in
//        let X3s = [Float](unsafeUninitializedCapacity: X3.count) { bufferX, initializedCountX in
//            vDSP_vmul(X3, 1, [3], 0, bufferX.baseAddress!, 1, vDSP_Length(X3.count))
//            initializedCountX = X3.count
//        }
//        
//        let Y3s = [Float](unsafeUninitializedCapacity: X3.count) { bufferX, initializedCountX in
//            vDSP_vmul(Y3, 1, [3], 0, bufferX.baseAddress!, 1, vDSP_Length(Y3.count))
//            initializedCountX = Y3.count
//        }
//        
//        let cosX = vForce.cos(X3s)
//        let cosY = vForce.cos(Y3s)
//        
//        for i in 0..<X3.count {
//            for j in 0..<Y3.count {
//                buffer[i * Y3.count + j] = 0.3 * (cosX[i] + cosY[j])
//            }
//        }
//        initializedCount = X3.count * Y3.count
//        
//    }
//    
//    let XCount = X3.count
//    let YCount = Y3.count
//    let totalSize = X3.count * Y3.count
//    
//    var X4 = [Float](unsafeUninitializedCapacity: totalSize) { buffer, count in
//        for i in 0..<XCount {
//            for j in 0..<YCount {
//                buffer[j * XCount + i] = X3[i]
//            }
//        }
//        count = totalSize
//    }
//    
//    var Y4 = [Float](unsafeUninitializedCapacity: totalSize) { buffer, count in
//        for i in 0..<YCount {
//            for j in 0..<XCount {
//                buffer[i * XCount + j] = Y3[i]
//            }
//        }
//        count = totalSize
//    }
////    
//    let start = DispatchTime.now()
//    let Z4 = [Float](unsafeUninitializedCapacity: totalSize) { buffer, initializedCount in
//        let X4s = [Float](unsafeUninitializedCapacity: totalSize) { bufferX, initializedCountX in
//            vDSP_vmul(X4, 1, [3], 0, bufferX.baseAddress!, 1, vDSP_Length(totalSize))
//            initializedCountX = totalSize
//        }
//        let Y4s = [Float](unsafeUninitializedCapacity: totalSize) { bufferX, initializedCountX in
//            vDSP_vmul(Y4, 1, [3], 0, bufferX.baseAddress!, 1, vDSP_Length(totalSize))
//            initializedCountX = totalSize
//        }
//    
//        let cosX = vForce.cos(X4s)
//        let cosY = vForce.cos(Y4s)
//        
//        vDSP_vadd(cosX, 1, cosY, 1, buffer.baseAddress!, 1, vDSP_Length(totalSize))
//
//        initializedCount = totalSize
//    
//    }
//    let end = DispatchTime.now()
//    let nanoTime = end.uptimeNanoseconds - start.uptimeNanoseconds
//    print("Elapsed time: \(nanoTime) nano seconds")
//    let plot3 = PlotSurface(X: X3, Y: Y3, Z: Z4, colour: .blue,  lineWidth: 0.1)
    
//    DispatchQueue.main.async {
//        Model.Objects32.append(plot3) // Model changes on the main thread
//    }
    
    let Quad = Cube()
    DispatchQueue.main.async {
        Model.Objects.append(Quad) // Model changes on the main thread
    }
//    
//    var rotationTimer: Timer?
//    rotationTimer = Timer.scheduledTimer(withTimeInterval: 0.01, repeats: true) { timer in
//            DispatchQueue.main.async {
//                Quad.rotation[1] += .pi / 700 // Increment Y-axis rotation
////                print("Updated rotation: \(Quad.rotation)")
//        }
//    }
    
//    Quad.extrude(0.5, Plevel: 0, Pface: 0..<1)
//    print(Quad.face)

    
    
        // Retain the timer in your object if you need to keep it running
        // (not strictly necessary if timer needs to be discarded after usage)
//    RunLoop.current.add(rotationTimer!, forMode: .common)
    

//    let X5: [Float] = NumpyArrange(-20, 20, 1600)
//    let Y5: [Float] = X5.map { ($0) *  ($0) }
//    let plot = Plot(X: X5, Y: Y5, colour: .blue, lineWidth: 0.01)
    
    
//    let Plane = Quadrilateral()
//    Plane.scale = [1, 0.5, 1]
////    Plane.texture = createTextTexture(text: "Hello World", font: .boldSystemFont(ofSize: 105), textureSize: CGSize(width: 500, height: 500), device: Model.metalDevice)
//    Plane.texture = createImageTexture(from: NSImage(named: "Pic")!, device: Model.metalDevice)
//    Plane.position = [0, 0, -1]
//    Plane.rotation = [0, 0, .pi / 2]
//    
//    Plane.applyTexture = true
//    
//    let quad = Quadrilateral()
//    let transform = [Identity(), RotateX(Angle: .pi / 2), RotateY(Angle: .pi / 2)]
//    let arrayQuad = ArrayShape(shape: quad, transform: transform)
//    
//    
////    Plane.position = [0, 0, 2]
//    print("Heloo")
////    Model.Objects.append(Plot1)
////    Model.Objects.append(Plot2)
//    Model.Objects.append(plot)
////    Model.Objects.append(Plane)
//    Model.ObjectsArrayed.append(arrayQuad)
}


class PanCaptureView: NSView {
    
    var onPan: ((CGSize) -> Void)?
    
    override func scrollWheel(with event: NSEvent) {
        // Use scroll delta to create pan offset
        let panOffset = CGSize(width: event.scrollingDeltaX, height: event.scrollingDeltaY)
        onPan?(panOffset)
    }
}

// Wrapper to integrate with SwiftUI
struct PanGestureScrollView: NSViewRepresentable {
    
    @Binding var panOffset: CGSize  // Binding to update the pan offset
    
    func makeNSView(context: Context) -> NSView {
        let panCaptureView = PanCaptureView()
        
        // Assign the onPan closure to update SwiftUI binding
        panCaptureView.onPan = { offset in
            panOffset.width += offset.width
            panOffset.height += offset.height
        }
        
        return panCaptureView
    }
    
    func updateNSView(_ nsView: NSView, context: Context) {}
}

func + (lhs: CGSize, rhs: CGSize) -> CGSize {
    return CGSize(width: lhs.width + rhs.width, height: lhs.height + rhs.height)
}


#Preview {
    ContentView()
        .environmentObject(ViewModel())
}

//struct Sidebar: View {
//    @StateObject var viewModel: ViewModel
//    @State private var showFileImporter = false
//    @State private var objFilePath: URL?
//    var body: some View {
//        List(viewModel.Objects, id: \.id, selection: $viewModel.currentIDs) {obj in
//            Text(obj.shape.rawValue)
//                .frame(maxWidth: .infinity)
//        }
//        .toolbar {
//            ToolbarItem(placement: .primaryAction) {
//                Menu("+") {
//                    ForEach(Geometry.allCases, id: \.self) { geo in
//                        Button("\(geo.rawValue)") {
//                            viewModel.AddShapes(shape: geo)
//                        }
//                    }
//                    Button("Import OBJ File") {
//                        showFileImporter.toggle()
//                    }
//                }
//            }
//        }
//        .fileImporter(isPresented: $showFileImporter, allowedContentTypes: [UTType(filenameExtension: "obj")!]) { result in
//            switch result {
//            case .success(let url):
//                objFilePath = url
//                print(url)
//                viewModel.AddModels(meshURL: url)
//                // Load and process the OBJ file here
////                            loadOBJFile(url: url)
//            case .failure(let error):
//                print("Error loading file: \(error.localizedDescription)")
//            }
//        }
//        Text("\(viewModel.currentIDs.count) selections")
//    }
//}

struct ItemView: View {
    @Binding var item: Shape3D
    var body: some View {
//        Text("\(item.rotation)")
        Text(item.shape.rawValue)
        VStack {
            HStack {
                subItemView(value: $item.position.x, title: "x")
                Spacer()
                subItemView(value: $item.position.y, title: "y")
                Spacer()
                subItemView(value: $item.position.z, title: "z")
            }
            HStack {
                subItemView(value: $item.rotation.x, title: "x")
                subItemView(value: $item.rotation.y, title: "y")
                subItemView(value: $item.rotation.z, title: "z")
            }
            HStack {
                subItemView(value: $item.scale.x, title: "x")
                subItemView(value: $item.scale.y, title: "y")
                subItemView(value: $item.scale.z, title: "z")
            }
        }
//        .onChange(of: item.rotation.x) {
//            print("changed at level 2")
//        }
    }
}

struct subItemView: View {
    @Binding var value: Float
    let title: String
    var body: some View {
        TextField(title, text: Binding(
                get: {String(value)},
                set: { val in
                    if let FloatValue = Float(val) {
//                        print("changed at level 1")
                        value = FloatValue
                    }
                }))
        .frame(minWidth: 30)
    }
}



struct InspecterView: View {
    @Binding var Item: Shape3D
    var body: some View {
        List {
            VStack {
                InspecterViewItem(property: $Item.position.x, title: "x pos")
                InspecterViewItem(property: $Item.position.y, title: "y pos")
                InspecterViewItem(property: $Item.position.z, title: "z pos")
            }
            .padding()
            VStack {
                InspecterViewItem(property: $Item.rotation.x, title: "x rotation")
                InspecterViewItem(property: $Item.rotation.y, title: "y rotation")
                InspecterViewItem(property: $Item.rotation.z, title: "z rotation")
            }
            .padding()
            VStack {
                InspecterViewItem(property: $Item.scale.x, title: "x scale")
                InspecterViewItem(property: $Item.scale.y, title: "y scale")
                InspecterViewItem(property: $Item.scale.z, title: "z scale")
            }
            .padding()
        }
    }
}

struct InspecterViewItem: View {
    @Binding var property: Float
    @State private var previousDragValue: Float = 0
    let title: String
    let step: Float = 0.1
    var body: some View {
        VStack {
            HStack {
                Text(title)
                    .padding()
                TextField(title, text: Binding(
                        get: {String(property)},
                        set: { val in
                            if let FloatValue = Float(val) {
                                print("changed at level 1")
                                property = FloatValue
                            }
                        }))
                .textFieldStyle(RoundedBorderTextFieldStyle())
                .gesture(
                    DragGesture(minimumDistance: 0)
                        .onChanged { gesture in
                            // Update value based on horizontal drag
                            let dragAmount = Float(gesture.translation.width)
                            property += (dragAmount - previousDragValue) * step
                            previousDragValue = dragAmount
                        }
                        .onEnded { _ in
                            // Reset the drag tracker when the drag ends
                            previousDragValue = 0
                        }
                )
                
            }
            Slider(value: $property, in: Float(-3)...Float(3), step: 0.01)
                .padding()
        }
    }
}
