//
//  MetalView.swift
//  Fusion3D
//
//  Created by Aditya Dudeja on 09/09/24.
//

import Foundation
import SwiftUI
import MetalKit
import simd
import Swift

func Identity() -> simd_float4x4 {
    let row0 : simd_float4 = [1.0, 0.0, 0.0, 0.0]
    let row1 : simd_float4 = [0.0, 1.0, 0.0, 0.0]
    let row2 : simd_float4 = [0.0, 0.0, 1.0, 0.0]
    let row3 : simd_float4 = [0.0, 0.0, 0.0, 1.0]
    return simd_matrix(row0, row1, row2, row3);
}

func RotateX(Angle: Float) -> simd_float4x4 {
    let row0 : simd_float4 = [ 1.0, 0.0, 0.0, 0.0 ]
    let row1 : simd_float4 = [ 0.0, cosf( Angle ), sinf( Angle ), 0.0 ]
    let row2 : simd_float4 = [ 0.0, -sinf( Angle ), cosf( Angle ), 0.0 ]
    let row3 : simd_float4 = [ 0.0, 0.0, 0.0, 1.0 ]
    return simd_matrix_from_rows(row0, row1, row2, row3)
}

func RotateY(Angle: Float) -> simd_float4x4 {
    let row0 : simd_float4 = [ cosf( Angle ), 0.0, sinf( Angle ), 0.0 ]
    let row1 : simd_float4 = [ 0.0, 1.0, 0.0, 0.0 ]
    let row2 : simd_float4 = [ -sinf( Angle ), 0.0, cosf( Angle ), 0.0 ]
    let row3 : simd_float4 = [ 0.0, 0.0, 0.0, 1.0 ]
    return simd_matrix_from_rows(row0, row1, row2, row3)
}

func RotateZ(Angle: Float) -> simd_float4x4 {
    let row0 : simd_float4 = [ cosf( Angle ), sinf( Angle ), 0.0, 0.0 ]
    let row1 : simd_float4 = [ -sinf( Angle ), cosf( Angle ), 0.0, 0.0 ]
    let row2 : simd_float4 = [ 0.0, 0.0, 1.0, 0.0 ]
    let row3 : simd_float4 = [ 0.0, 0.0, 0.0, 1.0 ]
    return simd_matrix_from_rows(row0, row1, row2, row3)
}

func ScaleXYZ(scale: simd_float3) -> simd_float4x4 {
    let row0 : simd_float4 = [ scale.x, 0,       0,       0 ]
    let row1 : simd_float4 = [ 0,       scale.y, 0,       0 ]
    let row2 : simd_float4 = [ 0,       0,       scale.z, 0 ]
    let row3 : simd_float4 = [ 0,       0,       0,     1.0 ]
    
    return simd_matrix(row0, row1, row2, row3)
}

func TranslateXYZ(pos: simd_float3) -> simd_float4x4 {
    let row0 : simd_float4 = [ 1,       0,       0,       pos.x ]
    let row1 : simd_float4 = [ 0,       1,       0,       pos.y ]
    let row2 : simd_float4 = [ 0,       0,       1,       pos.z ]
    let row3 : simd_float4 = [ 0,       0,       0,     1.0 ]
    
    return simd_matrix_from_rows(row0, row1, row2, row3)
}

struct MetalView: NSViewRepresentable {
    @StateObject var scene: SceneModel
    let SampleCount: Int = 4
    let MSAA = true
    
    func makeCoordinator() -> SceneRenderer {
        SceneRenderer(self)
    }
    
    func makeNSView(context: NSViewRepresentableContext<MetalView>) -> MTKView {
        print(scene.Objects)
        let mtkView = MTKView()
        mtkView.delegate = context.coordinator
        mtkView.colorPixelFormat = .bgra8Unorm_srgb
        mtkView.preferredFramesPerSecond = 60
        mtkView.enableSetNeedsDisplay = false
        
        mtkView.device = scene.metalDevice
        mtkView.depthStencilPixelFormat = .depth32Float
        if MSAA { mtkView.sampleCount = SampleCount }
        
        
        
        mtkView.framebufferOnly = true
        mtkView.drawableSize = mtkView.frame.size
        return mtkView
        
    }
    
    func updateNSView(_ nsView: MTKView, context: Context) { }
    
}

struct Vertex3D {
    var position: simd_float3
    let color: simd_float4
    var textCoord: simd_float2 = [0.0, 0.0]
    var normal: simd_float3 = [0.0, 0.0, 1.0]
}

enum ModelType {
    case MTL
    case OBJ
}

struct Shape3D: Identifiable, Hashable {
    let id = UUID()
    let vetexBuffer: MTLBuffer
    var indexBuffer: MTLBuffer? = nil
    let sizeOfIndex: Int
    var primitiveType: MTLPrimitiveType = .triangle
    
    var position: simd_float3 = [0.0, 0.0, 0.0]
    var scale: simd_float3 = [1.0, 1.0, 1.0]
    var rotation: simd_float3 = [0.0, 0.0, 0.0]
    
    var modelType: ModelType = .MTL
    var SubMeshes: [MTKSubmesh]? = nil
    
    var shape: Geometry = .cube
    
    var hashValue: Int {
        return id.hashValue
    }
    func hash(into hasher: inout Hasher) {}

    static func == (lhs: Shape3D, rhs: Shape3D) -> Bool {
        return lhs.hashValue == rhs.hashValue
    }
}

struct Surface {
    let uMin: Float = -1
    let uMax: Float = 1
    let vMin: Float = -1
    let vMax: Float = 1
    func makeSurfaceV3(u: Float, v: Float) -> Vertex3D {
        let S = sin(3.14 * u) * sin(3.14 * v)
        return Vertex3D(position: [u, S, v], color: [0.0, 1.0, 0.0])
    }
    
    func makeSurfaceV2(u: Float, v: Float) -> Vertex3D {
        let S = sin(3.14 * u) * sin(3.14 * v)
        return Vertex3D(position: [v * cos(u * (3.14)), v, v * sin(u * 3.14)], color: [1.0, 1.0, 0.0])
    }
    
    func makeSurface(u: Float, v: Float) -> Vertex3D {
        let S = sin(3.14 * u) * sin(3.14 * v)
        let r1: simd_float3 = [0.5 * cos(u * (3.14)), 0, 0.5 * sin(u * 3.14)]
        let z: simd_float3 = [0, 1, 0]
        print("Perpendicular \(simd_dot(r1, z))")
        let r2  =  (-1 * 0.2 * cos(3.14 * v) * simd_normalize(r1)) + (z * 0.2 * sin(3.14 * v))
        return Vertex3D(position: r1 + r2, color: [0.0, 1.0, 0.0])
    }
}

//class Renderer: NSObject, MTKViewDelegate {
//    
//    var parent: MetalView
//    var time: Int = 0
//    var metalDevice: MTLDevice!
//    var metalCommandQueue: MTLCommandQueue!
//    var PipelineState: MTLRenderPipelineState
//    let VertexDescriptor: MTLVertexDescriptor
//    let DepthStencilState: MTLDepthStencilState
//    var RenderQueue: [Shape3D] {
//        return parent.scene.Objects  // Dynamically fetch the updated objects
//    }
//    
//    init(_ parent: MetalView) {
//        self.parent = parent
//        if let MetalDevice = MTLCreateSystemDefaultDevice() {
//            self.metalDevice = MetalDevice
//        }
////        self.metalDevice =  parent.scene.metalDevice
//        self.metalCommandQueue = metalDevice.makeCommandQueue()
//        
//        let Library = metalDevice.makeDefaultLibrary()
//        let RenderPipelineDescriptor = MTLRenderPipelineDescriptor()
//        let DepthStencilDescriptor = MTLDepthStencilDescriptor()
//        
//        VertexDescriptor = MTLVertexDescriptor()
//        VertexDescriptor.attributes[0].format = .float3
//        VertexDescriptor.attributes[0].bufferIndex = 0
//        VertexDescriptor.attributes[0].offset = 0
//        VertexDescriptor.attributes[1].format = .float3
//        VertexDescriptor.attributes[1].bufferIndex = 0
//        VertexDescriptor.attributes[1].offset = MemoryLayout<Vertex3D>.offset(of: \.color)!
//        VertexDescriptor.attributes[2].format = .float2
//        VertexDescriptor.attributes[2].bufferIndex = 0
//        VertexDescriptor.attributes[2].offset = MemoryLayout<Vertex3D>.offset(of: \.textCoord)!
//        VertexDescriptor.layouts[0].stride = MemoryLayout<Vertex3D>.stride
//        
//        RenderPipelineDescriptor.vertexFunction = Library?.makeFunction(name: "vertexShaderBasic")
//        RenderPipelineDescriptor.fragmentFunction = Library?.makeFunction(name: "fragmentShaderBasic")
//        RenderPipelineDescriptor.colorAttachments[0].pixelFormat = .bgra8Unorm_srgb
//        RenderPipelineDescriptor.vertexDescriptor = VertexDescriptor
//        RenderPipelineDescriptor.depthAttachmentPixelFormat = .depth32Float
//        
//        DepthStencilDescriptor.depthCompareFunction = .less
//        DepthStencilDescriptor.isDepthWriteEnabled = true
//        DepthStencilState = metalDevice.makeDepthStencilState(descriptor: DepthStencilDescriptor)!
//        
//        do {
//            try PipelineState = metalDevice.makeRenderPipelineState(descriptor: RenderPipelineDescriptor)
//        } catch {
//            fatalError("Unable to create Render Pipeline State")
//        }
////        self.RenderQueue = parent.scene.Objects
//        
//        super.init()
//        
////        let Quad = BuildQuad()
////        RenderQueue.append(Quad)
//        
////        let Surface = Surface()
////        let surface = BuildParameterizedSurface(uSub: 100, vSub: 100, surface: Surface)
////        RenderQueue.append(surface)
//    }
//    
//    func buildRenderPipeline() {
//        let Library = metalDevice.makeDefaultLibrary()
//        let RenderPipelineDescriptor = MTLRenderPipelineDescriptor()
//        
//        RenderPipelineDescriptor.vertexFunction = Library?.makeFunction(name: "vertexShaderImage")
//        RenderPipelineDescriptor.fragmentFunction = Library?.makeFunction(name: "fragmentShaderImage")
//        do {
//            try PipelineState = metalDevice.makeRenderPipelineState(descriptor: RenderPipelineDescriptor)
//        } catch {
//            fatalError("Unable to create Render Pipeline State")
//        }
//    }
//    
//    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) { }
//    
//    func Transformer(shape: Shape3D) -> simd_float4x4 {
//        return TranslateXYZ(pos: shape.position) * RotateX(Angle: shape.rotation.x) * RotateY(Angle: shape.rotation.y) * RotateZ(Angle: shape.rotation.z) * ScaleXYZ(scale: shape.scale)
//    }
//    
//    func draw(in view: MTKView) {
//        guard let drawable = view.currentDrawable else { return }
//        time = time + 1
//        if time > 360 {
//            time = 0
//        }
//        
////        let depthBuffer = MTLBuffer(length: width * height * MemoryLayout<Float>.size, options: [])
//
//        // Set the depth buffer
////        let depthAttachmentDescriptor = MTLRenderPassDepthAttachmentDescriptor()
////        depthAttachmentDescriptor.loadAction = .clear
////        depthAttachmentDescriptor.storeAction = .store
////        depthAttachmentDescriptor.clearDepth = 1.0
////        depthAttachmentDescriptor.texture = depthBuffer
//        
//        let RenderPassDescriptor = view.currentRenderPassDescriptor
//        RenderPassDescriptor?.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1.0)
//        RenderPassDescriptor?.colorAttachments[0].loadAction = .clear
//        RenderPassDescriptor?.colorAttachments[0].storeAction = .store
//        RenderPassDescriptor?.depthAttachment.clearDepth = 1.0
//        
//        let commandBuffer = metalCommandQueue.makeCommandBuffer()
//        
//        let RenderEncoder = commandBuffer?.makeRenderCommandEncoder(descriptor: RenderPassDescriptor!)
//        RenderEncoder?.setRenderPipelineState(PipelineState)
//        RenderEncoder?.setDepthStencilState(DepthStencilState)
//        
//        
//        var transform = Identity()
////        var target: simd_float3 = [0,0,0]
////        print([Float(parent.scene.Cameras.DragMag.width), Float(parent.scene.Cameras.DragMag.height), -1])
////        parent.scene.Cameras.position = [Float(parent.scene.Cameras.DragMag.width), Float(parent.scene.Cameras.DragMag.height), -1]
//        
//        var camera: simd_float4x4 = parent.scene.Cameras.lookAt()
//        for shape in RenderQueue {
//            if shape.modelType == .MTL {
//                transform = Transformer(shape: shape)
//                RenderEncoder?.setVertexBuffer(shape.vetexBuffer, offset: 0, index: 0)
//                RenderEncoder?.setVertexBytes(&transform, length: MemoryLayout<float4x4>.stride, index: 1)
//                RenderEncoder?.setVertexBytes(&camera, length: MemoryLayout<float4x4>.stride, index: 2)
//                RenderEncoder?.setFragmentBytes(&time, length: MemoryLayout<Int>.stride, index: 1)
//                RenderEncoder?.drawIndexedPrimitives(type: shape.primitiveType, indexCount: shape.sizeOfIndex, indexType: .uint16, indexBuffer: shape.indexBuffer!, indexBufferOffset: 0, instanceCount: 1)
//            } else if shape.modelType == .OBJ {
//                transform = Transformer(shape: shape)
//                RenderEncoder?.setVertexBuffer(shape.vetexBuffer, offset: 0, index: 0)
//                RenderEncoder?.setVertexBytes(&transform, length: MemoryLayout<float4x4>.stride, index: 1)
//                RenderEncoder?.setVertexBytes(&camera, length: MemoryLayout<float4x4>.stride, index: 2)
//                for subMesh in shape.SubMeshes! {
//                    RenderEncoder?.drawIndexedPrimitives(type: .triangle, indexCount: subMesh.indexCount, indexType: subMesh.indexType, indexBuffer: subMesh.indexBuffer.buffer, indexBufferOffset: subMesh.indexBuffer.offset)
//                }
//            }
//        }
//        
//        RenderEncoder?.endEncoding()
//        commandBuffer?.present(drawable)
//        commandBuffer?.commit()
//        
//    }
//}

