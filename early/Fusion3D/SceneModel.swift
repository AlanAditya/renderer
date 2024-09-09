//
//  SceneModel.swift
//  Fusion3D
//
//  Created by Aditya Dudeja on 01/11/24.
//

import Foundation
import Metal
import simd
import MetalKit
import SwiftUI

typealias uint16 = UInt16
typealias uint32 = UInt32
public class SceneModel: ObservableObject {
    let metalDevice: MTLDevice
    @Published var Objects: [Shape<uint16>] = []
    @Published var Objects32: [Shape<uint32>] = []
    @Published var ObjectsArrayed: [ArrayShape<uint16>] = []
    var Cameras: Camera
    @Published var currentIDs = Set<UUID>() {
        didSet {
//            setSelectedItem(from: currentIDs.first)
        }
    }
    
    var backgroundColor: MTLClearColor = .init(red: 0.0, green: 0.0, blue: 0.0, alpha: 1.0)
    
    public init() {
        self.metalDevice = MTLCreateSystemDefaultDevice()!
        self.Cameras = Camera()
        Draw(Model: self)
    }
}

struct ArrayShape<IndexType: BinaryInteger> {
    let shape: Shape<IndexType>
    let transform: [float4x4]
}

class SceneRenderer: NSObject, MTKViewDelegate {
    var RenderPipelineStateNormal: MTLRenderPipelineState
    var RenderPipelineStateInstance: MTLRenderPipelineState
    var RenderPipelineStateTexture: MTLRenderPipelineState
    var DepthStencilState: MTLDepthStencilState
    var VertexDescriptor: MTLVertexDescriptor
    var metalDevice: MTLDevice
    var metalCommandQueue: MTLCommandQueue
    var parent: MetalView
    var Cameras: Camera
    var time: Int = 0
    
    
    init(_ parent: MetalView) {
        self.metalDevice = parent.scene.metalDevice
        self.metalCommandQueue = metalDevice.makeCommandQueue()!
        let Library = metalDevice.makeDefaultLibrary()!
        
        let RenderPipelineDescriptorNormal = MTLRenderPipelineDescriptor()
        let RenderPipelineDescriptorInstance = MTLRenderPipelineDescriptor()
        let RenderPipelineDescriptorTexture = MTLRenderPipelineDescriptor()
        let DepthStencilDescriptor = MTLDepthStencilDescriptor()
        
        VertexDescriptor = MTLVertexDescriptor()
        VertexDescriptor.attributes[0].format = .float3
        VertexDescriptor.attributes[0].bufferIndex = 0
        VertexDescriptor.attributes[0].offset = 0
        VertexDescriptor.attributes[1].format = .float4
        VertexDescriptor.attributes[1].bufferIndex = 0
        VertexDescriptor.attributes[1].offset = MemoryLayout<Vertex3D>.offset(of: \.color)!
        VertexDescriptor.attributes[2].format = .float2
        VertexDescriptor.attributes[2].bufferIndex = 0
        VertexDescriptor.attributes[2].offset = MemoryLayout<Vertex3D>.offset(of: \.textCoord)!
        VertexDescriptor.attributes[3].format = .float3
        VertexDescriptor.attributes[3].bufferIndex = 0
        VertexDescriptor.attributes[3].offset = MemoryLayout<Vertex3D>.offset(of: \.normal)!
        VertexDescriptor.layouts[0].stride = MemoryLayout<Vertex3D>.stride
        
        RenderPipelineDescriptorNormal.vertexFunction = Library.makeFunction(name: "vertexShaderBasic")
        RenderPipelineDescriptorNormal.fragmentFunction = Library.makeFunction(name: "fragmentShaderBasic")
        RenderPipelineDescriptorNormal.colorAttachments[0].pixelFormat = .bgra8Unorm_srgb
        RenderPipelineDescriptorNormal.vertexDescriptor = VertexDescriptor
        RenderPipelineDescriptorNormal.depthAttachmentPixelFormat = .depth32Float
        if parent.MSAA { RenderPipelineDescriptorNormal.rasterSampleCount = parent.SampleCount }
        
        RenderPipelineDescriptorInstance.vertexFunction = Library.makeFunction(name: "vertexShaderInstance")
        RenderPipelineDescriptorInstance.fragmentFunction = Library.makeFunction(name: "fragmentShaderBasic")
        RenderPipelineDescriptorInstance.colorAttachments[0].pixelFormat = .bgra8Unorm_srgb
        RenderPipelineDescriptorInstance.vertexDescriptor = VertexDescriptor
        RenderPipelineDescriptorInstance.depthAttachmentPixelFormat = .depth32Float
        if parent.MSAA { RenderPipelineDescriptorInstance.rasterSampleCount = parent.SampleCount }
        
        RenderPipelineDescriptorTexture.vertexFunction = Library.makeFunction(name: "vertexShaderBasic")
        RenderPipelineDescriptorTexture.fragmentFunction = Library.makeFunction(name: "fragmentShaderTexture")
        RenderPipelineDescriptorTexture.colorAttachments[0].pixelFormat = .bgra8Unorm_srgb
        RenderPipelineDescriptorTexture.vertexDescriptor = VertexDescriptor
        RenderPipelineDescriptorTexture.depthAttachmentPixelFormat = .depth32Float
        if parent.MSAA { RenderPipelineDescriptorTexture.rasterSampleCount = parent.SampleCount }
        
        DepthStencilDescriptor.depthCompareFunction = .less
        DepthStencilDescriptor.isDepthWriteEnabled = true
        self.DepthStencilState = metalDevice.makeDepthStencilState(descriptor: DepthStencilDescriptor)!
        self.Cameras = parent.scene.Cameras
        self.parent = parent
        do {
            try self.RenderPipelineStateNormal = metalDevice.makeRenderPipelineState(descriptor: RenderPipelineDescriptorNormal)
            try self.RenderPipelineStateInstance = metalDevice.makeRenderPipelineState(descriptor: RenderPipelineDescriptorInstance)
            try self.RenderPipelineStateTexture = metalDevice.makeRenderPipelineState(descriptor: RenderPipelineDescriptorTexture)
        } catch {
            fatalError("Error creating render pipeline state: \(error)")
        }
    }
    
    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) { }
    func Transformer<indexType: BinaryInteger>(shape: Shape<indexType>) -> simd_float4x4 {
        return TranslateXYZ(pos: shape.position) * RotateX(Angle: shape.rotation.x) * RotateY(Angle: shape.rotation.y) * RotateZ(Angle: shape.rotation.z) * ScaleXYZ(scale: shape.scale)

    }
    func draw(in view: MTKView) {
        guard let drawable = view.currentDrawable else { return }
        
        time = time + 1
        if time > 360 {
            time = 0
        }
        let RenderPassDescriptor = view.currentRenderPassDescriptor
        RenderPassDescriptor?.colorAttachments[0].clearColor = parent.scene.backgroundColor
        RenderPassDescriptor?.colorAttachments[0].loadAction = .clear
        RenderPassDescriptor?.colorAttachments[0].storeAction = parent.MSAA ? .multisampleResolve : .store
        RenderPassDescriptor?.depthAttachment.clearDepth = 1.0
        
        
        let commandBuffer = metalCommandQueue.makeCommandBuffer()
        
        let RenderEncoder = commandBuffer?.makeRenderCommandEncoder(descriptor: RenderPassDescriptor!)
        RenderEncoder?.setRenderPipelineState(RenderPipelineStateNormal)
        RenderEncoder?.setDepthStencilState(DepthStencilState)
        
        var transform = Identity()
//        var cameraWS: simd_float4x4 = self.Cameras.lookAt(scale: false)
        var camera: simd_float4x4 = self.Cameras.lookAt(scale: false)
        for shape in parent.scene.Objects {
            if shape.modelType == .MTL && shape.applyTexture == false {
                transform = Transformer(shape: shape)
                let (vertexBuffer, indexBuffer) = shape.getBuffers(device: metalDevice)
                RenderEncoder?.setVertexBuffer(vertexBuffer, offset: 0, index: 0)
                RenderEncoder?.setVertexBytes(&transform, length: MemoryLayout<float4x4>.stride, index: 1)
//                print(shape.scalable)
//                if shape.scalable {
                    RenderEncoder?.setVertexBytes(&camera, length: MemoryLayout<float4x4>.stride, index: 2)

                
                RenderEncoder?.setFragmentTexture(shape.texture, index: 0)
                RenderEncoder?.setFragmentBytes(&time, length: MemoryLayout<Int>.stride, index: 1)
                RenderEncoder?.setFragmentBytes(&shape.applyTexture, length: MemoryLayout<Bool>.stride, index: 2)
                RenderEncoder?.drawIndexedPrimitives(type: shape.primitiveType, indexCount: shape.indices.count, indexType: .uint16, indexBuffer: indexBuffer, indexBufferOffset: 0, instanceCount: 1)
            }
        }
        
        for shape in parent.scene.Objects32 {
            if shape.modelType == .MTL && shape.applyTexture == false {
                transform = Transformer(shape: shape)
                let (vertexBuffer, indexBuffer) = shape.getBuffers(device: metalDevice)
                RenderEncoder?.setVertexBuffer(vertexBuffer, offset: 0, index: 0)
                RenderEncoder?.setVertexBytes(&transform, length: MemoryLayout<float4x4>.stride, index: 1)
//                print(shape.scalable)
//                if shape.scalable {
                    RenderEncoder?.setVertexBytes(&camera, length: MemoryLayout<float4x4>.stride, index: 2)

                
                RenderEncoder?.setFragmentTexture(shape.texture, index: 0)
                RenderEncoder?.setFragmentBytes(&time, length: MemoryLayout<Int>.stride, index: 1)
                RenderEncoder?.setFragmentBytes(&shape.applyTexture, length: MemoryLayout<Bool>.stride, index: 2)
                RenderEncoder?.drawIndexedPrimitives(type: shape.primitiveType, indexCount: shape.indices.count, indexType: .uint32, indexBuffer: indexBuffer, indexBufferOffset: 0, instanceCount: 1)
            }
        }
        
        
        RenderEncoder?.setRenderPipelineState(RenderPipelineStateTexture)
        

        for shape in parent.scene.Objects {
            if shape.modelType == .MTL && shape.applyTexture == true {
                transform = Transformer(shape: shape)
                let (vertexBuffer, indexBuffer) = shape.getBuffers(device: metalDevice)
                RenderEncoder?.setVertexBuffer(vertexBuffer, offset: 0, index: 0)
                RenderEncoder?.setVertexBytes(&transform, length: MemoryLayout<float4x4>.stride, index: 1)
//                print(shape.scalable)
//                if shape.scalable {
                    RenderEncoder?.setVertexBytes(&camera, length: MemoryLayout<float4x4>.stride, index: 2)

                
                RenderEncoder?.setFragmentTexture(shape.texture, index: 0)
                RenderEncoder?.setFragmentBytes(&time, length: MemoryLayout<Int>.stride, index: 1)
                RenderEncoder?.drawIndexedPrimitives(type: shape.primitiveType, indexCount: shape.indices.count, indexType: .uint16, indexBuffer: indexBuffer, indexBufferOffset: 0, instanceCount: 1)
            }
        }
        
        RenderEncoder?.setRenderPipelineState(RenderPipelineStateInstance)
        for shapeArr in parent.scene.ObjectsArrayed {
            if shapeArr.shape.modelType == .MTL && shapeArr.shape.applyTexture == false {
                transform = Transformer(shape: shapeArr.shape)
                let (vertexBuffer, indexBuffer) = shapeArr.shape.getBuffers(device: metalDevice)
                RenderEncoder?.setVertexBuffer(vertexBuffer, offset: 0, index: 0)
                RenderEncoder?.setVertexBytes(&transform, length: MemoryLayout<float4x4>.stride, index: 1)
                RenderEncoder?.setVertexBytes(&camera, length: MemoryLayout<float4x4>.stride, index: 2)
                RenderEncoder?.setVertexBytes(shapeArr.transform, length: MemoryLayout<float4x4>.stride * shapeArr.transform.count, index: 3)
                RenderEncoder?.setFragmentTexture(shapeArr.shape.texture, index: 0)
                RenderEncoder?.setFragmentBytes(&time, length: MemoryLayout<Int>.stride, index: 1)
                RenderEncoder?.drawIndexedPrimitives(type: shapeArr.shape.primitiveType, indexCount: shapeArr.shape.indices.count, indexType: .uint16, indexBuffer: indexBuffer, indexBufferOffset: 0, instanceCount: shapeArr.transform.count)
            }
        }
        
        RenderEncoder?.endEncoding()
        commandBuffer?.present(drawable)
        commandBuffer?.commit()
    }
}


class Camera: ObservableObject {
    var gestureMode: GestureMode = .Pan
    @Published var position: simd_float3 = [0.0, 0.0, -3.0]
    @Published var oldposition: simd_float3 = [0.0, 0.0, -1.0]
//    @Published var withoutScale: simd_float3 = [0.0, 0.0, -1.0]
    @Published var target: simd_float3 = .zero
    
    var azimuthalAngle: Float = 0
    var polarAngle: Float = 0
    let sensitivity: Float = 1
    
    func update(value: simd_float2) {
        if gestureMode == .Pan {
            var up: simd_float3 = [0, 1, 0]
            let forward: simd_float3 = simd_normalize(target - position)
            let right: simd_float3 = simd_normalize(cross(up, forward))
            up = cross(forward, right)
            let dist = length(target - position)
            print(forward.x, forward.y, forward.z)
            position += up * value.y * sensitivity * length(target - position) - right * value.x * sensitivity * length(target - position)
            target = position + simd_normalize(forward) * dist
            updateOLD()
            // NO IDEA length(target - position)
        } else if gestureMode == .Orbit {
            // Method 1
            position = FFT(RotateY(Angle: value.x * sensitivity) * (RotateX(Angle: value.y * sensitivity) * simd_float4(position - target, 1))) + target
            
            // Method 2
            azimuthalAngle += Float(value.y) * sensitivity
            polarAngle += Float(value.x) * sensitivity 
            if (cos(azimuthalAngle) < 0) {
                upVector = [0, -1, 0]
            } else { upVector = [0, 1, 0]}
            let distance = length(target - position)
            // Clamp polar angle to avoid flipping
//            azimuthalAngle = max(0.01, min(.pi - 0.01, azimuthalAngle))
            let x = target.x + distance * sin(polarAngle) * cos(azimuthalAngle) * -upVector.y
            let y = target.y + distance * sin(azimuthalAngle)
            let z = target.z + distance * -cos(polarAngle) * cos(azimuthalAngle)
            updateOLD()
            
            position = SIMD3<Float>(x, y, z)
        } else if gestureMode == .Zoom {
            position = target + (1/value).x * (oldposition - target)
        }
    }
    
    func updateOLD() {
        oldposition = position
        
//        withoutScale = position
    }
    
    func ortho() {
        position = target + [0.0, 0.0, -1.0] * simd_length(target - position)
        azimuthalAngle = 0.0
        polarAngle = 0.0
        oldposition = position
    }
    
//    func simd_perspectiveProjection(_ fov: Float, aspectRatio: Float, near: Float, far: Float) -> simd_float4x4 {
//        let tanHalfFov = tan(fov / 2)
//        let leftRightRatio = tanHalfFov * aspectRatio
//        let bottomTopRatio = tanHalfFov
//        let nearFarRatio = near / (near - far)
//        let perspectiveProjectionMatrix = simd_float4x4([
//            leftRightRatio,
//    }
    func lookAt(scale: Bool) -> simd_float4x4 {
        let lookAtMatrix = simd_lookAt(position, target, upVector)
        
        return perspective(.pi / 4) * lookAtMatrix
//        return Identity()
    }
    
    var upVector: simd_float3 = [0,1,0]
    func simd_lookAt(_ position: simd_float3, _ target: simd_float3, _ up: simd_float3) -> simd_float4x4 {
        let zAxis = -normalize(position - target)
        var xAxis = normalize(cross(up, zAxis))

        let yAxis = cross(zAxis, xAxis)

    //    upVector = yAxis
        // dot is used because first the rotation is undone then
        let row0: simd_float4 = [xAxis.x, xAxis.y, xAxis.z, -dot(xAxis, position)]
        let row1: simd_float4 = [yAxis.x, yAxis.y, yAxis.z, -dot(yAxis, position)]
        let row2: simd_float4 = [zAxis.x, zAxis.y, zAxis.z, -dot(zAxis, position)]
        let row3: simd_float4 = [0,      0,      0,      1         ]
        
        return simd_matrix_from_rows(row0, row1, row2, row3)
        
    }

    func perspective(_ fov: Float) -> simd_float4x4 {
        let nearplane: Float = 0.1
        let farplane: Float = 1000
        let aspect: Float = 1.0  // Aspect ratio, typically width/height of the view

        let yScale = 1.0 / tan(fov * 0.5)          // Cotangent of half the FOV
        let xScale = yScale / aspect
        let zRange = farplane - nearplane
        let zScale = (farplane) / zRange
        let wzScale = -1 * farplane * nearplane / zRange

        return simd_matrix_from_rows(
            SIMD4<Float>(xScale, 0, 0, 0),
            SIMD4<Float>(0, yScale, 0, 0),
            SIMD4<Float>(0, 0, zScale, wzScale),
            SIMD4<Float>(0, 0, 1, 0)
        )
    }
    func FFT(_ inp: simd_float4) -> simd_float3 { return simd_float3(x: inp.x, y: inp.y, z: inp.z)}
}



class Shape<IndexType: BinaryInteger> {
    var vertices: [Vertex3D] = []
    var indices: [IndexType] = []
    var status: Builder = .update
    
    
    var position: simd_float3 = [0.0, 0.0, 0.0]
    var scale: simd_float3 = [1.0, 1.0, 1.0]
    var rotation: simd_float3 = [0.0, 0.0, 0.0]
    
    var VertexBuffers: MTLBuffer? = nil
    var IndexBuffer: MTLBuffer? = nil
    var ModelBuffer: MTLBuffer? = nil
    
    var modelType: ModelType = .MTL
    var primitiveType: MTLPrimitiveType = .triangle
    
    var applyTexture: Bool = false
    var texture: MTLTexture? = nil
    var scalable: Bool = true
    
    init(vertices: [Vertex3D], indicies: [IndexType]) {
        self.vertices = vertices
        self.indices = indicies
    }
    
    func getBuffers(device: MTLDevice) -> (vertexBuffer: MTLBuffer, indexBuffer: MTLBuffer) {
        if VertexBuffers == nil || IndexBuffer == nil || status == .update {
            self.VertexBuffers = device.makeBuffer(bytes: vertices, length: MemoryLayout<Vertex3D>.stride * vertices.count, options: [])
            self.IndexBuffer = device.makeBuffer(bytes: indices, length: MemoryLayout<IndexType>.stride * indices.count, options: [])
        }
        status = .upToDate
        return (VertexBuffers!, IndexBuffer!)
    }
}

enum Builder {
    case upToDate
    case update
}

class Triange: Shape<uint16> {
    init() {
        let vertices = [
            Vertex3D(position: [0,0,0], color: [1,1,1,1]),
            Vertex3D(position: [1,0,0], color: [1,1,1, 1]),
            Vertex3D(position: [0,1,0], color: [1,1,1, 1])
        ]
        let indices: [uint16] = [0, 1, 2]
        super.init(vertices: vertices, indicies: indices)
    }
    
    init(side: Float) {
        let vertices = [
            Vertex3D(position: [0,0,0], color: [1,1,1, 1]),
            Vertex3D(position: [side,0,0], color: [1,1,1, 1]),
            Vertex3D(position: [0,side,0], color: [1,1,1, 1])
        ]
        let indices: [uint16] = [0, 1, 2]
        super.init(vertices: vertices, indicies: indices)
    }
    
    init(EqSide: Float) {
        let vertices = [
            Vertex3D(position: [0,sqrtf(3/4)*EqSide,0], color: [1,1,1, 1]),
            Vertex3D(position: [EqSide/2,0,0], color: [1,1,1, 1]),
            Vertex3D(position: [-EqSide/2,0,0], color: [1,1,1, 1])
        ]
        let indices: [uint16] = [0, 1, 2]
        super.init(vertices: vertices, indicies: indices)
    }
}

class Quadrilateral: Shape<uint16> {
    var length: Float = 1 { didSet { updateVertices() } }
    var width: Float = 1 { didSet { updateVertices() } }
    var colour: Color = .blue { didSet { updateVertices() } }
    var RGB: simd_float3? = nil { didSet { updateVertices() } }
    var face: [[[uint16]]]
    init() {
        var (red, blue, green, alpha) = colour.toRGBA()!
        if RGB != nil {
            (red, blue, green, alpha) = (RGB!.x, RGB!.y, RGB!.z, 0.5)
        }
        
        let vertices = [
            Vertex3D(position: [-length/2, -width/2 ,0], color: [red, blue, green, alpha], textCoord: [0, +1], normal: [0, 0, -1]),
            Vertex3D(position: [-length/2,  width/2 ,0], color: [red, blue, green, alpha], textCoord: [0, 0], normal: [0, 0, -1]),
            Vertex3D(position: [ length/2, -width/2 ,0], color: [red, blue, green, alpha], textCoord: [+1, +1], normal: [0, 0, -1]),
            Vertex3D(position: [ length/2,  width/2 ,0], color: [red, blue, green, alpha], textCoord: [+1, +0], normal: [0, 0, -1])

        ]
        let indices: [uint16] = [0, 1, 2, 2, 1, 3]
        self.face = [[[0, 1, 3, 2]]]
        super.init(vertices: vertices, indicies: indices)
    }
    func updateVertices() {
        var (red, blue, green, alpha) = colour.toRGBA()!
        if RGB != nil {
            (red, blue, green) = (RGB!.x, RGB!.y, RGB!.z)
        }
        
        self.vertices = [
            Vertex3D(position: [-length/2, -width/2 ,0], color: [red, blue, green, alpha], textCoord: [0, 0], normal: [0, 0, -1]),
            Vertex3D(position: [-length/2,  width/2 ,0], color: [red, blue, green, alpha], textCoord: [0, +1], normal: [0, 0, -1]),
            Vertex3D(position: [ length/2, -width/2 ,0], color: [red, blue, green, alpha], textCoord: [+1, 0], normal: [0, 0, -1]),
            Vertex3D(position: [ length/2,  width/2 ,0], color: [red, blue, green, alpha], textCoord: [+1, +1], normal: [0, 0, -1])

        ]
        status = .update
    }
    
    func extrudeV2(_ distance: Float, Plevel: Int, Pface: Range<Int>) {
        if Pface.upperBound - 1 > face[Plevel].count { return }
        
        var indexCount = indices.count
        
        //        face.append([[]])
        var ind = 0
        
        
        // creates the girth
        for j in Pface {
            //            print(j)
            let normal = simd_normalize(simd_cross(( vertices[Int(face[Plevel][j][1])].position - vertices[Int(face[Plevel][j][0])].position), (vertices[Int(face[Plevel][j][2])].position - vertices[Int(face[Plevel][j][1])].position)))
            
            face.append([])
            ind = Int(face[Plevel][j][0])
            var newP = vertices[ind].position + normal * distance
            for i in 0..<face[Plevel][j].count {
                print(ind)
                indexCount = indices.count
                self.vertices.append(vertices[ind])
                if indices.count > indexCount + 2 { indices.append(indices[indices.count-2]); indices.append(indices[indices.count-2]); }
                self.indices.append(UInt16(vertices.count - 1))
                self.vertices.append(Vertex3D(position: newP, color: self.vertices[ind].color))
                if indices.count > indexCount + 2 { indices.append(indices[indices.count-2]); indices.append(indices[indices.count-2]); }
                self.indices.append(UInt16(vertices.count - 1))
                if (i + 1 == face[Plevel][j].count) {
                    print("first")
                    ind = Int(face[Plevel][j][0])
                } else {
                    ind = Int(face[Plevel][j][(i+1)])
                }
                newP = vertices[ind].position + normal * distance
                self.vertices.append(vertices[ind])
                if indices.count > indexCount + 2 { indices.append(indices[indices.count-2]); indices.append(indices[indices.count-2]); }
                self.indices.append(UInt16(vertices.count - 1))
                self.vertices.append(Vertex3D(position: newP, color: self.vertices[ind].color))
                if indices.count > indexCount + 2 { indices.append(indices[indices.count-2]); indices.append(indices[indices.count-2]); }
                self.indices.append(UInt16(vertices.count - 1))
                
                face[face.count - 1].append([uint16(vertices.count - 1), uint16(vertices.count - 2), uint16(vertices.count - 3), uint16(vertices.count - 4)])
                print(face)
            }
        }
        
        
        // creates the face
        indexCount = indices.count
        face.append([])
        print(indices)
        for j in Pface {
            indexCount = indices.count
            face[face.count-1].append([])
            for i in 0..<face[Plevel][j].count {
                print(j)
                let normal = simd_normalize(simd_cross(( vertices[Int(face[Plevel][j][1])].position - vertices[Int(face[Plevel][j][0])].position), (vertices[Int(face[Plevel][j][2])].position - vertices[Int(face[Plevel][j][1])].position)))
                ind = Int(face[Plevel][j][i])
                var newP = vertices[ind].position + normal * distance
                
                self.vertices.append(Vertex3D(position: newP, color: self.vertices[ind].color))
                if indices.count > indexCount + 2 { indices.append(indices[indices.count-1]); indices.append(indices[indices.count-3]); print("add") }
                self.indices.append(UInt16(vertices.count - 1))
                face[face.count-1][face[face.count-1].count-1].append(uint16(vertices.count - 1))
                
            }
        }
        print(indices)
        status = .update
    }
    
    func extrude(_ distance: Float, Plevel: Int, Pface: Range<Int>) {
        for f in Pface {
            let Vcount = face[Plevel][f].count
            let offsetV = vertices.count
            let offsetI = indices.count - 1
            let array = [uint16](repeating: 0, count: 3 * (Vcount - 2) + (Vcount * 6))
            indices.append(contentsOf: array)
            var v1 = vertices[Int(face[Plevel][f][1])].position - vertices[Int(face[Plevel][f][0])].position
            let v2 = vertices[Int(face[Plevel][f][2])].position - vertices[Int(face[Plevel][f][1])].position
//            let normal = -simd_normalize(simd_cross(v1, v2))
            let normal = vertices[Int(face[Plevel][f][0])].normal
            print("Main Normal: \(normal)")
            print("side \(v1)")
            face.append([])
            face.append([])
            let newL1 = face.count - 2
            let newL2 = face.count - 1
            face[newL2].append([])
            
            print("Vertex Offset: \(offsetV), Index Offset: \(offsetI)")
            var norm = -simd_cross(v1, normal)
            print("side normal: \(norm)")
            var p1 = vertices[Int(face[Plevel][f][0])]
//            vertices[Int(face[Plevel][f][0])].normal *= -1
            p1.normal = norm
            var p2 = Vertex3D(position: (p1.position + normal * distance), color: p1.color, normal: norm)
            var p3 = Vertex3D(position: p2.position, color: p2.color, normal: normal)
            var k = 0
            for i in 0..<Vcount {
                // for Front Face
                vertices.append(p3)
                vertices[Int(face[Plevel][f][i])].normal *= -1
                
                if (i+1) < Vcount {
                    v1 = vertices[Int(face[Plevel][f][i+1])].position - vertices[Int(face[Plevel][f][i])].position
                    norm = simd_cross(v1, normal)
                } else {
                    v1 = vertices[Int(face[Plevel][f][0])].position - vertices[Int(face[Plevel][f][i])].position
                    norm = simd_cross(v1, normal)
                }
                
//                norm = -simd_cross(v1, normal)
                print("Main Normal: \(normal)")
                print("side \(v1)")
                p1.normal = norm
                p2.normal = norm
                vertices.append(p1)
                vertices.append(p2)
                

                if (i+1) > 3 {
                    k = 1
                    indices[offsetI + (Vcount * 6) + (k * (i-3) * 2) + 1+i] = uint16(offsetV + ((i-1) * 5))
                    indices[offsetI + (Vcount * 6) + (k * (i-3) * 2) + 2+i] = uint16(offsetV )
                }
                indices[offsetI + (Vcount * 6) + i+1 + (k * (i-2) * 2)] = uint16(offsetV + (i * 5))
                face[newL2][0].append(uint16(offsetV + (i * 5)))
                
                
                indices[offsetI + (i * 6) + 1] = uint16(offsetV + (i * 5) + 1)
                indices[offsetI + (i * 6) + 2] = uint16(offsetV + (i * 5) + 2)
                
                if (i+1) < Vcount {
//                    v1 = vertices[Int(face[Plevel][f][i+1])].position - vertices[Int(face[Plevel][f][i])].position
//                    norm = -simd_cross(v1, normal)
                    
                    p1 = vertices[Int(face[Plevel][f][i+1])]
                    p1.normal = norm
                    p2 = Vertex3D(position: (p1.position + normal * distance), color: p1.color, normal: norm)
                    p3 = Vertex3D(position: p2.position, color: p2.color, normal: normal)
                } else {
                    v1 = vertices[Int(face[Plevel][f][0])].position - vertices[Int(face[Plevel][f][i])].position
                    norm = -simd_cross(v1, normal)
                    
                    p1 = vertices[Int(face[Plevel][f][0])]
                    p1.normal = norm
                    p2 = Vertex3D(position: (p1.position + normal * distance), color: p1.color, normal: norm)
                    p3 = Vertex3D(position: p2.position, color: p2.color, normal: normal)
                }
                vertices.append(p1)
                vertices.append(p2)
                
                indices[offsetI + (i * 6) + 3] = uint16(offsetV + (i * 5) + 3)
                
                // triangle strip
                indices[offsetI + (i * 6) + 4] = uint16(offsetV + (i * 5) + 3)
                indices[offsetI + (i * 6) + 5] = uint16(offsetV + (i * 5) + 2)
                
                indices[offsetI + (i * 6) + 6] = uint16(offsetV + (i * 5) + 4)
                
                face[newL1].append([uint16(offsetV + (i * 5) + 1), uint16(offsetV + (i * 5) + 2), uint16(offsetV + (i * 5) + 4), uint16(offsetV + (i * 5) + 3)])
                
            }
        }
        status = .update
    }
}

class Cube: Shape<uint16> {
    var length: Float = 1 { didSet { updateVertices() } }
    var width: Float = 1 { didSet { updateVertices() } }
    var height: Float = 1 { didSet { updateVertices() } }
    var colours: [Color] = Array(repeating: .gray, count: 6) { didSet { updateVertices() } }
    init() {
        let (r1, b1, g1, a1) = colours[0].toRGBA()!
        let (r2, b2, g2, a2) = colours[1].toRGBA()!
        let (r3, b3, g3, a3) = colours[2].toRGBA()!
        let (r4, b4, g4, a4) = colours[3].toRGBA()!
        let (r5, b5, g5, a5) = colours[4].toRGBA()!
        let (r6, b6, g6, a6) = colours[5].toRGBA()!
        
        let vertices = [
            //   Positions                              Colour
            Vertex3D(position: [ -length/2, -height/2, +width/2 ], color: [r1, g1, b1, a1], textCoord: [-1, -1], normal: [0, 0, 1]),
            Vertex3D(position: [ +length/2, -height/2, +width/2 ], color: [r1, g1, b1, a1], textCoord: [+1, -1], normal: [0, 0, 1]),
            Vertex3D(position: [ +length/2, +height/2, +width/2 ], color: [r1, g1, b1, a1], textCoord: [+1, +1], normal: [0, 0, 1]),
            Vertex3D(position: [ -length/2, +height/2, +width/2 ], color: [r1, g1, b1, a1], textCoord: [-1, +1], normal: [0, 0, 1]),

            Vertex3D(position: [ +length/2, -height/2, +width/2 ], color: [r2, g2, b2, a2], textCoord: [-1, -1], normal: [1, 0, 0]),
            Vertex3D(position: [ +length/2, -height/2, -width/2 ], color: [r2, g2, b2, a2], textCoord: [+1, -1], normal: [1, 0, 0]),
            Vertex3D(position: [ +length/2, +height/2, -width/2 ], color: [r2, g2, b2, a2], textCoord: [+1, +1], normal: [1, 0, 0]),
            Vertex3D(position: [ +length/2, +height/2, +width/2 ], color: [r2, g2, b2, a2], textCoord: [-1, +1], normal: [1, 0, 0]),

            Vertex3D(position: [ +length/2, -height/2, -width/2 ], color: [r3, g3, b3, a3], textCoord: [-1, -1], normal: [0, 0, -1]),
            Vertex3D(position: [ -length/2, -height/2, -width/2 ], color: [r3, g3, b3, a3], textCoord: [+1, -1], normal: [0, 0, -1]),
            Vertex3D(position: [ -length/2, +height/2, -width/2 ], color: [r3, g3, b3, a3], textCoord: [+1, +1], normal: [0, 0, -1]),
            Vertex3D(position: [ +length/2, +height/2, -width/2 ], color: [r3, g3, b3, a3], textCoord: [-1, +1], normal: [0, 0, -1]),

            Vertex3D(position: [ -length/2, -height/2, -width/2 ], color: [r4, g4, b4, a4], textCoord: [-1, -1], normal: [-1, 0, 0]),
            Vertex3D(position: [ -length/2, -height/2, +width/2 ], color: [r4, g4, b4, a4], textCoord: [+1, -1], normal: [-1, 0, 0]),
            Vertex3D(position: [ -length/2, +height/2, +width/2 ], color: [r4, g4, b4, a4], textCoord: [+1, +1], normal: [-1, 0, 0]),
            Vertex3D(position: [ -length/2, +height/2, -width/2 ], color: [r4, g4, b4, a4], textCoord: [-1, +1], normal: [-1, 0, 0]),

            Vertex3D(position: [ -length/2, +height/2, +width/2 ], color: [r5, g5, b5, a5], textCoord: [-1, -1], normal: [0, 1, 0]),
            Vertex3D(position: [ +length/2, +height/2, +width/2 ], color: [r5, g5, b5, a5], textCoord: [+1, -1], normal: [0, 1, 0]),
            Vertex3D(position: [ +length/2, +height/2, -width/2 ], color: [r5, g5, b5, a5], textCoord: [+1, +1], normal: [0, 1, 0]),
            Vertex3D(position: [ -length/2, +height/2, -width/2 ], color: [r5, g5, b5, a5], textCoord: [-1, +1], normal: [0, 1, 0]),

            Vertex3D(position: [ -length/2, -height/2, -width/2 ], color: [r6, g6, b6, a6], textCoord: [-1, -1], normal: [0, -1, 0]),
            Vertex3D(position: [ +length/2, -height/2, -width/2 ], color: [r6, g6, b6, a6], textCoord: [+1, -1], normal: [0, -1, 0]),
            Vertex3D(position: [ +length/2, -height/2, +width/2 ], color: [r6, g6, b6, a6], textCoord: [+1, +1], normal: [0, -1, 0]),
            Vertex3D(position: [ -length/2, -height/2, +width/2 ], color: [r6, g6, b6, a6], textCoord: [-1, +1], normal: [0, -1, 0])
        ]
        
        let indices: [uint16] = [
                                  0,  1,  2,  2,  3,  0, /* front */
                                  4,  5,  6,  6,  7,  4, /* right */
                                  8,  9, 10, 10, 11,  8, /* back */
                                  12, 13, 14, 14, 15, 12, /* left */
                                  16, 17, 18, 18, 19, 16, /* top */
                                  20, 21, 22, 22, 23, 20, /* bottom */
                                ]
        super.init(vertices: vertices, indicies: indices)
    }
    func updateVertices() {
        
        let (r1, b1, g1, a1) = colours[0].toRGBA()!
        let (r2, b2, g2, a2) = colours[1].toRGBA()!
        let (r3, b3, g3, a3) = colours[2].toRGBA()!
        let (r4, b4, g4, a4) = colours[3].toRGBA()!
        let (r5, b5, g5, a5) = colours[4].toRGBA()!
        let (r6, b6, g6, a6) = colours[5].toRGBA()!
        self.vertices = [
            //   Positions                              Colour
            Vertex3D(position: [ -length/2, -height/2, +width/2 ], color: [r1, g1, b1, a1], textCoord: [-1, -1], normal: [0, 0, 1]),
            Vertex3D(position: [ +length/2, -height/2, +width/2 ], color: [r1, g1, b1, a1], textCoord: [+1, -1], normal: [0, 0, 1]),
            Vertex3D(position: [ +length/2, +height/2, +width/2 ], color: [r1, g1, b1, a1], textCoord: [+1, +1], normal: [0, 0, 1]),
            Vertex3D(position: [ -length/2, +height/2, +width/2 ], color: [r1, g1, b1, a1], textCoord: [-1, +1], normal: [0, 0, 1]),

            Vertex3D(position: [ +length/2, -height/2, +width/2 ], color: [r2, g2, b2, a2], textCoord: [-1, -1], normal: [1, 0, 0]),
            Vertex3D(position: [ +length/2, -height/2, -width/2 ], color: [r2, g2, b2, a2], textCoord: [+1, -1], normal: [1, 0, 0]),
            Vertex3D(position: [ +length/2, +height/2, -width/2 ], color: [r2, g2, b2, a2], textCoord: [+1, +1], normal: [1, 0, 0]),
            Vertex3D(position: [ +length/2, +height/2, +width/2 ], color: [r2, g2, b2, a2], textCoord: [-1, +1], normal: [1, 0, 0]),

            Vertex3D(position: [ +length/2, -height/2, -width/2 ], color: [r3, g3, b3, a3], textCoord: [-1, -1], normal: [0, 0, -1]),
            Vertex3D(position: [ -length/2, -height/2, -width/2 ], color: [r3, g3, b3, a3], textCoord: [+1, -1], normal: [0, 0, -1]),
            Vertex3D(position: [ -length/2, +height/2, -width/2 ], color: [r3, g3, b3, a3], textCoord: [+1, +1], normal: [0, 0, -1]),
            Vertex3D(position: [ +length/2, +height/2, -width/2 ], color: [r3, g3, b3, a3], textCoord: [-1, +1], normal: [0, 0, -1]),

            Vertex3D(position: [ -length/2, -height/2, -width/2 ], color: [r4, g4, b4, a4], textCoord: [-1, -1], normal: [-1, 0, 0]),
            Vertex3D(position: [ -length/2, -height/2, +width/2 ], color: [r4, g4, b4, a4], textCoord: [+1, -1], normal: [-1, 0, 0]),
            Vertex3D(position: [ -length/2, +height/2, +width/2 ], color: [r4, g4, b4, a4], textCoord: [+1, +1], normal: [-1, 0, 0]),
            Vertex3D(position: [ -length/2, +height/2, -width/2 ], color: [r4, g4, b4, a4], textCoord: [-1, +1], normal: [-1, 0, 0]),

            Vertex3D(position: [ -length/2, +height/2, +width/2 ], color: [r5, g5, b5, a5], textCoord: [-1, -1], normal: [0, 1, 0]),
            Vertex3D(position: [ +length/2, +height/2, +width/2 ], color: [r5, g5, b5, a5], textCoord: [+1, -1], normal: [0, 1, 0]),
            Vertex3D(position: [ +length/2, +height/2, -width/2 ], color: [r5, g5, b5, a5], textCoord: [+1, +1], normal: [0, 1, 0]),
            Vertex3D(position: [ -length/2, +height/2, -width/2 ], color: [r5, g5, b5, a5], textCoord: [-1, +1], normal: [0, 1, 0]),

            Vertex3D(position: [ -length/2, -height/2, -width/2 ], color: [r6, g6, b6, a6], textCoord: [-1, -1], normal: [0, -1, 0]),
            Vertex3D(position: [ +length/2, -height/2, -width/2 ], color: [r6, g6, b6, a6], textCoord: [+1, -1], normal: [0, -1, 0]),
            Vertex3D(position: [ +length/2, -height/2, +width/2 ], color: [r6, g6, b6, a6], textCoord: [+1, +1], normal: [0, -1, 0]),
            Vertex3D(position: [ -length/2, -height/2, +width/2 ], color: [r6, g6, b6, a6], textCoord: [-1, +1], normal: [0, -1, 0])
        ]
        status = .update
    }
}

class Cylinder: Shape<uint16> {
    var radius: Float = 0.5 { didSet { updateVertices() } }
    var height: Float = 1 { didSet { updateVertices() } }
    var segments: Int  = 30 { didSet { updateVertices() } }
    var colour: Color = .red
    
    init() {
        var ang: Float = 0;
        var verticies: [Vertex3D] = []
        var indices: [UInt16] = []
        let (red, blue, green, alpha) = colour.toRGBA()!
        
        verticies.append(Vertex3D(position: [0, 0, height / 2], color: [red, green, blue, alpha]))
        for i in 0..<segments {
            ang = (2 * Float.pi / Float(segments)) * Float(i)
            verticies.append(Vertex3D(position: [radius * cos(ang),  height / 2, radius * sin(ang)], color: [red, green, blue, alpha]))
            indices.append(0)
            indices.append(UInt16(i + 1))
        }
        
        for i in 0..<segments {
            ang = (2 * Float.pi / Float(segments)) * Float(i)
            verticies.append(Vertex3D(position: [radius * cos(ang),  -height / 2, radius * sin(ang)], color: [red, green, blue, alpha]))
            indices.append(UInt16(i + 1))
            indices.append(UInt16(segments + 1 + i))
        }
        
        verticies.append(Vertex3D(position: [0, 0, -height / 2], color: [red, green, blue, alpha]))
        for i in 0..<segments {
            indices.append(UInt16(segments + 1 + i))
            indices.append(0)
        }
        
        super.init(vertices: verticies, indicies: indices)
        self.primitiveType = .triangleStrip
    }
    
    func updateVertices() {
        let (red, blue, green, alpha) = colour.toRGBA()!
        var ang: Float = 0;
        self.vertices.append(Vertex3D(position: [0, 0, height / 2], color: [red, green, blue, alpha]))
        for i in 0..<segments {
            ang = (2 * Float.pi / Float(segments)) * Float(i)
            self.vertices.append(Vertex3D(position: [radius * cos(ang),  height / 2, radius * sin(ang)], color: [red, green, blue, alpha]))
        }
        
        for i in 0..<segments {
            ang = (2 * Float.pi / Float(segments)) * Float(i)
            self.vertices.append(Vertex3D(position: [radius * cos(ang),  -height / 2, radius * sin(ang)], color: [red, green, blue, alpha]))
        }
        
        self.vertices.append(Vertex3D(position: [0, 0, -height / 2], color: [red, green, blue, alpha]))
        status = .update
    }
}

class Circle: Shape<uint16> {
    var radius: Float = 0.5 { didSet { updateVertices() } }
    var segments: Int  = 30 { didSet { updateVertices() } }
    var colour: Color = .red
    
    init() {
        var ang: Float = 0;
        var verticies: [Vertex3D] = []
        var indices: [UInt16] = []
        let (red, blue, green, alpha) = colour.toRGBA()!
        
        verticies.append(Vertex3D(position: [0, 0, 0], color: [red, green, blue, alpha]))
        for i in 0..<segments {
            ang = (2 * Float.pi / Float(segments)) * Float(i)
            verticies.append(Vertex3D(position: [radius * cos(ang), radius * sin(ang), 0], color: [red, green, blue, alpha]))
            indices.append(0)
            indices.append(UInt16(i + 1))
        }
        indices.append(0)
        indices.append(UInt16(1))
        super.init(vertices: verticies, indicies: indices)
        self.primitiveType = .triangleStrip
    }
    
    func updateVertices() {
        let (red, blue, green, alpha) = colour.toRGBA()!
        var ang: Float = 0;
        self.vertices = []
        self.indices = []
        self.vertices.append(Vertex3D(position: [0, 0, 0], color: [red, green, blue, alpha]))
        for i in 0..<segments {
            ang = (2 * Float.pi / Float(segments)) * Float(i)
            self.vertices.append(Vertex3D(position: [radius * cos(ang), radius * sin(ang), 0], color: [red, green, blue, alpha]))
            indices.append(0)
            indices.append(UInt16(i + 1))
        }
        indices.append(0)
        indices.append(UInt16(1))
        status = .update
    }
    
}

class Ring: Shape<uint16> {
    var radius: Float = 0.5 { didSet { updateVertices() } }
    var strokeWidth: Float = 0.1 { didSet { updateVertices() } }
    var segments: Int  = 30 { didSet { updateVertices() } }
    var colour: Color = .red { didSet { updateVertices() } }
    var face: [[uint16]]
    
    init() {
        var ang: Float = 0;
        var verticies: [Vertex3D] = []
        var indices: [UInt16] = []
        let (red, blue, green, alpha) = colour.toRGBA()!
        
        self.face = [[], []]
        for i in 0..<segments {
            ang = (2 * Float.pi / Float(segments)) * Float(i)
            verticies.append(Vertex3D(position: [(radius-(strokeWidth/2)) * cos(ang), (radius-(strokeWidth/2)) * sin(ang), 0], color: [red, green, blue, alpha]))
            verticies.append(Vertex3D(position: [(radius+(strokeWidth/2)) * cos(ang), (radius+(strokeWidth/2)) * sin(ang), 0], color: [red, green, blue, alpha]))
            if indices.count > 2 { indices.append(indices[indices.count-2]); indices.append(indices[indices.count-2]); }
            indices.append(UInt16(2*i))
            if indices.count > 2 { indices.append(indices[indices.count-2]); indices.append(indices[indices.count-2]); }
            indices.append(UInt16(2*i+1))
            
            face[0].append(UInt16(2 * i))
            face[1].append(UInt16(2 * i + 1))
        }
        if indices.count > 2 { indices.append(indices[indices.count-2]); indices.append(indices[indices.count-2]); }
        indices.append(0)
        if indices.count > 2 { indices.append(indices[indices.count-2]); indices.append(indices[indices.count-2]); }
        indices.append(UInt16(1))
        super.init(vertices: verticies, indicies: indices)
        self.primitiveType = .triangle
    }
    
    func updateVertices() {
        let (red, blue, green, alpha) = colour.toRGBA()!
        var ang: Float = 0;
        self.vertices = []
        self.indices = []
        self.face = [[], []]
        
        for i in 0..<segments {
            ang = (2 * Float.pi / Float(segments)) * Float(i)
            self.vertices.append(Vertex3D(position: [(radius-(strokeWidth/2)) * cos(ang), (radius-(strokeWidth/2)) * sin(ang), 0], color: [red, green, blue, alpha]))
            self.vertices.append(Vertex3D(position: [(radius+(strokeWidth/2)) * cos(ang), (radius+(strokeWidth/2)) * sin(ang), 0], color: [red, green, blue, alpha]))
            if indices.count > 2 { indices.append(indices[indices.count-2]); indices.append(indices[indices.count-2]); }
            indices.append(UInt16(2*i))
            if indices.count > 2 { indices.append(indices[indices.count-2]); indices.append(indices[indices.count-2]); }
            indices.append(UInt16(2*i+1))
            face[0].append(UInt16(2 * i))
            face[1].append(UInt16(2 * i + 1))
        }
        face[0].append(0)
        face[1].append(1)
        
        if indices.count > 2 { indices.append(indices[indices.count-2]); indices.append(indices[indices.count-2]); }
        indices.append(0)
        if indices.count > 2 { indices.append(indices[indices.count-2]); indices.append(indices[indices.count-2]); }
        indices.append(UInt16(1))
        status = .update
    }
    
    func extrude(_ distance: Float) {
        var indexCount = indices.count
        let normal = simd_normalize(simd_cross(( vertices[Int(face[0][1])].position - vertices[Int(face[0][0])].position), (vertices[Int(face[0][2])].position - vertices[Int(face[0][1])].position)))
        print(face)
        // Girth
        for j in 0..<face.count {
            indexCount = indices.count
            for i in 0..<face[j].count{
                let ind = Int(face[j][i])
                let newP = vertices[ind].position + normal * distance
                self.vertices.append(Vertex3D(position: newP, color: self.vertices[ind].color))
                if indices.count > indexCount + 2 { indices.append(indices[indices.count-2]); indices.append(indices[indices.count-2]); }
                self.indices.append(face[j][i])
                if indices.count > indexCount + 2 { indices.append(indices[indices.count-2]); indices.append(indices[indices.count-2]); }
                self.indices.append(UInt16(vertices.count - 1))
                face[j][i] = UInt16(vertices.count - 1)
            }
        }
        
        // Face 
        indexCount = indices.count
        for i in 0..<face[0].count {
            if indices.count > indexCount + 2 { indices.append(indices[indices.count-2]); indices.append(indices[indices.count-2]); }
            indices.append(face[0][i])
            if indices.count > indexCount + 2 { indices.append(indices[indices.count-2]); indices.append(indices[indices.count-2]); }
            indices.append(face[1][i])
        }
        if indices.count > indexCount + 2 { indices.append(indices[indices.count-2]); indices.append(indices[indices.count-2]); }
        indices.append(face[0][0])
        if indices.count > indexCount + 2 { indices.append(indices[indices.count-2]); indices.append(indices[indices.count-2]); }
        indices.append(face[1][0])
        status = .update
    }
    
    func scale(_ factor: Float) {
        var sum: simd_float3 = .zero
        for i in face {
            for j in i {
                sum += vertices[Int(j)].position
            }
        }
        sum /= Float(2 * face[0].count)
        
        for i in face {
            for j in i {
                vertices[Int(j)].position -= sum
                vertices[Int(j)].position *= factor
                vertices[Int(j)].position += sum
            }
        }
    }
}

class Plot: Shape<uint16> {
    var X: [Float]
    var Y: [Float]
    var colour: Color
    var lineWidth: Float
    
    
    init(X: [Float], Y: [Float], colour: Color, lineWidth: Float) {
        self.X = X
        self.Y = Y
        self.colour = colour
        self.lineWidth = lineWidth
        let (red, blue, green, alpha) = colour.toRGBA()!
        var vertices: [Vertex3D] = []
        var indicies: [uint16] = []
        let count = X.count
        for i in 0..<count {
            
            vertices.append(Vertex3D(position: [X[i], Y[i], 0], color: [red, green, blue, alpha]))
            indicies.append(uint16(2*i))
            if i != 0 || i == count - 1 {
                let der = simd_float2(X[i]-X[i-1], Y[i]-Y[i-1])
                let normal = simd_normalize(simd_float3(der.y, -der.x, 0))
                let point = simd_float3(X[i], Y[i], 0) + normal * lineWidth
                vertices.append(Vertex3D(position: point, color: [red, green, blue, alpha]))
                indicies.append(uint16(2*i+1))
            } else {
                let der = -simd_float2(X[i]-X[i+1], Y[i]-Y[i+1])
                let normal = simd_normalize(simd_float3(der.y, -der.x, 0))
                let point = simd_float3(X[i], Y[i], 0) + normal * lineWidth
                vertices.append(Vertex3D(position: point, color: [red, green, blue, alpha]))
                indicies.append(uint16(2*i+1))
            }
        }
        
        super.init(vertices: vertices, indicies: indicies)
        self.primitiveType = .triangleStrip
    }
    
    func updateVertices(X: [Float], Y: [Float], colour: Color, lineWidth: Float) {
        let (red, blue, green, alpha) = colour.toRGBA()!
        self.vertices.removeAll()
        self.indices.removeAll()
        let count = X.count
        for i in 0..<count {
            self.vertices.append(Vertex3D(position: [X[i], Y[i], 0], color: [red, green, blue, alpha]))
            self.indices.append(uint16(2*i))
            if i != 0 || i == count - 1 {
                let der = simd_float2(X[i]-X[i-1], Y[i]-Y[i-1])
                let normal = simd_normalize(simd_float3(der.y, -der.x, 0))
                let point = simd_float3(X[i], Y[i], 0) + normal * lineWidth
                self.vertices.append(Vertex3D(position: point, color: [red, green, blue, alpha]))
                self.indices.append(uint16(2*i+1))
            } else {
                let der = -simd_float2(X[i]-X[i+1], Y[i]-Y[i+1])
                let normal = simd_normalize(simd_float3(der.y, -der.x, 0))
                let point = simd_float3(X[i], Y[i], 0) + normal * lineWidth
                self.vertices.append(Vertex3D(position: point, color: [red, green, blue, alpha]))
                self.indices.append(uint16(2*i+1))
            }
        }
        self.status = .update
    }
}

class PlotSurface: Shape<uint32> {
    var X: [Float]
    var Y: [Float]
    var Z: [[Float]]
    var colour: Color
    var lineWidth: Float
    
    init(X: [Float], Y: [Float], Z: [[Float]], colour: Color, lineWidth: Float = 1) {
        self.X = X
        self.Y = Y
        self.Z = Z
        self.colour = colour
        self.lineWidth = lineWidth
        var vertices: [Vertex3D] = []
        var indicies: [uint32] = []
        let (red, blue, green, alpha) = colour.toRGBA()!
        var der1, der2: simd_float3
        var pt1, pt2, pt3, pt4, norm: simd_float3
        var run = 0
        let Ycount = Y.count-1
        for i in 0..<X.count-1 {
            for j in 0..<Ycount {
                pt1 = [X[i], Z[i][j], Y[j]]
                pt2 = [X[i+1], Z[i+1][j], Y[j]]
                pt3 = [X[i], Z[i][j+1], Y[j+1]]
                pt4 = [X[i+1], Z[i+1][j+1], Y[j+1]]
                
                der1 = pt2 - pt1
                der2 = pt3 - pt1
                norm = -simd_normalize(cross(der1, der2))
                vertices.append(Vertex3D(position: pt1, color: [red, green, blue, alpha], normal: norm))
                indicies.append(uint32(4 * run))
                
                vertices.append(Vertex3D(position: pt2, color: [red, green, blue, alpha], normal: norm))
                indicies.append(uint32((4 * run) + 1))
                
                vertices.append(Vertex3D(position: pt3, color: [red, green, blue, alpha], normal: norm))
                indicies.append(uint32((4 * run) + 2))
                
                indicies.append(uint32((4 * run) + 2))
                indicies.append(uint32((4 * run) + 1))
                
                
                vertices.append(Vertex3D(position: pt4, color: [red, green, blue, alpha], normal: norm))
                indicies.append(uint32((4 * run) + 3))
                run += 1
            }
        }
        
        super.init(vertices: vertices, indicies: indicies)
    }
    
    init(X: [Float], Y: [Float], Z: [Float], colour: Color, lineWidth: Float = 1) {
        
        let Ycount = Y.count
        let Xcount = X.count
        let Zcount = Z.count
        print(Xcount, Ycount, Zcount)
        if (Xcount * Ycount != Zcount) {
            fatalError("Invalid dimensions")
        }
        
        self.X = X
        self.Z = []
        self.Y = Y
        self.colour = colour
        self.lineWidth = lineWidth
        var vertices: [Vertex3D] = []
        var indicies: [uint32] = []
        let (red, blue, green, alpha) = colour.toRGBA()!
        var der1, der2: simd_float3
        var pt1, pt2, pt3, pt4, norm: simd_float3
        var run = 0

        
        for i in 0..<X.count-1 {
            for j in 0..<Ycount-1 {
                pt1 = [X[i], Z[i*Ycount + j], Y[j]]
                pt2 = [X[i+1], Z[(i+1)*Ycount + j], Y[j]]
                pt3 = [X[i], Z[i*Ycount + j+1], Y[j+1]]
                pt4 = [X[i+1], Z[(i+1)*Ycount + j+1], Y[j+1]]
                
                der1 = pt2 - pt1
                der2 = pt3 - pt1
                norm = -simd_normalize(cross(der1, der2))
                vertices.append(Vertex3D(position: pt1, color: [red, green, blue, alpha], normal: norm))
                indicies.append(uint32(4 * run))
                
                vertices.append(Vertex3D(position: pt2, color: [red, green, blue, alpha], normal: norm))
                indicies.append(uint32((4 * run) + 1))
                
                vertices.append(Vertex3D(position: pt3, color: [red, green, blue, alpha], normal: norm))
                indicies.append(uint32((4 * run) + 2))
                
                indicies.append(uint32((4 * run) + 2))
                indicies.append(uint32((4 * run) + 1))
                
                
                vertices.append(Vertex3D(position: pt4, color: [red, green, blue, alpha], normal: norm))
                indicies.append(uint32((4 * run) + 3))
                run += 1
            }
        }
        
        super.init(vertices: vertices, indicies: indicies)
    }
    
}

extension Color {
    func toRGBA() -> (red: Float, green: Float, blue: Float, alpha: Float)? {
        #if canImport(UIKit)
        let uiColor = UIColor(self)
        #elseif canImport(AppKit)
        let nsColor = NSColor(self)
        guard let rgbColor = nsColor.usingColorSpace(.deviceRGB) else { return nil }
        #endif

        var red: CGFloat = 0
        var green: CGFloat = 0
        var blue: CGFloat = 0
        var alpha: CGFloat = 0

        #if canImport(UIKit)
        uiColor.getRed(&red, green: &green, blue: &blue, alpha: &alpha)
        #elseif canImport(AppKit)
        rgbColor.getRed(&red, green: &green, blue: &blue, alpha: &alpha)
        #endif

        return (Float(red), Float(green), Float(blue), Float(alpha))
    }
}


func integrate(_ function: (Float) -> Float, from: Float, to: Float) -> Float {
    let dx: Float = 1/1000
    var result: Float = 0
    for x in NumpyArrange(from, to, Int(floor((to - from) / dx))) {
        result += function(x) * dx
    }
    return result
}

func FourierTransform(_ data: [Float], _ time: [Float], freq: Float) -> Float {
    var result: Float = 0
    for index in 1..<data.count {
        result += data[index] * sin(2 * .pi * freq * time[index]) * (time[index] - time[index-1])
    }
    return result
}

