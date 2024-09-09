//
//  Model.swift
//  Fusion3D
//
//  Created by Aditya Dudeja on 09/09/24.
//

import Foundation
import simd
import MetalKit
import Combine

class ViewModel: ObservableObject {
    @Published var Objects: [Shape3D] = []
    @Published var Cameras: Camera
    @Published var metalDevice: MTLDevice
    var allocator: MTKMeshBufferAllocator? = nil
    @Published var currentIDs = Set<UUID>() {
        didSet {
            setSelectedItem(from: currentIDs.first)
        }
    }
    @Published var selectedItemIndex: Int = 0
    
    init() {
        self.Objects = []
        let defCam = Camera()
        self.Cameras = defCam
        self.metalDevice = MTLCreateSystemDefaultDevice()!
        
        self.allocator = MTKMeshBufferAllocator(device: metalDevice)
        
        let Cube = BuildCube(side: 0.5)
        self.Objects.append(Cube)
        
        let quad = BuildQuad()
        self.Objects.append(quad)
        
        if let firstObject = Objects.first {
            currentIDs.insert(firstObject.id)
        }
        
        
    }
    
    func setSelectedItem(from selectionID: UUID?) {
        if let firstItemID = selectionID {
            if let foundShape = Objects.firstIndex(where: { $0.id == firstItemID }) {
                selectedItemIndex = foundShape
            }
        }
    }
    
    func AddShapes(shape: Geometry) {
        if shape == .cube {
            let Cube = BuildCube(side: 0.5)
            self.Objects.append(Cube)
        }
        
        if shape == .quad {
            let quad = BuildQuad()
            self.Objects.append(quad)
        }
    }
    
    func AddModels(meshURL: URL) {
        if let alloc = allocator {
            let Model = ObjMesh(device: self.metalDevice, allocator: alloc, filename: "Working Pipe")
            let shape = Shape3D(vetexBuffer: Model.metalMesh.vertexBuffers[0].buffer, sizeOfIndex: 5, modelType: .OBJ, SubMeshes: Model.metalMesh.submeshes)
            self.Objects.append(shape)
        }
    }
    
    func BuildQuad() -> Shape3D {
        let Verticies = [
            Vertex3D(position: [-1.0, 1.0, 0.0], color: [1.0, 1.0, 0.0], textCoord: [-1.0, 1.0]),
            Vertex3D(position: [1.0, 1.0, 0.0], color: [1.0, 1.0, 1.0], textCoord: [1.0, 1.0]),
            Vertex3D(position: [1.0, -1.0, 0.0], color: [1.0, 0.0, 0.0], textCoord: [1.0, -1.0]),
            Vertex3D(position: [-1.0, -1.0, 0.0], color: [1.0, 1.0, 0.0], textCoord: [-1.0, -1.0])
        ]
        
        let indices: [uint16] = [0, 1, 2, 2, 3, 0]
        
        let vertexBuffer = (metalDevice.makeBuffer(bytes: Verticies, length: Verticies.count * MemoryLayout<Vertex3D>.stride, options: []))!
        let indexBuffer = (metalDevice.makeBuffer(bytes: indices, length: indices.count * MemoryLayout<Int>.stride, options: []))!
        
        return Shape3D(vetexBuffer: vertexBuffer, indexBuffer: indexBuffer, sizeOfIndex: indices.count, shape: .quad)
    }
    
    func BuildParameterizedSurface(uSub: Int, vSub: Int, surface: Surface) -> Shape3D {
        var Verticies: [Vertex3D] = []
        var indices: [UInt16] = []
        
        
        let uArranged = NumpyArrange(surface.uMin, surface.uMax, uSub)
        let vArranged = NumpyArrange(surface.vMin, surface.vMax, vSub)
        
        
        for uValue in uArranged  {
            for vValue in vArranged  {
                Verticies.append(surface.makeSurface(u: uValue, v: vValue))
            }
        }
        
        for i in 0..<(uSub-1) {
            for j in 0..<(vSub) {
                if i % 2 == 0 {
                    indices.append(UInt16((i*(uSub)) + j))
                    indices.append(UInt16(((i+1)*(uSub)) + j))
                }
                else {
                    // To fix the cull mode, Reversed the order
                    indices.append(UInt16(((i+1)*(uSub)) + (vSub - j - 1)))
                    indices.append(UInt16((i*(uSub)) + (vSub - j - 1)))
                    
                }
            }
        }
        
        let vertexBuffer = (metalDevice.makeBuffer(bytes: Verticies, length: Verticies.count * MemoryLayout<Vertex3D>.stride, options: []))!
        let indexBuffer = (metalDevice.makeBuffer(bytes: indices, length: indices.count * MemoryLayout<Int>.stride, options: []))!
        
        return Shape3D(vetexBuffer: vertexBuffer, indexBuffer: indexBuffer, sizeOfIndex: indices.count, primitiveType: .triangleStrip)
        
    }
    
    func BuildCube(side: Float) -> Shape3D {
        let Verticies = [
            //   Positions                              Colour
            Vertex3D(position: [ -side, -side, +side ], color: [0.0, 1.0, 0.0]),
            Vertex3D(position: [ +side, -side, +side ], color: [0.0, 1.0, 0.0]),
            Vertex3D(position: [ +side, +side, +side ], color: [0.0, 1.0, 0.0]),
            Vertex3D(position: [ -side, +side, +side ], color: [0.0, 1.0, 0.0]),

            Vertex3D(position: [ +side, -side, +side ], color: [0.0, 0.0, 1.0]),
            Vertex3D(position: [ +side, -side, -side ], color: [0.0, 0.0, 1.0]),
            Vertex3D(position: [ +side, +side, -side ], color: [0.0, 0.0, 1.0]),
            Vertex3D(position: [ +side, +side, +side ], color: [0.0, 0.0, 1.0]),

            Vertex3D(position: [ +side, -side, -side ], color: [0.0, 1.0, 0.0]),
            Vertex3D(position: [ -side, -side, -side ], color: [0.0, 1.0, 0.0]),
            Vertex3D(position: [ -side, +side, -side ], color: [0.0, 1.0, 0.0]),
            Vertex3D(position: [ +side, +side, -side ], color: [0.0, 1.0, 0.0]),

            Vertex3D(position: [ -side, -side, -side ], color: [0.0, 0.0, 1.0]),
            Vertex3D(position: [ -side, -side, +side ], color: [0.0, 0.0, 1.0]),
            Vertex3D(position: [ -side, +side, +side ], color: [0.0, 0.0, 1.0]),
            Vertex3D(position: [ -side, +side, -side ], color: [0.0, 0.0, 1.0]),

            Vertex3D(position: [ -side, +side, +side ], color: [1.0, 0.0, 0.0]),
            Vertex3D(position: [ +side, +side, +side ], color: [1.0, 0.0, 0.0]),
            Vertex3D(position: [ +side, +side, -side ], color: [1.0, 0.0, 0.0]),
            Vertex3D(position: [ -side, +side, -side ], color: [1.0, 0.0, 0.0]),

            Vertex3D(position: [ -side, -side, -side ], color: [1.0, 1.0, 0.0]),
            Vertex3D(position: [ +side, -side, -side ], color: [1.0, 0.0, 0.0]),
            Vertex3D(position: [ +side, -side, +side ], color: [1.0, 0.0, 0.0]),
            Vertex3D(position: [ -side, -side, +side ], color: [1.0, 0.0, 0.0])
        ]
        
        let indices: [uint16] = [ 
                                  0,  1,  2,  2,  3,  0, /* front */
                                  4,  5,  6,  6,  7,  4, /* right */
                                  8,  9, 10, 10, 11,  8, /* back */
                                  12, 13, 14, 14, 15, 12, /* left */
                                  16, 17, 18, 18, 19, 16, /* top */
                                  20, 21, 22, 22, 23, 20, /* bottom */
                                ]
        
        let vertexBuffer = (metalDevice.makeBuffer(bytes: Verticies, length: Verticies.count * MemoryLayout<Vertex3D>.stride, options: []))!
        let indexBuffer = (metalDevice.makeBuffer(bytes: indices, length: indices.count * MemoryLayout<Int>.stride, options: []))!
        
        return Shape3D(vetexBuffer: vertexBuffer, indexBuffer: indexBuffer, sizeOfIndex: indices.count)
    }
}


//class Camera {
//    var gestureMode: GestureMode = .Pan
//    var lastGestureMode: GestureMode = .Pan
//    private var cancellables = Set<AnyCancellable>()
//    private let dragPublisher = PassthroughSubject<CGPoint, Never>()
//
////    var OldDragMag: CGSize = CGSize(width: 0, height: 0)
//    var lastPostition: simd_float3 = [0, 0, -1]
//    @Published var DragMag: CGPoint = .zero {
//        didSet {
//            if gestureMode == .Pan {
////                if lastGestureMode != gestureMode {
////                    OldDragMag = CGSize(width: 0, height: 0)
////                }
//                
//                position = lastPostition + ((Float(DragMag.x)) * right + (Float(DragMag.y)) * up)
//                target = position + simd_normalize(simd_cross(right, up))
//                
////                position = [Float(OldDragMag.width) + Float(DragMag.width), Float(OldDragMag.height) + Float(DragMag.height), -1]
////                target = [Float(OldDragMag.width) + Float(DragMag.width), Float(OldDragMag.height) + Float(DragMag.height), 0]
////                forward = simd_normalize(target - position)
////                right = simd_normalize( simd_cross(up, forward) )
////                up = simd_normalize(simd_cross(forward, right))
//                lastGestureMode = gestureMode
//            }
//            if gestureMode == .Orbit {
////                if lastGestureMode != gestureMode {
////                    OldDragMag = CGSize(width: 0, height: 0)
////                }
//                position = lastPostition
//                let transform = RotateY(Angle: -5.0 * (Float(DragMag.x))) * RotateX(Angle: -5.0 * (Float(DragMag.y))) * simd_float4(position, 1)
//                
//                position = simd_float3(x: transform.x, y: transform.y, z: transform.z)
////                print(position)
////                target = [0,0,0]
////                target = [Float(OldDragMag.width) + Float(DragMag.width), Float(OldDragMag.height) + Float(DragMag.height), 0]
//                forward = simd_normalize(target - position)
//                right = simd_normalize( simd_cross(up, forward) )
//                up = simd_normalize(simd_cross(forward, right))
//                lastGestureMode = gestureMode
//            }
//        }
//    }
//    init() {
//        dragPublisher
//            .throttle(for: .milliseconds(16), scheduler: RunLoop.main, latest: true)
//            .assign(to: &$DragMag)
//    }
//    
//    func updateDrag(value: CGPoint) {
//        dragPublisher.send(value)
//    }
//    
//    var target: simd_float3 = [0.0, 0.0, 0.0]
////    {
////        didSet {
////            forward = simd_normalize(target - position)
////            right = simd_normalize( simd_cross(up, forward) )
////            up = simd_normalize(simd_cross(forward, right))
////        }
////    }
////    var oldPosition: simd_float3 = [0.0, 0.0, 0.0]
//    var position: simd_float3 = [0.0, 0.0, 0.0]
////    {
////        didSet {
////            
//////            forward = simd_normalize(target - position)
//////            print(position)
//////            right = simd_normalize( simd_cross(up, forward) )
//////            up = simd_normalize(simd_cross(forward, right))
////        }
////    }
//    var eulers: simd_float3 = [0.0, 0.0, 0.0]
//    
//    var forward: simd_float3 = [0.0, 0.0, 1.0]
//    var right: simd_float3 = [1.0, 0.0, 0.0]
//    
//    var up: simd_float3 = [0.0, 1.0, 0.0]
//    
//    var zNear: Float = 0.1
//    var zFar: Float = 10
//    
//    var fov: Float = 90
//    
//    func lookAt() -> simd_float4x4 {
////        print(forward, right, up
//        let row0: simd_float4 = [right.x,   right.y,   right.z,   simd_dot(position, right)]
//        let row1: simd_float4 = [up.x,      up.y,      up.z,      simd_dot(position, up)]
//        let row2: simd_float4 = [forward.x, forward.y, forward.z, -simd_dot(position, forward)]
//        let row3: simd_float4 = [0,         0,         0,          1         ]
//        return simd_matrix_from_rows(row0, row1, row2, row3);
//    }
//    
//    func createPerspective(aspectRatio: Float) -> simd_float4x4 {
//        let b = zNear * tan(fov * 0.5)
//        let r = aspectRatio * b
//        
//        let row0: simd_float4 = [right.x,   right.y,   right.z,   -position.x]
//        let row1: simd_float4 = [up.x,      up.y,      up.z,      -position.z]
//        let row2: simd_float4 = [forward.x, forward.y, forward.z, -position.z]
//        let row3: simd_float4 = [0,         0,         0,          1         ]
//        return simd_matrix(row0, row1, row2, row3);
//    }
//}




func NumpyArrange(_ lowerLimit: Float, _ upperLimit: Float, _ iterations: Int) -> [Float] {
    let CD = (upperLimit - lowerLimit) / Float(iterations - 1)
    var ArrangedArray: [Float] = []
    for i in 1..<iterations+1 {
        ArrangedArray.append(lowerLimit + (CD * Float(i-1)))
    }
    return ArrangedArray
}

enum Geometry: String, CaseIterable {
    case cube = "Cube"
    case sphere = "Sphere"
    case donut = "Donut"
    case quad = "Quadrilateral"
}

enum GestureMode: String, CaseIterable {
    case Orbit = "Orbit"
    case Pan = "Pan"
    case Zoom = "Zoom"
}



