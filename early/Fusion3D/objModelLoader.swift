//
//  objModelLoader.swift
//  Fusion3D
//
//  Created by Aditya Dudeja on 14/09/24.
//

import Foundation
import MetalKit
import ModelIO

class ObjMesh {
    let modelIOMesh: MDLMesh
    let metalMesh: MTKMesh
    
    init(device: MTLDevice, allocator: MTKMeshBufferAllocator, filename: String) {
        guard let meshURL = Bundle.main.url(forResource: filename, withExtension: "obj") else { fatalError() }
        
        let VertexDescriptor = MTLVertexDescriptor()
        var offset: Int = 0
        
        VertexDescriptor.attributes[0].format = .float3
        VertexDescriptor.attributes[0].offset = offset
        VertexDescriptor.attributes[0].bufferIndex = 0
        
        offset += MemoryLayout<SIMD3<Float>>.stride
        
        // colour
        VertexDescriptor.attributes[1].format = .float3
        VertexDescriptor.attributes[1].bufferIndex = 0
        VertexDescriptor.attributes[1].offset = MemoryLayout<Vertex3D>.offset(of: \.color)!
        
        // texture coord
        VertexDescriptor.attributes[2].format = .float3
        VertexDescriptor.attributes[2].bufferIndex = 0
        VertexDescriptor.attributes[2].offset = MemoryLayout<Vertex3D>.offset(of: \.textCoord)!
        
        VertexDescriptor.layouts[0].stride = MemoryLayout<Vertex3D>.stride
        
//        VertexDescriptor.layouts[0].stride = offset
        
        let MeshDescriptor = MTKModelIOVertexDescriptorFromMetal(VertexDescriptor)
        (MeshDescriptor.attributes[0] as! MDLVertexAttribute).name = MDLVertexAttributePosition
        (MeshDescriptor.attributes[1] as! MDLVertexAttribute).name = MDLVertexAttributeColor
        (MeshDescriptor.attributes[2] as! MDLVertexAttribute).name = MDLVertexAttributeTextureCoordinate
        
        let asset = MDLAsset(url: meshURL, vertexDescriptor: MeshDescriptor, bufferAllocator: allocator)
        
        modelIOMesh = asset.childObjects(of: MDLMesh.self).first as! MDLMesh
        
        do { metalMesh = try MTKMesh(mesh: modelIOMesh, device: device) } catch { fatalError() }
    }
    
    init(device: MTLDevice, allocator: MTKMeshBufferAllocator, meshURL: URL) {
        
        let VertexDescriptor = MTLVertexDescriptor()
        var offset: Int = 0
        
        VertexDescriptor.attributes[0].format = .float3
        VertexDescriptor.attributes[0].offset = offset
        VertexDescriptor.attributes[0].bufferIndex = 0
        
//        VertexDescriptor.attributes[1].format = .float3
//        VertexDescriptor.attributes[1].offset = offset
//        VertexDescriptor.attributes[1].bufferIndex = 0
        
        offset += MemoryLayout<SIMD3<Float>>.stride
        VertexDescriptor.layouts[0].stride = offset
        
        let MeshDescriptor = MTKModelIOVertexDescriptorFromMetal(VertexDescriptor)
        (MeshDescriptor.attributes[0] as! MDLVertexAttribute).name = MDLVertexAttributePosition
        
        let asset = MDLAsset(url: meshURL, vertexDescriptor: MeshDescriptor, bufferAllocator: allocator)
        
        modelIOMesh = asset.childObjects(of: MDLMesh.self).first as! MDLMesh
        
        do { metalMesh = try MTKMesh(mesh: modelIOMesh, device: device) } catch { fatalError() }
    }
}
