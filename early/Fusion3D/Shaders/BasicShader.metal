//
//  BasicShader.metal
//  Fusion3D
//
//  Created by Aditya Dudeja on 09/09/24.
//

#include <metal_stdlib>
using namespace metal;

struct VertexOut {
    float4 position [[position]];
    float4 colour [[attribute(1)]];
    float2 textCoord [[attribute(2)]];
    float3 normal [[attribute(3)]];
};

struct VertexInput {
    float4 position [[attribute(0)]];
    float4 colour [[attribute(1)]];
    float2 textCoord [[attribute(2)]];
    float3 normal [[attribute(3)]];
};

struct InstanceData {
    float4x4 instanceTransform;
};

vertex VertexOut vertexShaderBasic(VertexInput vertexElement [[stage_in]], constant float4x4& transform [[buffer(1)]], constant float4x4& camera [[buffer(2)]]) {
    VertexInput input = vertexElement;
    VertexOut output;
    
//    half3 pos = half3(input.position);
//    output.position = camera * float4(half4x4(transform) * half4(pos, 1.0));
    output.position = camera * transform * input.position;
    float3x3 cam = float3x3(
                            camera.columns[0].xyz, // First column without the 4th element
                            camera.columns[1].xyz, // Second column without the 4th element
                            camera.columns[2].xyz  // Third column without the 4th element
                                             );
    output.normal = ((cam * input.normal));
    output.position.z = output.position.z / 5;
    
    output.colour = input.colour;
    output.textCoord = input.textCoord;
    return output;
}

fragment float4 fragmentShaderBasic(VertexOut input [[stage_in]], texture2d<float> objectTexture [[texture(0)]], constant int& time [[buffer(1)]], constant bool& applyTexture [[buffer(2)]]) {
    constexpr sampler samplerObject;
    
//    simd_float2 source1 = {0.5, -1};
//    float dist1 = length(input.textCoord - source1);
//    float mag1 = sin((dist1 * 20) - (time * 0.1));
//    
//    simd_float2 source2 = {-0.5, -1};
//    float dist2 = length(input.textCoord - source2);
//    float mag2 = sin((dist2 * 20) - (time * 0.1));
//    
//    float magT = 0;
//    int n = 3;
//    simd_float2 source;
//    float mag;
//    float dist;
//    for (int i=1; i <= n; i++) {
//        source = {-1.0 + ((i) * (2 / float(n + 1))), -1};
//        dist = length(input.textCoord - source);
//        mag = sin((dist * 30) - (time * 0.1));
//        magT = magT + mag;
//    }
    
//    magT = magT / float(n-1);
    
//    float redChannel= (magT + 2) / 4;
//    float blueChannel = (magT - 2) / -4;
//    return float4(magT, 0.0, 0.0, 0.5);

//    if (magT > 1) {
//        return float4(1.0, 0, 0, 0.5);
//    } else if (magT < -1) {
//        return float4(0.0, 0.0, 1.0, 0.5);
//    } else {
//        return float4(0.0, 0, 0, 0.5);
//    }
    float3 light = {0, 0, -1000};
    float spectre = (dot(input.normal, -normalize(light - input.position.xyz)));
    float ambientLight = 0.1;
//    if (applyTexture) {
//        return objectTexture.sample(samplerObject, input.textCoord);
//    }
    return (max(spectre, 0.0f) + ambientLight) * input.colour;

}

fragment float4 fragmentShaderTexture(VertexOut input [[stage_in]], texture2d<float> objectTexture [[texture(0)]], constant int& time [[buffer(1)]]) {
    constexpr sampler samplerObject;
    return objectTexture.sample(samplerObject, input.textCoord);
}


vertex VertexOut vertexShaderInstance(VertexInput vertexElement [[stage_in]], constant float4x4& transform [[buffer(1)]], constant float4x4& camera [[buffer(2)]], device const float4x4* instanceData [[buffer(3)]], uint instanceId [[instance_id]] ) {
    
    VertexInput input = vertexElement;
    VertexOut output;
    
//    half3 pos = half3(input.position);
//    output.position = camera * float4(half4x4(transform) * half4(pos, 1.0));
    output.position = camera * transform * instanceData[ instanceId ] * input.position;
    float3x3 cam = float3x3(
                            camera.columns[0].xyz, // First column without the 4th element
                            camera.columns[1].xyz, // Second column without the 4th element
                            camera.columns[2].xyz  // Third column without the 4th element
                                             );
    float3x3 insTrans = float3x3(instanceData[ instanceId ].columns[0].xyz,
                                 instanceData[ instanceId ].columns[1].xyz,
                                 instanceData[ instanceId ].columns[2].xyz
                                 );
    output.normal = ((cam * insTrans * input.normal));
    output.position.z = output.position.z / 5;
    
    output.colour = input.colour;
    output.textCoord = input.textCoord;
    return output;
}
