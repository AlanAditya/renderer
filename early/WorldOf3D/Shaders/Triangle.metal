//
//  Triangle.metal
//  WorldOf3D
//
//  Created by Aditya Dudeja on 14/06/24.
//

#include <metal_stdlib>
using namespace metal;

constant float4 positions[] = {
    float4(-0.75, -0.75, 0.0, 1.0),
    float4(0.75, -0.75, 0.0, 1.0),
    float4(0.0, 0.75, 0.0, 1.0)
};

constant half3 colours[] = {
    half3(1.0, 0.0, 0.0),
    half3(0.0, 1.0, 0.0),
    half3(0.0, 0.0, 1.0)
};

struct VertexPayload {
    float4 position [[ position ]];
    half3 colour;
};



VertexPayload vertex vertexMain(uint vertexID [[vertex_id]]) {
    VertexPayload payload;
    payload.position = positions[vertexID];
    payload.colour = colours[vertexID];
    return payload;
}

half4 fragment fragmentMain(VertexPayload frag [[ stage_in ]]) {
    return half4(frag.colour, 1);
}
