#pragma once
#include <cstdint>

// Plain C++ only: no Metal, no Objective-C. The backend (renderer/metal/) translates these.
// Everything lives in `render` so it never collides with the old SOPs (Material, Mesh, DepthBias...).
namespace render {

enum class Stage : uint8_t { Vertex, Fragment };

enum class Primitive : uint8_t { Points, Lines, LineStrip, Triangles, TriangleStrip };

enum class Blend : uint8_t {
    Opaque,          // no blending
    Alpha,           // src * a + dst * (1 - a)
    Premultiplied,   // src + dst * (1 - a)
    Additive,        // src * a + dst
    Multiply,        // src * dst
};

enum class Cull : uint8_t { None, Back, Front };

// Only the formats we use; add as needed.
enum class PixelFormat : uint8_t {
    Invalid,
    BGRA8Unorm,
    BGRA8Unorm_sRGB,   // the drawable
    RGBA16Float,       // HDR targets (bloom)
    R32Float,
    Depth32Float,
};

struct DepthBias {
    float bias = 0.0f;
    float slope_scale = 0.0f;
    float clamp = 0.0f;
};


}  // namespace render
