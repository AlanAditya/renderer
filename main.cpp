// A lit sphere ringed by glowing points, next to a travelling sine.
//   ./example             until the window is closed
//   ./example out.png     one frame, saved
#include "renderer/renderer.h"

int main(int argc, char** argv) {
    auto r = Renderer::init(1240, 720, "renderer");
    auto [scene, graph] = r.subplots<Viewer, GraphViewer>();

    scene->camera->lookAt(simd_make_float3(3.4f, 2.6f, -4.5f), simd_make_float3(0, 0, 0));
    scene->lights = {Light::directional(simd_make_float3(-0.5f, -0.6f, 1.0f), 1.0f)};
    auto ball = scene->add(SphereController("ball"));
    ball.node->material.colors = matrix{1.0f, 0.45f, 0.15f, 1.0f};
    ball.node->material.shading = Shading::Lit;

    matrix angles = matrix::linespace(0.0f, 2.0f * (float)M_PI, 256);
    auto ring_at = [&](float t) {   // [N, 3]: a wavy ring around the sphere, turned by t
        matrix a = angles + t;
        return matrix::stack({matrix::cos(a) * 1.6f, matrix::sin(a * 6.0f) * 0.12f, matrix::sin(a) * 1.6f}, -1);
    };
    matrix glow = matrix{0.2f, 0.6f, 1.0f, 0.8f};
    auto ring = scene->points(ring_at(0.0f), glow, 24.0f);
    ring.node->material.blend = render::Blend::Additive;
    ring.node->material.depth_write = false;

    matrix x = matrix::linespace(0.0f, 4.0f * (float)M_PI, 400);
    auto wave = graph->plot(x, matrix::sin(x), simd_make_float4(1.0f, 0.8f, 0.3f, 1.0f));

    if (argc > 1) return r.save(argv[1]) ? 0 : 1;

    for (float t = 0; r.is_open(); t += 1.0f / 120.0f) {
        @autoreleasepool {
            ring.update(ring_at(t), glow);
            wave.update(x, matrix::sin(x - t * 2.0f));
            r.show();
        }
    }
}
