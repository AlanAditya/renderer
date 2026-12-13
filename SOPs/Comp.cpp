#pragma once
// Compositions: layers of controllers animated by Curves over a timeline.
//
//   Comp comp(viewer, 60, 8.0);
//   auto& ball = comp.layer(SphereController("ball"), 0.0, 3.6);        // in, out (seconds)
//   ball.pos.y = {{0.0, 1.6f}, {1.4, 0.18f, Ease::OutBounce}};
//   auto& logo = comp.layer(QuadController("logo"), 3.0);
//   logo.scale = Curve3::uniform({{0.0, 0.0f}, {0.6, 1.0f, Ease::OutBack}});   // local time: 0 = its in-point
//   comp.play(window);                                                  // or comp.frame(t) yourself
//
// comp.frame(t) is a pure function of t: seek, scrub or export any frame in any order.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "Keys_and_Curves.cpp"
#include "Viewer.cpp"

// A [1, 4, 4] refcounted matrix holding m. A fresh buffer each time, so swapping it into a node never
// writes into memory an in-flight frame might still be reading (Viewer::frame_refs keeps the old one).
inline matrix transform_of(simd_float4x4 m) {
    matrix out = matrix::withShape({1, 4, 4}, dtype::Float);
    out.begin_refcount();
    out.SIMD_MAT(0) = m;
    return out;
}

// Three independent curves (After Effects' "separate dimensions"): a bounce animates y alone, a roll x alone.
struct Curve3 {
    Curve<float> x{{0.0, 0.0f}}, y{{0.0, 0.0f}}, z{{0.0, 0.0f}};

    simd_float3 operator()(double t) const { return simd_make_float3(x(t), y(t), z(t)); }
    double end() const { return std::max({x.end(), y.end(), z.end()}); }

    // The same curve on all three axes, e.g. a uniform scale.
    static Curve3 uniform(const Curve<float>& c) { Curve3 r; r.x = r.y = r.z = c; return r; }
    static Curve3 constant(simd_float3 v) {
        Curve3 r;
        r.x = Curve<float>{{0.0, v.x}};
        r.y = Curve<float>{{0.0, v.y}};
        r.z = Curve<float>{{0.0, v.z}};
        return r;
    }
};

// What every layer has, whatever its content. Comp only sees this.
class LayerBase {
public:
    std::string name;
    double in = 0.0, out = INFINITY;          // when it exists on the timeline (seconds)
    Curve3 pos;                               // position
    Curve3 rotation;                          // degrees about x, y, z (applied z, then y, then x)
    Curve3 scale = Curve3::constant(simd_make_float3(1.0f, 1.0f, 1.0f));
    Curve<float> opacity{{0.0, 1.0f}};        // multiplies the alpha of the node's colours
    LayerBase* parent = nullptr;              // follows the parent's transform (at the parent's own local time)

    virtual ~LayerBase() = default;
    virtual GeoNodeImpl node() const = 0;

    // The layer's own transform at timeline time t: parent's * T * Rz * Ry * Rx * S.
    simd_float4x4 transform(double t) const {
        const double lt = t - in;
        simd_float3 r = rotation(lt);
        simd_float4x4 local = Translation(pos(lt)) * RotationZ(r.z) * RotationY(r.y) * RotationX(r.x) * Scale(scale(lt));
        return parent ? simd_mul(parent->transform(t), local) : local;
    }

    // Past every key (its own and its parents') and no on_frame: nothing about it can change any more.
    bool settled(double t) const {
        if (has_on_frame()) return false;
        const double lt = t - in;
        const double last = std::max({pos.end(), rotation.end(), scale.end(), opacity.end()});
        return lt >= last && (!parent || parent->settled(t));
    }

    // Called by Comp with timeline time t.
    void frame(double t) {
        GeoNodeImpl n = node();
        const bool on = t >= in && t < out;
        n->visible = on;
        if (!on) { applied_final_ = false; return; }   // hidden: no work at all

        const bool done = settled(t);
        if (done && applied_final_) return;             // settled and already showing its final state

        n->set_local_transform(transform_of(transform(t)));
        apply_opacity(n, opacity(t - in));
        run_on_frame(t - in);
        applied_final_ = done;
    }

protected:
    virtual void run_on_frame(double lt) {}
    virtual bool has_on_frame() const { return false; }

private:
    bool applied_final_ = false;
    matrix base_colours_;                     // the content's own colours, before opacity
    const void* written_colours_ = nullptr;   // buffer of the colours we last wrote (to spot the content changing them)
    float applied_opacity_ = 1.0f;

    // Scales the colours' alpha by `o`. Rewrites them only when the opacity changes; if the content swapped
    // its colours since we last wrote them (e.g. a controller update()), those become the new base.
    void apply_opacity(GeoNodeImpl& n, float o) {
        matrix& colours = n->material.colors;
        const bool content_changed = colours.buffer != written_colours_;
        if (content_changed) {
            base_colours_ = colours;
            applied_opacity_ = 1.0f;
        }
        if (o == applied_opacity_ && !(content_changed && o != 1.0f)) return;
        if (base_colours_.total_size == 0 || base_colours_.total_size % 4 != 0 || base_colours_.type != dtype::Float) return;
        if (base_colours_.flags & NON_CONTIGUOUS_FLAG) base_colours_ = base_colours_.astype(dtype::Float, true);
        base_colours_.eval();
        const size_m* sh = base_colours_.shape();
        matrix out;
        switch (base_colours_.dims) {   // Material's colour shapes: [4], [V, 4], [I, V, 4]
            case 1: out = matrix::withShape({sh[0]}, dtype::Float); break;
            case 2: out = matrix::withShape({sh[0], sh[1]}, dtype::Float); break;
            case 3: out = matrix::withShape({sh[0], sh[1], sh[2]}, dtype::Float); break;
            default: return;
        }
        out.begin_refcount();
        const float* src = static_cast<const float*>(base_colours_.buffer);
        float* dst = static_cast<float*>(out.buffer);
        for (size_t i = 0; i < base_colours_.total_size; i += 4) {
            dst[i] = src[i], dst[i + 1] = src[i + 1], dst[i + 2] = src[i + 2], dst[i + 3] = src[i + 3] * o;
        }
        colours = out;
        written_colours_ = colours.buffer;
        applied_opacity_ = o;
    }
};

// A layer wrapping a specific controller, so you get the real controller back: layer.content.update(...).
template <class Controller>
class Layer : public LayerBase {
public:
    Controller content;
    std::function<void(double lt, Controller&)> on_frame;   // optional: anything curves can't express

    explicit Layer(Controller c) : content(std::move(c)) {}
    GeoNodeImpl node() const override { return content.node; }

protected:
    void run_on_frame(double lt) override { if (on_frame) on_frame(lt, content); }
    bool has_on_frame() const override { return bool(on_frame); }
};

// An animated light. Exists between in and out like a layer; its curves run on local time (t - in).
// With a parent, a point light's position (and a directional light's direction) follow the parent layer.
class LightLayer {
public:
    std::string name;
    double in = 0.0, out = INFINITY;
    Light::Type type = Light::Type::Directional;
    Curve3 position;                                                  // point
    Curve3 direction = Curve3::constant(simd_make_float3(0.5f, -0.8f, 0.6f));   // directional: the way it travels
    Curve3 color = Curve3::constant(simd_make_float3(1.0f, 1.0f, 1.0f));
    Curve<float> intensity{{0.0, 1.0f}};
    Curve<float> range{{0.0, 2.0f}};
    bool casts_shadows = false;   // directional: gets the shadow map (see Viewer::prepare)
    LayerBase* parent = nullptr;

    bool active(double t) const { return t >= in && t < out; }

    // The light at timeline time t.
    Light at(double t) const {
        const double lt = t - in;
        Light l;
        l.type = type;
        l.position = position(lt);
        l.direction = direction(lt);
        l.color = color(lt);
        l.intensity = intensity(lt);
        l.range = range(lt);
        l.casts_shadows = casts_shadows;
        if (parent) {
            simd_float4x4 m = parent->transform(t);
            l.position = simd_mul(m, simd_make_float4(l.position, 1.0f)).xyz;
            l.direction = simd_mul(m, simd_make_float4(l.direction, 0.0f)).xyz;
        }
        return l;
    }
};

class Comp {
public:
    double fps, duration;

    // Lights that are always on under the animated ones. Starts as the viewer's own lights.
    std::vector<Light> base_lights;

    Comp(std::shared_ptr<Viewer> target, double fps = 60.0, double duration = 10.0)
        : fps(fps), duration(duration), target_(std::move(target)) {
        base_lights = target_->lights;   // in the body: members initialise in declaration order, and target_ comes after
    }

    // Adds an animated light, starting from `light`'s values, and returns it to set curves on.
    LightLayer& light(const Light& light, double in = 0.0, double out = INFINITY) {
        auto l = std::make_unique<LightLayer>();
        l->in = in;
        l->out = out;
        l->type = light.type;
        l->position = Curve3::constant(light.position);
        l->direction = Curve3::constant(light.direction);
        l->color = Curve3::constant(light.color);
        l->intensity = Curve<float>{{0.0, light.intensity}};
        l->range = Curve<float>{{0.0, light.range}};
        l->casts_shadows = light.casts_shadows;
        LightLayer& ref = *l;
        light_layers_.push_back(std::move(l));
        return ref;
    }

    // Adds the controller's node to the viewer and returns its layer. The reference stays valid.
    template <class Controller>
    Layer<Controller>& layer(Controller content, double in = 0.0, double out = INFINITY) {
        auto l = std::make_unique<Layer<Controller>>(std::move(content));
        l->in = in;
        l->out = out;
        l->name = l->node()->name;
        l->node()->visible = false;           // until the first frame() places it
        target_->nodes.push_back(l->node());
        Layer<Controller>& ref = *l;
        layers_.push_back(std::move(l));
        return ref;
    }

    // Every layer at timeline time t, in the order added (add parents before their children).
    void frame(double t) {
        for (auto& l : layers_) l->frame(t);
        if (!light_layers_.empty()) {   // the viewer's lights: the base ones plus every light active at t
            std::vector<Light> lights = base_lights;
            for (auto& l : light_layers_) if (l->active(t)) lights.push_back(l->at(t));
            target_->lights = std::move(lights);
        }
    }

    // Real time: frame(wall-clock t) until the window closes or a key is pressed; loops over `duration`.
    // Window is anything with is_open() and wait_key(ms) (the standalone Renderer, for one).
    template <class Window>
    void play(Window& w, bool loop = true) {
        const auto start = std::chrono::steady_clock::now();
        while (w.is_open()) {
            double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            frame(loop ? std::fmod(t, duration) : std::min(t, duration));
            if (w.wait_key(1) != -1) break;
        }
    }

private:
    std::shared_ptr<Viewer> target_;
    std::vector<std::unique_ptr<LayerBase>> layers_;   // stable addresses: returned references stay valid
    std::vector<std::unique_ptr<LightLayer>> light_layers_;
};
