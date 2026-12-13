#pragma once
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <dispatch/dispatch.h>
#include <simd/simd.h>
#include "../matrix/matrix.h"
#include "GeoNode.cpp"

// --- Plot axes and ticks ------------------------------------------------------------------------
// The axis owns where ticks go; grids and labels both read ticks(axis), so they always agree.
// Panes that share an axis (XY and ZX both show x) get the same GridAxis and so the same lines.

struct GridAxis {
    double lo = 0.0, hi = 1.0;   // the range shown, in plot units
    double cell = 1.0;           // base of the step ladder: steps are cell * {1, 2, 5} * 10^k
    int max_ticks = 8;           // at most this many intervals between major lines

    bool operator==(const GridAxis& o) const {
        return lo == o.lo && hi == o.hi && cell == o.cell && max_ticks == o.max_ticks;
    }
    bool operator!=(const GridAxis& o) const { return !(*this == o); }

    // Where a plot-unit value sits along the axis: 0 at lo, 1 at hi.
    double fraction(double v) const { return (v - lo) / (hi - lo); }
};

// Major tick i is at (k0 + i) * step: multiples of step, so values stay exact (no drift from adding).
// Minors are the same at minor_step, including the ones under a major (minor_on_major says which).
struct Ticks {
    double step = 0.0;
    long long k0 = 0;
    int count = 0;

    double minor_step = 0.0;
    long long minor_k0 = 0;
    int minor_count = 0;
    int minor_div = 5;           // minors per major interval: 4 when the step is a 2, else 5

    double value(int i) const { return (double)(k0 + i) * step; }
    double minor_value(int j) const { return (double)(minor_k0 + j) * minor_step; }
    bool minor_on_major(int j) const {
        long long r = (minor_k0 + j) % minor_div;
        return r == 0;           // works for negative indices too: -10 % 5 == 0
    }
};

// Smallest step of the form cell * {1, 2, 5} * 10^k that splits [lo, hi] into at most max_ticks
// intervals. `mantissa` (optional) gets the 1, 2 or 5 it picked. 0 for an empty or invalid range.
inline double nice_step(double lo, double hi, double cell = 1.0, int max_ticks = 8, int* mantissa = nullptr) {
    const double range = hi - lo;
    if (!(range > 0.0) || !std::isfinite(range) || !(cell > 0.0) || max_ticks < 1) return 0.0;
    const double raw = range / max_ticks / cell;               // in cells
    double e = std::pow(10.0, std::floor(std::log10(raw)));
    const double m = raw / e;                                  // in [1, 10)
    int pick;
    if (m <= 1.0 + 1e-9) pick = 1;
    else if (m <= 2.0 + 1e-9) pick = 2;
    else if (m <= 5.0 + 1e-9) pick = 5;
    else { pick = 1; e *= 10.0; }
    if (mantissa) *mantissa = pick;
    return pick * e * cell;
}

// The multiples of `step` inside [lo, hi]: the first one's index and how many.
inline void multiples_in(double lo, double hi, double step, long long& k0, int& count, int cap) {
    const double eps = 1e-9;                                   // a tick landing on lo/hi stays in
    k0 = (long long)std::ceil(lo / step - eps);
    const double n = std::floor(hi / step + eps) - (double)k0 + 1.0;
    count = (int)std::clamp(n, 0.0, (double)cap);
}

inline Ticks ticks(const GridAxis& a) {
    Ticks t;
    int mantissa = 1;
    t.step = nice_step(a.lo, a.hi, a.cell, a.max_ticks, &mantissa);
    if (t.step <= 0.0) return t;
    multiples_in(a.lo, a.hi, t.step, t.k0, t.count, 1024);
    t.minor_div = mantissa == 2 ? 4 : 5;                       // step 2 -> minors every 0.5, not 0.4
    t.minor_step = t.step / t.minor_div;
    multiples_in(a.lo, a.hi, t.minor_step, t.minor_k0, t.minor_count, 1024 * 5);
    return t;
}

// --- Pane grid ----------------------------------------------------------------------------------
// Grid lines for one pane of a plot, drawn in its own unit square: local x (u) and y (v) in [0, 1],
// z = 0. It knows nothing about the world or the camera: give it the two axes the pane shows and
// it puts a vertical line at each u tick and a horizontal line at each v tick. The parent's
// transform lays the square onto a face of the box and the box onto the world.
//
//   v
//   1 ┌──┬─────┬──┐
//     ├──┼─────┼──┤   <- v tick (horizontal)
//   0 └──┴─────┴──┘
//     0           1  u
//        ^     ^ u ticks (vertical)
//
// Edge pipeline (6): constant on-screen width whatever the parent's scale, no clipping needed
// (every line is inside the square by construction). Majors and minors are two nodes because
// line_width is per node. update() / set_style() can be called from any thread (main-queue swap).
class PaneGridController {
public:
    GeoNodeImpl node;    // root: make it a child of the pane, or set its transform
    GeoNodeImpl major;
    GeoNodeImpl minor;

    PaneGridController(std::string name = "PaneGrid",
                       simd_float4 major_rgba = {0.62f, 0.68f, 0.74f, 0.55f},
                       simd_float4 minor_rgba = {0.62f, 0.68f, 0.74f, 0.18f},
                       float major_width = 0.0005f, float minor_width = 0.00025f) {
        node = GeoNode::create(name);
        major = GeoNode::create(name + " major");
        minor = GeoNode::create(name + " minor");
        auto style = [](const GeoNodeImpl& n, simd_float4 rgba, float width) {
            n->material.pipeline_state = 6;
            n->material.colors = rgba_matrix(rgba);
            n->material.line_width = width;   // edge shader: half-width = line_width * camera distance
            n->draggable = false;
        };
        style(major, major_rgba, major_width);
        style(minor, minor_rgba, minor_width);
        node->draggable = false;
        node->add_child(major);
        node->add_child(minor);
    }

    // u: the axis across the square (vertical lines), v: the axis up it (horizontal lines).
    // Nothing is rebuilt when both are the same as last time.
    void update(const GridAxis& u, const GridAxis& v) {
        if (has_last_ && u == last_u_ && v == last_v_) return;
        has_last_ = true;
        last_u_ = u;
        last_v_ = v;

        const Ticks tu = ticks(u), tv = ticks(v);
        std::vector<float> major_u, major_v, minor_u, minor_v;
        for (int i = 0; i < tu.count; ++i) push_fraction(major_u, u.fraction(tu.value(i)));
        for (int i = 0; i < tv.count; ++i) push_fraction(major_v, v.fraction(tv.value(i)));
        for (int j = 0; j < tu.minor_count; ++j)
            if (!tu.minor_on_major(j)) push_fraction(minor_u, u.fraction(tu.minor_value(j)));
        for (int j = 0; j < tv.minor_count; ++j)
            if (!tv.minor_on_major(j)) push_fraction(minor_v, v.fraction(tv.minor_value(j)));

        swap_in(major, build(major_u, major_v));
        swap_in(minor, build(minor_u, minor_v));
    }

    // Colours and widths of both line sets (widths: half-width = width * camera distance).
    void set_style(simd_float4 major_rgba, simd_float4 minor_rgba, float major_width, float minor_width) {
        GeoNodeImpl ma = major, mi = minor;
        matrix ca = rgba_matrix(major_rgba), ci = rgba_matrix(minor_rgba);
        dispatch_async(dispatch_get_main_queue(), ^{
            ma->material.colors = ca;
            ma->material.line_width = major_width;
            mi->material.colors = ci;
            mi->material.line_width = minor_width;
        });
    }

    // Hides it (the Viewer skips nodes with an empty mesh); the next update() redraws it.
    void clear() {
        has_last_ = false;
        swap_in(major, Lines{});
        swap_in(minor, Lines{});
    }

private:
    struct Lines {
        matrix vertices = matrix(0, 0, dtype::Float);
        matrix edges = matrix(0, 0, dtype::UInt32);
    };

    GridAxis last_u_, last_v_;
    bool has_last_ = false;

    static matrix rgba_matrix(simd_float4 c) {
        return matrix::of<float>({c.x, c.y, c.z, c.w}).reshape(1, 4);
    }

    // Keeps fractions inside the square; ones a hair outside (rounding at lo / hi) snap onto the edge.
    static void push_fraction(std::vector<float>& out, double f) {
        const double eps = 1e-6;
        if (!std::isfinite(f) || f < -eps || f > 1.0 + eps) return;
        out.push_back((float)std::clamp(f, 0.0, 1.0));
    }

    // Two vertices and one edge per line: vertical at each u, horizontal at each v.
    static Lines build(const std::vector<float>& us, const std::vector<float>& vs) {
        Lines l;
        const size_t n = us.size() + vs.size();
        if (n == 0) return l;
        l.vertices = matrix::withShape({(size_m)(2 * n), 3}, dtype::Float);
        l.edges = matrix::withShape({(size_m)n, 2}, dtype::UInt32);
        l.vertices.begin_refcount();
        l.edges.begin_refcount();
        float* p = static_cast<float*>(l.vertices.buffer);
        uint32_t* e = static_cast<uint32_t*>(l.edges.buffer);
        auto put = [&](float x0, float y0, float x1, float y1) {
            *p++ = x0; *p++ = y0; *p++ = 0.0f;
            *p++ = x1; *p++ = y1; *p++ = 0.0f;
            const uint32_t k = (uint32_t)(e - static_cast<uint32_t*>(l.edges.buffer));   // = 2 * line index
            *e++ = k;
            *e++ = k + 1;
        };
        for (float u : us) put(u, 0.0f, u, 1.0f);
        for (float v : vs) put(0.0f, v, 1.0f, v);
        return l;
    }

    static void swap_in(const GeoNodeImpl& n, Lines l) {
        GeoNodeImpl nd = n;
        matrix verts = l.vertices, edges = l.edges;
        dispatch_async(dispatch_get_main_queue(), ^{
            nd->mesh.vert_position = verts;
            nd->topology.edges = edges;
        });
    }
};
