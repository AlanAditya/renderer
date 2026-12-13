#pragma once
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>
#include <algorithm>
#include "Viewer.cpp"
#include "Controllers.cpp"
#include "PlotterViewer.h"   // get_colormap_inferno
#include "PlotGrid.cpp"
#include "../matrix/matrix.h"
@import Utils;

// Fewest decimals that show `step` exactly (5 -> "10", 0.5 -> "1.5", 0.25 -> "0.75"), no "-0".
inline std::string format_tick(double v, double step) {
    int d = 0;
    while (d < 8 && std::fabs(step * std::pow(10.0, d) - std::round(step * std::pow(10.0, d))) > 1e-6) d++;
    if (std::fabs(v) < step * 1e-6) v = 0.0;
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.*f", d, v);
    return buf;
}

// A 3D plot: a box with three grid panes, edges and tick labels, the 3D counterpart of GraphViewer.
// Three spaces, two transforms:
//
//   data (x, y, z)  --data_node: the limits-->  box [0,1]^3  --box_root: placement-->  world (y up)
//
// The limits (x_axis, y_axis, z_axis) are the one source of truth: panning and zooming change them,
// and data_node's transform, the grids and the labels are all rebuilt from them. The harness never
// moves in box space; only its lines and labels slide as the limits change.
//
// Each pane is a face of the box on the side away from the camera (re-picked every frame, only its
// transform changes) and owns a PaneGridController for the two axes it shows:
//   xy pane: x across, y up        (normal z: floor / ceiling)
//   yz pane: y across, z up        (normal x)
//   zx pane: z across, x up        (normal y)
//
// Input (cursor over a pane; anywhere else falls through to the camera):
//   Scroll / two-finger drag   pans the two axes of the pane under the cursor: the grid follows the fingers
//   Drag (drag_pans)           the same with the mouse, on the pane pressed; off: drag orbits as usual
//   Pinch (Zoom)               zooms the pane's two axes around the value under the cursor
class Plot3DViewer : public Viewer {
public:
    GridAxis x_axis{-1, 1}, y_axis{-1, 1}, z_axis{-1, 1};
    simd_float3 box_size;          // the box in world units: data x, data y, data z (z is drawn up)
    bool auto_fit = true;          // the first plot fits the limits to its data
    bool drag_pans = true;         // left-drag on a pane pans; false: left-drag always orbits
    bool frame_camera = true;      // look at the box from a 3/4 view on the first frame
    std::string x_label = "X", y_label = "Y", z_label = "Z";

    GeoNodeImpl box_root;          // box -> world
    GeoNodeImpl data_node;         // data -> box; plotted controllers are its children
    WireBoxController edges;
    LabelController labels;

    explicit Plot3DViewer(simd_float3 box = simd_make_float3(2.0f, 2.0f, 1.2f))
        : box_size(box),
          edges("box edges", simd_make_float4(0.75f, 0.78f, 0.82f, 1.0f), simd_make_float4(0.75f, 0.78f, 0.82f, 0.0f),
                0.0005f, 0.0005f),
          labels("tick labels") {
        show_grid = false;

        box_root = GeoNode::create("plot box");
        box_root->draggable = false;
        set_transform(box_root, box_to_world());
        nodes.push_back(box_root);

        data_node = GeoNode::create("plot data");
        data_node->draggable = false;
        box_root->add_child(data_node);

        // Each pane's columns are a cyclic swap of the box axes (a real rotation: windings survive).
        const int axes[3][3] = {{0, 1, 2}, {1, 2, 0}, {2, 0, 1}};   // across, up, normal
        const char* names[3] = {"xy", "yz", "zx"};
        for (int i = 0; i < 3; ++i) {
            Pane& p = panes_[i];
            p.a = axes[i][0];
            p.b = axes[i][1];
            p.n = axes[i][2];
            p.node = GeoNode::create(std::string("pane ") + names[i]);
            p.node->draggable = false;
            p.fill = GeoNode::create(std::string("pane fill ") + names[i]);
            p.fill->mesh = MeshPrimitives::quad(1.0f, 1.0f);
            p.fill->material.colors = matrix::of<float>({0.10f, 0.11f, 0.14f, 0.85f}).reshape(1, 4);
            p.fill->material.depth_bias = {true, 4.0f, 4.0f, 0.0f};   // behind its own grid lines
            p.fill->draggable = false;
            p.grid = PaneGridController(std::string("pane grid ") + names[i]);
            box_root->add_child(p.node);
            p.node->add_child(p.fill);
            p.node->add_child(p.grid.node);
            set_transform(p.fill, Translation(simd_make_float3(0.5f, 0.5f, 0.0f)));   // the quad is centred
            place_pane(p, 0);
        }

        box_root->add_child(edges.node);
        matrix centre = matrix::withShape({1, 4, 4}, dtype::Float);   // the edge cube is centred too
        centre.begin_refcount();
        centre.SIMD_MAT(0) = Translation(simd_make_float3(0.5f, 0.5f, 0.5f));
        edges.update(centre);

        box_root->add_child(labels.node);
        apply_limits();
    }

    // --- limits ---------------------------------------------------------------------------------

    void set_limits(GridAxis x, GridAxis y, GridAxis z) {
        x_axis = x;
        y_axis = y;
        z_axis = z;
        auto_fit = false;
        apply_limits();
    }
    void xlim(double lo, double hi) { x_axis.lo = lo; x_axis.hi = hi; auto_fit = false; apply_limits(); }
    void ylim(double lo, double hi) { y_axis.lo = lo; y_axis.hi = hi; auto_fit = false; apply_limits(); }
    void zlim(double lo, double hi) { z_axis.lo = lo; z_axis.hi = hi; auto_fit = false; apply_limits(); }

    // --- plotting: each returns the controller that owns the new node --------------------------

    // A surface over a grid: X, Y, Z all [N, M]. Coloured by Z through the inferno map.
    TriangleMeshController surface(const matrix& X, const matrix& Y, const matrix& Z) {
        matrix x = as_float(X), y = as_float(Y), z = as_float(Z);
        fit(x, y, z);
        matrix grid = matrix::stack({x, y, z}, -1);   // [N, M, 3], plain data order
        matrix indices = MeshPrimitives::triangulate_grid(grid);
        matrix flat_z = z.flatten();
        const float zmin = flat_z.min().at<float>(), zmax = flat_z.max().at<float>();
        matrix t = zmax > zmin ? (flat_z - zmin) / (zmax - zmin) : flat_z * 0.0f;
        matrix colours = get_colormap_inferno(t).pad(0, 1, -1, matrix::scalar(1.0f));

        TriangleMeshController mesh("surface");
        add_data(mesh.node);
        mesh.update(grid.flatten(0, -2), colours, indices);
        return mesh;
    }

    // Points: x, y, z all [N]; colours [4] or [N, 4].
    PointCloudController scatter(const matrix& X, const matrix& Y, const matrix& Z,
                                 matrix colours = matrix::of<float>({1.0f, 1.0f, 1.0f, 1.0f}), float size = 4.0f) {
        matrix x = as_float(X), y = as_float(Y), z = as_float(Z);
        fit(x, y, z);
        PointCloudController cloud("scatter");
        cloud.point_size = size;
        add_data(cloud.node);
        cloud.update(matrix::stack({x, y, z}, -1), colours);
        return cloud;
    }

    // A curve through x, y, z (all [N]).
    LineController plot3(const matrix& X, const matrix& Y, const matrix& Z,
                         simd_float4 colour = simd_make_float4(1, 1, 1, 1), float width = 0.0025f) {
        matrix x = as_float(X), y = as_float(Y), z = as_float(Z);
        fit(x, y, z);
        LineController line("plot3", width);
        line.node->material.colors = matrix::of<float>({colour.x, colour.y, colour.z, colour.w}).reshape(1, 4);
        add_data(line.node);
        line.update(matrix::stack({x, y, z}, -1));
        return line;
    }

    // Any other controller's node, drawn in data units and clipped to the box.
    void add_data(GeoNodeImpl node) {
        simd_float3 lo = simd_make_float3(INFINITY, INFINITY, INFINITY), hi = -lo;
        const simd_float4x4 m = box_to_world();
        for (int c = 0; c < 8; ++c) {
            simd_float3 w = simd_mul(m, simd_make_float4(c & 1, (c >> 1) & 1, (c >> 2) & 1, 1)).xyz;
            lo = simd_min(lo, w);
            hi = simd_max(hi, w);
        }
        const simd_float3 pad = 1e-4f * (hi - lo);   // boundary vertices stay in
        node->material.clip_min = lo - pad;
        node->material.clip_max = hi + pad;
        node->draggable = false;
        data_node->add_child(node);
    }

    // --- per frame -----------------------------------------------------------------------------

    void draw(id<MTLRenderCommandEncoder> cmdEncoder,
              id<MTLDevice> metalDevice,
              id<MTLRenderPipelineState> __strong (&predefinedStates)[9],
              Camera3D* cam,
              int& active_state) override {
        if (frame_camera) {
            frame_camera = false;
            const float d = simd_length(box_size);
            cam->lookAt(simd_make_float3(1.05f, 0.8f, -1.05f) * d, simd_make_float3(0, 0, 0));
        }

        // Each pane goes on the far side of the box from the camera, along its normal.
        const simd_float3 eye = to_box(cam->position, 1.0f);
        bool moved = false;
        for (Pane& p : panes_) moved |= place_pane(p, eye[p.n] > 0.5f ? 0 : 1);
        if (moved || labels_dirty_) rebuild_labels();

        Viewer::draw(cmdEncoder, metalDevice, predefinedStates, cam, active_state);
    }

    // --- input ---------------------------------------------------------------------------------

    bool handle_event(const ViewerEvent& renderer_event) override {
        const ViewerEvent e = in_viewer_space(renderer_event);
        switch (e.type) {
            case MouseEvent::Tap:     // mouse down: a drag that starts on a pane pans that pane
                drag_pane_ = drag_pans ? pane_under(e.ray_origin, e.ray_dir).pane : -1;
                return false;
            case MouseEvent::Hover:
                drag_pane_ = -1;
                return false;
            case MouseEvent::Drag:
                if (drag_pane_ < 0) return false;   // started off the box: orbit
                pan(panes_[drag_pane_], e);
                return true;
            case MouseEvent::Scroll: {
                PaneHit hit = pane_under(e.ray_origin, e.ray_dir);
                if (hit.pane < 0) return false;
                pan(panes_[hit.pane], e);
                return true;
            }
            case MouseEvent::Zoom: {
                PaneHit hit = pane_under(e.ray_origin, e.ray_dir);
                if (hit.pane < 0) return false;
                zoom(panes_[hit.pane], hit.point, 1.0f + e.zoom_magnitude);
                return true;
            }
        }
        return false;
    }

private:
    struct Pane {
        GeoNodeImpl node;          // unit square -> face of the box
        GeoNodeImpl fill;
        PaneGridController grid;
        int a = 0, b = 1, n = 2;   // box axes: across, up, normal
        int side = -1;             // 0 or 1 along n; -1 before the first placement
    };
    struct PaneHit {
        int pane = -1;
        simd_float3 point = {0, 0, 0};   // in box units
    };

    Pane panes_[3];
    int drag_pane_ = -1;
    bool labels_dirty_ = true;

    GridAxis& axis(int i) { return i == 0 ? x_axis : (i == 1 ? y_axis : z_axis); }

    static void set_transform(const GeoNodeImpl& n, simd_float4x4 m) {
        n->local_transform.SIMD_MAT(0) = m;
        n->local_transform.tape->version = ++global_epoch;
    }

    static matrix as_float(const matrix& m) { return m.type == dtype::Float ? m : m.astype(dtype::Float); }

    // Box [0,1]^3 -> world: data x -> world x, data y -> world z, data z -> world y (up), centred.
    simd_float4x4 box_to_world() const {
        const simd_float3 s = box_size;
        return simd_matrix(simd_make_float4(s.x, 0, 0, 0),
                           simd_make_float4(0, 0, s.y, 0),
                           simd_make_float4(0, s.z, 0, 0),
                           simd_make_float4(-0.5f * s.x, -0.5f * s.z, -0.5f * s.y, 1));
    }

    // A world point (w = 1) or direction (w = 0) in box units.
    simd_float3 to_box(simd_float3 v, float w) const {
        return simd_mul(simd_inverse(box_to_world()), simd_make_float4(v, w)).xyz;
    }

    // Data -> box, from the limits.
    simd_float4x4 data_to_box() const {
        const GridAxis* ax[3] = {&x_axis, &y_axis, &z_axis};
        simd_float4x4 m = matrix_identity_float4x4;
        for (int i = 0; i < 3; ++i) {
            const double range = ax[i]->hi - ax[i]->lo;
            m.columns[i][i] = (float)(1.0 / range);
            m.columns[3][i] = (float)(-ax[i]->lo / range);
        }
        return m;
    }

    bool place_pane(Pane& p, int side) {
        if (p.side == side) return false;
        p.side = side;
        auto unit = [](int i) { return simd_make_float4(i == 0 ? 1.0f : 0.0f, i == 1 ? 1.0f : 0.0f, i == 2 ? 1.0f : 0.0f, 0.0f); };
        const simd_float4 n = unit(p.n);
        set_transform(p.node, simd_matrix(unit(p.a), unit(p.b), n, simd_make_float4(n.xyz * (float)side, 1)));
        return true;
    }

    // Widens empty ranges, then pushes the limits into data_node, the grids and (next frame) the labels.
    void apply_limits() {
        for (int i = 0; i < 3; ++i) {
            GridAxis& a = axis(i);
            if (!(a.hi > a.lo)) { a.lo -= 1.0; a.hi += 1.0; }
        }
        set_transform(data_node, data_to_box());
        for (Pane& p : panes_) p.grid.update(axis(p.a), axis(p.b));
        labels_dirty_ = true;
    }

    // The first plot sets the limits to its data's range plus 5% (auto_fit).
    void fit(matrix x, matrix y, matrix z) {
        if (!auto_fit) return;
        auto_fit = false;
        matrix* d[3] = {&x, &y, &z};
        for (int i = 0; i < 3; ++i) {
            double lo = d[i]->min().at<float>(), hi = d[i]->max().at<float>();
            if (hi <= lo) { lo -= 1.0; hi += 1.0; }
            const double m = 0.05 * (hi - lo);
            axis(i).lo = lo - m;
            axis(i).hi = hi + m;
        }
        apply_limits();
    }

    // The pane the ray reaches first (the one drawn under the cursor), or -1.
    PaneHit pane_under(simd_float3 origin, simd_float3 dir) const {
        const simd_float3 o = to_box(origin, 1.0f), d = to_box(dir, 0.0f);
        PaneHit best;
        float best_t = INFINITY;
        for (int i = 0; i < 3; ++i) {
            const Pane& p = panes_[i];
            if (std::fabs(d[p.n]) < 1e-8f) continue;
            const float t = ((float)p.side - o[p.n]) / d[p.n];
            if (t <= 0.0f || t >= best_t) continue;
            const simd_float3 q = o + t * d;
            if (q[p.a] < 0.0f || q[p.a] > 1.0f || q[p.b] < 0.0f || q[p.b] > 1.0f) continue;
            best_t = t;
            best.pane = i;
            best.point = q;
        }
        return best;
    }

    // Where the ray meets the pane's (unbounded) plane, in box units; false if it runs along it.
    bool on_plane(const Pane& p, simd_float3 origin, simd_float3 dir, simd_float3& out) const {
        const simd_float3 o = to_box(origin, 1.0f), d = to_box(dir, 0.0f);
        if (std::fabs(d[p.n]) < 1e-4f) return false;
        out = o + (((float)p.side - o[p.n]) / d[p.n]) * d;
        return true;
    }

    // Grab-and-slide: the point under the cursor on the pane stays under the cursor, so the limits of
    // the pane's two axes move the other way by the cursor's travel (in box units, times the range).
    void pan(const Pane& p, const ViewerEvent& e) {
        simd_float3 from, to;
        if (!on_plane(p, e.prev_ray_origin, e.prev_ray_dir, from) || !on_plane(p, e.ray_origin, e.ray_dir, to)) return;
        const simd_float3 limit = simd_make_float3(0.5f, 0.5f, 0.5f);    // grazing angles: no huge jumps
        const simd_float3 delta = simd_clamp(to - from, -limit, limit);
        for (int i : {p.a, p.b}) {
            GridAxis& a = axis(i);
            const double shift = delta[i] * (a.hi - a.lo);
            a.lo -= shift;
            a.hi -= shift;
        }
        apply_limits();
    }

    // Shows 1/scale of the pane's two ranges, keeping the value under the cursor in place (like
    // GraphViewer on that plane). The third axis is left alone: zooming the floor keeps the full height.
    void zoom(const Pane& p, simd_float3 at, float scale) {
        if (!(scale > 0.0f)) return;
        for (int i : {p.a, p.b}) {
            GridAxis& a = axis(i);
            const double anchor = a.lo + std::clamp((double)at[i], 0.0, 1.0) * (a.hi - a.lo);
            a.lo = anchor - (anchor - a.lo) / scale;
            a.hi = anchor + (a.hi - anchor) / scale;
        }
        apply_limits();
    }

    // Tick values on the box edges nearest the camera, axis titles beyond them.
    void rebuild_labels() {
        labels_dirty_ = false;
        const float floor = (float)panes_[0].side;            // xy pane: the floor or the ceiling
        const float near_x = 1.0f - panes_[1].side;           // yz pane is the far x face
        const float near_y = 1.0f - panes_[2].side;           // zx pane is the far y face
        const float far_y = (float)panes_[2].side;
        const float out_x = near_x > 0.5f ? 1.0f : -1.0f, out_y = near_y > 0.5f ? 1.0f : -1.0f;

        std::vector<simd_float3> at;
        std::vector<std::string> text;
        auto ticks_of = [&](const GridAxis& a, auto anchor) {
            const Ticks t = ticks(a);
            for (int i = 0; i < t.count; ++i) {
                at.push_back(anchor((float)a.fraction(t.value(i))));
                text.push_back(format_tick(t.value(i), t.step));
            }
        };
        ticks_of(x_axis, [&](float f) { return simd_make_float3(f, near_y + 0.07f * out_y, floor); });
        ticks_of(y_axis, [&](float f) { return simd_make_float3(near_x + 0.07f * out_x, f, floor); });
        ticks_of(z_axis, [&](float f) { return simd_make_float3(near_x + 0.05f * out_x, far_y, f); });
        at.push_back(simd_make_float3(0.5f, near_y + 0.2f * out_y, floor));       text.push_back(x_label);
        at.push_back(simd_make_float3(near_x + 0.2f * out_x, 0.5f, floor));       text.push_back(y_label);
        at.push_back(simd_make_float3(near_x + 0.14f * out_x, far_y, 0.5f));      text.push_back(z_label);
        labels.update(at, text, simd_make_float4(0.85f, 0.88f, 0.92f, 1.0f), simd_make_float4(0, 0, 0, 0));
    }
};
