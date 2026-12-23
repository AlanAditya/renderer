# renderer

A Metal scene renderer for macOS where every input is a [matrix](https://github.com/AlanAditya/matrix): positions, colours, transforms and images are tensors, so anything you can compute you can draw.

```cpp
#include "renderer/renderer.h"

auto r = Renderer::init(1240, 720, "demo");
auto [scene, graph] = r.subplots<Viewer, GraphViewer>();

auto cloud = scene->points(xyz, rgba, 24.0f);              // [N, 3], [N, 4], size in pixels
cloud.node->material.blend = render::Blend::Additive;

auto wave = graph->plot(x, matrix::sin(x));
while (r.is_open()) { wave.update(x, matrix::sin(x - t)); r.poll(); }
```

## Build

Needs macOS on Apple silicon, Xcode (for the Metal compiler) and CMake 3.20 or later.

```bash
git clone --recursive https://github.com/AlanAditya/renderer.git && cd renderer
cmake -S . -B build && cmake --build build
./build/example
```

In your own CMake project, `add_subdirectory(renderer)` and link `renderer`. If a `matrix` target already exists, that one is used.

## Viewers

| Viewer | Draws |
|---|---|
| `Viewer` | 3D scenes: meshes, points, lines, edges, labels, images, with orbit controls and picking |
| `GraphViewer` | 2D line plots with a grid that follows the zoom |
| `Plot3DViewer` | 3D plots in a labelled box |
| `PlotterViewer` | Heatmaps |
| `HistogramViewer` | Histograms |

Drawing methods return a controller that owns the new node; call its `update` with new matrices to change it.

## In an app

`Renderer::create()` opens no window. `view()` returns an `MTKView` that draws itself and handles mouse, scroll and pinch, ready to wrap in an `NSViewRepresentable`:

```cpp
auto r = Renderer::create();
auto [scene] = r.subplots<Viewer>();
MTKView* view = r.view();        // keep r alive while the view is shown
```

## Layout

| Path | Contents |
|---|---|
| `renderer/` | the `Renderer`: window or view, input, frame loop, pipeline cache |
| `SOPs/` | the scene graph: `Viewer`, `GeoNode`, `Material`, controllers, mesh primitives |
| `Shaders.metal`, `DAGShaders.metal` | the shaders |
| `matrix/` | the tensor library, a submodule |
| `early/` | the projects that came before it, below |

## Where it came from

| | Project | |
|---|---|---|
| June 2024 | [`early/WorldOf3D`](early/WorldOf3D) | the first renderer: triangles and indexed meshes, C++ on metal-cpp |
| June 2024 | [`early/RotatingCube`](early/RotatingCube) | the first `Renderer` class |
| June 2024 | [`early/Scene2D`](early/Scene2D) | a bigger one |
| September 2024 | [`early/Fusion3D`](early/Fusion3D) | a 3D editor in Swift |
| February 2025 | [`early/ParticleSystem`](early/ParticleSystem) | GPU particles |
| June 2025 | `MatrixH.mm`, in the history | the renderer inside a larger app, next to its first tensor class |
| July 2026 | `SOPs/` | the scene graph used today, on `matrix` |
| December 2026 | `renderer/` | the standalone `Renderer` |

The early projects are kept to read, not built. They were written before they were in git, so each is one commit dated from its file headers.

This repo is a mirror, rebuilt from the project the renderer is developed in, so its history is rewritten on each update.
