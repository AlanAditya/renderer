#pragma once
#import <Metal/Metal.h>
#include <string>
#include <unordered_map>
#include "types.h"

// The pipelines drawn into one view, made on first use and shared by every Viewer the host draws.
// Hosts include this before SOPs/Viewer.cpp.

struct PipelineKey {
    std::string vertex, fragment;
    render::Blend blend = render::Blend::Alpha;
    bool operator==(const PipelineKey&) const = default;
};

struct PipelineKeyHash {
    size_t operator()(const PipelineKey& k) const {
        size_t h = std::hash<std::string>{}(k.vertex);
        h = h * 31 + std::hash<std::string>{}(k.fragment);
        return h * 31 + size_t(k.blend);
    }
};

class PipelineCache {
public:
    PipelineCache(id<MTLDevice> device, id<MTLLibrary> lib, MTLPixelFormat depth_format, NSUInteger samples)
        : device_(device), lib_(lib), depth_format_(depth_format), samples_(samples) {
        for (bool write : {false, true}) {
            MTLDepthStencilDescriptor* d = [MTLDepthStencilDescriptor new];
            d.depthCompareFunction = MTLCompareFunctionLess;
            d.depthWriteEnabled = write;
            depth_states_[write] = [device newDepthStencilStateWithDescriptor:d];
        }
    }

    id<MTLRenderPipelineState> get(const PipelineKey& key) {
        auto it = cache_.find(key);
        if (it != cache_.end()) return it->second;
        return cache_[key] = make(key);
    }

    // Depth test is always on; only the write changes (off for glow drawn over the scene).
    id<MTLDepthStencilState> depth_state(bool write) { return depth_states_[write]; }

    // Every pipeline has the view's depth format baked in: a new one empties the cache.
    void set_depth_format(MTLPixelFormat format) {
        if (format == depth_format_) return;
        depth_format_ = format;
        cache_.clear();
    }

private:
    id<MTLRenderPipelineState> make(const PipelineKey& key) {
        MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [lib_ newFunctionWithName:@(key.vertex.c_str())];
        d.fragmentFunction = [lib_ newFunctionWithName:@(key.fragment.c_str())];
        if (!d.vertexFunction || !d.fragmentFunction) {
            NSLog(@"PipelineCache: shader %s / %s not found", key.vertex.c_str(), key.fragment.c_str());
            return nil;
        }
        d.depthAttachmentPixelFormat = depth_format_;
        d.rasterSampleCount = samples_;

        MTLRenderPipelineColorAttachmentDescriptor* c = d.colorAttachments[0];
        c.pixelFormat = MTLPixelFormatBGRA8Unorm_sRGB;
        c.blendingEnabled = key.blend != render::Blend::Opaque;
        switch (key.blend) {   // RGB only; alpha keeps Metal's default (One, Zero), as the pipelines always had
            case render::Blend::Opaque:        break;
            case render::Blend::Alpha:         c.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha; c.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha; break;
            case render::Blend::Premultiplied: c.sourceRGBBlendFactor = MTLBlendFactorOne;         c.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha; break;
            case render::Blend::Additive:      c.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha; c.destinationRGBBlendFactor = MTLBlendFactorOne;                break;
            case render::Blend::Multiply:      c.sourceRGBBlendFactor = MTLBlendFactorZero;        c.destinationRGBBlendFactor = MTLBlendFactorSourceColor;        break;
        }

        NSError* error = nil;
        id<MTLRenderPipelineState> s = [device_ newRenderPipelineStateWithDescriptor:d error:&error];
        if (!s) NSLog(@"PipelineCache: %s / %s failed: %@", key.vertex.c_str(), key.fragment.c_str(), error);
        return s;
    }

    id<MTLDevice> device_;
    id<MTLLibrary> lib_;
    MTLPixelFormat depth_format_;
    NSUInteger samples_;
    id<MTLDepthStencilState> depth_states_[2];
    std::unordered_map<PipelineKey, id<MTLRenderPipelineState>, PipelineKeyHash> cache_;
};
