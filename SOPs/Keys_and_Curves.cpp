#pragma once
#include <algorithm>
#include <cassert>
#include <cmath>
#include <initializer_list>
#include <vector>

enum class Ease { Linear, Hold, InQuad, OutQuad, InOutQuad, InCubic, OutCubic, InOutCubic,
                  InSine, OutSine, InOutSine, OutBack, OutBounce };

// Reshapes linear progress u in [0, 1] into eased progress: 0 at u = 0, 1 at u = 1. OutBack
// overshoots past 1 on the way. The standard Penner easings (the same curves as CSS / After Effects).
inline float ease(Ease e, float u) {
    constexpr float pi = 3.14159265358979f;
    switch (e) {
        case Ease::Linear:     return u;
        case Ease::Hold:       return u < 1.0f ? 0.0f : 1.0f;   // stay on the previous value, jump at the key
        case Ease::InQuad:     return u * u;
        case Ease::OutQuad:    return 1.0f - (1.0f - u) * (1.0f - u);
        case Ease::InOutQuad:  return u < 0.5f ? 2.0f * u * u : 1.0f - std::pow(-2.0f * u + 2.0f, 2.0f) / 2.0f;
        case Ease::InCubic:    return u * u * u;
        case Ease::OutCubic:   return 1.0f - std::pow(1.0f - u, 3.0f);
        case Ease::InOutCubic: return u < 0.5f ? 4.0f * u * u * u : 1.0f - std::pow(-2.0f * u + 2.0f, 3.0f) / 2.0f;
        case Ease::InSine:     return 1.0f - std::cos(u * pi / 2.0f);
        case Ease::OutSine:    return std::sin(u * pi / 2.0f);
        case Ease::InOutSine:  return -(std::cos(pi * u) - 1.0f) / 2.0f;
        case Ease::OutBack: {
            constexpr float c1 = 1.70158f, c3 = c1 + 1.0f;
            return 1.0f + c3 * std::pow(u - 1.0f, 3.0f) + c1 * std::pow(u - 1.0f, 2.0f);
        }
        case Ease::OutBounce: {
            constexpr float n1 = 7.5625f, d1 = 2.75f;
            if (u < 1.0f / d1) return n1 * u * u;
            if (u < 2.0f / d1) { u -= 1.5f / d1;  return n1 * u * u + 0.75f; }
            if (u < 2.5f / d1) { u -= 2.25f / d1; return n1 * u * u + 0.9375f; }
            u -= 2.625f / d1;
            return n1 * u * u + 0.984375f;
        }
    }
    return u;
}

// One keyframe: at time x the property is y, and `ease` is how the curve arrives here from the previous key.
template <typename T>
struct Key {
    double x;
    T y;
    Ease ease = Ease::Linear;
};

// A property's value over time, from its keyframes. Holds the first value before the first key and
// the last value after the last key, so an animation that has finished just stays put. T is anything
// that supports T + (T - T) * float: float, simd_float3 (a position), simd_float4 (a colour), ...
template <typename T>
class Curve {
public:
    Curve(std::initializer_list<Key<T>> keys) : keys_(keys) {
        assert(!keys_.empty() && "a Curve needs at least one key");
        std::sort(keys_.begin(), keys_.end(), [](const auto& a, const auto& b) {
            return a.x < b.x;
        });
    }

    T operator() (double x) const {
        if (x <= keys_.front().x) return keys_.front().y;   // before the first key: hold
        if (x >= keys_.back().x)  return keys_.back().y;    // after the last key: hold

        // Binary search for the segment around x. Invariant: keys_[l].x <= x < keys_[r].x.
        size_t l = 0;
        size_t r = keys_.size() - 1;
        while (r > l + 1) {
            size_t m = (l + r) / 2;
            if (keys_[m].x <= x)
                l = m;
            else
                r = m;
        }

        const T& ly = keys_[l].y;
        const T& ry = keys_[r].y;
        float t = float((x - keys_[l].x) / (keys_[r].x - keys_[l].x));
        return ly + (ry - ly) * ease(keys_[r].ease, t);
    }

    // Time of the last key: past it the curve can't change any more.
    double end() const {
        return keys_.back().x;
    }

private:
    std::vector<Key<T>> keys_;
};
