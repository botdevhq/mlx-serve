#pragma once
#include <algorithm>
#include <array>
#include <barrier>
#include <optional>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <thread>
#include <utility>
#include <vector>

using uint = uint32_t;
using std::isnan;
namespace metal::precise { using std::tanh; }
template<class T, int D> struct alignas(D * sizeof(T)) vec {
    T x, y, z, w;
    vec() = default;
    explicit vec(T a) : x(a), y(a), z(a), w(a) {}
    vec(T a, T b, T c, T d) : x(a), y(b), z(c), w(d) {}
    template<class U> explicit vec(const vec<U, D>& v) : vec(v.x, v.y, v.z, v.w) {}
    template<class U> vec(const volatile vec<U, D>& v) : vec(v.x, v.y, v.z, v.w) {}
    T operator[](uint i) const {
        assert(i < 4);
        return i == 0 ? x : i == 1 ? y : i == 2 ? z : w;
    }
};
using char4 = vec<int8_t, 4>;
using uint4 = vec<uint, 4>;
using float4 = vec<float, 4>;
using half4 = float4;
struct alignas(8) uint2 {
    uint x, y;
    uint2(const volatile uint2& v) : x(v.x), y(v.y) {}
};
struct float2 {
    float2() = default;
    float x, y;
    explicit float2(float a) : x(a), y(a) {}
    float2(float a, float b) : x(a), y(b) {}
    float2 operator*(float2 b) const { return {x*b.x, y*b.y}; }
    float2 operator*(float b) const { return {x*b, y*b}; }
};
float dot(float4 a, float4 b) { return a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w; }
template<typename T> T as_type(uint x) { return std::bit_cast<T>(x); }
