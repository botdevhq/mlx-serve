// c++ -std=c++20 -O2 -fno-strict-aliasing -pthread tests/bg4_ksc6.cpp -o bg4-check
// Run the embedded Metal arithmetic and QMV body with synchronized CPU lanes.
#include <algorithm>
#include <barrier>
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

static thread_local uint tid;
static std::barrier sync_lanes(32);
template<class T> T simd_shuffle(T x, uint src) {
    static T slots[32];
    slots[tid] = x;
    sync_lanes.arrive_and_wait();
    const T v = slots[src % 32];
    sync_lanes.arrive_and_wait();
    return v;
}
template<class T> T simd_shuffle_up(T x, uint d) { return simd_shuffle(x, tid - d); }
template<class T> T simd_shuffle_down(T x, uint d) { return simd_shuffle(x, tid + d); }
float simd_sum(float x) {
    for (uint d = 16; d; d >>= 1) x += simd_shuffle_down(x, d);
    return x;
}
#define device
#define constant volatile
#define thread
#define NC_BG4_FAST6 1
#include "../src/plugins/nemochonk/kernels/bg4_v3_header.metal"

template<int RATE, int K, int N, int ROWS_PER_TG, int USE_SRC>
void qmv(const uint *stream, const float *srow, const float *x, const uint *groups,
         const uint *src_rows, float *y, uint sg_id) {
    using T = float;
    constexpr int BM = 8, NBANK = 1;
    const uint thread_index_in_simdgroup = tid, simdgroup_index_in_threadgroup = sg_id;
    struct { uint x, y; } threadgroup_position_in_grid = {0, 0};
    #include "../src/plugins/nemochonk/kernels/bg4_qmv_batch.metal"
}
#undef device
#undef constant
#undef thread

template<int Rate, uint K>
size_t check_blocks(std::mt19937& rng) {
    constexpr uint sw = nc_bg4_sw_words<Rate>(K);
    alignas(16) uint row[nc_bg4_rw_words<Rate>(K)];
    constexpr uint patterns[] = {0u, ~0u, 0xaaaaaaaau, 0x55555555u, 0x80000001u};
    for (uint trial = 0; trial < 32; ++trial) {
        for (uint& word : row) word = trial < 5 ? patterns[trial] : rng();
        const uint* f = row + sw;
        uint prev = 0;
        for (uint s = 0; s < K/64; ++s) {
            const uint* w = row + 3*s;
            nc_bg4_block6 b = {uint4(prev, w[0], w[1], w[2]), uint4(0)};
            if (Rate == 25) b.fine = uint4(f[2*s], f[2*s+1], 0, 0);
            if (Rate == 35) b.fine = nc_bg4_ld_u4(f, s);
            half4 tile[16];
            uint hi_prev = prev;
            nc_bg4_decode_half32_sub<Rate, K>(row, prev, s, 0, tile);
            nc_bg4_decode_half32_sub<Rate, K>(row, hi_prev, s, 1, tile + 8);
            assert(prev == w[2] && hi_prev == prev);
            auto group = [&]<uint G>() {
                const uint expect = nc_bg4_decode_at<Rate>(row, sw, s*16 + G);
                const uint got = nc_bg4_dec6<Rate, G>(b);
                assert(expect == got);
                for (uint i = 0; i < 4; ++i) assert(tile[G][i] == as_type<char4>(expect)[i]);
            };
            [&]<size_t... I>(std::index_sequence<I...>) {
                (group.template operator()<I>(), ...);
            }(std::make_index_sequence<16>{});
        }
    }
    return 32 * K;
}

template<int Rate, uint K, uint Rows, uint N, int UseSrc>
void check_dots(std::mt19937& rng) {
    constexpr uint sw = nc_bg4_sw_words<Rate>(K), rw = nc_bg4_rw_words<Rate>(K);
    std::vector<uint> stream(rw * N);
    std::vector<float> x(8 * K), scales(N), y(8 * N), expected(8 * N);
    for (auto& v : stream) v = rng();
    for (auto& v : x) v = int(rng() % 7) - 3;
    for (uint n = 0; n < N; ++n) scales[n] = n + 1;
    const uint src[] = {5, 7, 0, 3, 6, 2, 1, 4};
    uint groups[] = {0, 0, 4, 2, 6, 0, 5, 3, 7, 1};
    for (uint m = 0; m < 8; ++m) {
        for (uint n = 0; n < N; ++n) {
            int sum = 0;
            for (uint g = 0; g < K/4; ++g) {
                auto z = as_type<char4>(nc_bg4_decode_at<Rate>(stream.data()+n*rw, sw, g));
                for (uint i = 0; i < 4; ++i) sum += z[i] * int(x[(UseSrc ? src[m] : m)*K + 4*g+i]);
            }
            expected[m*N+n] = sum * (scales[n] * nc_bg4_unit<Rate>());
        }
    }
    std::vector<std::thread> lanes;
    for (uint l = 0; l < 32; ++l) lanes.emplace_back([&, l] {
        tid = l;
        for (uint live : {1u, 2u, 3u, 4u, 7u}) {
            if (l == 0) {
                groups[1] = live;
                std::fill(y.begin(), y.end(), -1.0f);
            }
            sync_lanes.arrive_and_wait();
            for (uint sg = 0; sg < 4; ++sg) {
                qmv<Rate, K, N, Rows, UseSrc>(stream.data(), scales.data(), x.data(),
                    groups, src, y.data(), sg);
            }
            sync_lanes.arrive_and_wait();
            if (l == 0) {
                for (uint j = 0; j < 8; ++j) for (uint n = 0; n < N; ++n) {
                    const uint i = groups[2+j]*N+n;
                    assert(y[i] == (j < live ? expected[i] : -1.0f));
                }
            }
            sync_lanes.arrive_and_wait();
        }
        // The barrier model requires converged shuffles in the full-group dot.
        if (K % 256 == 0 && (nc_bg4_ksc<Rate>() == 6u || K % 1024 == 0)) {
            const auto ptr = x.data();
            const auto v = nc_bg4_dot2<Rate, K, N, float>(stream.data(), scales.data(), 0, 0, l, ptr);
            const auto u = nc_bg4_dot1<Rate, K, N, float>(stream.data(), scales.data(), 0, 1, l, ptr);
            float a,b,c,d,e,f,g,h;
            nc_bg4_dot2_m<Rate, K, N, 4, float>(stream.data(), scales.data(), 0, 0, l,
                ptr, ptr+K, ptr+2*K, ptr+3*K, a,b,c,d,e,f,g,h);
            const float values[] = {a,b,c,d,e,f,g,h};
            assert(v.x == a && v.y == b && u == b);
            for (uint i = 0; i < 8; ++i) {
                const uint m = i/2;
                uint id = m;
                if (UseSrc) for (uint j = 0; j < 8; ++j) if (src[j] == m) id = j;
                assert(values[i] == expected[id*N+i%2]);
            }
        }
    });
    for (auto& t : lanes) t.join();
}

// Plant every edge in the second block, including bits carried from block zero.
template<int Rate, uint G> void edges() {
    for (uint edge = 0; edge < 16384; ++edge) {
        alignas(16) uint row[14] = {};
        for (uint bit = 0; bit < 14; ++bit) {
            const uint pos = 96 + (G+1)*6 - 1 - bit;
            row[pos / 32] |= ((edge >> bit) & 1u) << (31 - pos % 32);
        }
        for (uint i = 6; i < 14; ++i) row[i] = 0x9e3779b9u * (edge + i);
        const uint4 words(row[2], row[3], row[4], row[5]);
        assert(nc_bg4_edge6<G>(words) == edge);
        const uint start = Rate == 25 ? 8 : 10;
        const nc_bg4_block6 b = {words, uint4(row[start], row[start+1], row[start+2], row[start+3])};
        assert((nc_bg4_dec6<Rate, G>(b) == nc_bg4_decode_at<Rate>(row, 6, 16 + G)));
    }
}

template<int Rate> size_t check(std::mt19937& rng) {
    [&]<size_t... I>(std::index_sequence<I...>) {
        (edges<Rate, I>(), ...);
    }(std::make_index_sequence<16>{});
    check_dots<Rate, 768, 64, 64, 1>(rng);
    check_dots<Rate, 4096, 32, 32, 0>(rng);
    check_dots<Rate, 384, 4, 3, 1>(rng);
    check_dots<Rate, 192, 4, 4, 0>(rng);
    size_t weights = 0;
    [&]<uint... K>(std::integer_sequence<uint, K...>) {
        ((weights += check_blocks<Rate, K>(rng)), ...);
    }(std::integer_sequence<uint, 256, 768, 1536, 2048, 4096, 5632, 7168>{});
    return weights;
}

int main() {
    std::mt19937 rng(0x6c15);
    size_t n = 0;
    n += check<15>(rng);
    n += check<25>(rng);
    n += check<35>(rng);
    check_dots<20, 768, 32, 32, 1>(rng);
    check_dots<20, 2048, 32, 32, 0>(rng);
    check_dots<30, 4096, 32, 32, 0>(rng);
    check_dots<35, 5632, 32, 32, 0>(rng);
    std::printf("%zu random/pattern weights and 786432 planted edges, zero mismatches. QMV, paired and single dots passed.\n", n);
    return 0;
}
