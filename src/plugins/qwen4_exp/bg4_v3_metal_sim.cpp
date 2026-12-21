// Run via bg4_v3_metal_sim.py. Model threadgroups with one coroutine per
// thread. All 256 threads must yield at the same threadgroup_barrier (positive tag)
// and all 32 lanes of each SIMD group must yield at the same simd_shuffle (negative tag).
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cmath>
#include <coroutine>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <random>
#include <vector>
using namespace std;
#define thread
using half = _Float16;
using char4 = array<int8_t, 4>;
using uchar4 = array<uint8_t, 4>;
template<class T> T as_type(uint w) { return bit_cast<T>(w); }
struct uint2 {
    uint x, y;
    uint2() = default;
    uint2(uint a, uint b): x(a), y(b) {}
};
struct uint4 {
    uint x, y, z, w;
    uint4() = default;
    explicit uint4(uint a): x(a), y(a), z(a), w(a) {}
    uint4(uint a, uint b, uint c, uint d): x(a), y(b), z(c), w(d) {}
    uint operator[](uint i) const { return array{x, y, z, w}.at(i); }
};
struct float2 {
    float x, y;
    explicit float2(float a): x(a), y(a) {}
    float2(float a, float b): x(a), y(b) {}
    void operator+=(float2 b) { x += b.x; y += b.y; }
};
float2 operator*(float a, float2 b) { return {a * b.x, a * b.y}; }
float2 operator*(float2 a, float2 b) { return {a.x * b.x, a.y * b.y}; }
struct float4 {
    float x, y, z, w;
    float4() = default;
    explicit float4(float a): x(a), y(a), z(a), w(a) {}
    float4(float a, float b, float c, float d): x(a), y(b), z(c), w(d) {}
    template<class T> explicit float4(array<T, 4> a): float4(a[0], a[1], a[2], a[3]) {}
    float operator[](uint i) const { return array{x, y, z, w}.at(i); }
};
float4 operator*(float4 a, float4 b) { return {a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w}; }
float4 operator*(float4 a, float b) { return a * float4(b); }
float4 operator*(float a, float4 b) { return b * a; }
float4 operator+(float4 a, float b) { return {a.x + b, a.y + b, a.z + b, a.w + b}; }
float dot(float4 a, float4 b) { auto p = a * b; return (p.x + p.y) + (p.z + p.w); }
float rsqrt(float x) { return 1.f / sqrt(x); }

struct Coord { uint x = 0, y = 0, z = 0; };
uint cur_sg, lane, reduction;
uint32_t shuf_slot[2][8][32];
uint shuf_gen[8][32];

struct Task {
    struct promise_type {
        int line = 0;
        Task get_return_object() { return {coroutine_handle<promise_type>::from_promise(*this)}; }
        suspend_always initial_suspend() noexcept { return {}; }
        suspend_always final_suspend() noexcept { return {}; }
        suspend_always yield_value(int l) { line = l; return {}; }
        void return_void() {}
        void unhandled_exception() { abort(); }
    };
    coroutine_handle<promise_type> h;
    int step() { h.resume(); return h.done() ? 0 : h.promise().line; }
    ~Task() { if (h) h.destroy(); }
};
#define CALL(...) do { auto subtask = __VA_ARGS__; while (int line = subtask.step()) co_yield line; } while (0)
template<class T> struct ShufAwait {
    T val;
    uint src_lane;
    int tag;
    uint32_t* slot = nullptr;
    bool await_ready() const noexcept { return false; }
    void await_suspend(coroutine_handle<Task::promise_type> h) noexcept {
        const uint g = shuf_gen[cur_sg][lane];
        shuf_gen[cur_sg][lane] = g ^ 1u;
        shuf_slot[g][cur_sg][lane] = bit_cast<uint32_t>(val);
        h.promise().line = tag;
        slot = &shuf_slot[g][cur_sg][src_lane & 31u];
    }
    T await_resume() const noexcept { return bit_cast<T>(*slot); }
};
template<class T> ShufAwait<T> mk_shuf(T x, uint src, int tag) { return {x, src, tag, nullptr}; }
#define SIM_SHUF(X, IDX) (co_await mk_shuf((X), uint(IDX), -(__LINE__)))
#define SIM_SHUF_UP(X, D) (co_await mk_shuf((X), (lane >= uint(D)) ? (lane - uint(D)) : lane, -(__LINE__)))
#define SIM_SHUF_DOWN(X, D) (co_await mk_shuf((X), (lane + uint(D) < 32u) ? (lane + uint(D)) : lane, -(__LINE__)))
#define SIM_SHUF_XOR(X, M) (co_await mk_shuf((X), lane ^ uint(M), -(__LINE__)))

template<class F> void group(F make) {
    array<coroutine_handle<Task::promise_type>, 256> threads;
    for (uint i = 0; i < 256; ++i) {
        auto task = make(Coord{i});
        threads[i] = task.h;
        task.h = nullptr;
        shuf_gen[i / 32][i % 32] = 0;
    }
    int barrier;
    do {
        barrier = -1;
        for (int sg = 7; sg >= 0; --sg) {
            int sg_tag;
            do {
                sg_tag = 0;
                bool first = true;
                for (int l = 31; l >= 0; --l) {
                    cur_sg = uint(sg);
                    lane = uint(l);
                    reduction = 0;
                    auto h = threads[sg * 32 + l];
                    h.resume();
                    int at = h.done() ? 0 : h.promise().line;
                    if (first) { sg_tag = at; first = false; }
                    else assert(sg_tag == at);
                }
            } while (sg_tag < 0);
            if (barrier < 0) barrier = sg_tag;
            assert(barrier == sg_tag);
        }
    } while (barrier > 0);
    for (auto h : threads) h.destroy();
}

// One logical 8x8 fragment per SIMD group. Execute each collective once.
struct ulong2 { unsigned long x, y; };
template<class T> struct Matrix { T v[8][8]; };
using simdgroup_half8x8 = Matrix<half>;
using simdgroup_float8x8 = Matrix<float>;
template<class T, int M, int N> Matrix<T> make_filled_simdgroup_matrix(T value) {
    static_assert(M == 8 && N == 8);
    assert(value == 0);
    return {};
}
void simdgroup_load(Matrix<half>& a, const half* src, unsigned long stride,
                    ulong2 origin = {0, 0}, bool transpose = false) {
    assert(!origin.x && !origin.y);
    if (lane) return;
    for (int i = 0; i < 8; ++i) for (int j = 0; j < 8; ++j)
        a.v[i][j] = src[transpose ? j * stride + i : i * stride + j];
}
void simdgroup_multiply_accumulate(Matrix<float>& d, const Matrix<half>& a,
                                  const Matrix<half>& b, const Matrix<float>& c) {
    if (lane) return;
    for (int i = 0; i < 8; ++i) for (int j = 0; j < 8; ++j) {
        float s = c.v[i][j];
        for (int k = 0; k < 8; ++k) s += float(a.v[i][k]) * float(b.v[k][j]);
        d.v[i][j] = s;
    }
}
void simdgroup_store(const Matrix<float>& a, float* dst, unsigned long stride) {
    if (lane) return;
    for (int i = 0; i < 8; ++i) for (int j = 0; j < 8; ++j) dst[i * stride + j] = a.v[i][j];
}
#include "common.inc"

extern "C" int oracle(const int*, size_t, size_t, size_t, size_t, size_t, const int*, const float*, const float*,
    const uint*, const half*, const uint*, const half*, const uint*, const half*, const uint*, const half*,
    const uint*, const half*, const half*, const uint*, const half*, const half*,
    const double*, const uint*, const double*, double*);

mt19937 rng(3001);
struct Bank {
    vector<uint> words;
    vector<half> scales, biases;
    Bank(int rows, int k, int rate) {
        bool hot = rate <= 8;
        words.resize(rows * k * (hot ? rate * 5 : rate) / 160);
        scales.resize(hot ? rows * k / 64 : rows);
        biases.resize(scales.size());
        for (auto& w : words) w = rng();
        for (size_t i = 0; i < scales.size(); i++) {
            float s = uniform_real_distribution<float>(0.4f, 1.2f)(rng) / sqrt(float(k));
            if (hot) {
                s *= ((i & 1) ? 1.f : -1.f) / (1 << (rate - 1));
                biases[i] = half(-s * ((1 << (rate - 1)) + int(i % 5) - 2));
            }
            scales[i] = half(s);
        }
    }
};

void vectors6() {
    uint words[24]{};
    for (int n = 0; n < 2; n++) for (int j = 0; j < 64; j++) for (int bit = 0; bit < 6; bit++) {
        uint q = n ? 63 - j : j;
        uint pos = (64 * n + j) * 6 + bit;
        words[pos / 32] |= ((q >> bit) & 1u) << (pos % 32);
    }
    half scales[] = {1, -1}, biases[] = {0, 63};
    for (int n = 0; n < 2; n++) for (int g = 0; g < 16; g++) {
        auto v = q4bg::weight4<6, 64>(words, scales, biases, n, g);
        for (int j = 0; j < 4; j++) assert(v[j] == 4 * g + j);
        auto flip = q4bg::weight4<6, 64>(words, scales + 1, biases + 1, 0, g);
        for (int j = 0; j < 4; j++) assert(flip[j] == 63 - (4 * g + j));
    }
}

template<int WIDTH, int MID, int TOP, int RG, int RD, int HOT_BITS, int HG, int HD, int LG, int LD>
void run() {
    constexpr int NHOT = HOT_BITS ? 2 : 0, EXPERTS = TOP + 2, NHI = (EXPERTS - NHOT) / 2, NLO = EXPERTS - NHOT - NHI;
    constexpr bool fits = WIDTH <= 4096 && TOP * MID <= 4096;
    constexpr int rows = fits ? 35 : 1;
    int meta[] = {3001, 0, NHOT, NHI, NLO, HG, HD, LG, LD, RG, RD, 1};
    Bank hg(NHI * 2 * MID, WIDTH, HG), hd(NHI * WIDTH, MID, HD);
    Bank lg(NLO * 2 * MID, WIDTH, LG), ld(NLO * WIDTH, MID, LD);
    Bank qg(max(1, NHOT) * 2 * MID, WIDTH, HOT_BITS ? HOT_BITS : 8);
    Bank qd(max(1, NHOT) * WIDTH, MID, HOT_BITS ? HOT_BITS : 8);
    vector<float> sign_gu(WIDTH), sign_dn(MID), x(rows * WIDTH), scores(rows * TOP);
    vector<uint> id_data(rows * TOP); auto ids = id_data.data();
    vector<int> map_data(EXPERTS); auto remap = map_data.data();
    for (int e = 0; e < EXPERTS; e++) remap[e] = EXPERTS - 1 - e;
    for (auto& v : sign_gu) v = rng() % 2 ? 1 : -1;
    for (auto& v : sign_dn) v = rng() % 2 ? 1 : -1;
    for (auto& v : x) v = normal_distribution<float>(0, 0.65f)(rng);
    for (int t = 0; t < rows; t++) for (int k = 0; k < TOP; k++) {
        int slot = k == 0 ? 0 : k == 1 ? EXPERTS - 1 : 1 + (k + t - 2) % (EXPERTS - 2);
        if (t % 5 == 1 && k == 1) slot = 0;
        ids[t * TOP + k] = EXPERTS - 1 - slot;
        scores[t * TOP + k] = 2.f * (1 + k) / (TOP * (TOP + 1));
    }
    vector<double> xd(x.begin(), x.end()), sd(scores.begin(), scores.end()), ref(x.size());
    assert(!oracle(meta, WIDTH, MID, TOP, rows, HOT_BITS, remap, sign_gu.data(), sign_dn.data(),
        hg.words.data(), hg.scales.data(), hd.words.data(), hd.scales.data(),
        lg.words.data(), lg.scales.data(), ld.words.data(), ld.scales.data(),
        qg.words.data(), qg.scales.data(), qg.biases.data(), qd.words.data(), qd.scales.data(), qd.biases.data(),
        xd.data(), ids, sd.data(), ref.data()));

    using T = float;
    auto test = [&]<int BM, int M>() {
        constexpr uint PAIRS = M * TOP;
        constexpr uint CAPACITY = (PAIRS + (BM - 1) * min(PAIRS, uint(EXPERTS))) / BM * BM;
        constexpr bool tiled = BM > 1;
        vector<float> xrot(M * WIDTH, NAN), raw(PAIRS * MID, NAN), rot(PAIRS * MID, NAN),
            partial(PAIRS * WIDTH, NAN), out(M * WIDTH, NAN);
        vector<uint> grouped(CAPACITY, 0);
        auto order = grouped.data();
        {
            constexpr int ROT = RG;
            auto src = x.data(), signs = sign_gu.data(), result = xrot.data();
            for (uint z = 0; z < M; z++) for (uint b = 0; b < WIDTH / ROT; b++) {
                Coord threadgroup_position_in_grid{b, 0, z};
                group([&](Coord thread_position_in_threadgroup) -> Task {
#include "fwht_sign_rows.inc"
                });
            }
        }
        if constexpr (tiled) {
            auto result = order;
            group([&](Coord thread_position_in_threadgroup) -> Task {
#include "bg4_group_routes.inc"
            });
            vector<int> seen(PAIRS);
            bool padded = false;
            for (uint i = 0; i < CAPACITY; i++) {
                if (order[i] == UINT32_MAX) { padded = true; continue; }
                assert(order[i] < PAIRS && !seen.at(order[i])++);
                assert(id_data.at(order[i]) == id_data.at(order[i / BM * BM]));
            }
            assert(padded && count(seen.begin(), seen.end(), 1) == PAIRS);
        }
        {
            constexpr int ROT = RG, GU_ROWS = 16, RHI = HG, RLO = LG;
            auto xr = xrot.data(), result = raw.data();
            auto hi_words = hg.words.data(), lo_words = lg.words.data(), hot_words = qg.words.data();
            auto hi_scale = hg.scales.data(), lo_scale = lg.scales.data();
            auto hot_scales = qg.scales.data(), hot_biases = qg.biases.data();
            if constexpr (tiled) {
                constexpr uint GU_COLS = (BM == 32) ? 32u : 16u;
                for (uint y = 0; y < CAPACITY / BM; y++) for (uint b = 0; b < MID / GU_COLS; b++) {
                    Coord threadgroup_position_in_grid{b, y, 0};
                    group([&](Coord thread_position_in_threadgroup) -> Task {
#include "bg4_gu_tile.inc"
                    });
                }
            } else {
                for (uint z = 0; z < M; z++) for (uint y = 0; y < TOP; y++) for (uint b = 0; b < MID / GU_ROWS; b++) {
                    Coord threadgroup_position_in_grid{b, y, z};
                    group([&](Coord thread_position_in_threadgroup) -> Task {
#include "bg4_gu_swiglu.inc"
                    });
                }
            }
        }
        {
            constexpr int ROT = RD;
            auto src = raw.data(), signs = sign_dn.data(), result = rot.data();
            for (uint z = 0; z < M; z++) for (uint y = 0; y < TOP; y++) for (uint b = 0; b < MID / ROT; b++) {
                Coord threadgroup_position_in_grid{b, y, z};
                group([&](Coord thread_position_in_threadgroup) -> Task {
#include "fwht_dn_rows.inc"
                });
            }
        }
        {
            constexpr int ROT = RD, RHI = HD, RLO = LD;
            auto act = rot.data(), result = tiled ? partial.data() : out.data();
            auto hi_words = hd.words.data(), lo_words = ld.words.data(), hot_words = qd.words.data();
            auto hi_scale = hd.scales.data(), lo_scale = ld.scales.data();
            auto hot_scales = qd.scales.data(), hot_biases = qd.biases.data();
            if constexpr (tiled) {
                constexpr uint DN_COLS = (BM == 32) ? 64u : 32u;
                for (uint y = 0; y < CAPACITY / BM; y++) for (uint b = 0; b < WIDTH / DN_COLS; b++) {
                    Coord threadgroup_position_in_grid{b, y, 0};
                    group([&](Coord thread_position_in_threadgroup) -> Task {
#include "bg4_dn_tile.inc"
                    });
                }
            } else {
                for (uint z = 0; z < M; z++) for (uint b = 0; b < WIDTH / 16; b++) {
                    Coord threadgroup_position_in_grid{b, 0, z};
                    group([&](Coord thread_position_in_threadgroup) -> Task {
#include "bg4_dn_accum.inc"
                    });
                }
            }
        }
        if constexpr (tiled) {
            auto result = out.data(), partials = partial.data();
            for (uint z = 0; z < M; z++) for (uint j = 0; j < WIDTH; j++) {
                Coord thread_position_in_grid{j, 0, z};
#include "bg4_reduce.inc"
            }
        }
        double peak = 0;
        for (size_t i = 0; i < out.size(); i++) {
            double err = abs(out[i] - ref[i]);
            if (!(BM == 32 ? err <= 0.005 : err < 1e-5)) {
                fprintf(stderr, "BM=%d M=%d i=%zu got=%g ref=%g err=%g\n", BM, M, i, out[i], ref[i], err);
                abort();
            }
            peak = max(peak, err);
        }
        return peak;
    };
    double decode = test.template operator()<1, fits ? 3 : 1>();
    double verify4 = -1, small = -1, large = -1;
    if constexpr (fits) {
        verify4 = test.template operator()<8, 4>();
        small = test.template operator()<8, 17>();
        large = test.template operator()<32, 35>();
    }
    printf("%.12g %.12g %.12g %.12g\n", decode, verify4, small, large);
}
// Exercise both tight capacity bounds and the recycled 256-entry histogram.
template<uint BM, uint EXPERTS, uint PAIRS>
void stress_routes() {
    constexpr uint CAPACITY = (PAIRS + (BM - 1) * min(PAIRS, EXPERTS)) / BM * BM;
    vector<uint> keys(PAIRS), map(EXPERTS), buf(CAPACITY, 0), seen(PAIRS, 0);
    for (uint i = 0; i < EXPERTS; i++) map[i] = EXPERTS - 1 - i;
    for (uint i = 0; i < PAIRS; i++) keys[i] = i < EXPERTS ? i : (i * 73u) % EXPERTS;
    auto ids = keys.data(), remap = map.data(), result = buf.data();
    group([&](Coord thread_position_in_threadgroup) -> Task {
#include "bg4_group_routes.inc"
    });
    for (uint i = 0; i < CAPACITY; i++) {
        if (buf[i] == UINT32_MAX) continue;
        assert(buf[i] < PAIRS && !seen.at(buf[i])++);
        assert(keys.at(buf[i]) == keys.at(buf[i / BM * BM]));
        if (i % BM) assert(buf[i - 1] != UINT32_MAX);
    }
    assert(count(seen.begin(), seen.end(), 1) == PAIRS);
}
int main() {
#ifdef STRESS
    stress_routes<8, 256, 256>();
    stress_routes<32, 256, 256>();
    stress_routes<8, 513, 8192>();
    stress_routes<32, 513, 8192>();
#endif
    vectors6();
    run<GEOM>();
}
