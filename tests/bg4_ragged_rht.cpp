// Exercise the two per-row scale reductions with real CPU barriers and poisoned tails.
#include "bg4_cpu.h"
#include <cstring>
#ifdef NDEBUG
#error "Ragged conformance checks require assertions"
#endif

using std::abs;
using std::clamp;
using std::max;
using std::rint;
using half = _Float16;
using fp16x4 = vec<half,4>;
struct alignas(8) packed8 {
    uint x,y;
    explicit packed8(uint a): x(a), y(a) {}
    packed8(uint a,uint b): x(a), y(b) {}
};
template<class T> T as_type(float x) { return std::bit_cast<T>(x); }
template<class T> T as_type(char4 x) { return std::bit_cast<T>(x); }

static thread_local uint thread_id;
static float slots[256];
static std::optional<std::barrier<>> groups[8];
static std::optional<std::barrier<>> all_threads;
float simd_shuffle_xor(float v, uint mask) {
    auto& barrier = *groups[thread_id/32];
    slots[thread_id] = v;
    barrier.arrive_and_wait();
    float result = slots[thread_id ^ mask];
    barrier.arrive_and_wait();
    return result;
}
float simd_max(float x) {
    for (uint mask = 1; mask < 32; mask *= 2) x = max(x,simd_shuffle_xor(x,mask));
    return x;
}
#define device
#define threadgroup static
#define threadgroup_barrier(flags) all_threads->arrive_and_wait()
#define half4 fp16x4
#define uint2 packed8
#define NC_BG4_RAGGED 1
template<uint K, uint NSG, bool Quant>
void transform(uint row, const uint* widths, const float* x, const float* signs,
               half* xh, int8_t* xq, float* ascale) {
    using T = float;
    constexpr int ROT = 256, USE_SRC = 0, ACT = 1;
    const float params[] = {16, 1.0f/16};
    const uint meta[] = {2}, src_rows[] = {0,1};
    const uint thread_index_in_simdgroup = thread_id%32, simdgroup_index_in_threadgroup = thread_id/32;
    struct { uint x,y; } threadgroup_position_in_grid = {0,row};
    struct { uint x; } thread_position_in_threadgroup = {thread_id};
    if constexpr (Quant) {
        #include "../src/plugins/nemochonk/kernels/bg4_rht_quant.metal"
    } else {
        #include "../src/plugins/nemochonk/kernels/bg4_rht_half.metal"
    }
}
#undef NC_BG4_RAGGED
#undef uint2
#undef half4
#undef threadgroup_barrier
#undef threadgroup
#undef device

template<uint K, uint Live>
void check() {
    constexpr uint nsg = K >= 2048 ? 8 : 4;
    all_threads.emplace(32*nsg);
    for (uint i = 0; i < nsg; ++i) groups[i].emplace(32);
    const uint widths[] = {K,Live};
    std::vector<float> x(2*K,0), signs(K);
    std::vector<half> h(3*K,half(42));
    std::vector<int8_t> q(3*K,42);
    float sh[3]{}, sq[3]{};
    // Compare a full-width, zero-padded control with the same live prefix.
    // A third tile row has no corresponding input or width entry.
    for (uint i = 0; i < K; ++i) {
        signs[i] = (i%11 < 4 ? -1 : 1);
        if (i < Live) x[K+i] = x[i] = float(int(i%17)-8)/8;
        else x[K+i] = i%2 ? 120.0f : NAN;
    }
    std::vector<std::thread> workers;
    for (uint id = 0; id < nsg*32; ++id) {
        workers.emplace_back([&,id] {
            thread_id = id;
            for (uint r = 0; r < 3; ++r) {
                transform<K,nsg,false>(r,widths,x.data(),signs.data(),h.data(),q.data(),sh);
                all_threads->arrive_and_wait();
                transform<K,nsg,true>(r,widths,x.data(),signs.data(),h.data(),q.data(),sq);
                all_threads->arrive_and_wait();
            }
        });
    }
    for (auto& w : workers) w.join();
    assert(sh[0] > 0 && sh[0] == sh[1] && sh[2] == 0);
    assert(sq[0] > 0 && sq[0] == sq[1] && sq[2] == 0);
    assert(std::memcmp(h.data(),h.data()+K,Live*sizeof(half)) == 0);
    assert(std::memcmp(q.data(),q.data()+K,Live) == 0);
    assert(std::any_of(q.begin(),q.begin()+Live,[](int8_t v) { return v != 0; }));
    for (uint i = K+Live; i < 3*K; ++i) assert(h[i] == 0 && q[i] == 0);
    std::printf("RHT half and INT8 live=%u stride=%u: matched scales, live bytes and zero tails\n", Live,K);
}

int main() {
    check<768,256>();
    check<2304,1792>();
    check<7168,5376>();
}
