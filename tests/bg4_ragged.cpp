// Run with bash tests/test_bg4_ragged.sh. Metal intrinsics below model one SIMD group.
#include "bg4_cpu.h"
#include <memory>
#ifdef NDEBUG
#error "Ragged conformance checks require assertions"
#endif
#include <numeric>

// Shuffles of packed words do not depend on other lanes. Record those words,
// then replay lanes in descending order so every reduction reads ready inputs.
static uint tid, call_id, reduce_id;
static uint words[1024][32];
static float sums[128][32];
uint simd_shuffle(uint x, uint lane) {
    assert(call_id < 1024);
    auto& row = words[call_id++];
    row[tid] = x;
    return row[lane & 31];
}
uint simd_shuffle_up(uint x, uint d) { return simd_shuffle(x, tid - d); }
float simd_shuffle_down(float x, uint d) {
    assert(reduce_id < 128);
    auto& row = sums[reduce_id++];
    row[tid] = x;
    return tid+d < 32 ? row[tid+d] : 0;
}
float simd_sum(float x) {
    assert(reduce_id < 128);
    auto& row = sums[reduce_id++];
    row[tid] = x;
    return tid ? 0 : std::accumulate(row, row + 32, 0.0f);
}
template<class Fn> void lanes(Fn f) {
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 31; i >= 0; --i) {
            tid = i;
            call_id = reduce_id = 0;
            f();
        }
    }
}

#define device
#define constant volatile
#define thread
#include "../src/plugins/nemochonk/kernels/bg4_v3_header.metal"
#include "../src/plugins/nemochonk/kernels/bg4_v3_nax_header.metal"

template<int RATE, uint K, uint N, int UP, int ROWS_PER_TG>
void batch(const uint* stream, const float* srow, const float* x, const uint* groups,
           const uint* widths, uint SLOT_BASE, float* y, uint sg_id, uint tile) {
    using T = float;
    constexpr int BM = 4, NBANK = 512, USE_SRC = UP;
    const uint src_rows[] = {3, 0, 1, 2};
    const uint thread_index_in_simdgroup = tid, simdgroup_index_in_threadgroup = sg_id;
    struct { uint x, y; } threadgroup_position_in_grid = {tile, 0};
    #include "../src/plugins/nemochonk/kernels/bg4_qmv_batch.metal"
}

template<int RATE_HI, uint K, uint N>
void grouped(const uint* hi_s, const float* hi_sc, const float* act_rot, const uint* groups,
             const uint* widths, uint N_HI, float* y) {
    using T = float;
    constexpr int BM = 4, RATE_LO = RATE_HI;
    const uint N_LO = 512 - N_HI;
    const auto lo_s = hi_s;
    const auto lo_sc = hi_sc;
    const uint thread_index_in_simdgroup = tid, simdgroup_index_in_threadgroup = 0;
    struct { uint x, y; } threadgroup_position_in_grid = {0, 0};
    #include "../src/plugins/nemochonk/kernels/bg4_w2_grouped.metal"
}
#undef device
#undef constant
#undef thread

static uint64_t experts, staged, dots, qmv, fingerprint;
static std::mt19937 rng(0x42b);
const float marker = -1.25e30f;

// Read the MSB-first edge one bit at a time. Fine planes are lane-strided.
template<int Rate> int code(const uint* row, uint k, uint col) {
    constexpr uint bits = Rate % 10 ? 6 : 4;
    constexpr uint fb = Rate == 15 ? 0 : Rate >= 30 ? 2 : 1;
    constexpr int delta = Rate == 15 ? 0 : Rate == 20 ? 32 : Rate == 25 ? 24 : Rate == 30 ? 18 : 12;
    const uint g = col / 4, lane = col % 4, shift = lane * 8;
    int end = (g + 1) * bits;
    uint edge = 0;
    for (int b = std::max(0, end - 8 - int(bits)); b < end; ++b)
        edge = 2*edge + ((row[b/32] >> (31 - b%32)) & 1u);
    const uint h = edge ^ (edge >> 7) ^ 0x2a55u;
    const int a = ((h * NC_BG4_C0[g%4]) >> shift) & 255;
    const int b = ((h * NC_BG4_C1[g%4] + 0x5b93a71du) >> shift) & 255;
    int fine = 0;
    if constexpr (fb)
        fine = (row[k*bits/128 + g*fb/8] >> (shift + (g*fb)%8)) & ((1u << fb)-1);
    return a/8 + b/8 + 4*(a%8 + b%8) + delta*fine - (118 + ((1<<fb)-1)*delta)/2;
}

template<int Rate, uint K>
void check_row(const uint* row, uint k, const float* x, float scale, float* expected) {
    uint prev_h[4]{}, prev_i[4]{};
    double dense[4]{}, simd[4]{}, nax[4]{};
    for (uint g = 0; g < k/128; ++g) {
        uint bytes[32]{};
        for (uint q = 0; q < 4; ++q)
            nc_bg4_decode_block_g<Rate,K>(row,prev_i[q],g,q,NC_BG4_C0[q],NC_BG4_C1[q],bytes+q,k);
        for (uint part = 0; part < 2; ++part) {
            half4 tile[16]{};
            uint s = g*2 + part;
            if constexpr (NC_BG4_FAST6 || Rate%10 == 0) {
                for (uint q = 0; q < 2; ++q)
                    nc_bg4_decode_half32_sub<Rate,K>(row,prev_h[q],s,q,tile+8*q,k);
            } else {
                for (uint q = 0; q < 4; ++q)
                    nc_bg4_decode_half64_sub<Rate,K>(row,prev_h[q],s,q,NC_BG4_C0[q],NC_BG4_C1[q],tile+q,k);
            }
            for (uint j = 0; j < 64; ++j) {
                const uint col = 64*s+j;
                int ref = code<Rate>(row,k,col);
                int hv = int(tile[j/4][j%4]);
                int iv = as_type<char4>(bytes[part*16+j/4])[j%4];
                assert(ref == hv && ref == iv);
                for (uint m = 0; m < 4; ++m) {
                    const double a = x[m*K+col];
                    dense[m] += ref*a;
                    simd[m] += hv*a;
                    nax[m] += iv*a;
                }
            }
        }
    }
    staged += k;
    for (uint m = 0; m < 4; ++m) {
        assert(dense[m] == simd[m] && dense[m] == nax[m]);
        expected[m] = float(dense[m] * double(scale*nc_bg4_unit<Rate>()));
        ++dots;
    }
}

void compare(float a, float b) {
    if (std::bit_cast<uint>(a) != std::bit_cast<uint>(b)) {
        std::fprintf(stderr, "dot %llu: got %.9g expected %.9g\n", (unsigned long long)qmv, a, b);
        std::abort();
    }
    ++qmv;
    fingerprint = fingerprint*1000003 + std::bit_cast<uint>(a);
}

template<int Rate, uint K, uint N, bool Up>
void bank(const std::vector<uint>& table, uint base, uint count, uint split) {
    constexpr uint L = Up ? K : N;
    constexpr bool paired = Rate % 10 == 0 || NC_BG4_FAST6;
    constexpr uint rows = paired ? 256 / nc_bg4_sub_lanes<Rate,K>() : 4;
    constexpr uint per_sg = rows/4;
    const uint total = table[2*(base+count-1)] + table[2*(base+count-1)+1];
    const size_t size = size_t(total)*L*Rate/320;
    std::unique_ptr<uint[]> stream(new uint[size]);
    std::vector<float> sc(Up ? total : count*L), x(4*K), y(4*N,marker);
    // Invalid slots must zero live pairs without indexing the width table.
    const uint invalid[] = {512, 2, 3, 1};
    lanes([&] { batch<Rate,K,N,Up,rows>(nullptr,nullptr,nullptr,invalid,nullptr,base,y.data(),0,0); });
    for (uint i = 0; i < per_sg; ++i) {
        assert(y[3*N+i] == 0 && y[N+i] == 0);
        assert(y[i] == marker && y[2*N+i] == marker);
    }
    size_t off = 0, scale_off = 0;
    for (uint e = 0; e < count; ++e) {
        const uint slot = base+e;
        const uint u = table[2*slot], n = Up ? u : N, k = Up ? K : u;
        const uint rw = k*Rate/320;
        const uint* widths = table.data();
        const auto le = NC_BG4_EXPERT(e, slot, Up);
        const auto mat = nc_bg4_matrix_for<Rate,K,N>(le);
        assert(mat.words == off && mat.scales == scale_off && mat.k == k);
        for (uint r = 0; r < n; ++r)
            assert(mat.words + size_t(r+1)*nc_bg4_rw_words<Rate>(mat.k) == off + size_t(r+1)*rw);
        for (uint i = 0; i < 4*K; ++i)
            x[i] = i%K < k ? float(int(rng()%7)-3) : NAN;
        const uint live = slot%4 + 1;
        uint groups[] = {e, live, 3, 0, 1, 2};
        for (uint start : {0u, n-per_sg}) {
            float expect[per_sg][4]{};
            for (uint i = 0; i < per_sg; ++i) {
                const uint row = start+i;
                auto* ptr = stream.get()+off+size_t(row)*rw;
                for (uint j = 0; j < rw; ++j) ptr[j] = rng();
                const float scale = float(1+(e+row)%31)/32;
                sc[scale_off+row] = scale;
                check_row<Rate,K>(ptr,k,x.data(),scale,expect[i]);
                for (uint m = 0; m < 4; ++m) y[m*N+row] = marker;
            }
            lanes([&] {
                batch<Rate,K,N,Up,rows>(stream.get(),sc.data(),x.data(),groups,widths,base,y.data(),
                                      (start%rows)/per_sg,start/rows);
            });
            for (uint j = 0; j < 4; ++j) {
                const uint m = groups[j+2], src = Up ? (m+3)%4 : m;
                for (uint i = 0; i < per_sg; ++i)
                    compare(y[m*N+start+i],j < live ? expect[i][src] : marker);
            }
            if (!Up && start == 0) {
                groups[0] = slot;
                for (uint m = 0; m < 4; ++m) y[m*N] = y[m*N+1] = marker;
                if constexpr (per_sg == 1) {
                    auto* ptr = stream.get()+off+rw;
                    for (uint j = 0; j < rw; ++j) ptr[j] = rng();
                    sc[scale_off+1] = 1;
                }
                float ref[4];
                check_row<Rate,K>(stream.get()+off+rw,k,x.data(),sc[scale_off+1],ref);
                lanes([&] { grouped<Rate,K,N>(stream.get(),sc.data(),x.data(),groups,widths,split,y.data()); });
                for (uint j = 0; j < 4; ++j) {
                    const uint m = groups[j+2];
                    compare(y[m*N],j < live ? expect[0][m] : marker);
                    compare(y[m*N+1],j < live ? ref[m] : marker);
                }
                // Solo decode selects a different KSC4 strategy for K > 4096.
                // Replay its paired path and the unpaired last-row helper.
                lanes([&] {
                    const auto pair = nc_bg4_dot2<Rate,K,N,float,(K <= 4096)>(
                        stream.get(),sc.data(),le,0,tid,x.data());
                    const auto single = nc_bg4_dot1<Rate,K,N,float>(
                        stream.get(),sc.data(),le,1,tid,x.data());
                    if (!tid) {
                        y[0] = pair.x;
                        y[1] = pair.y;
                        y[2] = single;
                    }
                });
                compare(y[0],expect[0][0]);
                compare(y[1],ref[0]);
                compare(y[2],ref[0]);
                groups[0] = e;
            }
        }
        if (Up && n < N) {
            y[3*N+n] = marker;
            lanes([&] { batch<Rate,K,N,Up,rows>(stream.get(),sc.data(),x.data(),groups,widths,base,y.data(),0,n/rows); });
            assert(y[3*N+n] == marker);
        }
        off += size_t(n)*rw;
        scale_off += n;
        ++experts;
    }
    assert(off == size && scale_off == sc.size());
}

template<uint L, uint U> void layer(std::vector<uint> widths, uint split) {
    std::vector<uint> table;
    uint prefix = 0;
    for (uint u : widths) {
        if (table.size() == split*2) prefix = 0;
        assert(u && u <= U && u%256 == 0);
        table.insert(table.end(), {u,prefix});
        prefix += u;
    }
    auto check = [&]<int Rate>() {
        for (auto [base,count] : {std::pair{0u,split},std::pair{split,uint(widths.size())-split}}) {
            if (!count) continue;
            bank<Rate,L,U,true>(table,base,count,split);
            bank<Rate,U,L,false>(table,base,count,split);
        }
    };
    check.template operator()<15>();
    check.template operator()<20>();
    check.template operator()<25>();
    check.template operator()<30>();
    check.template operator()<35>();
}

int main() {
#ifdef NC_BG4_RAGGED
    for (uint li : {5u,16u,33u}) {
        std::vector<uint> widths(512);
        for (auto& u : widths) if (std::scanf("%u", &u) != 1) return 2;
        if (li == 5) layer<1536,5120>(widths,257);
        if (li == 16) layer<1536,2304>(widths,0);
        if (li == 33) layer<1536,7168>(widths,512);
    }
    layer<768,4096>({256,512,768,4096,3840,1024,1792,256},4);
#else
    layer<1536,7168>(std::vector<uint>(8,7168),4);
    layer<768,4096>(std::vector<uint>(8,4096),4);
#endif
    std::printf("FAST6=%d projections=%llu staged_weights=%llu fp64_dots=%llu qmv_checks=%llu bits=%016llx mismatches=0\n",
        NC_BG4_FAST6,(unsigned long long)experts,(unsigned long long)staged,(unsigned long long)dots,
        (unsigned long long)qmv,(unsigned long long)fingerprint);
}
