// iGPU op implementations: OpenCL C kernels from kernels/ml.cl and the assembly GEMMs. Offsets
// passed to OpenCL kernels are in floats (arena byte offset / 4). Everything is queued; values
// returned to the host (losses, metrics, norms) wait for the queue once.

#include "igpu/ops_igpu.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <utility>
#include <vector>

#include "igpu/runtime.hpp"
#include "ml/profile.hpp"

namespace ml::igpu {

namespace {

constexpr std::size_t kLocal = 64;

Runtime& rt() {
    return Runtime::get();
}

std::uint32_t f(const Tensor& t) {  // float offset
    return t.arena_offset() / 4;
}

int n32(std::int64_t v) {
    return static_cast<int>(v);
}

std::int64_t n64(std::size_t v) {
    return static_cast<std::int64_t>(v);
}

std::size_t g(std::int64_t n) {
    return static_cast<std::size_t>(n);
}

// With the profiler on, wait for each op so its recorded time is the GPU time.
void done() {
    if (prof::enabled()) {
        rt().sync();
    }
}

Tensor temp(std::int64_t n) {
    return Tensor::empty({n}, DType::F32, Device::igpu());
}

// part [2 n] of (value, valid) pairs -> sum of values, number of valid rows.
std::pair<double, double> sum_pairs(const Tensor& part, std::int64_t n) {
    const float* p   = part.f32();  // waits for the queue
    double       sum = 0, count = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        sum += p[2 * i];
        count += p[2 * i + 1];
    }
    return {sum, count};
}

constexpr std::size_t kLocalBytes = 65536;  // Iris Xe shared local memory per work-group

// Query rows per tile of the banded kernels: the largest R in {64, 32, 16} whose staged arrays
// fit in local memory (forward / query backward: 2 R + 2 (R + W - 1) rows of dh floats); 0 = none.
int band_rows(int dh, int W) {
    for (const int R : {64, 32, 16}) {
        const std::size_t rows =
            (2 * static_cast<std::size_t>(R)) + (2 * static_cast<std::size_t>(R + W - 1));
        if (rows * static_cast<std::size_t>(dh) * sizeof(float) <= kLocalBytes) {
            return R;
        }
    }
    return 0;
}
LocalBytes rows_local(int rows, int dh) {
    return LocalBytes{
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(dh) * sizeof(float)
    };
}

LocalBytes att_local(int T, int dh) {
    return LocalBytes{static_cast<std::size_t>(T) * static_cast<std::size_t>(dh) * sizeof(float)};
}

std::size_t cols(int n) {  // one 256-wide work-group per column
    return static_cast<std::size_t>(n) * 256;
}

// Calls fn(offset, length) for pieces of a tensor of n elements: one GPU thread handles each, so
// big and small tensors share the GPU evenly.
template <class F>
void for_chunks(std::int64_t n, F fn) {
    constexpr std::int64_t kChunk = 2048;
    for (std::int64_t at = 0; at < n; at += kChunk) {
        fn(static_cast<std::uint32_t>(at), static_cast<std::uint32_t>(std::min(kChunk, n - at)));
    }
}

// A table of descriptors on the GPU, uploaded again only when its contents change (an optimizer
// uses the same one at every step).
class CachedTable {
public:
    std::uint32_t operator()(const std::vector<std::uint32_t>& rows) {
        if (rows != rows_) {
            Tensor host = Tensor::empty({n64(rows.size())}, DType::I32, Device::cpu());
            std::memcpy(host.i32(), rows.data(), rows.size() * sizeof(std::uint32_t));
            table_ = host.to(Device::igpu());
            rows_  = rows;
        }
        return f(table_);
    }

private:
    std::vector<std::uint32_t> rows_;
    Tensor                     table_;
};

std::uint32_t mask_off(const Tensor& mask) {
    return mask.defined() ? f(mask) : 0U;
}

}  // namespace

void gemm(
    const Tensor& a, const Tensor& b, Tensor& c, int m, int n, int k, bool ta, bool tb, bool acc
) {
    const Off A = a.arena_offset(), B = b.arena_offset(), C = c.arena_offset();
    if (!ta && !tb) {
        rt().gemm(A, k, B, n, C, n, m, n, k, acc);  // assembly when aligned
    } else if (ta && !tb) {
        rt().gemmt(A, m, B, n, C, n, /*shared rows*/ k, m, n, acc);  // A stored [k, m]
    } else if (!ta) {
        rt().gemm_nt(A, B, C, m, n, k, acc);  // B stored [n, k]
    } else {
        rt().gemm_generic(A, 1, m, B, 1, k, C, n, m, n, k, acc ? 1.0F : 0.0F);
    }
    done();
}

void add_row_vector(Tensor& y, const Tensor& v) {
    const int m = n32(y.shape().outer()), n = n32(y.shape().inner());
    rt().run("add_row", g(y.numel()), kLocal, f(y), f(v), m, n);
    done();
}

void mul_row_vector(Tensor& y, const Tensor& v) {
    const int m = n32(y.shape().outer()), n = n32(y.shape().inner());
    rt().run("mul_row", g(y.numel()), kLocal, f(y), f(v), m, n);
    done();
}

void col_sums(const Tensor& x, Tensor& out) {
    const int m = n32(x.shape().outer()), n = n32(x.shape().inner());
    rt().run("col_sums", cols(n), 256, f(x), f(out), m, n);
    done();
}

void col_dots(const Tensor& a, const Tensor& b, Tensor& out) {
    const int m = n32(a.shape().outer()), n = n32(a.shape().inner());
    rt().run("col_dots", cols(n), 256, f(a), f(b), f(out), m, n);
    done();
}

void normalize_rows_fwd(const Tensor& x, Tensor& y, Tensor& inv) {
    const int m = n32(x.shape().outer()), n = n32(x.shape().inner());
    rt().run("normalize_fwd", g(std::int64_t{m} * 32), 32, f(x), f(y), f(inv), m, n);
    done();
}

void normalize_rows_bwd(const Tensor& y, const Tensor& inv, const Tensor& dy, Tensor& dx) {
    const int m = n32(y.shape().outer()), n = n32(y.shape().inner());
    rt().run("normalize_bwd", g(std::int64_t{m} * 32), 32, f(y), f(inv), f(dy), f(dx), m, n);
    done();
}

void sigmoid_fwd(const Tensor& x, Tensor& y) {
    rt().run("sigmoid_fwd", g(x.numel()), kLocal, f(x), f(y), n32(x.numel()));
    done();
}

void sigmoid_bwd(const Tensor& y, const Tensor& dy, Tensor& dx) {
    rt().run("sigmoid_bwd", g(y.numel()), kLocal, f(y), f(dy), f(dx), n32(y.numel()));
    done();
}

void softplus_fwd(const Tensor& u, Tensor& y) {
    rt().run("softplus_fwd", g(u.numel()), kLocal, f(u), f(y), n32(u.numel()));
    done();
}

void temperature_fwd(
    const Tensor& c, const Tensor& gn, const Tensor& b, Tensor& u, Tensor& t, int m, int groups
) {
    rt().run(
        "temp_fwd", g(std::int64_t{m} * groups), kLocal, f(c), f(gn), f(b), f(u), f(t), m, groups
    );
    done();
}

void temperature_bwd(
    const Tensor& c,
    const Tensor& u,
    const Tensor& gn,
    const Tensor& b,
    const Tensor& dt,
    Tensor&       dc,
    Tensor&       dg,
    Tensor&       db,
    int           m,
    int           groups
) {
    rt().run(
        "temp_bwd",
        cols(groups),
        256,
        f(c),
        f(u),
        f(gn),
        f(b),
        f(dt),
        f(dc),
        f(dg),
        f(db),
        m,
        groups
    );
    done();
}

void softplus_bwd(const Tensor& u, const Tensor& dy, Tensor& du) {
    rt().run("softplus_bwd", g(u.numel()), kLocal, f(u), f(dy), f(du), n32(u.numel()));
    done();
}

// SinCos with P a power of two <= 16: one lane per pair (sincos_*_small), instead of 32 lanes per
// (row, group) of which only P work.
namespace {
bool small_pairs(int P) {
    return P > 1 && P <= 16 && (P & (P - 1)) == 0;
}
std::size_t small_pairs_global(int m, int groups, int P) {
    const auto lanes = static_cast<std::size_t>(m) * static_cast<std::size_t>(groups)
                       * static_cast<std::size_t>(P);
    return (lanes + 63) / 64 * 64;
}
}  // namespace

void sincos_fwd(
    const Tensor& z,
    const Tensor& t,
    const Tensor& kappa,
    Tensor&       y,
    int           groups,
    int           P,
    int           seq,
    float         theta
) {
    const int m = n32(z.shape().outer());
    if (small_pairs(P)) {
        rt().run(
            "sincos_fwd_small",
            small_pairs_global(m, groups, P),
            64,
            f(z),
            f(t),
            f(kappa),
            f(y),
            m,
            groups,
            P,
            seq,
            theta
        );
        done();
        return;
    }
    rt().run(
        "sincos_fwd",
        static_cast<std::size_t>(m) * static_cast<std::size_t>(groups) * 32,
        32,
        f(z),
        f(t),
        f(kappa),
        f(y),
        m,
        groups,
        P,
        seq,
        theta
    );
    done();
}

void sincos_bwd(
    const Tensor& z,
    const Tensor& t,
    const Tensor& kappa,
    const Tensor& y,
    const Tensor& dy,
    Tensor&       dz,
    Tensor&       dt,
    Tensor&       dkappa,
    int           groups,
    int           P
) {
    const int  m     = n32(z.shape().outer());
    Tensor     dk    = Tensor::empty({m, groups}, DType::F32, Device::igpu());
    const bool small = small_pairs(P);
    rt().run(
        small ? "sincos_bwd_small" : "sincos_bwd",
        small ? small_pairs_global(m, groups, P)
              : static_cast<std::size_t>(m) * static_cast<std::size_t>(groups) * 32,
        small ? 64 : 32,
        f(z),
        f(t),
        f(kappa),
        f(y),
        f(dy),
        f(dz),
        f(dt),
        f(dk),
        m,
        groups,
        P
    );
    rt().run("col_sums", cols(groups), 256, f(dk), f(dkappa), m, groups);
    done();
}

void stream_update_fwd(
    const Tensor& h, const Tensor& y, const Tensor& alpha, Tensor& out, Tensor& inv
) {
    const int m = n32(h.shape().outer()), d = n32(h.shape().inner());
    rt().run(
        "stream_fwd",
        static_cast<std::size_t>(m) * 32,
        32,
        f(h),
        f(y),
        f(alpha),
        f(out),
        f(inv),
        m,
        d
    );
    done();
}

void stream_update_bwd(
    const Tensor& h,
    const Tensor& y,
    const Tensor& alpha,
    const Tensor& out,
    const Tensor& inv,
    const Tensor& dout,
    Tensor&       dh,
    Tensor&       dy,
    Tensor&       dalpha
) {
    const int m = n32(h.shape().outer()), d = n32(h.shape().inner());
    Tensor    part = Tensor::empty({m, d}, DType::F32, Device::igpu());
    rt().run(
        "stream_bwd",
        static_cast<std::size_t>(m) * 32,
        32,
        f(h),
        f(y),
        f(alpha),
        f(out),
        f(inv),
        f(dout),
        f(dh),
        f(dy),
        f(part),
        m,
        d
    );
    rt().run("col_sums", cols(d), 256, f(part), f(dalpha), m, d);
    done();
}

namespace {

int round_up(int n, int multiple) {
    return (n + multiple - 1) / multiple * multiple;
}

// Causal attention as batched matrix products on the assembly GEMMs, as PyTorch does it, but
// computing only the 16 x 32 tiles on or below the diagonal.
//
// Any T >= 32 and any dh >= 32 that is a multiple of 4 (block messages need 16-byte alignment) run
// without copying q, k, v or the results to padded buffers. A last tile that would not fit is moved
// back until it does, and recomputes a few entries of its neighbour:
//
//     dh = 48:  [ 0 .. 31 ]
//                     [ 16 .. 47 ]
//
// Sums are rounded up to what the kernels can do. The extra terms are 0 because one factor is: the
// table beyond its T x T scores, or the transposed input. The other factor is whatever follows in
// memory, which exists except after the last batch; that batch is then read from a copy that ends
// in zeros (Source). Sums also stop at whole blocks of 32 rows, so the two tiles of a thread pair
// always have the same length (Runtime::Tile).
struct HeadProducts {
    int B, T, H, dh;
    int S = round_up(T, 32);   // side of a table: ops::attention_probs_shape
    int D = round_up(dh, 16);  // length of the sums over dh
    int W = H * dh;
    // Outputs with one column per head entry (o, dq, dk, dv) are written in 32-column tiles: with
    // dh = 16 they go to a temporary of O = 32 columns per head, cut to dh after (padded_out). The
    // tiles' extra columns read the next head's entries, and the cut drops what they make.
    int O     = std::max(dh, 32);
    int WO    = H * O;
    int first = 0, last = B;  // the batches the products and softmax below work on

    using Tiles = std::vector<Runtime::Tile>;

    struct Source {
        const Tensor& x;     // [B, T, W]
        Tensor        tail;  // its last batch followed by zeros, or undefined
    };

    static bool fits(int T, int dh) { return T >= 32 && ((dh >= 32 && dh % 4 == 0) || dh == 16); }
    bool        padded_out() const { return O != dh; }
    // where the outputs go: y itself, or a temporary of O columns per head
    Tensor out(const Tensor& y) const { return padded_out() ? temp(std::int64_t{B} * T * WO) : y; }
    void   cut(const Tensor& wide, const Tensor& y) const {
        if (padded_out()) {
            rt().run("resize", g(std::int64_t{B} * T) * 16, 16, f(wide), f(y), H, T, O, T, dh);
        }
    }
    // inputs read as the second operand of the output tiles run past their head (by O - dh)
    bool reads_past_heads() const { return padded_out(); }

    Source source(const Tensor& x, bool reads_past_end) const {
        if (!reads_past_end) {
            return {x, {}};
        }
        const int           rows = S + 1;  // sums over dh run into the next row
        const std::uint32_t from = f(x) + static_cast<std::uint32_t>(std::int64_t{B - 1} * T * W);
        Tensor              tail = temp(std::int64_t{rows} * W);
        rt().run("resize", g(rows) * 16, 16, from, f(tail), 1, T, W, rows, W);
        return {x, tail};
    }

    Off table(const Tensor& t, int b, int h, int row, int col) const {
        const std::int64_t at = (((std::int64_t{b} * H + h) * S + row) * S) + col;
        return t.arena_offset() + static_cast<Off>(at * 4);
    }
    Off rows(const Tensor& x, int b, int h, int row, int col) const {  // x [B, T, W]
        const std::int64_t at = ((std::int64_t{b} * T + row) * W) + (h * dh) + col;
        return x.arena_offset() + static_cast<Off>(at * 4);
    }
    Off rows_out(const Tensor& y, int b, int h, int row, int col) const {  // y [B, T, WO]
        const std::int64_t at = ((std::int64_t{b} * T + row) * WO) + (h * O) + col;
        return y.arena_offset() + static_cast<Off>(at * 4);
    }
    Off rows(const Source& s, int b, int h, int row, int col) const {
        return s.tail.defined() && b == B - 1 ? rows(s.tail, 0, h, row, col)
                                              : rows(s.x, b, h, row, col);
    }

    // tile(list, b, h, row, col, end) for every 16 x 32 tile of every head, 32 rows at a time. The
    // last 32 rows (end) and the last 32 columns are moved back to end at T and at `columns`.
    template <class F>
    Tiles tiles(int columns, F tile) const {
        Tiles out;
        out.reserve(g(std::int64_t{last - first} * H * (S / 16) * (round_up(columns, 32) / 32)));
        for (int b = first; b < last; ++b) {
            for (int h = 0; h < H; ++h) {
                for (int block = 0; block < T; block += 32) {
                    const int top = std::min(block, T - 32);
                    for (const int row : {top, top + 16}) {
                        for (int col = 0; col < columns; col += 32) {
                            tile(out, b, h, row, std::min(col, columns - 32), block + 32 >= T);
                        }
                    }
                }
            }
        }
        return out;
    }

    Tensor transposed(const Tensor& x) const {  // [H, D, B, S]
        Tensor xt = temp(std::int64_t{H} * D * B * S);
        rt().run2("transpose_heads", g(H * D), g(B * S), 16, 16, f(x), f(xt), B, T, H, dh, S, D);
        return xt;
    }

    // table = x y^T, given yt = transposed(y)
    void outer(const Source& x, const Tensor& yt, const Tensor& out) const {
        rt().gemm_tiles(tiles(S, [&](Tiles& list, int b, int h, int row, int col, bool) {
            if (col > row + 15) {
                return;  // masked
            }
            const std::int64_t at = ((std::int64_t{h} * D * B + b) * S) + col;
            list.push_back(
                {rows(x, b, h, row, 0),
                 W,
                 yt.arena_offset() + static_cast<Off>(at * 4),
                 B * S,
                 table(out, b, h, row, col),
                 S,
                 D}
            );
        }));
    }
    // y = table x: row i sums over j up to the end of its block
    void apply(const Tensor& t, const Source& x, const Tensor& y) const {  // y [B, T, WO]
        rt().gemm_tiles(tiles(O, [&](Tiles& list, int b, int h, int row, int col, bool end) {
            list.push_back(
                {table(t, b, h, row, 0),
                 S,
                 rows(x, b, h, 0, col),
                 W,
                 rows_out(y, b, h, row, col),
                 WO,
                 end ? round_up(T, 16) : (row | 31) + 1}
            );
        }));
    }
    // y = table^T x: row j sums over i from the start of its block
    void apply_transposed(const Tensor& t, const Source& x, const Tensor& y) const {  // [B, T, WO]
        // Column T - 32 of the table is only aligned if T is a multiple of 4. Otherwise the last
        // block starts at S - 32, and as its rows end beyond T they are computed aside.
        const bool   aside = T % 4 != 0;
        const Tensor ends  = aside ? temp(std::int64_t{B} * 32 * WO) : Tensor{};
        rt().gemmt_tiles(tiles(O, [&](Tiles& list, int b, int h, int row, int col, bool end) {
            int from = row / 32 * 32;
            Off to   = rows_out(y, b, h, row, col);
            if (end) {
                const int second = row - (T - 32);  // 0 or 16
                from             = aside ? S - 32 : T - 32;
                row              = from + second;
                if (aside) {
                    const std::int64_t at = ((std::int64_t{b} * 32 + second) * WO) + (h * O) + col;
                    to                    = ends.arena_offset() + static_cast<Off>(at * 4);
                }
            }
            list.push_back(
                {table(t, b, h, from, row),
                 S,
                 rows(x, b, h, from, col),
                 W,
                 to,
                 WO,
                 round_up(T, 4) - from}
            );
        }));
        if (aside) {
            const int from = S - 32;
            rt().run2(
                "put_last_rows",
                g(round_up(WO, 16)),
                g((last - first) * (T - from)),
                16,
                1,
                f(ends) + static_cast<std::uint32_t>(first * 32 * WO),
                f(y) + static_cast<std::uint32_t>(std::int64_t{first} * T * WO),
                T,
                WO,
                from
            );
        }
    }

    void softmax(const Tensor& t, const Tensor& tau) const {
        rt().run("attn_softmax", row_threads(), 16, first_row(t, S), f(tau), H, T, S);
    }
    void softmax_bwd(const Tensor& probs, const Tensor& ds, const Tensor& tau, const Tensor& dtp)
        const {
        rt().run(
            "attn_softmax_bwd",
            row_threads(),
            16,
            first_row(probs, S),
            first_row(ds, S),
            f(tau),
            first_row(dtp, 1),
            H,
            T,
            S
        );
    }
    std::size_t   row_threads() const { return g(std::int64_t{last - first} * H * S * 16); }
    std::uint32_t first_row(const Tensor& t, int row_size) const {
        return f(t) + static_cast<std::uint32_t>(std::int64_t{first} * H * S * row_size);
    }

    // work(group) for groups of batches, one after the other. With their scores (up to about 3
    // million) still in the L3 cache, softmax and the products after it run faster. Long sequences
    // do not fit, and large heads gain nothing: one group. Measured with bench/attention.
    template <class F>
    void in_groups(F work) const {
        constexpr int kScores = 3 << 20;
        const int     most    = T <= 512 && dh <= 64 ? std::max(1, kScores / (H * S * S)) : B;
        const int     groups = (B + most - 1) / most, length = (B + groups - 1) / groups;
        for (int from = 0; from < B; from += length) {
            HeadProducts group = *this;
            group.first        = from;
            group.last         = std::min(B, from + length);
            work(group);
        }
    }
};

// The shortest sequences are faster in one work-group per head, with everything in local memory.
// Measured with bench/attention: the products win from about T T dh = 12000 on.
bool tiny(int T, int dh) {
    return !HeadProducts::fits(T, dh) && T <= 32 && T * dh <= 1024 && T * T * dh <= 10240;
}

// Other sizes HeadProducts cannot run get heads padded with zeros. Extra tokens come last, so the
// causal mask hides them; extra head columns add nothing to a dot product.
struct PaddedHeads {
    int B, T, H, dh;
    int T2  = std::max(T, 32);
    int dh2 = std::max(round_up(dh, 4), 32);

    Tensor empty() const { return temp(std::int64_t{B} * T2 * H * dh2); }
    Tensor pad(const Tensor& x) const {
        Tensor y = empty();
        rt().run("resize", g(std::int64_t{B} * T2) * 16, 16, f(x), f(y), H, T, dh, T2, dh2);
        return y;
    }
    void cut(const Tensor& y, const Tensor& x) const {
        rt().run("resize", g(std::int64_t{B} * T) * 16, 16, f(y), f(x), H, T2, dh2, T, dh);
    }
};

}  // namespace

void attention_fwd(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const Tensor& tau,
    Tensor&       o,
    Tensor&       probs,
    int           B,
    int           T,
    int           H,
    int           dh,
    int           W
) {
    if (W > 0 && band_rows(dh, W) > 0) {
        const int R     = band_rows(dh, W);
        const int tiles = (T + R - 1) / R;
        rt().run(
            "attn_band_fwd_wg",
            static_cast<std::size_t>(B) * static_cast<std::size_t>(H)
                * static_cast<std::size_t>(tiles) * 64,
            64,
            f(q),
            f(k),
            f(v),
            f(tau),
            f(o),
            f(probs),
            B,
            T,
            H,
            dh,
            W,
            R,
            rows_local(R, dh),
            rows_local(R + W - 1, dh),
            rows_local(R + W - 1, dh)
        );
        done();
        return;
    }
    if (W > 0) {
        rt().run(
            "attn_band_fwd",
            g(std::int64_t{B} * H * T),
            kLocal,
            f(q),
            f(k),
            f(v),
            f(tau),
            f(o),
            f(probs),
            B,
            T,
            H,
            dh,
            W
        );
        done();
        return;
    }
    if (tiny(T, dh)) {
        rt().run(
            "attn_fwd_wg",
            static_cast<std::size_t>(B) * static_cast<std::size_t>(H) * 64,
            64,
            f(q),
            f(k),
            f(v),
            f(tau),
            f(o),
            f(probs),
            B,
            T,
            H,
            dh,
            att_local(T, dh),
            att_local(T, dh),
            att_local(T, dh)
        );
        done();
        return;
    }
    if (!HeadProducts::fits(T, dh)) {
        const PaddedHeads p{B, T, H, dh};
        Tensor            out = p.empty();
        attention_fwd(p.pad(q), p.pad(k), p.pad(v), tau, out, probs, B, p.T2, H, p.dh2, 0);
        p.cut(out, o);
        done();
        return;
    }
    const HeadProducts p{B, T, H, dh};
    const auto         xq   = p.source(q, dh % 16 != 0);
    const auto         xv   = p.source(v, T % 16 != 0 || p.reads_past_heads());
    const Tensor       kt   = p.transposed(k);
    const Tensor       wide = p.out(o);
    p.in_groups([&](const HeadProducts& group) {
        group.outer(xq, kt, probs);
        group.softmax(probs, tau);
        group.apply(probs, xv, wide);
    });
    p.cut(wide, o);
    done();
}

void attention_bwd(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const Tensor& tau,
    const Tensor& probs,
    const Tensor& d_o,
    Tensor&       dq,
    Tensor&       dk,
    Tensor&       dv,
    Tensor&       dtau,
    int           B,
    int           T,
    int           H,
    int           dh,
    int           W
) {
    const std::int64_t rows = std::int64_t{B} * H * T;
    if (W > 0 && band_rows(dh, W) > 0) {
        const int         R     = band_rows(dh, W);
        const int         tiles = (T + R - 1) / R;
        const std::size_t wgs   = static_cast<std::size_t>(B) * static_cast<std::size_t>(H)
                                * static_cast<std::size_t>(tiles) * 64;
        Tensor ds  = temp(rows * W);
        Tensor qkb = temp(rows * W);
        Tensor dtp = temp(rows);
        rt().run(
            "attn_band_bwd_q_wg",
            wgs,
            64,
            f(q),
            f(k),
            f(v),
            f(tau),
            f(probs),
            f(d_o),
            f(dq),
            f(ds),
            f(dtp),
            f(qkb),
            B,
            T,
            H,
            dh,
            W,
            R,
            rows_local(R, dh),
            rows_local(R, dh),
            rows_local(R + W - 1, dh),
            rows_local(R + W - 1, dh)
        );
        rt().run(
            "attn_band_bwd_kv_wg",
            wgs,
            64,
            f(q),
            f(tau),
            f(probs),
            f(d_o),
            f(ds),
            f(dk),
            f(dv),
            B,
            T,
            H,
            dh,
            W,
            R,
            rows_local(R + W - 1, dh),
            rows_local(R + W - 1, dh)
        );
        rt().run("attn_dtau", g(H) * 256, 256, f(dtp), f(dtau), B, H, T);
        done();
        return;
    }
    if (W > 0) {
        Tensor ds  = temp(rows * W);
        Tensor dtp = temp(rows);
        rt().run(
            "attn_band_bwd_q",
            g(rows),
            kLocal,
            f(q),
            f(k),
            f(v),
            f(tau),
            f(probs),
            f(d_o),
            f(dq),
            f(ds),
            f(dtp),
            B,
            T,
            H,
            dh,
            W
        );
        rt().run(
            "attn_band_bwd_kv",
            g(rows),
            kLocal,
            f(q),
            f(tau),
            f(probs),
            f(d_o),
            f(ds),
            f(dk),
            f(dv),
            B,
            T,
            H,
            dh,
            W
        );
        rt().run("attn_dtau", g(H) * 256, 256, f(dtp), f(dtau), B, H, T);
        done();
        return;
    }
    if (!HeadProducts::fits(T, dh) && !tiny(T, dh)) {
        const PaddedHeads p{B, T, H, dh};
        Tensor            q2 = p.empty(), k2 = p.empty(), v2 = p.empty();
        attention_bwd(
            p.pad(q),
            p.pad(k),
            p.pad(v),
            tau,
            probs,
            p.pad(d_o),
            q2,
            k2,
            v2,
            dtau,
            B,
            p.T2,
            H,
            p.dh2,
            0
        );
        p.cut(q2, dq);
        p.cut(k2, dk);
        p.cut(v2, dv);
        done();
        return;
    }
    if (tiny(T, dh)) {
        Tensor ds  = temp(rows * T);
        Tensor dtp = temp(rows);
        rt().run(
            "attn_bwd_wg",
            static_cast<std::size_t>(B) * static_cast<std::size_t>(H) * 64,
            64,
            f(q),
            f(k),
            f(v),
            f(tau),
            f(probs),
            f(d_o),
            f(dq),
            f(dk),
            f(dv),
            f(ds),
            f(dtp),
            B,
            T,
            H,
            dh,
            att_local(T, dh),
            att_local(T, dh),
            att_local(T, dh),
            att_local(T, dh),
            LocalBytes{static_cast<std::size_t>(T) * static_cast<std::size_t>(T) * sizeof(float)}
        );
        rt().run("attn_dtau", g(H) * 256, 256, f(dtp), f(dtau), B, H, T);
        done();
        return;
    }
    const HeadProducts p{B, T, H, dh};
    const Tensor       ds   = temp(std::int64_t{B} * H * p.S * p.S);
    const Tensor       dtp  = temp(std::int64_t{B} * H * p.S);
    const bool         past = p.reads_past_heads();
    const auto         xq   = p.source(q, T % 4 != 0 || past);
    const auto         xk   = p.source(k, T % 16 != 0 || past);
    const auto         xo   = p.source(d_o, T % 4 != 0 || dh % 16 != 0 || past);
    const Tensor       vt   = p.transposed(v);
    const Tensor       wq = p.out(dq), wk = p.out(dk), wv = p.out(dv);
    p.in_groups([&](const HeadProducts& group) {
        group.outer(xo, vt, ds);
        group.softmax_bwd(probs, ds, tau, dtp);
        group.apply(ds, xk, wq);
        group.apply_transposed(ds, xq, wk);
        group.apply_transposed(probs, xo, wv);
    });
    p.cut(wq, dq);
    p.cut(wk, dk);
    p.cut(wv, dv);
    rt().run("attn_dtau", g(H) * 256, 256, f(dtp), f(dtau), B, H, p.S);
    done();
}

void mul(const Tensor& a, const Tensor& b, Tensor& y) {
    rt().run("mul_ew", g(a.numel()), kLocal, f(a), f(b), f(y), n32(a.numel()));
    done();
}

void rglru_fwd(
    const Tensor& v,
    const Tensor& r,
    const Tensor& nu,
    const Tensor& h0,
    Tensor&       h,
    Tensor&       last,
    int           B,
    int           T,
    int           d,
    float         c
) {
    rt().run(
        "rglru_fwd",
        g(std::int64_t{B} * d),
        kLocal,
        f(v),
        f(r),
        f(nu),
        f(h0),
        f(h),
        f(last),
        B,
        T,
        d,
        c
    );
    done();
}

void rglru_bwd(
    const Tensor& v,
    const Tensor& r,
    const Tensor& nu,
    const Tensor& h0,
    const Tensor& h,
    const Tensor& dh,
    Tensor&       dv,
    Tensor&       dr,
    Tensor&       dnu,
    int           B,
    int           T,
    int           d,
    float         c
) {
    Tensor part = temp(std::int64_t{B} * d);
    rt().run(
        "rglru_bwd",
        g(std::int64_t{B} * d),
        kLocal,
        f(v),
        f(r),
        f(nu),
        f(h0),
        f(h),
        f(dh),
        f(dv),
        f(dr),
        f(part),
        B,
        T,
        d,
        c
    );
    rt().run("col_part_sum", g(d), kLocal, f(part), f(dnu), B, d);
    done();
}

namespace {

// The recurrences below run one SIMD16 thread per (batch, 16 channels).
std::size_t channel_threads(int B, int channels) {
    return g(std::int64_t{B} * ((channels + 15) / 16) * 16);
}

// out += the sum over the batch of part [B, n]; returns where the next part starts.
std::uint32_t add_batches(std::uint32_t part, const Tensor& out, int B) {
    const int n = n32(out.numel());
    rt().run("col_part_sum", g(n), kLocal, part, f(out), B, n);
    return part + static_cast<std::uint32_t>(std::int64_t{B} * n);
}

}  // namespace

void clru_fwd(
    const Tensor& x,
    const Tensor& nu,
    const Tensor& theta,
    const Tensor& h0,
    Tensor&       h,
    Tensor&       last,
    int           B,
    int           T,
    int           w
) {
    rt().run(
        "clru_fwd", channel_threads(B, w), 16, f(x), f(nu), f(theta), f(h0), f(h), f(last), B, T, w
    );
    done();
}

void clru_bwd(
    const Tensor& x,
    const Tensor& nu,
    const Tensor& theta,
    const Tensor& h0,
    const Tensor& h,
    const Tensor& dh,
    Tensor&       dx,
    Tensor&       dnu,
    Tensor&       dtheta,
    int           B,
    int           T,
    int           w
) {
    const Tensor part = temp(std::int64_t{2} * B * w);
    rt().run(
        "clru_bwd",
        channel_threads(B, w),
        16,
        f(x),
        f(nu),
        f(theta),
        f(h0),
        f(h),
        f(dh),
        f(dx),
        f(part),
        B,
        T,
        w
    );
    add_batches(add_batches(f(part), dnu, B), dtheta, B);
    done();
}

namespace {

// How many blocks of tokens a gated recurrence works on at the same time. Its threads take 16
// channels of one sequence, so a few long sequences would leave the GPU idle. Blocks need a first
// pass to find their starting states, which pays from 4 of them on; more threads than these only
// fight for the memory. Measured with bench/recurrence.
int time_blocks(int B, int T, int d, bool cplx) {
    const int threads = B * ((d + 15) / 16), enough = cplx ? 256 : 512;
    const int blocks = std::min(enough / threads, T / 32);
    return blocks >= 4 ? blocks : 1;
}

}  // namespace

void gated_lru_fwd(
    const ops::GatedLru& x, Tensor& h, Tensor& last, Tensor& z, int B, int T, int d
) {
    const bool          cplx   = x.theta.defined();
    const std::uint32_t theta  = cplx ? f(x.theta) : 0U;
    const int           P      = time_blocks(B, T, d, cplx);
    Tensor              starts = x.h0;
    if (P > 1) {
        const std::int64_t n = std::int64_t{B} * P * (cplx ? 2 * d : d);
        starts               = temp(n);
        const Tensor factors = temp(n);
        rt().run(
            cplx ? "gated_clru_ends" : "gated_lru_ends",
            channel_threads(B * P, d),
            16,
            f(x.u),
            f(x.i),
            f(x.r),
            f(x.bi),
            f(x.br),
            f(x.nu),
            theta,
            f(starts),
            f(factors),
            P,
            T,
            d,
            x.c
        );
        rt().run(
            cplx ? "gated_clru_starts" : "gated_lru_starts",
            channel_threads(B, d),
            16,
            f(starts),
            f(factors),
            f(x.h0),
            P,
            d,
            0
        );
    }
    rt().run(
        cplx ? "gated_clru_fwd" : "gated_lru_fwd",
        channel_threads(B * P, d),
        16,
        f(x.u),
        f(x.i),
        f(x.r),
        f(x.o),
        f(x.bi),
        f(x.br),
        f(x.bo),
        f(x.nu),
        theta,
        f(starts),
        f(h),
        f(last),
        f(z),
        P,
        T,
        d,
        x.c
    );
    done();
}

void gated_lru_bwd(
    const ops::GatedLru& x,
    const Tensor&        h,
    const Tensor&        dz,
    ops::GatedLruGrads&  grad,
    int                  B,
    int                  T,
    int                  d
) {
    const bool          cplx  = x.theta.defined();
    const std::uint32_t theta = cplx ? f(x.theta) : 0U;
    const int           P     = time_blocks(B, T, d, cplx);
    const std::int64_t  n     = std::int64_t{B} * P * (cplx ? 2 * d : d);
    const Tensor        part  = temp(std::int64_t{cplx ? 7 : 4} * B * P * d);
    const Tensor        carry = temp(n);  // the gradient each block gets from the next one
    if (P > 1) {
        const Tensor factors = temp(n);
        rt().run(
            cplx ? "gated_clru_ends_bwd" : "gated_lru_ends_bwd",
            channel_threads(B * P, d),
            16,
            f(x.r),
            f(x.o),
            f(x.br),
            f(x.bo),
            f(x.nu),
            theta,
            f(dz),
            f(carry),
            f(factors),
            P,
            T,
            d,
            x.c
        );
        rt().run(
            cplx ? "gated_clru_starts" : "gated_lru_starts",
            channel_threads(B, d),
            16,
            f(carry),
            f(factors),
            0U,
            P,
            d,
            1
        );
    } else {
        rt().run("fill", g(n), kLocal, f(carry), n32(n), 0.0F);
    }
    rt().run(
        cplx ? "gated_clru_bwd" : "gated_lru_bwd",
        channel_threads(B * P, d),
        16,
        f(x.u),
        f(x.i),
        f(x.r),
        f(x.o),
        f(x.bi),
        f(x.br),
        f(x.bo),
        f(x.nu),
        theta,
        f(x.h0),
        f(h),
        f(dz),
        f(grad.u),
        f(grad.i),
        f(grad.r),
        f(grad.o),
        f(part),
        f(carry),
        B,
        P,
        T,
        d,
        x.c
    );
    std::uint32_t from = add_batches(f(part), grad.nu, B * P);
    if (cplx) {
        from = add_batches(from, grad.theta, B * P);
    }
    from = add_batches(from, grad.br, B * P);
    from = add_batches(from, grad.bi, B * P);
    add_batches(from, grad.bo, B * P);
    done();
}

void crglru_fwd(
    const Tensor& v,
    const Tensor& r,
    const Tensor& nu,
    const Tensor& theta,
    const Tensor& h0,
    Tensor&       h,
    Tensor&       last,
    int           B,
    int           T,
    int           w,
    float         c
) {
    rt().run(
        "crglru_fwd",
        g(std::int64_t{B} * w),
        kLocal,
        f(v),
        f(r),
        f(nu),
        f(theta),
        f(h0),
        f(h),
        f(last),
        B,
        T,
        w,
        c
    );
    done();
}

void crglru_bwd(
    const Tensor& v,
    const Tensor& r,
    const Tensor& nu,
    const Tensor& theta,
    const Tensor& h0,
    const Tensor& h,
    const Tensor& dh,
    Tensor&       dv,
    Tensor&       dr,
    Tensor&       dnu,
    Tensor&       dtheta,
    int           B,
    int           T,
    int           w,
    float         c
) {
    Tensor part = temp(std::int64_t{2} * B * w);  // [B, w] d/d nu, then [B, w] d/d theta
    rt().run(
        "crglru_bwd",
        g(std::int64_t{B} * w),
        kLocal,
        f(v),
        f(r),
        f(nu),
        f(theta),
        f(h0),
        f(h),
        f(dh),
        f(dv),
        f(dr),
        f(part),
        B,
        T,
        w,
        c
    );
    rt().run("col_part_sum", g(w), kLocal, f(part), f(dnu), B, w);
    rt().run(
        "col_part_sum", g(w), kLocal, f(part) + static_cast<std::uint32_t>(B * w), f(dtheta), B, w
    );
    done();
}

void rmsnorm_fwd(const Tensor& x, const Tensor& w, Tensor& y, Tensor& inv, float eps) {
    const std::int64_t m = x.shape().outer();
    rt().run("rmsnorm_fwd", g(m * 16), 16, f(x), f(w), f(y), f(inv), n32(x.shape().inner()), eps);
    done();
}

void rmsnorm_bwd(
    const Tensor& x, const Tensor& w, const Tensor& inv, const Tensor& dy, Tensor& dx, Tensor& dw
) {
    const int     m = n32(x.shape().outer()), n = n32(x.shape().inner());
    constexpr int kBlock = 4;  // rows per thread: measured best of 4 .. 32
    const int     blocks = (m + kBlock - 1) / kBlock;
    Tensor        part   = temp(std::int64_t{blocks} * n);
    rt().run(
        "rmsnorm_bwd",
        g(std::int64_t{blocks} * 16),
        16,
        f(x),
        f(w),
        f(inv),
        f(dy),
        f(dx),
        f(part),
        m,
        n,
        kBlock,
        LocalBytes{static_cast<std::size_t>(n) * sizeof(float)}
    );
    rt().run("col_sums", cols(n), 256, f(part), f(dw), blocks, n);
    done();
}

std::size_t groups256(std::int64_t n) {  // global size: whole 256-wide groups covering n
    return static_cast<std::size_t>((n + 255) / 256) * 256;
}

void muon_momentum(
    const Tensor& g, Tensor& m, Tensor& u, Tensor& part, int rows, int cols, bool trans, float beta
) {
    rt().run(
        "muon_momentum",
        groups256(g.numel()),
        256,
        f(g),
        f(m),
        f(u),
        f(part),
        rows,
        cols,
        trans ? 1 : 0,
        beta
    );
    done();
}

void muon_normalize(Tensor& x, const Tensor& part, float eps) {
    rt().run(
        "muon_normalize",
        groups256(x.numel()),
        256,
        f(x),
        f(part),
        n32(part.numel()),
        n32(x.numel()),
        eps
    );
    done();
}

void lincomb(const Tensor& x, const Tensor& y, Tensor& out, float a, float b) {
    rt().run("lincomb", g(x.numel()), kLocal, f(x), f(y), f(out), n32(x.numel()), a, b);
    done();
}

void muon_update(
    Tensor& w, Tensor& gr, const Tensor& o, int rows, int cols, bool trans, float lr, float keep
) {
    rt().run(
        "muon_update", g(w.numel()), kLocal, f(w), f(gr), f(o), rows, cols, trans ? 1 : 0, lr, keep
    );
    done();
}

// One launch for every problem: 64 x 64 output tiles, a 16 x 16 work-group computing 4 x 4 each.
// Descriptors (14 words per problem) are uploaded once.
void gemm_batched(ops::GemmBatch& gb, const std::vector<cpu::GemmProblem>& probs) {
    if (!gb.table.defined()) {
        std::vector<std::uint32_t> d;
        for (std::size_t i = 0; i < probs.size(); ++i) {
            const auto&                 p  = probs[i];
            const ops::GemmBatch::Item& it = gb.items[i];
            float                       al = p.alpha, be = p.beta;
            std::uint32_t               ab = 0, bb = 0;
            std::memcpy(&ab, &al, 4);
            std::memcpy(&bb, &be, 4);
            d.insert(
                d.end(),
                {f(*it.a),
                 static_cast<std::uint32_t>(p.ars),
                 static_cast<std::uint32_t>(p.acs),
                 f(*it.b),
                 static_cast<std::uint32_t>(p.brs),
                 static_cast<std::uint32_t>(p.bcs),
                 f(*it.c),
                 static_cast<std::uint32_t>(p.crs),
                 it.e != nullptr ? f(*it.e) : 0U,
                 static_cast<std::uint32_t>(p.m),
                 static_cast<std::uint32_t>(p.n),
                 static_cast<std::uint32_t>(p.k),
                 ab,
                 bb}
            );
        }
        Tensor host =
            Tensor::empty({static_cast<std::int64_t>(d.size())}, DType::I32, Device::cpu());
        std::memcpy(host.i32(), d.data(), d.size() * sizeof(std::uint32_t));
        gb.table = host.to(Device::igpu());
    }
    const int tiles_m = (gb.max_m + 63) / 64, tiles_n = (gb.max_n + 63) / 64;
    rt().run2(
        "gemm_batched",
        static_cast<std::size_t>(tiles_n) * 16,
        static_cast<std::size_t>(tiles_m) * 16 * probs.size(),
        16,
        16,
        f(gb.table),
        tiles_m
    );
    done();
}

namespace {

// The (in, out) pairs of the `symmetric` kernel, in the order of NewtonSchulz::Group::table.
enum class Mirror : std::uint8_t { Gram, Poly, GramToNext, GramToX };

}  // namespace

std::vector<ops::NewtonSchulz::Item*> newton_schulz_groups(ops::NewtonSchulz& ns) {
    std::vector<ops::NewtonSchulz::Item*>            rest;
    std::map<std::int64_t, std::vector<std::size_t>> by_size;
    for (std::size_t i = 0; i < ns.items.size(); ++i) {
        const Shape& s = ns.items[i].x.shape();
        if (s[1] >= 32 && s[1] % 16 == 0 && s[0] % 4 == 0) {
            by_size[s[1]].push_back(i);
        } else {
            rest.push_back(&ns.items[i]);
        }
    }
    for (const auto& [n, items] : by_size) {
        std::vector<std::uint32_t> pairs;
        for (const Mirror which :
             {Mirror::Gram, Mirror::Poly, Mirror::GramToNext, Mirror::GramToX}) {
            for (const std::size_t i : items) {
                const ops::NewtonSchulz::Item& it = ns.items[i];
                pairs.push_back(f(which == Mirror::Poly ? it.poly : it.gram));
                pairs.push_back(
                    f(which == Mirror::Gram         ? it.gram
                      : which == Mirror::Poly       ? it.poly
                      : which == Mirror::GramToNext ? it.next
                                                    : it.x)
                );
            }
        }
        Tensor host = Tensor::empty({n64(pairs.size())}, DType::I32, Device::cpu());
        std::memcpy(host.i32(), pairs.data(), pairs.size() * sizeof(std::uint32_t));
        ns.groups.push_back({items, host.to(Device::igpu())});
    }
    return rest;
}

// The tiles of all matrices of a stage go out together: those of one small matrix would not fill
// the GPU. G and P = a I + G (b I + c G) are symmetric, so only their lower halves are computed,
// and the terms in I cost no product: X P is the whole update.
void newton_schulz(ops::NewtonSchulz& ns, const ops::NewtonSchulz::Group& group, int steps) {
    using Tiles     = std::vector<Runtime::Tile>;
    const int n     = n32(ns.items[group.items[0]].x.shape()[1]);
    const int count = n32(n64(group.items.size()));

    const auto at = [n](const Tensor& t, int row, int col) {
        return t.arena_offset() + static_cast<Off>(((std::int64_t{row} * n) + col) * 4);
    };
    // tile(row, col) for the 16 x 32 tiles of an [m, n] matrix or of its lower half. Last tiles
    // that do not fit are moved back. An even number of them, for the thread pairs (Runtime::Tile).
    const auto add = [n](Tiles& out, int m, bool lower, auto tile) {
        const std::size_t before = out.size();
        for (int row = 0; row < m; row += 16) {
            for (int col = 0; col < n && (!lower || col < row + 16); col += 32) {
                out.push_back(tile(std::min(row, m - 16), std::min(col, n - 32)));
            }
        }
        if ((out.size() - before) % 2 != 0) {
            out.push_back(out.back());
        }
    };
    // out = scale * in + diagonal * I, with the upper half of `in` taken from the lower
    const auto mirror = [&](Mirror which, float scale, float diagonal) {
        const std::size_t tiles = g(std::int64_t{n / 16} * (n / 16));
        const auto        from  = static_cast<std::uint32_t>(static_cast<int>(which) * 2 * count);
        rt().run(
            "symmetric", g(count) * tiles * 256, 256, f(group.table) + from, n, scale, diagonal
        );
    };
    for (int k = 0; k < steps; ++k) {
        Tiles gram, poly, step;
        for (const std::size_t i : group.items) {
            const ops::NewtonSchulz::Item& it   = ns.items[i];
            const Tensor&                  x    = k % 2 == 0 ? it.x : it.next;
            const Tensor&                  next = k % 2 == 0 ? it.next : it.x;
            const int                      m    = n32(x.shape()[0]);
            add(gram, n, true, [&](int row, int col) {
                return Runtime::Tile{
                    at(x, 0, row), n, at(x, 0, col), n, at(it.gram, row, col), n, m
                };
            });
            add(poly, n, true, [&](int row, int col) {  // `next` holds b I + c G for now
                return Runtime::Tile{
                    at(it.gram, row, 0), n, at(next, 0, col), n, at(it.poly, row, col), n, n
                };
            });
            add(step, m, false, [&](int row, int col) {
                return Runtime::Tile{
                    at(x, row, 0), n, at(it.poly, 0, col), n, at(next, row, col), n, n
                };
            });
        }
        rt().gemmt_tiles(gram);
        mirror(Mirror::Gram, 1.0F, 0.0F);
        mirror(k % 2 == 0 ? Mirror::GramToNext : Mirror::GramToX, ns.c, ns.b);
        rt().gemm_tiles(poly);
        mirror(Mirror::Poly, 1.0F, ns.a);
        rt().gemm_tiles(step);
    }
    done();
}

void cglru_fwd(const Tensor& p, const Tensor& h0, Tensor& h, Tensor& last, int B, int T, int w) {
    rt().run("cglru_fwd", g(std::int64_t{B} * w), kLocal, f(p), f(h0), f(h), f(last), B, T, w);
    done();
}

void cglru_bwd(
    const Tensor& p,
    const Tensor& h0,
    const Tensor& h,
    const Tensor& dh,
    Tensor&       dp,
    int           B,
    int           T,
    int           w
) {
    rt().run("cglru_bwd", g(std::int64_t{B} * w), kLocal, f(p), f(h0), f(h), f(dh), f(dp), B, T, w);
    done();
}

void concat_cols(const Tensor& a, const Tensor& b, Tensor& y) {
    const int m = n32(a.shape().outer()), na = n32(a.shape().inner()), nb = n32(b.shape().inner());
    rt().run("concat_cols", g(y.numel()), kLocal, f(a), f(b), f(y), m, na, nb);
    done();
}

void split_cols(const Tensor& y, Tensor& a, Tensor& b) {
    const int m = n32(a.shape().outer()), na = n32(a.shape().inner()), nb = n32(b.shape().inner());
    rt().run("split_cols", g(y.numel()), kLocal, f(y), f(a), f(b), m, na, nb);
    done();
}

void pair_mul_fwd(const Tensor& x, const Tensor& gate, Tensor& y) {
    const int m = n32(x.shape().outer()), w = n32(gate.shape().inner());
    rt().run("pair_mul_fwd", g(std::int64_t{m} * w), kLocal, f(x), f(gate), f(y), m, w);
    done();
}

void pair_mul_bwd(const Tensor& x, const Tensor& gate, const Tensor& dy, Tensor& dx, Tensor& dg) {
    const int m = n32(x.shape().outer()), w = n32(gate.shape().inner());
    rt().run(
        "pair_mul_bwd", g(std::int64_t{m} * w), kLocal, f(x), f(gate), f(dy), f(dx), f(dg), m, w
    );
    done();
}

void rope(
    const Tensor& x, Tensor& y, int rows, int T, int H, int dh, float theta, float sign, int offset
) {
    const std::int64_t n = static_cast<std::int64_t>(rows) * H * (dh / 2);
    rt().run("rope", g(n), kLocal, f(x), f(y), rows, T, H, dh, theta, sign, offset);
    done();
}

void cache_write(const Tensor& x, Tensor& cache, int B, int Tmax, int d, int t) {
    rt().run("cache_write", g(x.numel()), kLocal, f(x), f(cache), B, Tmax, d, t);
    done();
}

// One 32-lane work-group per (row, head): lanes over the dh entries, keys looped.
void attend_one(
    const Tensor& q,
    const Tensor& kc,
    const Tensor& vc,
    const Tensor& scale,
    Tensor&       o,
    int           B,
    int           Tmax,
    int           H,
    int           dh,
    int           t,
    int           window
) {
    const bool        blocks = dh == 16 || dh == 32;
    const std::size_t lanes  = blocks ? 16 : 32;
    rt().run(
        blocks ? "attend_one16" : "attend_one",
        static_cast<std::size_t>(B) * static_cast<std::size_t>(H) * lanes,
        lanes,
        f(q),
        f(kc),
        f(vc),
        f(scale),
        f(o),
        B,
        Tmax,
        H,
        dh,
        t,
        window
    );
    done();
}

void scale_rows(const Tensor& x, const Tensor& gate, Tensor& y, bool accumulate) {
    const int m = n32(x.shape().outer()), n = n32(x.shape().inner());
    rt().run("scale_rows", g(x.numel()), kLocal, f(x), f(gate), f(y), m, n, accumulate ? 1 : 0);
    done();
}

void row_dots(const Tensor& a, const Tensor& b, Tensor& out) {
    const int m = n32(a.shape().outer()), n = n32(a.shape().inner());
    rt().run("row_dots", g(m), kLocal, f(a), f(b), f(out), m, n);
    done();
}

void gelu_fwd(const Tensor& x, Tensor& y) {
    rt().run("gelu_fwd", g(x.numel()), kLocal, f(x), f(y), n32(x.numel()));
    done();
}

void gelu_bwd(const Tensor& x, const Tensor& dy, Tensor& dx) {
    rt().run("gelu_bwd", g(x.numel()), kLocal, f(x), f(dy), f(dx), n32(x.numel()));
    done();
}

void swiglu_fwd(const Tensor& z, Tensor& y) {
    const int m = n32(y.shape().outer()), fw = n32(y.shape().inner());
    rt().run("swiglu_fwd", g(y.numel()), kLocal, f(z), f(y), m, fw);
    done();
}

void swiglu_bwd(const Tensor& z, const Tensor& dy, Tensor& dz) {
    const int m = n32(dy.shape().outer()), fw = n32(dy.shape().inner());
    rt().run("swiglu_bwd", g(dy.numel()), kLocal, f(z), f(dy), f(dz), m, fw);
    done();
}

void lru_fwd(
    const Tensor& x,
    const Tensor& nu,
    const Tensor& h0,
    Tensor&       h,
    Tensor&       last,
    int           B,
    int           T,
    int           d
) {
    rt().run("lru_fwd", g(std::int64_t{B} * d), kLocal, f(x), f(nu), f(h0), f(h), f(last), B, T, d);
    done();
}

void lru_bwd(
    const Tensor& x,
    const Tensor& nu,
    const Tensor& h0,
    const Tensor& h,
    const Tensor& dh,
    Tensor&       dx,
    Tensor&       dnu,
    int           B,
    int           T,
    int           d
) {
    Tensor part = temp(std::int64_t{B} * d);
    rt().run(
        "lru_bwd",
        g(std::int64_t{B} * d),
        kLocal,
        f(x),
        f(nu),
        f(h0),
        f(h),
        f(dh),
        f(dx),
        f(part),
        B,
        T,
        d
    );
    rt().run("lru_dnu", g(d), kLocal, f(nu), f(part), f(dnu), B, d);
    done();
}

void embedding_fwd(const Tensor& ids, const Tensor& w, Tensor& y, int n, int d, int vocab) {
    rt().run("embed_fwd", g(std::int64_t{n} * d), kLocal, f(ids), f(w), f(y), n, d, vocab);
    done();
}

void embedding_bwd(const Tensor& ids, const Tensor& dy, Tensor& dw, int n, int d, int vocab) {
    // Group the token positions by id with a counting sort on the host. Memory is shared, so the
    // GPU reads the result in place; the sort takes microseconds, less than launching one on the
    // GPU. An id with many tokens (padding) is split into chunks of at most kChunk rows, summed in
    // parallel into partial rows, then added up in a fixed order: one thread looping over all
    // its rows would take the whole step.
    constexpr int             kChunk = 64;
    const std::int32_t*       id     = ids.i32();  // waits for the queue
    std::vector<std::int32_t> start(static_cast<std::size_t>(vocab) + 1, 0);
    const auto                valid = [&](int r) {
        return id[r] >= 0 && id[r] < vocab;
    };
    for (int r = 0; r < n; ++r) {
        if (valid(r)) {
            ++start[static_cast<std::size_t>(id[r]) + 1];
        }
    }
    int chunks = 0, slots = 0, sums = 0;
    for (int v = 0; v < vocab; ++v) {
        const int k = (start[static_cast<std::size_t>(v) + 1] + kChunk - 1) / kChunk;
        chunks += k;
        slots += k > 1 ? k : 0;
        sums += k > 1 ? 1 : 0;
    }
    Tensor table = temp(std::int64_t{n} + (4 * std::int64_t{chunks}) + (3 * std::int64_t{sums}));
    std::int32_t* order = reinterpret_cast<std::int32_t*>(table.raw());
    std::int32_t* chunk = order + n;             // (id, first, count, slot) per chunk
    std::int32_t* sum   = chunk + (4 * chunks);  // (id, first slot, slots) per split id
    int           c = 0, slot = 0, s = 0;
    for (int v = 0; v < vocab; ++v) {
        const std::int32_t count = start[static_cast<std::size_t>(v) + 1];
        const std::int32_t first = start[static_cast<std::size_t>(v)];
        const int          k     = (count + kChunk - 1) / kChunk;
        if (k > 1) {
            sum[(3 * s) + 0] = v;
            sum[(3 * s) + 1] = slot;
            sum[(3 * s) + 2] = k;
            ++s;
        }
        for (int i = 0; i < k; ++i, ++c) {
            chunk[(4 * c) + 0] = v;
            chunk[(4 * c) + 1] = first + (i * kChunk);
            chunk[(4 * c) + 2] = std::min(kChunk, count - (i * kChunk));
            chunk[(4 * c) + 3] = k > 1 ? slot++ : -1;
        }
        start[static_cast<std::size_t>(v) + 1] += first;
    }
    for (int r = 0; r < n; ++r) {
        if (valid(r)) {
            order[start[static_cast<std::size_t>(id[r])]++] = r;
        }
    }
    if (chunks > 0) {
        const auto slabs    = static_cast<std::size_t>((d + 63) / 64);
        const auto order_at = f(table);
        const auto chunk_at = order_at + static_cast<std::uint32_t>(n);
        const auto sum_at   = chunk_at + static_cast<std::uint32_t>(4 * chunks);
        Tensor     part     = temp(std::max<std::int64_t>(1, std::int64_t{slots} * d));
        rt().run(
            "embed_bwd",
            static_cast<std::size_t>(chunks) * slabs * 16,
            16,
            order_at,
            chunk_at,
            f(dy),
            f(dw),
            f(part),
            d
        );
        if (sums > 0) {
            rt().run(
                "embed_bwd_sum",
                static_cast<std::size_t>(sums) * slabs * 16,
                16,
                sum_at,
                f(part),
                f(dw),
                d
            );
        }
    }
    done();
}

float bce(const Tensor& p, const Tensor& t, const Tensor& mask, Tensor& dp, float weight) {
    const int n    = n32(p.numel());
    Tensor    part = temp(2 * std::int64_t{n});
    rt().run(
        "bce", g(n), kLocal, f(p), f(t), mask_off(mask), mask.defined() ? 1 : 0, f(dp), f(part), n
    );
    const auto [sum, count] = sum_pairs(part, n);
    scale(dp, count > 0 ? static_cast<float>(weight / count) : 0.0F);
    return count > 0 ? static_cast<float>(sum / count) : 0.0F;
}

float binary_accuracy(const Tensor& p, const Tensor& t, const Tensor& mask) {
    const int n    = n32(p.numel());
    Tensor    part = temp(2 * std::int64_t{n});
    rt().run(
        "bin_acc", g(n), kLocal, f(p), f(t), mask_off(mask), mask.defined() ? 1 : 0, f(part), n
    );
    const auto [hit, count] = sum_pairs(part, n);
    return count > 0 ? static_cast<float>(hit / count) : 0.0F;
}

float softmax_xent(
    const Tensor& logits,
    const Tensor& target,
    const Tensor& mask,
    Tensor&       dl,
    int           m,
    int           V,
    float         weight
) {
    Tensor part = temp((2 * std::int64_t{m}) + 1);  // (loss, valid) per row, then the mask's count
    const std::uint32_t valid = f(part) + static_cast<std::uint32_t>(2 * m);
    if (mask.defined()) {
        rt().run("mask_count", 256, 256, f(mask), m, valid);
    }
    rt().run(
        "xent",
        g(std::int64_t{m} * 16),
        16,
        f(logits),
        f(target),
        mask_off(mask),
        mask.defined() ? 1 : 0,
        valid,
        f(dl),
        f(part),
        V,
        mask.defined() ? weight : weight / static_cast<float>(m)
    );
    const auto [sum, count] = sum_pairs(part, m);
    return count > 0 ? static_cast<float>(sum / count) : 0.0F;
}

void weighted_xent(
    const Tensor& logits,
    const Tensor& target,
    const Tensor& weight,
    Tensor&       nll,
    Tensor&       dl,
    int           m,
    int           V
) {
    const bool grad = dl.defined();
    rt().run(
        "wxent",
        g(std::int64_t{m} * 16),
        16,
        f(logits),
        f(target),
        grad ? f(weight) : 0U,
        f(nll),
        grad ? f(dl) : 0U,
        grad ? 1 : 0,
        V
    );
    done();
}

float token_accuracy(const Tensor& logits, const Tensor& target, const Tensor& mask, int m, int V) {
    Tensor part = temp(2 * std::int64_t{m});
    rt().run(
        "token_acc",
        g(m),
        kLocal,
        f(logits),
        f(target),
        mask_off(mask),
        mask.defined() ? 1 : 0,
        f(part),
        m,
        V
    );
    const auto [hit, count] = sum_pairs(part, m);
    return count > 0 ? static_cast<float>(hit / count) : 0.0F;
}

float sequence_accuracy(
    const Tensor& logits, const Tensor& target, const Tensor& mask, int B, int T, int V
) {
    // every row in parallel (token_acc), then each sequence over its rows
    const int m    = B * T;
    Tensor    rows = temp(2 * std::int64_t{m});
    rt().run(
        "token_acc",
        g(m),
        kLocal,
        f(logits),
        f(target),
        mask_off(mask),
        mask.defined() ? 1 : 0,
        f(rows),
        m,
        V
    );
    Tensor part = temp(2 * std::int64_t{B});
    rt().run("seq_acc", g(B), kLocal, f(rows), f(part), B, T);
    const auto [hit, count] = sum_pairs(part, B);
    return count > 0 ? static_cast<float>(hit / count) : 0.0F;
}

void fill(Tensor& x, float v) {
    rt().run("fill", g(x.numel()), kLocal, f(x), n32(x.numel()), v);
    done();
}

void copy(const Tensor& src, Tensor& dst) {
    const auto words = static_cast<std::int64_t>(src.bytes() / 4);
    rt().run("copy_f", g(words), kLocal, f(src), f(dst), n32(words));
    done();
}

void scale(Tensor& x, float a) {
    rt().run("scale", g(x.numel()), kLocal, f(x), n32(x.numel()), a);
    done();
}

void scale_by(Tensor& x, const Tensor& s) {
    rt().run("scale_by", g(x.numel()), kLocal, f(x), n32(x.numel()), f(s));
    done();
}

void axpy(const Tensor& x, Tensor& y, float a) {
    rt().run("axpy", g(x.numel()), kLocal, f(x), f(y), n32(x.numel()), a);
    done();
}

void dot_acc(const Tensor& x, const Tensor& y, Tensor& out) {
    constexpr int kGroups = 64;  // 64 work-groups of 256: partials, then one reduction
    Tensor        part    = temp(kGroups);
    rt().run("dot_part", g(kGroups * 256), 256, f(x), f(y), n32(x.numel()), f(part));
    rt().run("reduce_into", 1, 1, f(part), kGroups, f(out));
    done();
}

void sum_squares_acc(const std::vector<const Tensor*>& xs, Tensor& out) {
    // Table of (offset, length) chunks, rebuilt only when the tensor set changes.
    static std::vector<std::uint32_t> key;
    static Tensor                     table, part;
    std::vector<std::uint32_t>        now;
    for (const Tensor* x : xs) {
        for_chunks(x->numel(), [&](std::uint32_t at, std::uint32_t n) {
            now.insert(now.end(), {f(*x) + at, n});
        });
    }
    if (now != key) {
        Tensor host =
            Tensor::empty({static_cast<std::int64_t>(now.size())}, DType::I32, Device::cpu());
        std::memcpy(host.i32(), now.data(), now.size() * sizeof(std::uint32_t));
        table = host.to(Device::igpu());
        part  = temp(static_cast<std::int64_t>(now.size() / 2));
        key   = now;
    }
    const int count = static_cast<int>(now.size() / 2);
    rt().run("sumsq_multi", static_cast<std::size_t>(count) * 16, 16, f(table), f(part));
    rt().run("reduce_into", 1, 1, f(part), count, f(out));
    done();
}

void adam_multi(const std::vector<ops::AdamItem>& items, const cpu::AdamArgs& a) {
    static CachedTable         table;
    std::vector<std::uint32_t> chunks;
    for (const ops::AdamItem& it : items) {
        for_chunks(it.w->numel(), [&](std::uint32_t at, std::uint32_t n) {
            chunks.insert(
                chunks.end(),
                {f(*it.w) + at, f(*it.g) + at, f(*it.m) + at, f(*it.v) + at, n, it.decay ? 1U : 0U}
            );
        });
    }
    rt().run(
        "adam_multi",
        chunks.size() / 6 * 16,
        16,
        table(chunks),
        a.lr,
        a.beta1,
        a.beta2,
        a.eps,
        a.weight_decay,
        a.bias1,
        a.bias2
    );
    done();
}

double dot(const Tensor& x, const Tensor& y) {
    Tensor out = Tensor::zeros({1}, DType::F32, Device::igpu());
    dot_acc(x, y, out);
    return out.f32()[0];
}

void adam_step(Tensor& w, const Tensor& gr, Tensor& m, Tensor& v, const cpu::AdamArgs& a) {
    rt().run(
        "adam",
        g(w.numel()),
        kLocal,
        f(w),
        f(gr),
        f(m),
        f(v),
        n32(w.numel()),
        a.lr,
        a.beta1,
        a.beta2,
        a.eps,
        a.weight_decay,
        a.bias1,
        a.bias2
    );
    done();
}

void sphere_project(const Tensor& w, Tensor& gr, int rows, int cols, bool by_cols) {
    rt().run(
        "sphere_project", g(by_cols ? cols : rows), kLocal, f(w), f(gr), rows, cols, by_cols ? 1 : 0
    );
    done();
}

void sphere_normalize(Tensor& w, int rows, int cols, bool by_cols) {
    rt().run(
        "sphere_normalize", g(by_cols ? cols : rows), kLocal, f(w), rows, cols, by_cols ? 1 : 0
    );
    done();
}

void sphere_adam(const std::vector<ops::SphereAdamItem>& items, const cpu::AdamArgs& a) {
    static CachedTable         col_table, row_table;
    std::vector<std::uint32_t> by_cols, by_rows;
    for (const ops::SphereAdamItem& it : items) {
        const auto rows = static_cast<std::uint32_t>(it.w->shape().outer());
        const auto cols = static_cast<std::uint32_t>(it.w->shape().inner());
        const auto add  = [&](std::vector<std::uint32_t>& table, std::uint32_t at) {
            table.insert(table.end(), {f(*it.w) + at, f(*it.g) + at, f(*it.m) + at, f(*it.v) + at});
        };
        if (it.by_cols) {
            for (std::uint32_t c = 0; c < cols; c += 16) {
                add(by_cols, c);
                by_cols.insert(by_cols.end(), {rows, cols, std::min(16U, cols - c)});
            }
        } else {
            const std::uint32_t some = std::max(1U, 2048 / cols);  // about 2048 values per thread
            for (std::uint32_t r = 0; r < rows; r += some) {
                add(by_rows, r * cols);
                by_rows.insert(by_rows.end(), {std::min(some, rows - r), cols});
            }
        }
    }
    const auto run = [&](const char* kernel, std::size_t groups, int size, std::uint32_t table) {
        const auto local = static_cast<std::size_t>(size);
        rt().run(
            kernel, groups * local, local, table, a.lr, a.beta1, a.beta2, a.eps, a.bias1, a.bias2
        );
    };
    if (!by_cols.empty()) {
        run("sphere_adam_cols", by_cols.size() / 7, 256, col_table(by_cols));
    }
    if (!by_rows.empty()) {
        run("sphere_adam_rows", by_rows.size() / 6, 16, row_table(by_rows));
    }
    done();
}

}  // namespace ml::igpu
