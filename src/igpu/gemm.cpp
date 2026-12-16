// Matrix products on the iGPU: which tiles, in which order, in which blocks. The products of one
// 16 x 32 output tile are the assembly kernels of tools/isagen.cpp; this file decides how to feed
// them.
//
// Around 670 tiles run at once, and the speed depends on how much of A and B those threads share in
// the L3 cache. Two tools keep it near the peak at any size, as in oneDNN:
//   - the order of the tiles: along a Hilbert curve, tiles that run together are close in rows and
//   in
//     columns, so they share both A and B;
//   - blocks of the summed dimension, one after the other, each adding to C: the threads stay close
//     together and reread what is still in the cache.
// Both cost a little, so products that fit the cache skip them. Measured with bench/matmul.

#include <algorithm>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include "igpu/runtime.hpp"

namespace ml::igpu {

namespace {

constexpr std::size_t kCacheBytes = 3 << 20;  // of the 3.8 MB L3
constexpr int         kSumBlock   = 2048;     // A B: longest sum in one pass
constexpr int         kRowBlock   = 1024;     // A^T B: shared rows per block or slice
constexpr int         kManyTiles  = 2000;     // enough to keep the GPU busy for several rounds
constexpr int         kMinPieces  = 512;      // fewer threads than this leave the GPU half empty

using Order = std::vector<std::pair<int, int>>;  // (row, column) of every tile

// Generalized Hilbert curve over the rectangle spanned by (ax, ay) and (bx, by), from (x, y).
// After J. Cerveny, https://github.com/jakubcerveny/gilbert
void hilbert(Order& out, int x, int y, int ax, int ay, int bx, int by) {
    const auto sign = [](int v) {
        return (v > 0) - (v < 0);
    };
    const int w = std::abs(ax + ay), h = std::abs(bx + by);
    const int dax = sign(ax), day = sign(ay), dbx = sign(bx), dby = sign(by);
    if (h == 1 || w == 1) {
        const int n = h == 1 ? w : h, dx = h == 1 ? dax : dbx, dy = h == 1 ? day : dby;
        for (int i = 0; i < n; ++i) {
            out.emplace_back(x + (i * dx), y + (i * dy));
        }
        return;
    }
    int ax2 = ax / 2, ay2 = ay / 2, bx2 = bx / 2, by2 = by / 2;
    if (2 * w > 3 * h) {  // long: two halves side by side
        if (std::abs(ax2 + ay2) % 2 != 0 && w > 2) {
            ax2 += dax;
            ay2 += day;
        }
        hilbert(out, x, y, ax2, ay2, bx, by);
        hilbert(out, x + ax2, y + ay2, ax - ax2, ay - ay2, bx, by);
        return;
    }
    if (std::abs(bx2 + by2) % 2 != 0 && h > 2) {
        bx2 += dbx;
        by2 += dby;
    }
    hilbert(out, x, y, bx2, by2, ax2, ay2);
    hilbert(out, x + bx2, y + by2, ax, ay, bx - bx2, by - by2);
    hilbert(
        out,
        x + (ax - dax) + (bx2 - dbx),
        y + (ay - day) + (by2 - dby),
        -bx2,
        -by2,
        -(ax - ax2),
        -(ay - ay2)
    );
}

// Every tile of a rows x cols grid, along a Hilbert curve or row by row. Kept between calls: a
// model uses few shapes, and building the list would cost as much as a small product.
const Order& tile_order(int rows, int cols, bool along_curve) {
    static std::map<std::tuple<int, int, bool>, Order> known;
    Order&                                             order = known[{rows, cols, along_curve}];
    if (!order.empty()) {
        return order;
    }
    order.reserve(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols));
    if (along_curve && rows >= cols) {
        hilbert(order, 0, 0, rows, 0, 0, cols);
    } else if (along_curve) {
        hilbert(order, 0, 0, 0, cols, rows, 0);
    } else {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                order.emplace_back(r, c);
            }
        }
    }
    return order;
}

// Length of the blocks that split n into parts of at most `most`, rounded up to `multiple`.
int block_length(int n, int most, int multiple) {
    const int parts = (n + most - 1) / most;
    return ((n + parts - 1) / parts + multiple - 1) / multiple * multiple;
}

bool aligned16(Off o, int ld) {
    return o % 16 == 0 && ld % 4 == 0;
}

Off floats(std::int64_t n) {  // in bytes
    return static_cast<Off>(n * 4);
}

// The job record of a tile. Built here and copied to the table in one piece: the table is mapped
// GPU memory, slow to write in bits and very slow to read.
Job make_job(const Runtime::Tile& t, int steps) {
    const Off ldc = floats(t.ldc);
    return {
        {t.a,
         floats(t.lda),
         t.b,
         floats(t.ldb),
         t.c,
         ldc,
         static_cast<Off>(steps),
         t.c,  // the adding kernels: what to add, here C itself
         ldc}
    };
}

void check_pairs(const std::vector<Runtime::Tile>& tiles) {
    for (std::size_t i = 0; i + 1 < tiles.size(); i += 2) {
        if (tiles[i].inner != tiles[i + 1].inner) {
            throw std::runtime_error("igpu: paired GEMM tiles need the same inner length");
        }
    }
}
}  // namespace

void Runtime::gemm_generic(
    Off   a,
    int   a_rs,
    int   a_cs,
    Off   b,
    int   b_rs,
    int   b_cs,
    Off   c,
    int   c_rs,
    int   m,
    int   n,
    int   k,
    float beta
) {
    cl_kernel kk = kernel("gemm_generic");
    set_args(kk, 1, a / 4, a_rs, a_cs, b / 4, b_rs, b_cs, c / 4, c_rs, m, n, k, beta);
    enqueue2(kk, static_cast<std::size_t>(n), static_cast<std::size_t>(m), 16, 16);
}

void Runtime::transpose(Off src, Off dst, int rows, int cols) {
    const auto round16 = [](int n) {
        return static_cast<std::size_t>((n + 15) / 16 * 16);
    };
    run2("transpose", round16(cols), round16(rows), 16, 16, src / 4, dst / 4, rows, cols);
}

// Writes the jobs make(0) .. make(n - 1) and runs `k` on them, some thousands at a time: the table
// is finite, and the GPU starts on the first ones while the rest are written.
template <class F>
void Runtime::run_jobs(Isa k, std::size_t n, F make) {
    constexpr std::size_t kBatch = 1 << 16;  // even, so thread pairs stay together
    for (std::size_t from = 0; from < n; from += kBatch) {
        const std::size_t count = std::min(kBatch, n - from);
        if (jobs_top_ + count > max_jobs_) {
            sync();  // everything queued has run: the table can be reused
            jobs_top_ = 0;
        }
        Job* out = jobs_ + jobs_top_;
        for (std::size_t i = 0; i < count; ++i) {
            out[i] = make(from + i);
        }
        dispatch(k, jobs_top_, static_cast<std::uint32_t>(count));
        jobs_top_ += static_cast<std::uint32_t>(count);
    }
}

void Runtime::gemm_tiles(const std::vector<Tile>& tiles) {
    check_pairs(tiles);
    run_jobs(Isa::Gemm, tiles.size(), [&](std::size_t i) {
        return make_job(tiles[i], tiles[i].inner / 16);
    });
}

void Runtime::gemmt_tiles(const std::vector<Tile>& tiles) {
    check_pairs(tiles);
    run_jobs(Isa::Gemmt, tiles.size(), [&](std::size_t i) {
        return make_job(tiles[i], tiles[i].inner / 4);
    });
}

void Runtime::gemm(Off a, int lda, Off b, int ldb, Off c, int ldc, int m, int n, int k, bool acc) {
    if (m == 0 || n == 0) {
        return;
    }
    const int m0 = m / 16 * 16, n0 = n / 32 * 32, k0 = k / 16 * 16;  // the part whole tiles cover
    if (m0 == 0 || n0 == 0 || k0 == 0 || !aligned16(a, lda) || !aligned16(b, ldb)
        || !aligned16(c, ldc)) {
        gemm_generic(a, lda, 1, b, ldb, 1, c, ldc, m, n, k, acc ? 1.0F : 0.0F);
        return;
    }
    const bool b_fits =
        static_cast<std::size_t>(n0) * static_cast<std::size_t>(k0) * 4 <= kCacheBytes;
    const Order& order  = tile_order(m0 / 16, n0 / 32, /*along_curve=*/!b_fits);
    const int    length = block_length(k0, kSumBlock, 16);
    for (int from = 0; from < k0; from += length) {
        run_jobs(acc || from > 0 ? Isa::GemmAdd : Isa::Gemm, order.size(), [&](std::size_t i) {
            const auto [row, col] = order[i];
            const Tile t{
                a + floats((std::int64_t{row} * 16 * lda) + from),
                lda,
                b + floats((std::int64_t{from} * ldb) + (col * 32)),
                ldb,
                c + floats((std::int64_t{row} * 16 * ldc) + (col * 32)),
                ldc,
                std::min(length, k0 - from)
            };
            return make_job(t, t.inner / 16);
        });
    }
    // the edges: the rest of the sum, then the last columns, then the last rows
    const float beta = acc ? 1.0F : 0.0F;
    if (k0 < k) {
        const Off ak = a + floats(k0), bk = b + floats(std::int64_t{k0} * ldb);
        gemm_generic(ak, lda, 1, bk, ldb, 1, c, ldc, m0, n0, k - k0, 1.0F);
    }
    if (n0 < n) {
        gemm_generic(a, lda, 1, b + floats(n0), ldb, 1, c + floats(n0), ldc, m0, n - n0, k, beta);
    }
    if (m0 < m) {
        const Off am = a + floats(std::int64_t{m0} * lda), cm = c + floats(std::int64_t{m0} * ldc);
        gemm_generic(am, lda, 1, b, ldb, 1, cm, ldc, m - m0, n, k, beta);
    }
}

void Runtime::gemm_nt(Off a, Off b, Off c, int m, int n, int k, bool acc) {
    if (m == 0 || n == 0) {
        return;
    }
    if (m < 16 || n < 32 || k < 16 || !aligned16(a, k) || !aligned16(c, n)) {
        gemm_generic(a, k, 1, b, 1, k, c, n, m, n, k, acc ? 1.0F : 0.0F);
        return;
    }
    const std::size_t bytes = static_cast<std::size_t>(k) * static_cast<std::size_t>(n) * 4;
    if (bytes > tr_tmp_bytes_) {
        if (tr_tmp_bytes_ != 0) {
            release(tr_tmp_);
        }
        tr_tmp_       = allocate(bytes);
        tr_tmp_bytes_ = bytes;
    }
    transpose(b, tr_tmp_, n, k);
    gemm(a, k, tr_tmp_, n, c, n, m, n, k, acc);
}

void Runtime::gemmt(Off a, int lda, Off b, int ldb, Off c, int ldc, int m, int k, int n, bool acc) {
    if (k == 0 || n == 0) {
        return;
    }
    if (n < 32 && m >= 4096 && k * n <= 4096) {
        // Few output columns, many rows (temperature weights of long batches): blocks of rows
        // make partial products of every output, then a reduce adds them in order. Each block
        // reads its rows once; one work-group per output would read whole columns k * n times.
        constexpr int     kRows  = 64;
        const int         blocks = (m + kRows - 1) / kRows;
        const std::size_t bytes =
            static_cast<std::size_t>(blocks) * static_cast<std::size_t>(k * n) * 4;
        // per call, not kept: a buffer kept for good would split the free arena. Releasing it
        // right after the launches is safe (in-order queue).
        const Off part = allocate(bytes);
        run("gemmt_rows",
            static_cast<std::size_t>(blocks) * 256,
            256,
            a / 4,
            lda,
            b / 4,
            ldb,
            part / 4,
            m,
            k,
            n,
            kRows);
        run("gemmt_rows_sum",
            (static_cast<std::size_t>(k * n) + 63) / 64 * 64,
            64,
            part / 4,
            c / 4,
            ldc,
            k,
            n,
            blocks,
            acc ? 1 : 0);
        release(part);
        return;
    }
    if (n < 32 && m >= 256) {
        // Few output columns (e.g. temperature weights): one work-group per output reduces over
        // the shared rows, instead of one work-item looping over them.
        run("gemmt_small",
            static_cast<std::size_t>(k) * static_cast<std::size_t>(n) * 256,
            256,
            a / 4,
            lda,
            b / 4,
            ldb,
            c / 4,
            ldc,
            m,
            k,
            n,
            acc ? 1 : 0);
        return;
    }
    const int m0 = m / 4 * 4, k0 = k / 16 * 16, n0 = n / 32 * 32;  // the part whole tiles cover
    if (m0 == 0 || k0 == 0 || n0 == 0 || !aligned16(a, lda) || !aligned16(b, ldb)
        || !aligned16(c, ldc)) {
        gemm_generic(a, 1, lda, b, ldb, 1, c, ldc, k, n, m, acc ? 1.0F : 0.0F);
        return;
    }
    if (m0 < m || k0 < k
        || n0 < n) {  // the edges: the last rows of the sum, then of C's columns and rows
        const float beta = acc ? 1.0F : 0.0F;
        gemmt(a, lda, b, ldb, c, ldc, m0, k0, n0, acc);
        if (m0 < m) {
            const Off am = a + floats(std::int64_t{m0} * lda),
                      bm = b + floats(std::int64_t{m0} * ldb);
            gemm_generic(am, 1, lda, bm, ldb, 1, c, ldc, k0, n0, m - m0, 1.0F);
        }
        if (n0 < n) {
            gemm_generic(
                a, 1, lda, b + floats(n0), ldb, 1, c + floats(n0), ldc, k0, n - n0, m, beta
            );
        }
        if (k0 < k) {
            const Off ck = c + floats(std::int64_t{k0} * ldc);
            gemm_generic(a + floats(k0), 1, lda, b, ldb, 1, ck, ldc, k - k0, n, m, beta);
        }
        return;
    }
    const int    tiles = (k / 16) * (n / 32);
    const Order& order = tile_order(k / 16, n / 32, /*along_curve=*/true);
    // Job i of the product over rows [from, from + rows), written to `to`.
    const auto tile_job = [&](std::size_t i, int from, int rows, Off to, int stride) {
        const auto [row, col] = order[i];
        const Tile t{
            a + floats((std::int64_t{from} * lda) + (row * 16)),
            lda,
            b + floats((std::int64_t{from} * ldb) + (col * 32)),
            ldb,
            to,
            stride,
            rows
        };
        return make_job(t, rows / 4);
    };
    const auto in_c = [&](int row, int col) {
        return c + floats((std::int64_t{row} * 16 * ldc) + (col * 32));
    };

    // Many tiles: blocks of rows one after the other, adding to C.
    if (tiles >= kManyTiles || (acc && ldc != n)) {
        const int length = block_length(m, kRowBlock, 4);
        for (int from = 0; from < m; from += length) {
            const Isa isa = acc || from > 0 ? Isa::GemmtAdd : Isa::Gemmt;
            run_jobs(isa, order.size(), [&](std::size_t i) {
                const Off to = in_c(order[i].first, order[i].second);
                return tile_job(i, from, std::min(length, m - from), to, ldc);
            });
        }
        return;
    }
    if (acc) {
        // The assembly gemmt only overwrites: compute into a reused temporary, then add it
        // into C. The in-order queue makes reusing the temporary across calls safe.
        const std::size_t bytes = static_cast<std::size_t>(k) * static_cast<std::size_t>(n) * 4;
        if (bytes > acc_tmp_bytes_) {
            if (acc_tmp_bytes_ != 0) {
                release(acc_tmp_);
            }
            acc_tmp_       = allocate(bytes);
            acc_tmp_bytes_ = bytes;
        }
        gemmt(a, lda, b, ldb, acc_tmp_, n, m, k, n, false);
        const int count = k * n;
        run("axpy",
            static_cast<std::size_t>((count + 255) / 256 * 256),
            256,
            acc_tmp_ / 4,
            c / 4,
            count,
            1.0F);
        return;
    }
    // Few tiles: slices of the rows at the same time, each into partial tiles in scratch memory,
    // then one merge adds them up. More slices while the GPU is not full, or while they stay long.
    int        slices = 1;
    const auto twice  = [&] {
        return m / (slices * 2);
    };
    const auto fits = [&] {
        return static_cast<std::size_t>(tiles * slices) * 4096 <= scratch_bytes_;
    };
    while (twice() % 4 == 0 && twice() >= 64 && fits()
           && (tiles * slices < kMinPieces || (tiles * slices < 2048 && twice() >= kRowBlock))) {
        slices *= 2;
    }
    if (slices == 1) {
        run_jobs(Isa::Gemmt, order.size(), [&](std::size_t i) {
            return tile_job(i, 0, m, in_c(order[i].first, order[i].second), ldc);
        });
        return;
    }
    const auto partials = [&](int row, int col) {  // the tile's `slices` partial sums, 2 KB each
        return scratch_ + static_cast<Off>(((row * (n / 32)) + col) * slices * 2048);
    };
    // slice by slice: threads on the same rows share the cache
    run_jobs(Isa::Gemmt, order.size() * static_cast<std::size_t>(slices), [&](std::size_t i) {
        const std::size_t tile  = i % order.size();
        const int         slice = static_cast<int>(i / order.size());
        const Off         to =
            partials(order[tile].first, order[tile].second) + static_cast<Off>(slice * 2048);
        return tile_job(tile, slice * (m / slices), m / slices, to, 32);
    });
    run_jobs(Isa::GemmtMerge, order.size(), [&](std::size_t i) {
        const auto [row, col] = order[i];
        return Job{{partials(row, col), static_cast<Off>(slices), in_c(row, col), floats(ldc)}};
    });
}

}  // namespace ml::igpu
