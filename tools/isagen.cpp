// Generator of the Xe-LP (Gen12.1, Iris Xe) assembly kernels: prints iga64 assembly for one
// kernel. iga64 encodes it (-Xauto-deps fills the software scoreboard) and the runtime swaps
// the result into the driver-compiled stub of the same name (src/igpu/runtime.cpp).
//
//   ml_isagen <kernel> > kernel.iga
//
// Every kernel has the job-table signature of kernels/jobs.cl: BTI 0 = jobs, BTI 1 = arena,
// BTI 2 = spare; `first` in r3.6. One hardware thread (a SIMD8 work-group) reads its own
// 64-byte job record. Offsets are bytes into the arena, every send is oword aligned.
// Register conventions: r1-r2 scratch, r4 scalars, r5/r8/r9 send headers, r6-r7 the job,
// r21-r84 accumulators, r126 the saved r0.
//
// Kernels:
//   ml_gemm        C[16x32] = A[16xK] B[Kx32]                 job: a, a_stride, b, b_stride, c,
//   c_stride, K/16 ml_gemm_add    C[16x32] = R + A B (R may be C)             ... + 7 r, 8 r_stride
//   ml_gemmt       C[16x32] = sum_m A[m][16] B[m][32] (A^T B)  job: a, a_stride, b, b_stride, c,
//   c_stride, M/4 ml_gemmt_add   C[16x32] = R + A^T B         ... + 7 r, 8 r_stride
//   ml_gemmt_merge C[16x32] = sum of slices (128 B per row)    job: in, slices, c,
//   c_stride
//
// The tile loops follow tiny-lm's measured layouts: two registers of each A row per send,
// accumulators alternating parity against their B register (a 5% difference on this EU).

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int kHdr   = 5;  // send header for A / generic reads
constexpr int kJob   = 6;  // r6-r7: the job record
constexpr int kHdrB  = 8;
constexpr int kHdrC  = 9;
constexpr int kArena = 1;

constexpr int kAcc  = 21;  // r21-r84: 16 rows x 4 registers
constexpr int kA    = 85;
constexpr int kB    = 102;
constexpr int kB2   = 118;  // B when A rows take two registers (r85-r116)
constexpr int kRows = 16;
constexpr int kCols = 4;

const char* const kRA    = "r4.0";
const char* const kCount = "r4.1";
const char* const kCAddr = "r4.3";

struct ReadDesc {
    int      simd;
    unsigned desc;
};
ReadDesc read_desc(int n) {
    switch (n) {
        case 1:
            return {8, 0x02184200U};
        case 2:
            return {16, 0x02284300U};
        default:
            return {16, 0x02484400U};
    }
}
struct WriteDesc {
    int      simd;
    unsigned desc;
    unsigned ex;
};
WriteDesc write_desc(int n) {
    switch (n) {
        case 1:
            return {8, 0x020A0200U, 0x40U};
        case 2:
            return {16, 0x020A0300U, 0x80U};
        default:
            return {16, 0x020A0400U, 0x100U};
    }
}

int acc(int row, int col) {
    return kAcc + (4 * row) + col;
}

std::string reg(int r, int sub) {
    return "r" + std::to_string(r) + "." + std::to_string(sub);
}

class Kernel {
public:
    void label(const std::string& name) { lines_.push_back(name + ":"); }

    // NoMask instruction with an optional flag predicate.
    void w(const std::string& ins, const char* predicate = nullptr) {
        std::string prefix = predicate != nullptr ? std::string("(W&") + predicate + ")" : "(W)";
        prefix.resize(16, ' ');
        lines_.push_back(prefix + ins);
    }

    void plain(const std::string& ins) { lines_.push_back(std::string(16, ' ') + ins); }

    // acc += b * a.sub, SIMD8 fp32. acc and b must have opposite parity.
    void mad(int a_acc, int b, int a, int sub) {
        if (((a_acc ^ b) & 1) == 0) {
            std::fprintf(stderr, "isagen: r%d and r%d have the same parity\n", a_acc, b);
            std::exit(1);
        }
        char buf[160];
        std::snprintf(
            buf,
            sizeof buf,
            "mad (8|M0) r%d.0<1>:f r%d.0<8;1>:f r%d.0<8;1>:f r%d.%d<0>:f {Compacted}",
            a_acc,
            a_acc,
            b,
            a,
            sub
        );
        plain(buf);
    }

    void add_f(int dst, int src) {
        char buf[128];
        std::snprintf(
            buf, sizeof buf, "add (8|M0) r%d.0<1>:f r%d.0<8;8,1>:f r%d.0<8;8,1>:f", dst, dst, src
        );
        w(buf);
    }

    int tok() {
        token_ = (token_ + 1) % 14;
        return token_;
    }

    // Thread entry: save r0, set the fp mode, read the job record into r6-r7.
    void start() {
        w("mov (8|M0) r126.0<1>:ud r0.0<1;1,0>:ud");
        w("or (1|M0) cr0.0<1>:ud cr0.0<0;1,0>:ud 0x4C0:uw");
        w("add (1|M0) r1.0<1>:ud r3.6<0;1,0>:ud r126.1<0;1,0>:ud");
        w("shl (1|M0) r5.2<1>:ud r1.0<0;1,0>:ud 6:w");
        send_read(kJob, kHdr, 1, 0);
        w("add (1|M0) r5.2<1>:ud r5.2<0;1,0>:ud 32:w");
        send_read(kJob + 1, kHdr, 1, 0);
    }

    static std::string field(int i) { return reg(kJob + (i / 8), i % 8); }

    void send_read(int dst, int hdr, int n, int bti) {
        const ReadDesc d = read_desc(n);
        char           buf[128];
        std::snprintf(
            buf,
            sizeof buf,
            "send.dc0 (%d|M0) r%d r%d null 0x0 0x%08X {$%d}",
            d.simd,
            dst,
            hdr,
            d.desc | static_cast<unsigned>(bti),
            tok()
        );
        w(buf);
    }

    // Reads n registers from the arena at header.2 (bytes).
    void rd(int dst, int hdr, int n = 4) { send_read(dst, hdr, n, kArena); }

    // Writes n registers to the arena at header.2 (owords).
    void wr(int hdr, int src, int n = 4) {
        const WriteDesc d = write_desc(n);
        char            buf[128];
        std::snprintf(
            buf,
            sizeof buf,
            "send.dc0 (%d|M0) null r%d r%d 0x%x 0x%08X {$%d}",
            d.simd,
            hdr,
            src,
            d.ex,
            d.desc | static_cast<unsigned>(kArena),
            tok()
        );
        w(buf);
    }

    void rd_at(int dst, int hdr, const std::string& addr, int n = 4) {
        mov(reg(hdr, 2), addr);
        rd(dst, hdr, n);
    }

    void wr_at(int hdr, const std::string& addr, int src, int n = 4) {
        w("shr (1|M0) " + reg(hdr, 2) + "<1>:ud " + addr + "<0;1,0>:ud 4:w");
        wr(hdr, src, n);
    }

    void addi(const std::string& r, int value) {
        const char* ty = (value >= -32768 && value < 32768) ? "w" : "d";
        w("add (1|M0) " + r + "<1>:d " + r + "<0;1,0>:d " + std::to_string(value) + ":" + ty);
    }

    void addr(const std::string& r, const std::string& other) {
        w("add (1|M0) " + r + "<1>:d " + r + "<0;1,0>:d " + other + "<0;1,0>:d");
    }

    void mov(const std::string& dst, const std::string& src) {
        w("mov (1|M0) " + dst + "<1>:ud " + src + "<0;1,0>:ud");
    }

    void end_loop(const std::string& name, const std::string& counter) {
        w("add (1|M0) (ne)f0.0 " + counter + "<1>:d " + counter + "<0;1,0>:d -1:w");
        w("jmpi (1|M0) " + name, "f0.0");
    }

    void zero(int first, int n) {
        for (int r = first; r < first + n; ++r) {
            w("mov (8|M0) r" + std::to_string(r) + ".0<1>:f 0x0:f");
        }
    }

    // Make the writes globally visible, wait, end the thread.
    void finish() {
        w("send.dc0 (8|M0) r1 r126 null 0x0 0x0219E000 {$15}");
        w("mov (8|M0) null<1>:ud r1.0<8;8,1>:ud");
        w("mov (8|M0) r127.0<1>:f r126.0<8;8,1>:f");
        w("send.ts (1|M0) null r127 null 0x0 0x02000010 {EOT}");
        for (const std::string& l : lines_) {
            std::puts(l.c_str());
        }
    }

private:
    std::vector<std::string> lines_;
    int                      token_ = 0;
};

void store_rows(Kernel& p) {
    p.mov(kCAddr, Kernel::field(4));
    for (int r = 0; r < kRows; ++r) {
        p.wr_at(kHdrC, kCAddr, acc(r, 0));
        p.addr(kCAddr, Kernel::field(5));
    }
}

// acc += R, rows of 32 floats at job field 7, stride field 8. Reuses registers of A, free after the loop.
void add_rows(Kernel& p) {
    // R rows into r86-r89 / r90-r93 (A's registers, free now), one read ahead.
    const int         buf[2] = {86, 90};
    const std::string addr   = "r4.4";
    p.mov(addr, Kernel::field(7));
    p.rd_at(buf[0], kHdr, addr);
    for (int r = 0; r < kRows; ++r) {
        if (r + 1 < kRows) {
            p.addr(addr, Kernel::field(8));
            p.rd_at(buf[(r + 1) % 2], kHdr, addr);
        }
        for (int c = 0; c < kCols; ++c) {
            p.add_f(acc(r, c), buf[r % 2] + c);
        }
    }
}

// C = (R +) A B with two registers (16 values) of every A row per send.
void gemm(bool add_residual) {
    Kernel p;
    p.start();
    p.mov(kRA, Kernel::field(0));
    p.mov(reg(kHdrB, 2), Kernel::field(2));
    p.mov(kCount, Kernel::field(6));
    p.zero(kAcc, kRows * kCols);
    p.label("GROUP");
    p.mov(reg(kHdr, 2), kRA);
    for (int r = 0; r < kRows; ++r) {
        p.rd(kA + (2 * r), kHdr, 2);
        p.addr(reg(kHdr, 2), Kernel::field(1));
    }
    p.addi(kRA, 64);
    for (int s = 0; s < 8; ++s) {
        for (int step = 0; step < 2; ++step) {
            p.rd(kB2 + (step * 4), kHdrB);
            p.addr(reg(kHdrB, 2), Kernel::field(3));
        }
        for (int step = 0; step < 2; ++step) {
            const int k = (s * 2) + step;
            for (int r = 0; r < kRows; ++r) {
                for (int c = 0; c < kCols; ++c) {
                    p.mad(acc(r, c), kB2 + (step * 4) + c, kA + (2 * r) + (k / 8), k % 8);
                }
            }
        }
    }
    p.end_loop("GROUP", kCount);
    if (add_residual) {
        add_rows(p);
    }
    store_rows(p);
    p.finish();
}

// C = (R +) A^T B over the shared rows, two register sets so one set's reads overlap the other's
// mads. The last iteration reads two rows past the end (allocate slack).
void gemmt(bool add_residual) {
    Kernel     p;
    const int  sets[2][2] = {{kA, kB}, {kA + 4, kB + 8}};
    const auto read       = [&](int s) {
        for (int step = 0; step < 2; ++step) {
            p.rd(sets[s][0] + (2 * step), kHdr, 2);
            p.addr(reg(kHdr, 2), Kernel::field(1));
            p.rd(sets[s][1] + (step * 4), kHdrB);
            p.addr(reg(kHdrB, 2), Kernel::field(3));
        }
    };
    const auto mads = [&](int s) {
        const int a = sets[s][0];
        const int b = sets[s][1];
        for (int step = 0; step < 2; ++step) {
            for (int r = 0; r < kRows; ++r) {
                for (int c = 0; c < kCols; ++c) {
                    p.mad(acc(r, c), b + (step * 4) + c, a + (2 * step) + (r / 8), r % 8);
                }
            }
        }
    };
    p.start();
    p.mov(reg(kHdr, 2), Kernel::field(0));
    p.mov(reg(kHdrB, 2), Kernel::field(2));
    p.mov(kCount, Kernel::field(6));
    p.zero(kAcc, kRows * kCols);
    read(0);
    p.label("STEP");
    read(1);
    mads(0);
    read(0);
    mads(1);
    p.end_loop("STEP", kCount);
    if (add_residual) {
        add_rows(p);
    }
    store_rows(p);
    p.finish();
}

// Sums the slices of one 16x32 tile (each 2048 bytes, rows of 128 bytes) into C.
void gemmt_merge() {
    Kernel            p;
    const int         in = 90;
    const std::string ri = "r4.0";
    const std::string n  = "r4.1";
    p.start();
    p.zero(kAcc, kRows * kCols);
    p.mov(ri, Kernel::field(0));
    p.mov(n, Kernel::field(1));
    p.label("SLICE");
    for (int r = 0; r < kRows; ++r) {
        p.rd_at(in, kHdr, ri);
        for (int c = 0; c < kCols; ++c) {
            p.add_f(acc(r, c), in + c);
        }
        p.addi(ri, 128);
    }
    p.end_loop("SLICE", n);
    p.mov(kCAddr, Kernel::field(2));
    for (int r = 0; r < kRows; ++r) {
        p.wr_at(kHdrC, kCAddr, acc(r, 0));
        p.addr(kCAddr, Kernel::field(3));
    }
    p.finish();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: ml_isagen <kernel>\n");
        return 2;
    }
    const std::string k = argv[1];
    if (k == "ml_gemm") {
        gemm(false);
    } else if (k == "ml_gemm_add") {
        gemm(true);
    } else if (k == "ml_gemmt") {
        gemmt(false);
    } else if (k == "ml_gemmt_add") {
        gemmt(true);
    } else if (k == "ml_gemmt_merge") {
        gemmt_merge();
    } else {
        std::fprintf(stderr, "ml_isagen: unknown kernel %s\n", k.c_str());
        return 2;
    }
    return 0;
}
