// mllib OpenCL C kernels for the iGPU backend. One kernel per CPU kernel in src/kernels_cpu.cpp,
// same math. A = the arena; every offset is in floats (4-byte words) into it; integer tensors
// (ids, targets) are read through an int view of the same arena. Reductions that would race
// write per-row partials that a second kernel (col_sums / reduce) adds up.

#define I(A) ((global const int*)(A))

// ---- SIMD16 threads ------------------------------------------------------------------------------
// A ROW_THREAD kernel is one hardware thread per work-group: its 16 lanes hold 16 neighbouring
// floats, moved by block messages. Reading past the end of a row is harmless (mask the values);
// writing is not, so rows end with store_lanes().
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#define ROW_THREAD __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16, 1, 1)))
#define LOAD16(at) as_float(intel_sub_group_block_read((global const uint*)(A + (at))))
#define STORE16(at, v) intel_sub_group_block_write((global uint*)(A + (at)), as_uint(v))

inline void store_lanes(global float* A, uint at, float v, int lanes) {  // the first `lanes` of 16
    if (lanes >= 16 && at % 4 == 0)  // block writes need 16-byte alignment
        STORE16(at, v);
    else if ((int)get_sub_group_local_id() < lanes)
        A[at + get_sub_group_local_id()] = v;
}

// ---- elementwise / rows ----------------------------------------------------------------------

kernel void fill(global float* A, uint x, int n, float v) {
    const int i = get_global_id(0);
    if (i < n) A[x + i] = v;
}

kernel void copy_f(global float* A, uint src, uint dst, int n) {
    const int i = get_global_id(0);
    if (i < n) A[dst + i] = A[src + i];
}

kernel void scale(global float* A, uint x, int n, float a) {
    const int i = get_global_id(0);
    if (i < n) A[x + i] *= a;
}

kernel void scale_by(global float* A, uint x, int n, uint s) {  // x *= A[s]
    const int i = get_global_id(0);
    if (i < n) A[x + i] *= A[s];
}

// dst[c, r] = src[r, c] for a [rows, cols] matrix; 16x16 tiles through local memory.
kernel void transpose(global float* A, uint src, uint dst, int rows, int cols) {
    local float t[16][17];
    const int   c0 = get_group_id(0) * 16, r0 = get_group_id(1) * 16;
    const int   lx = get_local_id(0), ly = get_local_id(1);
    if (r0 + ly < rows && c0 + lx < cols) t[ly][lx] = A[src + (r0 + ly) * cols + c0 + lx];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (c0 + ly < cols && r0 + lx < rows) A[dst + (c0 + ly) * rows + r0 + lx] = t[lx][ly];
}

kernel void axpy(global float* A, uint x, uint y, int n, float a) {
    const int i = get_global_id(0);
    if (i < n) A[y + i] = mad(a, A[x + i], A[y + i]);
}

kernel void add_row(global float* A, uint y, uint v, int m, int n) {
    const int i = get_global_id(0);
    if (i < m * n) A[y + i] += A[v + i % n];
}

kernel void mul_row(global float* A, uint y, uint v, int m, int n) {
    const int i = get_global_id(0);
    if (i < m * n) A[y + i] *= A[v + i % n];
}

// Column reductions: one work-group of 256 per column, lanes stride over the rows, then a
// local-memory tree. Launch with global = n * 256, local = 256.
inline float group_sum256(float s, local float* red) {
    const int l = get_local_id(0);
    red[l] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int w = 128; w > 0; w >>= 1) {
        if (l < w) red[l] += red[l + w];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    return red[0];
}

kernel void col_sums(global float* A, uint x, uint out, int m, int n) {  // out += sum_i x[i]
    local float red[256];
    const int   j = get_group_id(0), l = get_local_id(0);
    float       s = 0.0f;
    for (int i = l; i < m; i += 256) s += A[x + i * n + j];
    s = group_sum256(s, red);
    if (l == 0) A[out + j] += s;
}

// SinCos temperature: u = g c, t = softplus(u) + softplus(b); c, u, t [m, groups].
inline float softplus1(float x) { return x > 20.0f ? x : log1p(exp(x)); }
kernel void temp_fwd(global float* A, uint c, uint g, uint b, uint u, uint t, int m, int groups) {
    const int i = get_global_id(0);
    if (i >= m * groups) return;
    const int   j  = i % groups;
    const float uv = A[g + j] * A[c + i];
    A[u + i] = uv;
    A[t + i] = softplus1(uv) + softplus1(A[b + j]);
}

// Backward, one 256-lane work-group per group column: dc = dt s(u) g, dg += sum dt s(u) c,
// db += s(b) sum dt. global = groups * 256, local = 256.
kernel void temp_bwd(global float* A, uint c, uint u, uint g, uint b, uint dt, uint dc, uint dg, uint db,
                     int m, int groups) {
    local float red[256];
    const int   j = get_group_id(0), l = get_local_id(0);
    const float gj = A[g + j];
    float       sd = 0.0f, sdc = 0.0f;
    for (int r = l; r < m; r += 256) {
        const int   at = r * groups + j;
        const float d  = A[dt + at];
        const float du = d / (1.0f + exp(-A[u + at]));
        sd += d;
        sdc = mad(du, A[c + at], sdc);
        A[dc + at] = du * gj;
    }
    sd  = group_sum256(sd, red);
    barrier(CLK_LOCAL_MEM_FENCE);
    sdc = group_sum256(sdc, red);
    if (l == 0) {
        A[db + j] += sd / (1.0f + exp(-A[b + j]));
        A[dg + j] += sdc;
    }
}

// C[k, n] (+)= A^T B with A [m, k] (lda), B [m, n] (ldb): one 256-lane work-group per output,
// lanes stride over the m shared rows. For small n. global = k * n * 256, local = 256.
kernel void gemmt_small(global float* A, uint a, int lda, uint b, int ldb, uint c, int ldc, int m, int k,
                        int n, int acc) {
    local float red[256];
    const int   o = get_group_id(0), i = o / n, j = o % n, l = get_local_id(0);
    float       s = 0.0f;
    for (int r = l; r < m; r += 256) s = mad(A[a + r * lda + i], A[b + r * ldb + j], s);
    s = group_sum256(s, red);
    if (l == 0) A[c + i * ldc + j] = acc ? A[c + i * ldc + j] + s : s;
}

// Partial C = A^T B over blocks of `rows` rows, every output of the block: part[blk, k * n].
// A [m, k] (lda), B [m, n] (ldb). global = blocks * 256, local = 256; lane l makes outputs
// l, l + 256, ... (output o = i * n + j). For small n and many rows.
kernel void gemmt_rows(global float* A, uint a, int lda, uint b, int ldb, uint part, int m, int k,
                       int n, int rows) {
    const int blk = get_group_id(0), l = get_local_id(0), kn = k * n;
    const int r0 = blk * rows, r1 = min(m, r0 + rows);
    for (int o = l; o < kn; o += 256) {
        const int i = o / n, j = o % n;
        float     s = 0.0f;
        for (int r = r0; r < r1; ++r) s = mad(A[a + r * lda + i], A[b + r * ldb + j], s);
        A[part + blk * kn + o] = s;
    }
}

// C[i, j] (+)= the sum of the blocks' partials, in block order. global >= k * n.
kernel void gemmt_rows_sum(global float* A, uint part, uint c, int ldc, int k, int n, int blocks, int acc) {
    const int o = get_global_id(0), kn = k * n;
    if (o >= kn) return;
    float s = 0.0f;
    for (int blk = 0; blk < blocks; ++blk) s += A[part + blk * kn + o];
    const uint at = c + (o / n) * ldc + o % n;
    A[at] = acc ? A[at] + s : s;
}

kernel void col_dots(global float* A, uint a, uint b, uint out, int m, int n) {
    local float red[256];
    const int   j = get_group_id(0), l = get_local_id(0);
    float       s = 0.0f;
    for (int i = l; i < m; i += 256) s = mad(A[a + i * n + j], A[b + i * n + j], s);
    s = group_sum256(s, red);
    if (l == 0) A[out + j] += s;
}

kernel void sigmoid_fwd(global float* A, uint x, uint y, int n) {
    const int i = get_global_id(0);
    if (i < n) A[y + i] = 1.0f / (1.0f + exp(-A[x + i]));
}

kernel void sigmoid_bwd(global float* A, uint y, uint dy, uint dx, int n) {
    const int i = get_global_id(0);
    if (i < n) {
        const float v = A[y + i];
        A[dx + i] = A[dy + i] * v * (1.0f - v);
    }
}

kernel void softplus_fwd(global float* A, uint u, uint y, int n) {
    const int i = get_global_id(0);
    if (i < n) {
        const float x = A[u + i];
        A[y + i] = x > 20.0f ? x : log1p(exp(x));
    }
}

kernel void softplus_bwd(global float* A, uint u, uint dy, uint du, int n) {
    const int i = get_global_id(0);
    if (i < n) A[du + i] = A[dy + i] / (1.0f + exp(-A[u + i]));
}

// ---- nGPT ------------------------------------------------------------------------------------

// One work-item per (row, group).
// SinCos: one 32-lane work-group per (row, group), lanes stride over the P pairs.
// Launch with global = m * groups * 32, local = 32.
#define SC_WG 32
inline float wg_sum32(float v, local float* red) {
    const int l = get_local_id(0);
    barrier(CLK_LOCAL_MEM_FENCE);
    red[l] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int w = SC_WG / 2; w > 0; w >>= 1) {
        if (l < w) red[l] += red[l + w];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    return red[0];
}
inline float wg_max32(float v, local float* red) {
    const int l = get_local_id(0);
    barrier(CLK_LOCAL_MEM_FENCE);
    red[l] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int w = SC_WG / 2; w > 0; w >>= 1) {
        if (l < w) red[l] = fmax(red[l], red[l + w]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    return red[0];
}

kernel void sincos_fwd(global float* A, uint z, uint t, uint kappa, uint y, int m, int groups, int P,
                       int seq, float theta) {
    local float red[SC_WG];
    const int   id = get_group_id(0), l = get_local_id(0);
    const int   r = id / groups, g = id % groups;
    const int   width = groups * 2 * P;
    const uint  za = z + r * width + g * 2 * P, zr = za + P;
    const uint  ys = y + r * width + g * 2 * P, yc = ys + P;
    const float tg  = A[t + r * groups + g];
    const float pos = seq > 0 ? (float)(r % seq) : 0.0f;
    float mx = -3.4e38f;
    for (int i = l; i < P; i += SC_WG) mx = fmax(mx, tg * A[zr + i]);
    mx = wg_max32(mx, red);
    float sum = 0.0f;
    for (int i = l; i < P; i += SC_WG) sum += exp(tg * A[zr + i] - mx);
    const float inv = 1.0f / wg_sum32(sum, red);
    const float kp  = A[kappa + g] * M_PI_F;
    for (int i = l; i < P; i += SC_WG) {
        const float rad = sqrt(exp(tg * A[zr + i] - mx) * inv);
        float       th  = kp * A[za + i];
        if (seq > 0) th += pos * pow(theta, -(float)i / (float)P);
        float       c;
        const float s = sincos(th, &c);
        A[ys + i] = rad * s;
        A[yc + i] = rad * c;
    }
}

// Writes dz, dt [m, groups] and dk [m, groups] (per-row contributions to dkappa).
kernel void sincos_bwd(global float* A, uint z, uint t, uint kappa, uint y, uint dy, uint dz, uint dt,
                       uint dk, int m, int groups, int P) {
    local float red[SC_WG];
    const int   id = get_group_id(0), l = get_local_id(0);
    const int   r = id / groups, g = id % groups;
    const uint  o = r * groups * 2 * P + g * 2 * P;
    const float tg = A[t + r * groups + g];
    const float kp = A[kappa + g] * M_PI_F;
    float gs = 0.0f, k = 0.0f;
    for (int i = l; i < P; i += SC_WG) {
        const float ys = A[y + o + i], yc = A[y + o + P + i];
        const float dys = A[dy + o + i], dyc = A[dy + o + P + i];
        const float dth = dys * yc - dyc * ys;
        A[dz + o + i] = kp * dth;
        k += M_PI_F * A[z + o + i] * dth;
        gs += 0.5f * (dys * ys + dyc * yc);
    }
    gs = wg_sum32(gs, red);
    k  = wg_sum32(k, red);
    float dtg = 0.0f;
    for (int i = l; i < P; i += SC_WG) {
        const float ys = A[y + o + i], yc = A[y + o + P + i];
        const float dys = A[dy + o + i], dyc = A[dy + o + P + i];
        const float p  = ys * ys + yc * yc;
        const float ds = 0.5f * (dys * ys + dyc * yc) - p * gs;
        A[dz + o + P + i] = tg * ds;
        dtg += A[z + o + P + i] * ds;
    }
    dtg = wg_sum32(dtg, red);
    if (l == 0) {
        A[dt + r * groups + g] = dtg;
        A[dk + r * groups + g] = k;
    }
}

// SinCos with few pairs (P a power of two <= 16, e.g. 8 for heads of 16): one lane per pair, the
// P lanes of a (row, group) are consecutive in a 16-lane subgroup and reduce with xor shuffles
// (offsets P/2 .. 1: the same additions as wg_sum32 without its zeros). Lanes past the last
// (row, group) are whole segments: they compute on row 0 and store nothing.
// Launch with global = m * groups * P rounded up to 64, local = 64.
inline float seg_sum(float v, int P) {
    for (int w = P / 2; w > 0; w >>= 1) v += intel_sub_group_shuffle_xor(v, (uint)w);
    return v;
}
inline float seg_max(float v, int P) {
    for (int w = P / 2; w > 0; w >>= 1) v = fmax(v, intel_sub_group_shuffle_xor(v, (uint)w));
    return v;
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void sincos_fwd_small(global float* A, uint z, uint t, uint kappa, uint y, int m, int groups,
                             int P, int seq, float theta) {
    const int  e = get_global_id(0), i = e % P;
    const bool on = e / P < m * groups;
    const int  rg = on ? e / P : 0, r = rg / groups, g = rg % groups;
    const int  width = groups * 2 * P;
    const uint za = z + r * width + g * 2 * P, zr = za + P;
    const uint ys = y + r * width + g * 2 * P, yc = ys + P;
    const float tg  = A[t + r * groups + g];
    const float pos = seq > 0 ? (float)(r % seq) : 0.0f;
    const float mx  = seg_max(tg * A[zr + i], P);
    const float inv = 1.0f / seg_sum(exp(tg * A[zr + i] - mx), P);
    const float kp  = A[kappa + g] * M_PI_F;
    const float rad = sqrt(exp(tg * A[zr + i] - mx) * inv);
    float       th  = kp * A[za + i];
    if (seq > 0) th += pos * pow(theta, -(float)i / (float)P);
    float       c;
    const float s = sincos(th, &c);
    if (on) {
        A[ys + i] = rad * s;
        A[yc + i] = rad * c;
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void sincos_bwd_small(global float* A, uint z, uint t, uint kappa, uint y, uint dy, uint dz,
                             uint dt, uint dk, int m, int groups, int P) {
    const int  e = get_global_id(0), i = e % P;
    const bool on = e / P < m * groups;
    const int  rg = on ? e / P : 0, r = rg / groups, g = rg % groups;
    const uint o  = r * groups * 2 * P + g * 2 * P;
    const float tg = A[t + r * groups + g];
    const float kp = A[kappa + g] * M_PI_F;
    const float ys = A[y + o + i], yc = A[y + o + P + i];
    const float dys = A[dy + o + i], dyc = A[dy + o + P + i];
    const float dth = dys * yc - dyc * ys;
    const float gs  = seg_sum(0.5f * (dys * ys + dyc * yc), P);
    const float k   = seg_sum(M_PI_F * A[z + o + i] * dth, P);
    const float p   = ys * ys + yc * yc;
    const float ds  = 0.5f * (dys * ys + dyc * yc) - p * gs;
    const float dtg = seg_sum(A[z + o + P + i] * ds, P);
    if (on) {
        A[dz + o + i]     = kp * dth;
        A[dz + o + P + i] = tg * ds;
        if (i == 0) {
            A[dt + r * groups + g] = dtg;
            A[dk + r * groups + g] = k;
        }
    }
}

// Every row to unit L2 norm: one 32-lane work-group per row, lanes stride over the columns.
// Launch with global = m * 32, local = 32.
kernel void normalize_fwd(global float* A, uint x, uint y, uint inv, int m, int n) {
    local float red[SC_WG];
    const int   r = get_group_id(0), l = get_local_id(0);
    const uint  xr = x + r * n, yr = y + r * n;
    float       ss = 0.0f;
    for (int j = l; j < n; j += SC_WG) ss = mad(A[xr + j], A[xr + j], ss);
    const float iv = rsqrt(wg_sum32(ss, red) + 1e-12f);
    if (l == 0) A[inv + r] = iv;
    for (int j = l; j < n; j += SC_WG) A[yr + j] = A[xr + j] * iv;
}

kernel void normalize_bwd(global float* A, uint y, uint inv, uint dy, uint dx, int m, int n) {
    local float red[SC_WG];
    const int   r = get_group_id(0), l = get_local_id(0);
    const uint  yr = y + r * n, dyr = dy + r * n, dxr = dx + r * n;
    float       yd = 0.0f;
    for (int j = l; j < n; j += SC_WG) yd = mad(A[yr + j], A[dyr + j], yd);
    yd = wg_sum32(yd, red);
    const float iv = A[inv + r];
    for (int j = l; j < n; j += SC_WG) A[dxr + j] = (A[dyr + j] - A[yr + j] * yd) * iv;
}

// Stream update: one 32-lane work-group per row. Launch with global = m * 32, local = 32.
kernel void stream_fwd(global float* A, uint h, uint y, uint alpha, uint out, uint inv, int m, int d) {
    local float red[SC_WG];
    const int   r = get_group_id(0), l = get_local_id(0);
    float       ss = 0.0f;
    for (int i = l; i < d; i += SC_WG) {
        const float a  = 1.0f / (1.0f + exp(-A[alpha + i]));
        const float hv = A[h + r * d + i];
        const float o  = hv + a * (A[y + r * d + i] - hv);
        A[out + r * d + i] = o;
        ss = mad(o, o, ss);
    }
    const float iv = 1.0f / sqrt(wg_sum32(ss, red) + 1e-12f);
    if (l == 0) A[inv + r] = iv;
    for (int i = l; i < d; i += SC_WG) A[out + r * d + i] *= iv;
}

// Writes dh, dy and part [m, d] (per-row contributions to dalpha).
kernel void stream_bwd(global float* A, uint h, uint y, uint alpha, uint out, uint inv, uint dout,
                       uint dh, uint dy, uint part, int m, int d) {
    local float red[SC_WG];
    const int   r = get_group_id(0), l = get_local_id(0);
    float       od = 0.0f;
    for (int i = l; i < d; i += SC_WG) od = mad(A[out + r * d + i], A[dout + r * d + i], od);
    od = wg_sum32(od, red);
    const float iv = A[inv + r];
    for (int i = l; i < d; i += SC_WG) {
        const float a    = 1.0f / (1.0f + exp(-A[alpha + i]));
        const float dpre = (A[dout + r * d + i] - A[out + r * d + i] * od) * iv;
        A[dh + r * d + i]   = dpre * (1.0f - a);
        A[dy + r * d + i]   = dpre * a;
        A[part + r * d + i] = dpre * (A[y + r * d + i] - A[h + r * d + i]) * a * (1.0f - a);
    }
}

// dst [N, Td, H, dd] = src [N, Ts, H, ds], cut or filled with zeros in the two sizes that differ. One
// thread per (n, row).
ROW_THREAD kernel void resize(global float* A, uint src, uint dst, int H, int Ts, int ds, int Td, int dd) {
    const int b = get_group_id(0) / Td, i = get_group_id(0) % Td, l = get_sub_group_local_id();
    for (int h = 0; h < H; ++h) {
        const uint from = src + ((b * Ts + i) * H + h) * ds, to = dst + ((b * Td + i) * H + h) * dd;
        for (int e = 0; e < dd; e += 16) {
            const float v = i < Ts && e < ds ? LOAD16(from + e) : 0.0f;
            store_lanes(A, to + e, e + l < ds ? v : 0.0f, dd - e);
        }
    }
}

// dst [H, D, B, S] = src [B, T, H, dh], zero where the source has nothing; 16x16 tiles.
kernel void transpose_heads(global float* A, uint src, uint dst, int B, int T, int H, int dh, int S, int D) {
    local float t[16][17];
    const int   c0 = get_group_id(0) * 16, r0 = get_group_id(1) * 16;
    const int   lx = get_local_id(0), ly = get_local_id(1);
    const int   b = r0 / S, i = r0 % S + ly, h = c0 / D, e = c0 % D + lx;
    t[ly][lx] = i < T && e < dh ? A[src + ((b * T + i) * H + h) * dh + e] : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    A[dst + (c0 + ly) * B * S + r0 + lx] = t[lx][ly];
}

// Rows from .. T - 1 of every batch of y [B, T, W] = the first rows of src [B, 32, W].
kernel void put_last_rows(global float* A, uint src, uint y, int T, int W, int from) {
    const int c = get_global_id(0), r = get_global_id(1), n = T - from, b = r / n, i = r % n;
    if (c < W) A[y + (b * T + from + i) * W + c] = A[src + (b * 32 + i) * W + c];
}

// Softmax over the causal rows of a [B, H, S, S] table that holds T x T scores, in place, and its
// backward. One SIMD16 thread per row. The GEMMs around them read whole blocks of 32 (the last one
// ends at T, see HeadProducts): what they read beyond the scores is set to 0, the rest is left alone.
inline int scores_end(int i, int T, int S) { return i >= T - 32 ? S : (i | 31) + 1; }

ROW_THREAD kernel void attn_softmax(global float* A, uint probs, uint tau, int H, int T, int S) {
    const int   id = get_group_id(0), i = id % S, l = get_sub_group_local_id();
    const uint  p  = probs + id * S;
    const int   n  = scores_end(i, T, S);
    if (i >= T) {
        for (int x = 0; x < n; x += 16) STORE16(p + x, 0.0f);
        return;
    }
    const float th = A[tau + (id / S) % H];
    float mx = -INFINITY;
    for (int x = 0; x < n; x += 16) mx = fmax(mx, x + l <= i ? th * LOAD16(p + x) : -INFINITY);
    mx = sub_group_reduce_max(mx);
    float sum = 0.0f;
    for (int x = 0; x < n; x += 16) {
        const float e = x + l <= i ? exp(th * LOAD16(p + x) - mx) : 0.0f;
        STORE16(p + x, e);
        sum += e;
    }
    const float inv = 1.0f / sub_group_reduce_add(sum);
    for (int x = 0; x < n; x += 16) STORE16(p + x, inv * LOAD16(p + x));
}

// ds holds dp on entry and tau ds on exit, ds = p (dp - sum p dp). The gradient of tau is
// sum_j ds_j <q, k_j>; as tau <q, k_j> = log p_j + const and sum_j ds_j = 0, log p replaces <q, k_j>.
ROW_THREAD kernel void attn_softmax_bwd(global float* A, uint probs, uint ds, uint tau, uint dtp, int H,
                                        int T, int S) {
    const int   id = get_group_id(0), i = id % S, l = get_sub_group_local_id();
    const uint  p = probs + id * S, s = ds + id * S;
    const int   n  = scores_end(i, T, S);
    if (i >= T) {
        for (int x = 0; x < n; x += 16) STORE16(s + x, 0.0f);
        if (l == 0) A[dtp + id] = 0.0f;
        return;
    }
    const float th = A[tau + (id / S) % H];
    float pdp = 0.0f;
    for (int x = 0; x < n; x += 16) pdp += x + l <= i ? LOAD16(p + x) * LOAD16(s + x) : 0.0f;
    pdp = sub_group_reduce_add(pdp);
    float dt = 0.0f;
    for (int x = 0; x < n; x += 16) {
        const float pj = LOAD16(p + x), dsj = x + l <= i ? pj * (LOAD16(s + x) - pdp) : 0.0f;
        dt += pj > 0.0f ? dsj * log(pj) : 0.0f;
        STORE16(s + x, th * dsj);
    }
    dt = sub_group_reduce_add(dt);
    if (l == 0) A[dtp + id] = dt / th;
}

// Attention, one 64-lane work-group per (b, h): the head's q, k, v (and do) rows are staged in
// local memory (arrays of T * dh floats, passed as local arguments sized by the host), then lanes
// split the (i, j) and (row, e) loops.
#define ATT_WG 64
inline void att_load(global const float* A, uint src, local float* dst, int b, int h, int T, int H,
                     int dh) {
    const int d = H * dh;
    for (int x = get_local_id(0); x < T * dh; x += ATT_WG)
        dst[x] = A[src + (b * T + x / dh) * d + h * dh + x % dh];
}

kernel void attn_fwd_wg(global float* A, uint q, uint k, uint v, uint tau, uint o, uint probs, int B,
                        int T, int H, int dh, local float* Q, local float* K, local float* V) {
    const int   b = get_group_id(0) / H, h = get_group_id(0) % H, l = get_local_id(0);
    const int   d = H * dh;
    att_load(A, q, Q, b, h, T, H, dh);
    att_load(A, k, K, b, h, T, H, dh);
    att_load(A, v, V, b, h, T, H, dh);
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint  p  = probs + (b * H + h) * T * T;
    const float th = A[tau + h];
    for (int x = l; x < T * T; x += ATT_WG) {
        const int i = x / T, j = x % T;
        if (j > i) continue;
        float s = 0.0f;
        for (int e = 0; e < dh; ++e) s = mad(Q[i * dh + e], K[j * dh + e], s);
        A[p + x] = th * s;
    }
    barrier(CLK_GLOBAL_MEM_FENCE);
    for (int i = l; i < T; i += ATT_WG) {
                float mx = -3.4e38f;
        for (int j = 0; j <= i; ++j) mx = fmax(mx, A[p + i * T + j]);
        float sum = 0.0f;
        for (int j = 0; j <= i; ++j) {
            const float ev = exp(A[p + i * T + j] - mx);
            A[p + i * T + j] = ev;
            sum += ev;
        }
        const float inv = 1.0f / sum;
        for (int j = 0; j <= i; ++j) A[p + i * T + j] *= inv;
    }
    barrier(CLK_GLOBAL_MEM_FENCE);
    for (int x = l; x < T * dh; x += ATT_WG) {
        const int i = x / dh, e = x % dh;
        float     acc = 0.0f;
        for (int j = 0; j <= i; ++j) acc = mad(A[p + i * T + j], V[j * dh + e], acc);
        A[o + (b * T + i) * d + h * dh + e] = acc;
    }
}

// Backward in one kernel: ds = p (dp - rowsum(p dp)), dq, dk, dv, and dtp [B, H, T] for dtau.
kernel void attn_bwd_wg(global float* A, uint q, uint k, uint v, uint tau, uint probs, uint dO, uint dq,
                        uint dk, uint dv, uint ds, uint dtp, int B, int T, int H, int dh,
                        local float* Q, local float* K, local float* V, local float* G,
                        local float* QK) {
    const int   b = get_group_id(0) / H, h = get_group_id(0) % H, l = get_local_id(0);
    const int   d = H * dh;
    att_load(A, q, Q, b, h, T, H, dh);
    att_load(A, k, K, b, h, T, H, dh);
    att_load(A, v, V, b, h, T, H, dh);
    att_load(A, dO, G, b, h, T, H, dh);
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint  p  = probs + (b * H + h) * T * T;
    const uint  s  = ds + (b * H + h) * T * T;
    const float th = A[tau + h];
    for (int x = l; x < T * T; x += ATT_WG) {  // dp_ij = <do_i, v_j>, qk_ij = <q_i, k_j>
        const int i = x / T, j = x % T;
        if (j > i) continue;
        float dp = 0.0f, qk = 0.0f;
        for (int e = 0; e < dh; ++e) {
            dp = mad(G[i * dh + e], V[j * dh + e], dp);
            qk = mad(Q[i * dh + e], K[j * dh + e], qk);
        }
        A[s + x] = dp;
        QK[x]    = qk;
    }
    barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);
    for (int i = l; i < T; i += ATT_WG) {
                float pdp = 0.0f;
        for (int j = 0; j <= i; ++j) pdp = mad(A[p + i * T + j], A[s + i * T + j], pdp);
        float dt = 0.0f;
        for (int j = 0; j <= i; ++j) {
            const float dsj = A[p + i * T + j] * (A[s + i * T + j] - pdp);
            A[s + i * T + j] = dsj;
            dt = mad(dsj, QK[i * T + j], dt);
        }
        A[dtp + (b * H + h) * T + i] = dt;
    }
    barrier(CLK_GLOBAL_MEM_FENCE);
    for (int x = l; x < T * dh; x += ATT_WG) {
        const int r = x / dh, e = x % dh;
        float     gq = 0.0f, gk = 0.0f, gv = 0.0f;
        for (int j = 0; j <= r; ++j) gq = mad(A[s + r * T + j], K[j * dh + e], gq);
        for (int i = r; i < T; ++i) {
            gv = mad(A[p + i * T + r], G[i * dh + e], gv);
            gk = mad(A[s + i * T + r], Q[i * dh + e], gk);
        }
        const uint at = (b * T + r) * d + h * dh + e;
        A[dq + at] = th * gq;
        A[dk + at] = th * gk;
        A[dv + at] = gv;
    }
}

// Banded attention (window W): query i sees keys j = i - W + 1 + w, w in [0, W), j >= 0.
// probs / ds [B, H, T, W]. One work-item per (b, h, row); memory and work O(T W).
kernel void attn_band_fwd(global float* A, uint q, uint k, uint v, uint tau, uint o, uint probs, int B,
                          int T, int H, int dh, int W) {
    const int id = get_global_id(0);
    if (id >= B * H * T) return;
    const int  i = id % T, h = (id / T) % H, b = id / (T * H);
    const int  d  = H * dh;
    const uint qi = q + (b * T + i) * d + h * dh;
    const uint p  = probs + id * W;  // id = (b H + h) T + i
    const int  w0 = max(0, W - 1 - i);
    const float th = A[tau + h];
    for (int w = 0; w < w0; ++w) A[p + w] = 0.0f;
    float mx = -3.4e38f;
    for (int w = w0; w < W; ++w) {
        const uint kj = k + (b * T + i - W + 1 + w) * d + h * dh;
        float s = 0.0f;
        for (int e = 0; e < dh; ++e) s = mad(A[qi + e], A[kj + e], s);
        A[p + w] = th * s;
        mx = fmax(mx, A[p + w]);
    }
    float sum = 0.0f;
    for (int w = w0; w < W; ++w) {
        A[p + w] = exp(A[p + w] - mx);
        sum += A[p + w];
    }
    const float inv = 1.0f / sum;
    const uint  oi  = o + (b * T + i) * d + h * dh;
    for (int e = 0; e < dh; ++e) A[oi + e] = 0.0f;
    for (int w = w0; w < W; ++w) {
        A[p + w] *= inv;
        const uint vj = v + (b * T + i - W + 1 + w) * d + h * dh;
        for (int e = 0; e < dh; ++e) A[oi + e] = mad(A[p + w], A[vj + e], A[oi + e]);
    }
}

// Per query row: ds = p (dp - sum p dp) into ds [B, H, T, W], dq, and dtp [B, H, T] for dtau.
kernel void attn_band_bwd_q(global float* A, uint q, uint k, uint v, uint tau, uint probs, uint dO,
                            uint dq, uint ds, uint dtp, int B, int T, int H, int dh, int W) {
    const int id = get_global_id(0);
    if (id >= B * H * T) return;
    const int  i = id % T, h = (id / T) % H, b = id / (T * H);
    const int  d  = H * dh;
    const uint ri = (b * T + i) * d + h * dh;
    const uint p  = probs + id * W;
    const uint s  = ds + id * W;
    const int  w0 = max(0, W - 1 - i);
    float pdp = 0.0f;
    for (int w = 0; w < w0; ++w) A[s + w] = 0.0f;
    for (int w = w0; w < W; ++w) {
        const uint vj = v + (b * T + i - W + 1 + w) * d + h * dh;
        float dp = 0.0f;
        for (int e = 0; e < dh; ++e) dp = mad(A[dO + ri + e], A[vj + e], dp);
        A[s + w] = dp;
        pdp = mad(A[p + w], dp, pdp);
    }
    const float th = A[tau + h];
    for (int e = 0; e < dh; ++e) A[dq + ri + e] = 0.0f;
    float dt = 0.0f;
    for (int w = w0; w < W; ++w) {
        const float dsw = A[p + w] * (A[s + w] - pdp);
        A[s + w] = dsw;
        const uint kj = k + (b * T + i - W + 1 + w) * d + h * dh;
        float qk = 0.0f;
        for (int e = 0; e < dh; ++e) {
            qk = mad(A[q + ri + e], A[kj + e], qk);
            A[dq + ri + e] = mad(th * dsw, A[kj + e], A[dq + ri + e]);
        }
        dt = mad(dsw, qk, dt);
    }
    A[dtp + id] = dt;
}

// Per key row j: queries i = j .. j + W - 1 (i < T) see it at band entry w = j - i + W - 1.
kernel void attn_band_bwd_kv(global float* A, uint q, uint tau, uint probs, uint dO, uint ds, uint dk,
                             uint dv, int B, int T, int H, int dh, int W) {
    const int id = get_global_id(0);
    if (id >= B * H * T) return;
    const int  j = id % T, h = (id / T) % H, b = id / (T * H);
    const int  d  = H * dh;
    const uint rj = (b * T + j) * d + h * dh;
    const float th = A[tau + h];
    for (int e = 0; e < dh; ++e) {
        A[dk + rj + e] = 0.0f;
        A[dv + rj + e] = 0.0f;
    }
    const int hi = min(T, j + W);
    for (int i = j; i < hi; ++i) {
        const uint  ri  = (b * T + i) * d + h * dh;
        const uint  at  = ((b * H + h) * T + i) * W + (j - i + W - 1);
        const float pij = A[probs + at];
        const float sij = A[ds + at];
        for (int e = 0; e < dh; ++e) {
            A[dv + rj + e] = mad(pij, A[dO + ri + e], A[dv + rj + e]);
            A[dk + rj + e] = mad(th * sij, A[q + ri + e], A[dk + rj + e]);
        }
    }
}

// Tiled banded attention: one 64-lane work-group per (b, h, tile of R query rows). The tile's
// q rows and the key / value rows it can see ([i0 - W + 1, i0 + R)) are staged in local memory
// (sized by the host). Row r of a staged key array = key k0 + r, k0 = i0 - W + 1 (may be < 0).
inline void band_load(global const float* A, uint src, local float* dst, int first, int n, int b, int h,
                      int T, int H, int dh) {
    const int d = H * dh;
    for (int x = get_local_id(0); x < n * dh; x += ATT_WG) {
        const int r = first + x / dh;
        dst[x]      = (r >= 0 && r < T) ? A[src + (b * T + r) * d + h * dh + x % dh] : 0.0f;
    }
}

kernel void attn_band_fwd_wg(global float* A, uint q, uint k, uint v, uint tau, uint o, uint probs,
                             int B, int T, int H, int dh, int W, int R, local float* Q, local float* K,
                             local float* V) {
    const int tiles = (T + R - 1) / R;
    const int g = get_group_id(0), l = get_local_id(0);
    const int t = g % tiles, h = (g / tiles) % H, b = g / (tiles * H);
    const int i0 = t * R, k0 = i0 - W + 1, nk = R + W - 1;
    const int d  = H * dh;
    band_load(A, q, Q, i0, R, b, h, T, H, dh);
    band_load(A, k, K, k0, nk, b, h, T, H, dh);
    band_load(A, v, V, k0, nk, b, h, T, H, dh);
    barrier(CLK_LOCAL_MEM_FENCE);
    const float th = A[tau + h];
    const uint  pb = probs + (b * H + h) * T * W;
    for (int x = l; x < R * W; x += ATT_WG) {  // scores
        const int r = x / W, w = x % W, i = i0 + r;
        if (i >= T) continue;
        float s = 0.0f;
        if (i - W + 1 + w >= 0) {
            for (int e = 0; e < dh; ++e) s = mad(Q[r * dh + e], K[(r + w) * dh + e], s);
            s *= th;
        }
        A[pb + i * W + w] = s;
    }
    barrier(CLK_GLOBAL_MEM_FENCE);
    for (int r = l; r < R; r += ATT_WG) {  // softmax per row over the valid band
        const int i = i0 + r;
        if (i >= T) continue;
        const int  w0 = max(0, W - 1 - i);
        const uint p  = pb + i * W;
        float mx = -3.4e38f;
        for (int w = w0; w < W; ++w) mx = fmax(mx, A[p + w]);
        float sum = 0.0f;
        for (int w = w0; w < W; ++w) {
            const float ev = exp(A[p + w] - mx);
            A[p + w] = ev;
            sum += ev;
        }
        const float inv = 1.0f / sum;
        for (int w = 0; w < W; ++w) A[p + w] = w < w0 ? 0.0f : A[p + w] * inv;
    }
    barrier(CLK_GLOBAL_MEM_FENCE);
    for (int x = l; x < R * dh; x += ATT_WG) {  // o = p V
        const int r = x / dh, e = x % dh, i = i0 + r;
        if (i >= T) continue;
        const uint p   = pb + i * W;
        float      acc = 0.0f;
        for (int w = max(0, W - 1 - i); w < W; ++w) acc = mad(A[p + w], V[(r + w) * dh + e], acc);
        A[o + (b * T + i) * d + h * dh + e] = acc;
    }
}

// Query side of the backward, per (b, h, tile of R query rows): ds [B, H, T, W], dq, dtp.
kernel void attn_band_bwd_q_wg(global float* A, uint q, uint k, uint v, uint tau, uint probs, uint dO,
                               uint dq, uint ds, uint dtp, uint qkb, int B, int T, int H, int dh, int W,
                               int R, local float* Q, local float* G, local float* K, local float* V) {
    const int tiles = (T + R - 1) / R;
    const int g = get_group_id(0), l = get_local_id(0);
    const int t = g % tiles, h = (g / tiles) % H, b = g / (tiles * H);
    const int i0 = t * R, k0 = i0 - W + 1, nk = R + W - 1;
    const int d  = H * dh;
    band_load(A, q, Q, i0, R, b, h, T, H, dh);
    band_load(A, dO, G, i0, R, b, h, T, H, dh);
    band_load(A, k, K, k0, nk, b, h, T, H, dh);
    band_load(A, v, V, k0, nk, b, h, T, H, dh);
    barrier(CLK_LOCAL_MEM_FENCE);
    const float th = A[tau + h];
    const uint  pb = probs + (b * H + h) * T * W;
    const uint  sb = ds + (b * H + h) * T * W;
    const uint  qb = qkb + (b * H + h) * T * W;
    for (int x = l; x < R * W; x += ATT_WG) {  // dp = <do_i, v_j>, qk = <q_i, k_j>
        const int r = x / W, w = x % W, i = i0 + r;
        if (i >= T) continue;
        float dp = 0.0f, c = 0.0f;
        if (i - W + 1 + w >= 0) {
            for (int e = 0; e < dh; ++e) {
                dp = mad(G[r * dh + e], V[(r + w) * dh + e], dp);
                c  = mad(Q[r * dh + e], K[(r + w) * dh + e], c);
            }
        }
        A[sb + i * W + w] = dp;
        A[qb + i * W + w] = c;
    }
    barrier(CLK_GLOBAL_MEM_FENCE);
    for (int r = l; r < R; r += ATT_WG) {  // ds = p (dp - sum p dp), dtp = sum ds qk
        const int i = i0 + r;
        if (i >= T) continue;
        const uint p = pb + i * W, s = sb + i * W, c = qb + i * W;
        float pdp = 0.0f;
        for (int w = 0; w < W; ++w) pdp = mad(A[p + w], A[s + w], pdp);
        float dt = 0.0f;
        for (int w = 0; w < W; ++w) {
            const float dsw = A[p + w] * (A[s + w] - pdp);  // p = 0 outside the band
            A[s + w] = dsw;
            dt = mad(dsw, A[c + w], dt);
        }
        A[dtp + (b * H + h) * T + i] = dt;
    }
    barrier(CLK_GLOBAL_MEM_FENCE);
    for (int x = l; x < R * dh; x += ATT_WG) {  // dq = tau sum_w ds k
        const int r = x / dh, e = x % dh, i = i0 + r;
        if (i >= T) continue;
        const uint s   = sb + i * W;
        float      acc = 0.0f;
        for (int w = max(0, W - 1 - i); w < W; ++w) acc = mad(A[s + w], K[(r + w) * dh + e], acc);
        A[dq + (b * T + i) * d + h * dh + e] = th * acc;
    }
}

// Key side, per (b, h, tile of R key rows j0 ..): queries i in [j0, j0 + R + W - 1) see key j
// at band entry w = j - i + W - 1. dv = sum p do, dk = tau sum ds q.
kernel void attn_band_bwd_kv_wg(global float* A, uint q, uint tau, uint probs, uint dO, uint ds, uint dk,
                                uint dv, int B, int T, int H, int dh, int W, int R, local float* Q,
                                local float* G) {
    const int tiles = (T + R - 1) / R;
    const int g = get_group_id(0), l = get_local_id(0);
    const int t = g % tiles, h = (g / tiles) % H, b = g / (tiles * H);
    const int j0 = t * R, nq = R + W - 1;
    const int d  = H * dh;
    band_load(A, q, Q, j0, nq, b, h, T, H, dh);
    band_load(A, dO, G, j0, nq, b, h, T, H, dh);
    barrier(CLK_LOCAL_MEM_FENCE);
    const float th = A[tau + h];
    const uint  pb = probs + (b * H + h) * T * W;
    const uint  sb = ds + (b * H + h) * T * W;
    for (int x = l; x < R * dh; x += ATT_WG) {
        const int r = x / dh, e = x % dh, j = j0 + r;
        if (j >= T) continue;
        float gv = 0.0f, gk = 0.0f;
        const int n = min(W, T - j);  // queries i = j .. j + n - 1
        for (int u = 0; u < n; ++u) {
            const int  i  = j + u;
            const uint at = i * W + (W - 1 - u);
            gv = mad(A[pb + at], G[(r + u) * dh + e], gv);
            gk = mad(A[sb + at], Q[(r + u) * dh + e], gk);
        }
        const uint o = (b * T + j) * d + h * dh + e;
        A[dv + o]    = gv;
        A[dk + o]    = th * gk;
    }
}

// dtau[h] += sum of the head's rows of dtp [B, H, T]. Launch with global = H * 256, local = 256.
kernel void attn_dtau(global float* A, uint dtp, uint dtau, int B, int H, int T) {
    local float red[256];
    const int   h = get_group_id(0), l = get_local_id(0);
    float       s = 0.0f;
    for (int x = l; x < B * T; x += 256) s += A[dtp + (x / T * H + h) * T + x % T];
    s = group_sum256(s, red);
    if (l == 0) A[dtau + h] += s;
}

// Real diagonal LRU, lambda = exp(-exp(nu)): h_t = lambda h_{t-1} + sqrt(1 - lambda^2) x_t.
// Forward: one work-item per (b, channel), sequential over T.
kernel void lru_fwd(global float* A, uint x, uint nu, uint h0, uint h, uint last, int B, int T, int d) {
    const int id = get_global_id(0);
    if (id >= B * d) return;
    const int   b = id / d, c = id % d;
    const float lam = exp(-exp(A[nu + c]));
    const float gam = sqrt(fmax(1.0f - lam * lam, 0.0f));
    float       s   = A[h0 + id];
    for (int t = 0; t < T; ++t) {
        const uint r = (b * T + t) * d + c;
        s            = mad(lam, s, gam * A[x + r]);
        A[h + r]     = s;
    }
    A[last + id] = s;
}

// Backward: one work-item per (b, channel), sequential over T; the dlambda part of each goes to
// part [B, d] and lru_dnu sums it over the batch (no atomics).
kernel void lru_bwd(global float* A, uint x, uint nu, uint h0, uint h, uint dh, uint dx, uint part, int B,
                    int T, int d) {
    const int id = get_global_id(0);
    if (id >= B * d) return;
    const int   b = id / d, c = id % d;
    const float lam  = exp(-exp(A[nu + c]));
    const float gam  = sqrt(fmax(1.0f - lam * lam, 1e-12f));
    const float dgam = -lam / gam;
    float       g = 0.0f, dlam = 0.0f;
    for (int t = T - 1; t >= 0; --t) {
        const uint  r    = (b * T + t) * d + c;
        g                = mad(lam, g, A[dh + r]);
        A[dx + r]        = gam * g;
        const float prev = t > 0 ? A[h + r - d] : A[h0 + id];
        dlam             = mad(g, mad(dgam, A[x + r], prev), dlam);
    }
    A[part + id] = dlam;
}

kernel void lru_dnu(global float* A, uint nu, uint part, uint dnu, int B, int d) {
    const int c = get_global_id(0);
    if (c >= d) return;
    float s = 0.0f;
    for (int b = 0; b < B; ++b) s += A[part + b * d + c];
    const float lam = exp(-exp(A[nu + c]));
    A[dnu + c] += s * lam * log(lam);
}

kernel void mul_ew(global float* A, uint a, uint b, uint y, int n) {
    const int i = get_global_id(0);
    if (i < n) A[y + i] = A[a + i] * A[b + i];
}

// RG-LRU: a_t = exp(-k r_t), k = c exp(nu); h_t = a_t h_{t-1} + sqrt(1 - a_t^2) v_t.
// One work-item per (b, channel), sequential over T.
kernel void rglru_fwd(global float* A, uint v, uint r, uint nu, uint h0, uint h, uint last, int B, int T,
                      int d, float c) {
    const int id = get_global_id(0);
    if (id >= B * d) return;
    const int   b = id / d, ch = id % d;
    const float k = c * exp(A[nu + ch]);
    float       s = A[h0 + id];
    for (int t = 0; t < T; ++t) {
        const uint  i = (b * T + t) * d + ch;
        const float a = exp(-k * A[r + i]);
        s             = mad(a, s, sqrt(fmax(1.0f - a * a, 0.0f)) * A[v + i]);
        A[h + i]      = s;
    }
    A[last + id] = s;
}

// Backward per (b, channel): dv, dr; the dnu part goes to part [B, d] (summed by col_part_sum).
kernel void rglru_bwd(global float* A, uint v, uint r, uint nu, uint h0, uint h, uint dh, uint dv, uint dr,
                      uint part, int B, int T, int d, float c) {
    const int id = get_global_id(0);
    if (id >= B * d) return;
    const int   b = id / d, ch = id % d;
    const float k = c * exp(A[nu + ch]);
    float       g = 0.0f, a_next = 0.0f, dnk = 0.0f;
    for (int t = T - 1; t >= 0; --t) {
        const uint  i    = (b * T + t) * d + ch;
        const float a    = exp(-k * A[r + i]);
        const float beta = sqrt(fmax(1.0f - a * a, 1e-12f));
        g                = mad(a_next, g, A[dh + i]);
        a_next           = a;
        A[dv + i]        = beta * g;
        const float prev = t > 0 ? A[h + i - d] : A[h0 + id];
        const float da   = g * (prev - (a / beta) * A[v + i]);
        A[dr + i]        = -k * a * da;
        dnk              = mad(-k * A[r + i] * a, da, dnk);
    }
    A[part + id] = dnk;
}

kernel void col_part_sum(global float* A, uint part, uint out, int B, int d) {  // out += sum_b part
    const int ch = get_global_id(0);
    if (ch >= d) return;
    float s = 0.0f;
    for (int b = 0; b < B; ++b) s += A[part + b * d + ch];
    A[out + ch] += s;
}

// The gated LRU with a real state (see ops.hpp): one thread per (b, 16 channels) walks along T, or along
// one of P blocks of it, starting from `start` [B, P, d] (see the *_ends kernels). Done as
// separate kernels, the same work reads and writes memory three times as much.
inline float logistic1(float x) { return 1.0f / (1.0f + exp(-x)); }

ROW_THREAD kernel void gated_lru_fwd(global float* A, uint u, uint pi, uint pr, uint po, uint bi, uint br,
                                       uint bo, uint nu, uint theta, uint start, uint h, uint last, uint z, int P, int T,
                                       int d, float c) {
    const int   parts = (d + 15) / 16, id = get_group_id(0), q = id / parts, b = q / P, p = q % P;
    const int   e = id % parts * 16, lanes = d - e, K = (T + P - 1) / P, t0 = p * K, t1 = min(T, t0 + K);
    const float k = c * exp(LOAD16(nu + e));
    const float vi = LOAD16(bi + e), vr = LOAD16(br + e), vo = LOAD16(bo + e);
    float       s = LOAD16(start + q * d + e);
    for (int t = t0; t < t1; ++t) {
        const uint  at = (b * T + t) * d + e;
        const float a = exp(-k * logistic1(LOAD16(pr + at) + vr));
        const float v = logistic1(LOAD16(pi + at) + vi) * LOAD16(u + at);
        s = mad(a, s, sqrt(fmax(1.0f - a * a, 0.0f)) * v);
        store_lanes(A, h + at, s, lanes);
        store_lanes(A, z + at, s * logistic1(LOAD16(po + at) + vo), lanes);
    }
    if (p == P - 1) store_lanes(A, last + b * d + e, s, lanes);
}

// part [4, B, d]: the gradients of nu, br, bi and bo of each batch (summed by col_part_sum). Reads
// everything of a step before writing it, so the outputs may overwrite dz, u and the logits.
ROW_THREAD kernel void gated_lru_bwd(global float* A, uint u, uint pi, uint pr, uint po, uint bi, uint br,
                                       uint bo, uint nu, uint theta, uint h0, uint h, uint dz, uint du, uint dpi,
                                       uint dpr, uint dpo, uint part, uint carry, int B, int P, int T, int d, float c) {
    const int   parts = (d + 15) / 16, id = get_group_id(0), q = id / parts, b = q / P, p = q % P;
    const int   e = id % parts * 16, lanes = d - e, K = (T + P - 1) / P, t0 = p * K, t1 = min(T, t0 + K);
    const float k = c * exp(LOAD16(nu + e));
    const float vi = LOAD16(bi + e), vr = LOAD16(br + e), vo = LOAD16(bo + e);
    float       back = LOAD16(carry + q * d + e);  // a_{t+1} g_{t+1}
    float       sum_nu = 0.0f, sum_i = 0.0f, sum_r = 0.0f, sum_o = 0.0f;
    float       ht = LOAD16(h + (b * T + t1 - 1) * d + e);
    for (int t = t1 - 1; t >= t0; --t) {
        const uint  at = (b * T + t) * d + e;
        const float prev = t > 0 ? LOAD16(h + at - d) : LOAD16(h0 + b * d + e);
        const float gi = logistic1(LOAD16(pi + at) + vi), gr = logistic1(LOAD16(pr + at) + vr);
        const float go = logistic1(LOAD16(po + at) + vo), y = LOAD16(dz + at), ut = LOAD16(u + at);
        const float a = exp(-k * gr), beta = sqrt(fmax(1.0f - a * a, 1e-12f));
        const float g = back + go * y;
        back = a * g;
        const float da = g * (prev - (a / beta) * gi * ut), dv = beta * g;
        const float di = dv * ut * gi * (1.0f - gi);
        const float dr = -k * a * da * gr * (1.0f - gr);
        const float d_o = y * ht * go * (1.0f - go);
        store_lanes(A, du + at, dv * gi, lanes);
        store_lanes(A, dpi + at, di, lanes);
        store_lanes(A, dpr + at, dr, lanes);
        store_lanes(A, dpo + at, d_o, lanes);
        sum_nu = mad(-k * gr * a, da, sum_nu);
        sum_i += di;
        sum_r += dr;
        sum_o += d_o;
        ht = prev;
    }
    const uint to = part + q * d + e, size = B * P * d;
    store_lanes(A, to, sum_nu, lanes);
    store_lanes(A, to + size, sum_r, lanes);
    store_lanes(A, to + 2 * size, sum_i, lanes);
    store_lanes(A, to + 3 * size, sum_o, lanes);
}

// Splitting T: with few sequences most of the GPU would be idle. What a block of tokens does to the state
// is  state -> factor state + end. So every block finds its end (from a zero state) and its factor (the
// product of its a_t) at the same time, gated_*_starts chains them along the blocks, and the
// kernels above run all blocks from the right start. The backward is the same from the last block to
// the first, with the gradient that comes from the next block as the state.
ROW_THREAD kernel void gated_lru_ends(global float* A, uint u, uint pi, uint pr, uint bi, uint br, uint nu,
                                      uint theta, uint ends, uint factors, int P, int T, int d, float c) {
    const int   parts = (d + 15) / 16, id = get_group_id(0), q = id / parts, b = q / P, p = q % P;
    const int   e = id % parts * 16, lanes = d - e, K = (T + P - 1) / P, t0 = p * K, t1 = min(T, t0 + K);
    const float rate = -exp(LOAD16(nu + e)), vi = LOAD16(bi + e), vr = LOAD16(br + e);
    float       s = 0.0f, factor = 1.0f;
    for (int t = t0; t < t1; ++t) {
        const uint  at = (b * T + t) * d + e;
        const float a = exp(c * logistic1(LOAD16(pr + at) + vr) * rate);
        factor *= a;
        s = mad(a, s, sqrt(fmax(1.0f - a * a, 0.0f)) * logistic1(LOAD16(pi + at) + vi) * LOAD16(u + at));
    }
    store_lanes(A, ends + q * d + e, s, lanes);
    store_lanes(A, factors + q * d + e, factor, lanes);
}
ROW_THREAD kernel void gated_lru_ends_bwd(global float* A, uint pr, uint po, uint br, uint bo, uint nu,
                                          uint theta, uint dz, uint ends, uint factors, int P, int T, int d, float c) {
    const int   parts = (d + 15) / 16, id = get_group_id(0), q = id / parts, b = q / P, p = q % P;
    const int   e = id % parts * 16, lanes = d - e, K = (T + P - 1) / P, t0 = p * K, t1 = min(T, t0 + K);
    const float rate = -exp(LOAD16(nu + e)), vr = LOAD16(br + e), vo = LOAD16(bo + e);
    float       back = 0.0f, factor = 1.0f;
    for (int t = t1 - 1; t >= t0; --t) {
        const uint  at = (b * T + t) * d + e;
        const float a = exp(c * logistic1(LOAD16(pr + at) + vr) * rate);
        factor *= a;
        back = a * (back + logistic1(LOAD16(po + at) + vo) * LOAD16(dz + at));
    }
    store_lanes(A, ends + q * d + e, back, lanes);
    store_lanes(A, factors + q * d + e, factor, lanes);
}
// ends [B, P, d] -> starts, in place: from h0 forward, or from zero backward.
ROW_THREAD kernel void gated_lru_starts(global float* A, uint ends, uint factors, uint h0, int P, int d,
                                        int backward) {
    const int   parts = (d + 15) / 16, b = get_group_id(0) / parts, e = get_group_id(0) % parts * 16;
    float       s = backward ? 0.0f : LOAD16(h0 + b * d + e);
    for (int i = 0; i < P; ++i) {
        const uint  at = (b * P + (backward ? P - 1 - i : i)) * d + e;
        const float end = LOAD16(ends + at);
        store_lanes(A, ends + at, s, d - e);
        s = mad(LOAD16(factors + at), s, end);
    }
}

// The same with a complex state. Pairs of 16 channels: the real parts at x, the imaginary parts w
// floats further (float2 = real, imaginary).
inline float2 load_pair(global const float* A, uint x, int w) { return (float2)(LOAD16(x), LOAD16(x + w)); }
inline void   store_pair(global float* A, uint x, int w, float2 v, int lanes) {
    store_lanes(A, x, v.x, lanes);
    store_lanes(A, x + w, v.y, lanes);
}
inline float2 logistic2(float2 x) { return 1.0f / (1.0f + exp(-x)); }
inline float2 cmul(float2 a, float2 b) { return (float2)(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
inline float2 conj2(float2 a) { return (float2)(a.x, -a.y); }
inline float2 cexp(float2 x) {
    float       c;
    const float s = sincos(x.y, &c), m = exp(x.x);
    return (float2)(m * c, m * s);
}

ROW_THREAD kernel void gated_clru_fwd(global float* A, uint u, uint pi, uint pr, uint po, uint bi, uint br,
                                      uint bo, uint nu, uint theta, uint start, uint h, uint last, uint z,
                                      int P, int T, int w, float c) {
    const int    parts = (w + 15) / 16, id = get_group_id(0), q = id / parts, b = q / P, p = q % P;
    const int    e = id % parts * 16, lanes = w - e, K = (T + P - 1) / P, t0 = p * K, t1 = min(T, t0 + K);
    const float2 rate = (float2)(-exp(LOAD16(nu + e)), LOAD16(theta + e));  // log lambda
    const float2 vi = load_pair(A, bi + e, w), vo = load_pair(A, bo + e, w);
    const float  vr = LOAD16(br + e);
    float2       s = load_pair(A, start + q * 2 * w + e, w);
    for (int t = t0; t < t1; ++t) {
        const uint   row = b * T + t, at = row * 2 * w + e;
        const float2 x = c * logistic1(LOAD16(pr + row * w + e) + vr) * rate;
        const float2 v = logistic2(load_pair(A, pi + at, w) + vi) * load_pair(A, u + at, w);
        s = cmul(cexp(x), s) + sqrt(fmax(-expm1(2.0f * x.x), 0.0f)) * v;
        store_pair(A, h + at, w, s, lanes);
        store_pair(A, z + at, w, s * logistic2(load_pair(A, po + at, w) + vo), lanes);
    }
    if (p == P - 1) store_pair(A, last + b * 2 * w + e, w, s, lanes);
}

// part: the gradients of nu, theta, br [B, w] each, then bi and bo [B, 2 w] each.
ROW_THREAD kernel void gated_clru_bwd(global float* A, uint u, uint pi, uint pr, uint po, uint bi, uint br,
                                      uint bo, uint nu, uint theta, uint h0, uint h, uint dz, uint du,
                                      uint dpi, uint dpr, uint dpo, uint part, uint carry, int B, int P, int T, int w, float c) {
    const int    parts = (w + 15) / 16, id = get_group_id(0), q = id / parts, b = q / P, p = q % P;
    const int    e = id % parts * 16, lanes = w - e, K = (T + P - 1) / P, t0 = p * K, t1 = min(T, t0 + K);
    const float2 rate = (float2)(-exp(LOAD16(nu + e)), LOAD16(theta + e));
    const float2 vi = load_pair(A, bi + e, w), vo = load_pair(A, bo + e, w);
    const float  vr = LOAD16(br + e);
    float2       carried = load_pair(A, carry + q * 2 * w + e, w);  // conj(a_{t+1}) g_{t+1}
    float2       sum_rate = 0.0f, sum_i = 0.0f, sum_o = 0.0f;
    float        sum_r = 0.0f;
    float2       ht = load_pair(A, h + (b * T + t1 - 1) * 2 * w + e, w);
    for (int t = t1 - 1; t >= t0; --t) {
        const uint   row = b * T + t, at = row * 2 * w + e, rt = row * w + e;
        const float2 prev = load_pair(A, t > 0 ? h + at - 2 * w : h0 + b * 2 * w + e, w);
        const float2 gi = logistic2(load_pair(A, pi + at, w) + vi), ut = load_pair(A, u + at, w);
        const float2 go = logistic2(load_pair(A, po + at, w) + vo), y = load_pair(A, dz + at, w);
        const float  gr = logistic1(LOAD16(pr + rt) + vr), clock = c * gr;
        const float2 a = cexp(clock * rate);
        const float  in = sqrt(fmax(-expm1(2.0f * clock * rate.x), 1e-12f));
        const float2 g = go * y + carried;
        carried = cmul(conj2(a), g);
        // dL = Re(conj(g) dh): through a = exp(clock rate) and through `in`
        const float2 back = cmul(cmul(conj2(g), prev), a);
        const float2 drate = (float2)(back.x - dot(g, gi * ut) * dot(a, a) / in, -back.y);
        const float2 di = in * g * ut * gi * (1.0f - gi), d_o = y * ht * go * (1.0f - go);
        const float  dr = c * dot(drate, rate) * gr * (1.0f - gr);
        store_pair(A, du + at, w, in * g * gi, lanes);
        store_pair(A, dpi + at, w, di, lanes);
        store_pair(A, dpo + at, w, d_o, lanes);
        store_lanes(A, dpr + rt, dr, lanes);
        sum_rate += clock * drate;
        sum_i += di;
        sum_o += d_o;
        sum_r += dr;
        ht = prev;
    }
    const uint to = part + q * w + e, size = B * P * w, pairs = part + 3 * size + q * 2 * w + e;
    store_lanes(A, to, sum_rate.x * rate.x, lanes);
    store_lanes(A, to + size, sum_rate.y, lanes);
    store_lanes(A, to + 2 * size, sum_r, lanes);
    store_pair(A, pairs, w, sum_i, lanes);
    store_pair(A, pairs + 2 * size, w, sum_o, lanes);
}

ROW_THREAD kernel void gated_clru_ends(global float* A, uint u, uint pi, uint pr, uint bi, uint br, uint nu,
                                       uint theta, uint ends, uint factors, int P, int T, int w, float c) {
    const int    parts = (w + 15) / 16, id = get_group_id(0), q = id / parts, b = q / P, p = q % P;
    const int    e = id % parts * 16, lanes = w - e, K = (T + P - 1) / P, t0 = p * K, t1 = min(T, t0 + K);
    const float2 rate = (float2)(-exp(LOAD16(nu + e)), LOAD16(theta + e)), vi = load_pair(A, bi + e, w);
    const float  vr = LOAD16(br + e);
    float2       s = 0.0f, factor = (float2)(1.0f, 0.0f);
    for (int t = t0; t < t1; ++t) {
        const uint   row = b * T + t, at = row * 2 * w + e;
        const float2 x = c * logistic1(LOAD16(pr + row * w + e) + vr) * rate, a = cexp(x);
        const float2 v = logistic2(load_pair(A, pi + at, w) + vi) * load_pair(A, u + at, w);
        factor = cmul(a, factor);
        s = cmul(a, s) + sqrt(fmax(-expm1(2.0f * x.x), 0.0f)) * v;
    }
    store_pair(A, ends + q * 2 * w + e, w, s, lanes);
    store_pair(A, factors + q * 2 * w + e, w, factor, lanes);
}
ROW_THREAD kernel void gated_clru_ends_bwd(global float* A, uint pr, uint po, uint br, uint bo, uint nu,
                                           uint theta, uint dz, uint ends, uint factors, int P, int T, int w,
                                           float c) {
    const int    parts = (w + 15) / 16, id = get_group_id(0), q = id / parts, b = q / P, p = q % P;
    const int    e = id % parts * 16, lanes = w - e, K = (T + P - 1) / P, t0 = p * K, t1 = min(T, t0 + K);
    const float2 rate = (float2)(-exp(LOAD16(nu + e)), LOAD16(theta + e)), vo = load_pair(A, bo + e, w);
    const float  vr = LOAD16(br + e);
    float2       back = 0.0f, factor = (float2)(1.0f, 0.0f);
    for (int t = t1 - 1; t >= t0; --t) {
        const uint   row = b * T + t, at = row * 2 * w + e;
        const float2 a = conj2(cexp(c * logistic1(LOAD16(pr + row * w + e) + vr) * rate));
        const float2 dh = logistic2(load_pair(A, po + at, w) + vo) * load_pair(A, dz + at, w);
        factor = cmul(a, factor);
        back = cmul(a, back + dh);
    }
    store_pair(A, ends + q * 2 * w + e, w, back, lanes);
    store_pair(A, factors + q * 2 * w + e, w, factor, lanes);
}
ROW_THREAD kernel void gated_clru_starts(global float* A, uint ends, uint factors, uint h0, int P, int w, int backward) {
    const int    parts = (w + 15) / 16, b = get_group_id(0) / parts, e = get_group_id(0) % parts * 16;
    float2       s = backward ? (float2)(0.0f) : load_pair(A, h0 + b * 2 * w + e, w);
    for (int i = 0; i < P; ++i) {
        const uint   at = (b * P + (backward ? P - 1 - i : i)) * 2 * w + e;
        const float2 end = load_pair(A, ends + at, w);
        store_pair(A, ends + at, w, s, w - e);
        s = cmul(load_pair(A, factors + at, w), s) + end;
    }
}

// Plain complex LRU: lambda = exp(-exp(nu) + i theta) is fixed per channel.
ROW_THREAD kernel void clru_fwd(global float* A, uint x, uint nu, uint theta, uint h0, uint h, uint last,
                                int B, int T, int w) {
    const int    id = get_group_id(0), parts = (w + 15) / 16, b = id / parts, e = id % parts * 16;
    const int    lanes = w - e;
    const float2 rate = (float2)(-exp(LOAD16(nu + e)), LOAD16(theta + e)), lam = cexp(rate);
    const float  in = sqrt(-expm1(2.0f * rate.x));
    float2       s = load_pair(A, h0 + b * 2 * w + e, w);
    for (int t = 0; t < T; ++t) {
        const uint at = (b * T + t) * 2 * w + e;
        s = cmul(lam, s) + in * load_pair(A, x + at, w);
        store_pair(A, h + at, w, s, lanes);
    }
    store_pair(A, last + b * 2 * w + e, w, s, lanes);
}

// part [2, B, w]: the gradients of nu and theta of each batch.
ROW_THREAD kernel void clru_bwd(global float* A, uint x, uint nu, uint theta, uint h0, uint h, uint dh,
                                uint dx, uint part, int B, int T, int w) {
    const int    id = get_group_id(0), parts = (w + 15) / 16, b = id / parts, e = id % parts * 16;
    const int    lanes = w - e;
    const float2 rate = (float2)(-exp(LOAD16(nu + e)), LOAD16(theta + e)), lam = cexp(rate);
    const float  in = sqrt(fmax(-expm1(2.0f * rate.x), 1e-12f));
    float2       g = 0.0f, back = 0.0f;  // back = sum conj(g) h_{t-1}
    float        along = 0.0f;           // sum Re(conj(g) x)
    for (int t = T - 1; t >= 0; --t) {
        const uint at = (b * T + t) * 2 * w + e;
        g = load_pair(A, dh + at, w) + cmul(conj2(lam), g);
        back += cmul(conj2(g), load_pair(A, t > 0 ? h + at - 2 * w : h0 + b * 2 * w + e, w));
        along += dot(g, load_pair(A, x + at, w));
        store_pair(A, dx + at, w, in * g, lanes);
    }
    const float2 turned = cmul(back, lam);
    store_lanes(A, part + b * w + e, (turned.x - along * dot(lam, lam) / in) * rate.x, lanes);
    store_lanes(A, part + B * w + b * w + e, -turned.y, lanes);
}

kernel void embed_fwd(global float* A, uint ids, uint w, uint y, int n, int d, int vocab) {
    const int id = get_global_id(0);
    if (id >= n * d) return;
    const int r = id / d, j = id % d;
    const int t = I(A)[ids + r];
    A[y + id] = (t >= 0 && t < vocab) ? A[w + t * d + j] : 0.0f;
}

// dw[id] += the gradient rows of that id's tokens. The host groups the token positions by id
// (ops_igpu.cpp): `order` lists them; chunk c = (id, first, count, slot) at chunks + 4 c covers at
// most 64 of them. slot < 0: the id has one chunk, added into dw directly; else the chunk's sum
// goes to row `slot` of part, and embed_bwd_sum adds an id's partial rows in order. One SIMD16
// thread per (chunk, 64 columns), so no two threads write the same element.
ROW_THREAD kernel void embed_bwd(global float* A, uint order, uint chunks, uint dy, uint dw, uint part, int d) {
    const int  slabs = (d + 63) / 64, l = get_sub_group_local_id();
    const int  at    = get_group_id(0), col = (at % slabs) * 64;
    const uint c     = chunks + 4 * (at / slabs);
    const int  id = I(A)[c], first = I(A)[c + 1], count = I(A)[c + 2], slot = I(A)[c + 3];
    float4 s = 0.0f;
    for (int r = first; r < first + count; ++r) {
        const uint row = dy + I(A)[order + r] * d + col;  // may read up to 63 floats past the row
        s += as_float4(intel_sub_group_block_read4((global const uint*)(A + row)));
    }
    const float v[4] = {s.s0, s.s1, s.s2, s.s3};
    for (int k = 0; k < 4; ++k) {
        const int j = col + 16 * k + l;
        if (j < d) {
            if (slot < 0) A[dw + id * d + j] += v[k];
            else A[part + slot * d + j] = v[k];
        }
    }
}

// dw[id] += the partial rows first .. first + count - 1 of an id with several chunks; group
// g = (id, first, count) at sums + 3 g. One SIMD16 thread per (group, 64 columns).
ROW_THREAD kernel void embed_bwd_sum(global float* A, uint sums, uint part, uint dw, int d) {
    const int  slabs = (d + 63) / 64, l = get_sub_group_local_id();
    const int  at    = get_group_id(0), col = (at % slabs) * 64;
    const uint g     = sums + 3 * (at / slabs);
    const int  id = I(A)[g], first = I(A)[g + 1], count = I(A)[g + 2];
    for (int k = 0; k < 4; ++k) {
        const int j = col + 16 * k + l;
        if (j >= d) continue;
        float s = 0.0f;
        for (int p = first; p < first + count; ++p) s += A[part + p * d + j];
        A[dw + id * d + j] += s;
    }
}

// ---- losses and metrics: per-row partials, summed on the host ------------------------------

// dl = scale (softmax - onehot); part[2r] = loss, part[2r+1] = valid. One thread per row. The scale
// is weight / number of valid rows: passed in, or read from A[count] (mask_count) with a mask.
ROW_THREAD kernel void xent(global float* A, uint logits, uint target, uint mask, int has_mask, uint count,
                            uint dl, uint part, int V, float weight) {
    const int  r = get_group_id(0), l = get_sub_group_local_id();
    const uint x = logits + r * V, g = dl + r * V;
    if (has_mask && A[mask + r] == 0.0f) {
        for (int j = 0; j < V; j += 16) store_lanes(A, g + j, 0.0f, V - j);
        if (l < 2) A[part + 2 * r + l] = 0.0f;
        return;
    }
    // max and sum of exp(x - max) in one pass: the sum is rescaled whenever the maximum grows
    float mx = -3.4e38f, sum = 0.0f;
    for (int j = 0; j < V; j += 16) {
        const float v = LOAD16(x + j);
        if (j + l < V) {
            const float top = fmax(mx, v);
            sum = sum * exp(mx - top) + exp(v - top);
            mx  = top;
        }
    }
    const float top = sub_group_reduce_max(mx);
    sum = sub_group_reduce_add(sum * exp(mx - top));
    const float scale = has_mask ? weight / A[count] : weight, k = scale / sum;
    const int   t = I(A)[target + r];
    const float right = A[x + t];  // before the loop: dl may be the same memory as logits
    for (int j = 0; j < V; j += 16)
        store_lanes(A, g + j, k * exp(LOAD16(x + j) - top) - (j + l == t ? scale : 0.0f), V - j);
    if (l == 0) A[part + 2 * r] = log(sum) + top - right;
    if (l == 1) A[part + 2 * r + 1] = 1.0f;
}

// Cross-entropy with a weight per row: nll[r] = -log p(target), dl = weight[r] (p - onehot).
ROW_THREAD kernel void wxent(global float* A, uint logits, uint target, uint weight, uint nll, uint dl,
                             int grad, int V) {
    const int  r = get_group_id(0), l = get_sub_group_local_id();
    const uint x = logits + r * V, g = dl + r * V;
    float mx = -3.4e38f, sum = 0.0f;  // as in xent
    for (int j = 0; j < V; j += 16) {
        const float v = LOAD16(x + j);
        if (j + l < V) {
            const float top = fmax(mx, v);
            sum = sum * exp(mx - top) + exp(v - top);
            mx  = top;
        }
    }
    const float top = sub_group_reduce_max(mx);
    sum = sub_group_reduce_add(sum * exp(mx - top));
    const int   t = I(A)[target + r];
    const float right = A[x + t];  // before the loop: dl may be the same memory as logits
    if (grad) {
        const float w = A[weight + r], k = w / sum;
        for (int j = 0; j < V; j += 16)
            store_lanes(A, g + j, k * exp(LOAD16(x + j) - top) - (j + l == t ? w : 0.0f), V - j);
    }
    if (l == 0) A[nll + r] = log(sum) + top - right;
}

// out[0] = number of nonzero entries. One 256-lane work-group.
kernel void mask_count(global float* A, uint mask, int n, uint out) {
    local float red[256];
    const int   l = get_local_id(0);
    float       s = 0.0f;
    for (int i = l; i < n; i += 256) s += A[mask + i] != 0.0f ? 1.0f : 0.0f;
    s = group_sum256(s, red);
    if (l == 0) A[out] = s;
}

kernel void token_acc(global float* A, uint logits, uint target, uint mask, int has_mask, uint part, int m,
                      int V) {
    const int r = get_global_id(0);
    if (r >= m) return;
    if (has_mask && A[mask + r] == 0.0f) {
        A[part + 2 * r] = 0.0f;
        A[part + 2 * r + 1] = 0.0f;
        return;
    }
    const uint x = logits + r * V;
    int best = 0;
    for (int j = 1; j < V; ++j) best = A[x + j] > A[x + best] ? j : best;
    A[part + 2 * r]     = best == I(A)[target + r] ? 1.0f : 0.0f;
    A[part + 2 * r + 1] = 1.0f;
}

// A sequence is right when every scored token is: the (hit, valid) pairs of token_acc, per row
// in `rows`, reduced over each sequence's T rows.
kernel void seq_acc(global float* A, uint rows, uint part, int B, int T) {
    const int b = get_global_id(0);
    if (b >= B) return;
    int any = 0, ok = 1;
    for (int t = 0; t < T; ++t) {
        const uint r = rows + 2 * (b * T + t);
        if (A[r + 1] == 0.0f) continue;
        any = 1;
        ok  = ok && A[r] != 0.0f;
    }
    A[part + 2 * b]     = any && ok ? 1.0f : 0.0f;
    A[part + 2 * b + 1] = any ? 1.0f : 0.0f;
}

// dp = (q - t) / (q (1 - q)) (the caller scales by weight / count).
kernel void bce(global float* A, uint p, uint t, uint mask, int has_mask, uint dp, uint part, int n) {
    const int i = get_global_id(0);
    if (i >= n) return;
    if (has_mask && A[mask + i] == 0.0f) {
        A[dp + i] = 0.0f;
        A[part + 2 * i] = 0.0f;
        A[part + 2 * i + 1] = 0.0f;
        return;
    }
    const float q  = clamp(A[p + i], 1e-7f, 1.0f - 1e-7f);
    const float tv = A[t + i];
    A[part + 2 * i]     = -(tv * log(q) + (1.0f - tv) * log(1.0f - q));
    A[part + 2 * i + 1] = 1.0f;
    A[dp + i]           = (q - tv) / (q * (1.0f - q));
}

kernel void bin_acc(global float* A, uint p, uint t, uint mask, int has_mask, uint part, int n) {
    const int i = get_global_id(0);
    if (i >= n) return;
    const int valid = !(has_mask && A[mask + i] == 0.0f);
    A[part + 2 * i]     = valid && ((A[p + i] >= 0.5f) == (A[t + i] >= 0.5f)) ? 1.0f : 0.0f;
    A[part + 2 * i + 1] = valid ? 1.0f : 0.0f;
}

// Work-group partial sums of x*y (y == x for a sum of squares): part[group].
kernel void dot_part(global float* A, uint x, uint y, int n, uint part) {
    local float s[256];
    const int   l = get_local_id(0);
    float       acc = 0.0f;
    for (int i = get_global_id(0); i < n; i += get_global_size(0)) acc = mad(A[x + i], A[y + i], acc);
    s[l] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int w = 128; w > 0; w >>= 1) {
        if (l < w) s[l] += s[l + w];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (l == 0) A[part + get_group_id(0)] = s[0];
}

// Adam over a table of (w, g, m, v, n, decay) chunks, one thread per chunk; zeroes g. Chunks start at
// multiples of 16 floats from the (64-byte aligned) start of their tensor.
ROW_THREAD kernel void adam_multi(global float* A, uint table, float lr, float b1, float b2, float eps,
                                  float wd, float bias1, float bias2) {
    global const uint* e = (global const uint*)(A + table) + 6 * get_group_id(0);
    const uint  w = e[0], g = e[1], m = e[2], v = e[3];
    const int   n = (int)e[4];
    const float keep = e[5] ? 1.0f - lr * wd : 1.0f, ib1 = 1.0f / bias1, ib2 = 1.0f / bias2;
    for (int i = 0; i < n; i += 16) {
        const float gi = LOAD16(g + i);
        const float mi = mad(b1, LOAD16(m + i), (1.0f - b1) * gi);
        const float vi = mad(b2, LOAD16(v + i), (1.0f - b2) * gi * gi);
        const float u  = mi * ib1 / (sqrt(vi * ib2) + eps);
        store_lanes(A, m + i, mi, n - i);
        store_lanes(A, v + i, vi, n - i);
        store_lanes(A, w + i, LOAD16(w + i) * keep - lr * u, n - i);
        store_lanes(A, g + i, 0.0f, n - i);
    }
}

// part[c] = ||chunk c||^2 over a table of (offset, length) chunks, one thread per chunk.
ROW_THREAD kernel void sumsq_multi(global float* A, uint table, uint part) {
    const int c = get_group_id(0), l = get_sub_group_local_id();
    global const uint* tb = (global const uint*)(A + table) + 2 * c;
    const uint  x = tb[0];
    const int   n = (int)tb[1];
    float       s = 0.0f;
    for (int i = 0; i < n; i += 16) {
        const float v = LOAD16(x + i);
        if (i + l < n) s = mad(v, v, s);
    }
    s = sub_group_reduce_add(s);
    if (l == 0) A[part + c] = s;
}

kernel void reduce_into(global float* A, uint part, int n, uint out) {  // out[0] += sum(part)
    if (get_global_id(0) != 0) return;
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += A[part + i];
    A[out] += s;
}

// ---- optimizer -------------------------------------------------------------------------------

kernel void adam(global float* A, uint w, uint g, uint m, uint v, int n, float lr, float b1, float b2,
                 float eps, float wd, float bias1, float bias2) {
    const int i = get_global_id(0);
    if (i >= n) return;
    const float gi = A[g + i];
    const float mi = b1 * A[m + i] + (1.0f - b1) * gi;
    const float vi = b2 * A[v + i] + (1.0f - b2) * gi * gi;
    A[m + i] = mi;
    A[v + i] = vi;
    const float u = (mi / bias1) / (sqrt(vi / bias2) + eps);
    A[w + i] = A[w + i] * (1.0f - lr * wd) - lr * u;
}

// One work-item per unit vector (a column when by_cols, else a row).
kernel void sphere_project(global float* A, uint w, uint g, int rows, int cols, int by_cols) {
    const int u = get_global_id(0);
    const int count = by_cols ? cols : rows, len = by_cols ? rows : cols;
    if (u >= count) return;
    const int step = by_cols ? cols : 1, base = by_cols ? u : u * cols;
    float d = 0.0f;
    for (int i = 0; i < len; ++i) d = mad(A[w + base + i * step], A[g + base + i * step], d);
    for (int i = 0; i < len; ++i) A[g + base + i * step] -= d * A[w + base + i * step];
}

kernel void sphere_normalize(global float* A, uint w, int rows, int cols, int by_cols) {
    const int u = get_global_id(0);
    const int count = by_cols ? cols : rows, len = by_cols ? rows : cols;
    if (u >= count) return;
    const int step = by_cols ? cols : 1, base = by_cols ? u : u * cols;
    float s = 0.0f;
    for (int i = 0; i < len; ++i) s = mad(A[w + base + i * step], A[w + base + i * step], s);
    const float inv = rsqrt(fmax(s, 1e-24f));
    for (int i = 0; i < len; ++i) A[w + base + i * step] *= inv;
}

// Riemannian Adam on unit vectors: project the gradient onto the tangent space, update, scale back to
// length 1, zero the gradient. No weight decay: the length is fixed. One launch for all parameters.
inline float sphere_adam_step(global float* A, uint w, uint g, uint m, uint v, float along, int lanes,
                              float lr, float b1, float b2, float eps, float ib1, float ib2) {
    const float wi = LOAD16(w), gi = LOAD16(g) - along * wi;
    const float mi = mad(b1, LOAD16(m), (1.0f - b1) * gi);
    const float vi = mad(b2, LOAD16(v), (1.0f - b2) * gi * gi);
    const float out = wi - lr * mi * ib1 / (sqrt(vi * ib2) + eps);
    store_lanes(A, m, mi, lanes);
    store_lanes(A, v, vi, lanes);
    store_lanes(A, w, out, lanes);
    store_lanes(A, g, 0.0f, lanes);
    return out;
}

// Sum over the threads of a work-group, lane by lane.
inline float sum_threads(float s, local float* red) {
    const int l = get_sub_group_local_id();
    red[get_sub_group_id() * 16 + l] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    float t = 0.0f;
    for (int k = 0; k < 16; ++k) t += red[k * 16 + l];
    barrier(CLK_LOCAL_MEM_FENCE);
    return t;
}

// Unit columns. Table of (w, g, m, v, rows, stride, columns): up to 16 neighbouring columns, their rows
// shared by the 16 threads of a work-group. The columns are read three times, so few are in progress
// at once: they stay in the cache.
__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(256, 1, 1)))
kernel void sphere_adam_cols(global float* A, uint table, float lr, float b1, float b2, float eps,
                             float bias1, float bias2) {
    global const uint* e = (global const uint*)(A + table) + 7 * get_group_id(0);
    const uint  w = e[0], g = e[1], m = e[2], v = e[3];
    const int   rows = (int)e[4], stride = (int)e[5], lanes = (int)e[6], first = get_sub_group_id();
    local float red[256];
    float       along = 0.0f, ss = 0.0f;
    for (int i = first; i < rows; i += 16) along = mad(LOAD16(w + i * stride), LOAD16(g + i * stride), along);
    along = sum_threads(along, red);
    for (int i = first; i < rows; i += 16) {
        const uint  at = i * stride;
        const float x  = sphere_adam_step(A, w + at, g + at, m + at, v + at, along, lanes, lr, b1, b2, eps,
                                          1.0f / bias1, 1.0f / bias2);
        ss = mad(x, x, ss);
    }
    const float inv = rsqrt(fmax(sum_threads(ss, red), 1e-24f));
    for (int i = first; i < rows; i += 16)
        store_lanes(A, w + i * stride, LOAD16(w + i * stride) * inv, lanes);
}

// Unit rows. Table of (w, g, m, v, rows, n): some rows of n values, one after the other.
ROW_THREAD kernel void sphere_adam_rows(global float* A, uint table, float lr, float b1, float b2,
                                        float eps, float bias1, float bias2) {
    global const uint* e = (global const uint*)(A + table) + 6 * get_group_id(0);
    const int rows = (int)e[4], n = (int)e[5], l = get_sub_group_local_id();
    for (int r = 0; r < rows; ++r) {
        const uint w = e[0] + r * n, g = e[1] + r * n, m = e[2] + r * n, v = e[3] + r * n;
        float      along = 0.0f, ss = 0.0f;
        for (int i = 0; i < n; i += 16) along += i + l < n ? LOAD16(w + i) * LOAD16(g + i) : 0.0f;
        along = sub_group_reduce_add(along);
        for (int i = 0; i < n; i += 16) {
            const float x = sphere_adam_step(A, w + i, g + i, m + i, v + i, along, n - i, lr, b1, b2, eps,
                                             1.0f / bias1, 1.0f / bias2);
            ss += i + l < n ? x * x : 0.0f;
        }
        const float inv = rsqrt(fmax(sub_group_reduce_add(ss), 1e-24f));
        for (int i = 0; i < n; i += 16) store_lanes(A, w + i, LOAD16(w + i) * inv, n - i);
    }
}

// ---- profiler peaks --------------------------------------------------------------------------

kernel void peak_fma(global float* A, uint out, int iters) {  // 32 FLOP per iteration
    const float  x = (float)get_global_id(0) * 1e-7f;
    float4       a = (float4)(x, x + 1e-3f, x + 2e-3f, x + 3e-3f), b = a + 0.1f, c = a + 0.2f, d = a + 0.3f;
    const float4 m = (float4)(0.9999f), k = (float4)(1e-5f);
    for (int i = 0; i < iters; ++i) {
        a = mad(a, m, k);
        b = mad(b, m, k);
        c = mad(c, m, k);
        d = mad(d, m, k);
    }
    A[out + get_global_id(0)] = dot(a + b, c + d);
}

// ---- Euclidean blocks: RMSNorm, SwiGLU, complex gated LRU ----------------------------------

// y = x q w, q = 1 / sqrt(mean(x^2) + eps). One thread per row.
ROW_THREAD kernel void rmsnorm_fwd(global float* A, uint x, uint w, uint y, uint inv, int n, float eps) {
    const int  i = get_group_id(0), l = get_sub_group_local_id();
    const uint r = x + i * n, o = y + i * n;
    float      s = 0.0f;
    for (int j = 0; j < n; j += 16) {
        const float v = LOAD16(r + j);
        if (j + l < n) s = mad(v, v, s);
    }
    const float q = rsqrt(sub_group_reduce_add(s) / n + eps);
    if (l == 0) A[inv + i] = q;
    for (int j = 0; j < n; j += 16) store_lanes(A, o + j, LOAD16(r + j) * q * LOAD16(w + j), n - j);
}

// dx = q (w dy - x q^2 mean(w dy x)). One thread per `block` rows; it sums its rows' share of
// dw = sum dy x q in local memory and writes it to part [blocks, n], which col_sums adds up.
ROW_THREAD kernel void rmsnorm_bwd(global float* A, uint x, uint w, uint inv, uint dy, uint dx, uint part,
                                   int m, int n, int block, local float* dw) {
    const int b = get_group_id(0), l = get_sub_group_local_id();
    for (int j = l; j < n; j += 16) dw[j] = 0.0f;
    for (int i = b * block; i < min(m, (b + 1) * block); ++i) {
        const uint  r = x + i * n, gd = dy + i * n;
        const float q = A[inv + i];
        float       s = 0.0f;
        for (int j = 0; j < n; j += 16) {
            const float c = LOAD16(gd + j) * LOAD16(r + j), wc = LOAD16(w + j) * c;
            if (j + l < n) {
                s += wc;
                dw[j + l] = mad(c, q, dw[j + l]);
            }
        }
        const float k = q * q * sub_group_reduce_add(s) / n;
        for (int j = 0; j < n; j += 16)
            store_lanes(A, dx + i * n + j, q * (LOAD16(w + j) * LOAD16(gd + j) - LOAD16(r + j) * k), n - j);
    }
    for (int j = l; j < n; j += 16) A[part + b * n + j] = dw[j];
}

kernel void swiglu_fwd(global float* A, uint z, uint y, int m, int f) {
    const int id = get_global_id(0);
    if (id >= m * f) return;
    const int   i = id / f, j = id % f;
    const float gt = A[z + i * 2 * f + j], up = A[z + i * 2 * f + f + j];
    A[y + id] = gt * up / (1.0f + exp(-gt));
}

kernel void swiglu_bwd(global float* A, uint z, uint dy, uint dz, int m, int f) {
    const int id = get_global_id(0);
    if (id >= m * f) return;
    const int   i = id / f, j = id % f;
    const uint  zg = z + i * 2 * f + j, dg = dz + i * 2 * f + j;
    const float gt = A[zg], up = A[zg + f], d = A[dy + id];
    const float sg = 1.0f / (1.0f + exp(-gt));
    A[dg + f]      = d * gt * sg;
    A[dg]          = d * up * sg * (1.0f + gt * (1.0f - sg));
}

// One work-item per (b, complex channel). v, h [B, T, 2w]: real parts then imaginary parts.
kernel void crglru_fwd(global float* A, uint v, uint r, uint nu, uint theta, uint h0, uint h, uint last,
                       int B, int T, int w, float c) {
    const int id = get_global_id(0);
    if (id >= B * w) return;
    const int   b = id / w, ch = id % w, W2 = 2 * w;
    const float sr = -exp(A[nu + ch]), th = A[theta + ch];
    float       hr = A[h0 + b * W2 + ch], hi = A[h0 + b * W2 + w + ch];
    for (int t = 0; t < T; ++t) {
        const uint  row = b * T + t;
        const float al  = c * A[r + row * w + ch];
        const float mg  = exp(al * sr);
        float       cs;
        const float sn = sincos(al * th, &cs);
        const float ar = mg * cs, ai = mg * sn;
        const float n  = sqrt(fmax(-expm1(2.0f * al * sr), 0.0f));
        const uint  ir = row * W2 + ch, ii = ir + w;
        const float nr = ar * hr - ai * hi + n * A[v + ir];
        const float ni = ar * hi + ai * hr + n * A[v + ii];
        hr             = nr;
        hi             = ni;
        A[h + ir]      = hr;
        A[h + ii]      = hi;
    }
    A[last + b * W2 + ch]     = hr;
    A[last + b * W2 + w + ch] = hi;
}

// Backward per (b, channel): dv, dr; part [B, w] gets d/d nu, part + B w gets d/d theta.
kernel void crglru_bwd(global float* A, uint v, uint r, uint nu, uint theta, uint h0, uint h, uint dh,
                       uint dv, uint dr, uint part, int B, int T, int w, float c) {
    const int id = get_global_id(0);
    if (id >= B * w) return;
    const int   b = id / w, ch = id % w, W2 = 2 * w;
    const float sr = -exp(A[nu + ch]), th = A[theta + ch];
    float       gr = 0.0f, gi = 0.0f, nar = 0.0f, nai = 0.0f, ds = 0.0f, dth = 0.0f;
    for (int t = T - 1; t >= 0; --t) {
        const uint  row = b * T + t;
        const uint  ir = row * W2 + ch, ii = ir + w;
        const float ngr = A[dh + ir] + nar * gr + nai * gi;
        const float ngi = A[dh + ii] + nar * gi - nai * gr;
        gr              = ngr;
        gi              = ngi;
        const float al  = c * A[r + row * w + ch];
        const float mg  = exp(al * sr);
        float       cs;
        const float sn = sincos(al * th, &cs);
        const float ar = mg * cs, ai = mg * sn;
        const float n  = sqrt(fmax(-expm1(2.0f * al * sr), 1e-12f));
        nar            = ar;
        nai            = ai;
        A[dv + ir]     = n * gr;
        A[dv + ii]     = n * gi;
        const float pr = t > 0 ? A[h + ir - W2] : A[h0 + b * W2 + ch];
        const float pi = t > 0 ? A[h + ii - W2] : A[h0 + b * W2 + w + ch];
        const float Ar = gr * pr + gi * pi, Bi = gi * pr - gr * pi;
        const float dn = gr * A[v + ir] + gi * A[v + ii];
        const float mn = mg * mg / n;
        const float dal = Ar * (sr * ar - th * ai) + Bi * (sr * ai + th * ar) - dn * sr * mn;
        A[dr + row * w + ch] = c * dal;
        ds += al * (Ar * ar + Bi * ai - dn * mn);
        dth += al * (Bi * ar - Ar * ai);
    }
    A[part + id]         = ds * sr;
    A[part + B * w + id] = dth;
}

kernel void gelu_fwd(global float* A, uint x, uint y, int n) {
    const int i = get_global_id(0);
    if (i < n) A[y + i] = 0.5f * A[x + i] * (1.0f + erf(A[x + i] * 0.70710678f));
}

kernel void gelu_bwd(global float* A, uint x, uint dy, uint dx, int n) {
    const int i = get_global_id(0);
    if (i < n) {
        const float v   = A[x + i];
        const float cdf = 0.5f * (1.0f + erf(v * 0.70710678f));
        const float pdf = 0.39894228f * exp(-0.5f * v * v);
        A[dx + i]       = A[dy + i] * (cdf + v * pdf);
    }
}

// Per-pair gate, one work-item per (row, pair): x, y, dy, dx [m, 2w], g, dg [m, w].
kernel void pair_mul_fwd(global float* A, uint x, uint g, uint y, int m, int w) {
    const int id = get_global_id(0);
    if (id >= m * w) return;
    const int   i = id / w, k = id % w;
    const uint  a = x + i * 2 * w + k, o = y + i * 2 * w + k;
    const float gv = A[g + id];
    A[o]     = A[a] * gv;
    A[o + w] = A[a + w] * gv;
}

kernel void pair_mul_bwd(global float* A, uint x, uint g, uint dy, uint dx, uint dg, int m, int w) {
    const int id = get_global_id(0);
    if (id >= m * w) return;
    const int   i = id / w, k = id % w;
    const uint  a = x + i * 2 * w + k, d = dy + i * 2 * w + k, o = dx + i * 2 * w + k;
    const float gv = A[g + id];
    A[dg + id] = A[d] * A[a] + A[d + w] * A[a + w];
    A[o]       = A[d] * gv;
    A[o + w]   = A[d + w] * gv;
}

// Complex gated LRU, input-dependent rotation: one work-item per (b, channel).
// p [B, T, 4w] = [a | theta | ur | ui]; h [B, T, 2w] = [re | im].
kernel void cglru_fwd(global float* A, uint p, uint h0, uint h, uint last, int B, int T, int w) {
    const int id = get_global_id(0);
    if (id >= B * w) return;
    const int b = id / w, k = id % w, W2 = 2 * w, W4 = 4 * w;
    float     hr = A[h0 + b * W2 + k], hi = A[h0 + b * W2 + w + k];
    for (int t = 0; t < T; ++t) {
        const uint  row = b * T + t, pr = p + row * W4;
        const float g   = 1.0f / (1.0f + exp(-A[pr + k]));
        float       c;
        const float s  = sincos(A[pr + w + k], &c);
        const float nr = g * (c * hr - s * hi) + (1.0f - g) * A[pr + 2 * w + k];
        const float ni = g * (c * hi + s * hr) + (1.0f - g) * A[pr + 3 * w + k];
        hr             = nr;
        hi             = ni;
        A[h + row * W2 + k]     = hr;
        A[h + row * W2 + w + k] = hi;
    }
    A[last + b * W2 + k]     = hr;
    A[last + b * W2 + w + k] = hi;
}

kernel void cglru_bwd(global float* A, uint p, uint h0, uint h, uint dh, uint dp, int B, int T, int w) {
    const int id = get_global_id(0);
    if (id >= B * w) return;
    const int b = id / w, k = id % w, W2 = 2 * w, W4 = 4 * w;
    float     gr = 0.0f, gi = 0.0f, nar = 0.0f, nai = 0.0f;
    for (int t = T - 1; t >= 0; --t) {
        const uint  row = b * T + t, pr = p + row * W4, dpr = dp + row * W4;
        const uint  ir = h + row * W2 + k, ii = ir + w;
        const uint  dr = dh + row * W2 + k, di = dr + w;
        const float ngr = A[dr] + nar * gr + nai * gi;
        const float ngi = A[di] + nar * gi - nai * gr;
        gr              = ngr;
        gi              = ngi;
        const float g   = 1.0f / (1.0f + exp(-A[pr + k]));
        float       c;
        const float s  = sincos(A[pr + w + k], &c);
        nar            = g * c;
        nai            = g * s;
        const float ur = A[pr + 2 * w + k], ui = A[pr + 3 * w + k];
        const float hr = t > 0 ? A[ir - W2] : A[h0 + b * W2 + k];
        const float hi = t > 0 ? A[ii - W2] : A[h0 + b * W2 + w + k];
        const float dar = gr * hr + gi * hi, dai = gi * hr - gr * hi;
        const float dg  = dar * c + dai * s - (gr * ur + gi * ui);
        A[dpr + k]         = dg * g * (1.0f - g);
        A[dpr + w + k]     = g * (dai * c - dar * s);
        A[dpr + 2 * w + k] = (1.0f - g) * gr;
        A[dpr + 3 * w + k] = (1.0f - g) * gi;
    }
}

kernel void concat_cols(global float* A, uint a, uint b, uint y, int m, int na, int nb) {
    const int id = get_global_id(0), n = na + nb;
    if (id >= m * n) return;
    const int i = id / n, j = id % n;
    A[y + id] = j < na ? A[a + i * na + j] : A[b + i * nb + j - na];
}

kernel void split_cols(global float* A, uint y, uint a, uint b, int m, int na, int nb) {
    const int id = get_global_id(0), n = na + nb;
    if (id >= m * n) return;
    const int i = id / n, j = id % n;
    if (j < na) A[a + i * na + j] = A[y + id];
    else A[b + i * nb + j - na] = A[y + id];
}

// ---- Muon (orthogonalized momentum) -------------------------------------------------------
// m = beta m + g; u = g + beta m; part[group] = sum u^2 over the 256-wide group.
kernel void muon_momentum(global float* A, uint g, uint m, uint u, uint part, int rows, int cols,
                          int trans, float beta) {
    local float red[256];
    const int   i = get_global_id(0), l = get_local_id(0), n = rows * cols;
    float       s = 0.0f;
    if (i < n) {
        const float gv = A[g + i];
        const float mv = mad(beta, A[m + i], gv);
        const float uv = mad(beta, mv, gv);
        A[m + i]       = mv;
        A[u + (trans ? (i % cols) * rows + i / cols : i)] = uv;
        s              = uv * uv;
    }
    s = group_sum256(s, red);
    if (l == 0) A[part + get_group_id(0)] = s;
}

// x *= 1 / sqrt(sum(part) + eps); each group sums the partials itself (no host round trip).
kernel void muon_normalize(global float* A, uint x, uint part, int nparts, int n, float eps) {
    local float red[256];
    const int   i = get_global_id(0), l = get_local_id(0);
    float       s = 0.0f;
    for (int k = l; k < nparts; k += 256) s += A[part + k];
    s = group_sum256(s, red);
    if (i < n) A[x + i] *= rsqrt(s + eps);
}

kernel void lincomb(global float* A, uint x, uint y, uint out, int n, float a, float b) {
    const int i = get_global_id(0);
    if (i < n) A[out + i] = a * A[x + i] + b * A[y + i];
}

kernel void muon_update(global float* A, uint w, uint g, uint o, int rows, int cols, int trans, float lr,
                        float keep) {
    const int i = get_global_id(0);
    if (i < rows * cols) {
        const float ov = A[o + (trans ? (i % cols) * rows + i / cols : i)];
        A[w + i]       = keep * A[w + i] - lr * ov;
        A[g + i]       = 0.0f;
    }
}

// Batched GEMM with epilogue (Muon's Newton-Schulz): problem z = group_id(1) / tiles_m,
// C = beta op(A) op(B) + alpha E. 64 x 64 tile per 16 x 16 work-group, 4 x 4 outputs per lane,
// K in steps of 16 through local memory. Descriptor words: a ars acs b brs bcs c crs e m n k alpha beta.
kernel void gemm_batched(global float* A, uint table, int tiles_m) {
    const int          z = get_group_id(1) / tiles_m, ti = get_group_id(1) % tiles_m;
    global const uint* d = (global const uint*)(A + table) + 14 * z;
    const uint         a = d[0], b = d[3], c = d[6], e = d[8];
    const int          ars = (int)d[1], acs = (int)d[2], brs = (int)d[4], bcs = (int)d[5];
    const int          crs = (int)d[7], m = (int)d[9], n = (int)d[10], k = (int)d[11];
    const float        alpha = as_float(d[12]), beta = as_float(d[13]);
    const int          i0 = ti * 64, j0 = get_group_id(0) * 64;
    if (i0 >= m || j0 >= n) return;  // uniform over the work-group
    local float As[16][64];
    local float Bs[16][64];
    const int   tx = get_local_id(0), ty = get_local_id(1), lid = ty * 16 + tx;
    float       acc[4][4];
    for (int r = 0; r < 4; ++r)
        for (int q = 0; q < 4; ++q) acc[r][q] = 0.0f;
    for (int p0 = 0; p0 < k; p0 += 16) {
        for (int r = 0; r < 4; ++r) {
            const int idx = lid + r * 256;
            // A tile 64 (rows) x 16 (k): consecutive lanes walk along whichever stride is 1
            int mi, kp;
            if (acs == 1) { mi = idx / 16; kp = idx % 16; }
            else { mi = idx % 64; kp = idx / 64; }
            const int gi = i0 + mi, gp = p0 + kp;
            As[kp][mi] = (gi < m && gp < k) ? A[a + gi * ars + gp * acs] : 0.0f;
            int kb, nj;
            if (bcs == 1) { kb = idx / 64; nj = idx % 64; }
            else { kb = idx % 16; nj = idx / 16; }
            const int gb = p0 + kb, gj = j0 + nj;
            Bs[kb][nj] = (gb < k && gj < n) ? A[b + gb * brs + gj * bcs] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int q = 0; q < 16; ++q) {
            float av[4], bv[4];
            for (int r = 0; r < 4; ++r) av[r] = As[q][ty * 4 + r];
            for (int r = 0; r < 4; ++r) bv[r] = Bs[q][tx * 4 + r];
            for (int r = 0; r < 4; ++r)
                for (int s = 0; s < 4; ++s) acc[r][s] = mad(av[r], bv[s], acc[r][s]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int r = 0; r < 4; ++r) {
        const int gi = i0 + ty * 4 + r;
        if (gi >= m) break;
        for (int s = 0; s < 4; ++s) {
            const int gj = j0 + tx * 4 + s;
            if (gj >= n) break;
            float v = beta * acc[r][s];
            if (alpha != 0.0f) v = mad(alpha, A[e + gi * crs + gj], v);
            A[c + gi * crs + gj] = v;
        }
    }
}

// For every (in, out) of the table: out = scale S + diagonal I, where S is the symmetric [n, n] matrix
// whose lower half is in `in`. 16 x 16 tiles, each with its mirror image. in == out needs scale = 1.
kernel void symmetric(global float* A, uint table, int n, float scale, float diagonal) {
    const int side = n / 16, id = get_group_id(0), pair = id / (side * side), tile = id % (side * side);
    const int r0 = tile / side * 16, c0 = tile % side * 16, l = get_local_id(0), r = l / 16, c = l % 16;
    if (c0 > r0) return;  // uniform over the work-group
    const uint  in = I(A)[table + 2 * pair], out = I(A)[table + 2 * pair + 1];
    local float s[16][16];
    s[r][c] = scale * A[in + (r0 + r) * n + c0 + c];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (r0 == c0) {
        A[out + (r0 + r) * n + c0 + c] = s[max(r, c)][min(r, c)] + (r == c ? diagonal : 0.0f);
    } else {
        A[out + (r0 + r) * n + c0 + c] = s[r][c];
        A[out + (c0 + r) * n + r0 + c] = s[c][r];
    }
}

// RoPE, rotate-half pairs (e, e + dh/2) per head; one work item per pair.
kernel void rope(global float* A, uint x, uint y, int rows, int T, int H, int dh, float theta,
                 float sign, int offset) {
    const int hd = dh / 2;
    const int id   = get_global_id(0);
    if (id >= rows * H * hd) return;
    const int   e    = id % hd;
    const int   rh   = id / hd;
    const int   r    = rh / H;
    const float a    = (float)(offset + r % T) * pow(theta, -2.0f * (float)e / (float)dh);
    const float c    = cos(a), s = sign * sin(a);
    const uint  base = (uint)rh * (uint)dh;
    const float x0 = A[x + base + e], x1 = A[x + base + e + hd];
    A[y + base + e]        = x0 * c - x1 * s;
    A[y + base + e + hd] = x0 * s + x1 * c;
}

kernel void scale_rows(global float* A, uint x, uint g, uint y, int m, int n, int acc) {
    const int i = get_global_id(0);
    if (i >= m * n) return;
    const float v = A[g + i / n] * A[x + i];
    A[y + i]      = acc ? A[y + i] + v : v;
}

// One work item per row (rows are short: d numbers).
kernel void row_dots(global float* A, uint a, uint b, uint out, int m, int n) {
    const int r = get_global_id(0);
    if (r >= m) return;
    float s = 0.0f;
    for (int c = 0; c < n; ++c) s += A[a + r * n + c] * A[b + r * n + c];
    A[out + r] = s;
}

kernel void cache_write(global float* A, uint x, uint cache, int B, int Tmax, int d, int t) {
    const int i = get_global_id(0);
    if (i >= B * d) return;
    const int b = i / d, e = i % d;
    A[cache + ((uint)b * (uint)Tmax + (uint)t) * (uint)d + (uint)e] = A[x + i];
}

// attend_one for dh = 16 or 32: one thread per (b, h), a key or value is one or two block reads.
ROW_THREAD kernel void attend_one16(global float* A, uint q, uint kc, uint vc, uint scale, uint o, int B,
                                    int Tmax, int H, int dh, int t, int window) {
    const int   grp = get_group_id(0), b = grp / H, h = grp % H, d = H * dh;
    const int   lo = window > 0 ? max(0, t - window + 1) : 0;
    const bool  two = dh > 16;
    const uint  at = (uint)h * (uint)dh, qb = q + (uint)b * (uint)d + at, ob = o + (uint)b * (uint)d + at;
    const uint  row = (uint)b * (uint)Tmax;
    const float q0 = LOAD16(qb), q1 = two ? LOAD16(qb + 16) : 0.0f, sc = A[scale + h];
    float m = -3.4e38f, l = 0.0f, a0 = 0.0f, a1 = 0.0f;
    for (int j = lo; j <= t; ++j) {
        const uint  kv = (row + (uint)j) * (uint)d + at;
        float       part = q0 * LOAD16(kc + kv);
        if (two) part += q1 * LOAD16(kc + kv + 16);
        const float sj = sc * sub_group_reduce_add(part);
        const float mn = fmax(m, sj), c = exp(m - mn), w = exp(sj - mn);
        a0 = a0 * c + w * LOAD16(vc + kv);
        if (two) a1 = a1 * c + w * LOAD16(vc + kv + 16);
        l = l * c + w;
        m = mn;
    }
    store_lanes(A, ob, a0 / l, 16);
    if (two) store_lanes(A, ob + 16, a1 / l, 16);
}

// One 32-lane work-group per (row b, head h). Online softmax over the keys; each lane holds up
// to 2 entries of the head (dh <= 64). Scores: sub-group reduction of the lane products.
kernel void attend_one(global float* A, uint q, uint kc, uint vc, uint scale, uint o, int B,
                       int Tmax, int H, int dh, int t, int window) {
    const int  grp = get_group_id(0), lane = get_local_id(0);
    const int  b = grp / H, h = grp % H, d = H * dh;
    const int  lo = window > 0 ? max(0, t - window + 1) : 0;
    const uint qb = q + (uint)b * (uint)d + (uint)h * (uint)dh;
    const float q0 = lane < dh ? A[qb + lane] : 0.0f;
    const float q1 = lane + 32 < dh ? A[qb + lane + 32] : 0.0f;
    const float sc = A[scale + h];
    float m = -3.4e38f, l = 0.0f, a0 = 0.0f, a1 = 0.0f;
    local float red[32];
    for (int j = lo; j <= t; ++j) {
        const uint kb = kc + ((uint)b * (uint)Tmax + (uint)j) * (uint)d + (uint)h * (uint)dh;
        float part = (lane < dh ? q0 * A[kb + lane] : 0.0f) + (lane + 32 < dh ? q1 * A[kb + lane + 32] : 0.0f);
        red[lane] = part;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int s = 16; s > 0; s >>= 1) {
            if (lane < s) red[lane] += red[lane + s];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        const float sj = sc * red[0];
        barrier(CLK_LOCAL_MEM_FENCE);
        const float mn = fmax(m, sj);
        const float c  = exp(m - mn), w = exp(sj - mn);
        const uint  vb = vc + ((uint)b * (uint)Tmax + (uint)j) * (uint)d + (uint)h * (uint)dh;
        a0 = a0 * c + (lane < dh ? w * A[vb + lane] : 0.0f);
        a1 = a1 * c + (lane + 32 < dh ? w * A[vb + lane + 32] : 0.0f);
        l  = l * c + w;
        m  = mn;
    }
    const uint ob = o + (uint)b * (uint)d + (uint)h * (uint)dh;
    if (lane < dh) A[ob + lane] = a0 / l;
    if (lane + 32 < dh) A[ob + lane + 32] = a1 / l;
}
