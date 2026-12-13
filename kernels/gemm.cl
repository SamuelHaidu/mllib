// Generic strided GEMM (fallback and odd shapes): C(i,j) = beta C(i,j) + sum_p A(i,p) B(p,j).
// Offsets and strides in floats. 16x16 tiles through local memory.
kernel void gemm_generic(global float* arena, uint a, int a_rs, int a_cs, uint b, int b_rs, int b_cs,
                         uint c, int c_rs, int m, int n, int k, float beta) {
    local float ta[16][17];
    local float tb[16][17];
    const int j  = get_global_id(0);
    const int i  = get_global_id(1);
    const int lj = get_local_id(0);
    const int li = get_local_id(1);
    const int i0 = get_group_id(1) * 16;
    const int j0 = get_group_id(0) * 16;
    float acc = 0.0f;
    for (int p0 = 0; p0 < k; p0 += 16) {
        const int ai = i0 + li, ap = p0 + lj;
        ta[li][lj] = (ai < m && ap < k) ? arena[a + ai * a_rs + ap * a_cs] : 0.0f;
        const int bp = p0 + li, bj = j0 + lj;
        tb[li][lj] = (bp < k && bj < n) ? arena[b + bp * b_rs + bj * b_cs] : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int q = 0; q < 16; ++q) {
            acc = mad(ta[li][q], tb[q][lj], acc);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (i < m && j < n) {
        global float* dst = arena + c + i * c_rs + j;
        *dst = beta == 0.0f ? acc : beta * *dst + acc;
    }
}
