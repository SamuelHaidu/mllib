// Stubs for the assembly kernels (tools/isagen.cpp). The driver compiles these for their
// metadata only: argument layout and binding table. The runtime swaps in our machine code and
// checks the driver really runs it. All share one signature, so the payload registers are the
// same everywhere: jobs is BTI 0, arena BTI 1, spare BTI 2, `first` lands in r3.6.
#pragma OPENCL EXTENSION cl_intel_subgroups : enable

#define ML_JOB_KERNEL(name)                                                                        \
    __attribute__((intel_reqd_sub_group_size(8))) __attribute__((reqd_work_group_size(8, 1, 1)))   \
    kernel void name(global const uint* jobs, global uint* arena, uint first, uint aux,            \
                     global uint* spare) {                                                         \
        uint value = intel_sub_group_block_read(jobs + first + get_group_id(0));                   \
        intel_sub_group_block_write(spare + aux, value);                                           \
        intel_sub_group_block_write(arena + aux, value);                                           \
    }

ML_JOB_KERNEL(ml_gemm)
ML_JOB_KERNEL(ml_gemm_add)
ML_JOB_KERNEL(ml_gemmt)
ML_JOB_KERNEL(ml_gemmt_add)
ML_JOB_KERNEL(ml_gemmt_merge)
