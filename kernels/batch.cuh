// A verification batch can include prefixes of different lengths. Only
// attention and the convolutions need to know about sequence boundaries.
extern "C" __global__ void n2_batch_attention(
    const float4* q, const uint2* ks, const uint16_t* vs,
    const float* rel, const float* proj, float* out, float* m, float* l,
    int window, const N2Lane* lanes, int pass
) {
    n2_group_fp16<1>(q, nullptr, nullptr, ks, vs, rel, proj, out, m, l,
                     0, window, 0, 0, nullptr, lanes, pass);
}

// Copy the uncommitted rows to their owners. Each original verifier then
// applies its own sampler/RNG, proposal acceptance and two-kernel commit.
// There is no write to a live cache before the caller chooses its prefix.
__device__ __forceinline__ void n2_copy_row(const void* dst, const void* src,
                                             int to, int from, int bytes) {
    const int words = bytes / 16;
    auto d = (uint4*)dst + to * words;
    auto s = (const uint4*)src + from * words;
    for (int i = threadIdx.x; i < words; i += blockDim.x) d[i] = s[i];
}

extern "C" __global__ void n2_batch_export(
    const N2Lane* __restrict__ lanes, const SpecCommitDesc* __restrict__ stage,
    const float* logits, const uint32_t* ids, const float* values, const float* taps,
    int stride, int vocab
) {
    const int r = blockIdx.y, p = blockIdx.x;
    const auto& u = lanes[r];
    const int j = r - u.offset;
    if (p < 48) {
        const auto& d = u.state[p];
        const auto& s = stage[p];
        n2_copy_row(d.k_stage, s.k_stage, j, r, 2048);
        n2_copy_row(d.v_stage, s.v_stage, j, r, 2048);
        n2_copy_row(d.k_raw, s.k_raw, j, r, 4096);
        n2_copy_row(d.v_raw, s.v_raw, j, r, 4096);
        n2_copy_row(d.o_out, s.o_out, j, r, 9216);
        n2_copy_row(d.moe_sum, s.moe_sum, j, r, 9216);
    } else if (p < 52) {
        if (u.taps) n2_copy_row(u.taps, taps, (p-48)*u.stride+j, (p-48)*stride+r, 9216);
        if (p == 48 && !threadIdx.x) {
            u.ids[j] = ids[r];
            u.values[j] = values[r];
        }
    } else {
        for (int i = (p-52)*blockDim.x + threadIdx.x; i < vocab; i += (gridDim.x-52)*blockDim.x)
            u.logits[j*vocab + i] = logits[r*vocab + i];
    }
}
