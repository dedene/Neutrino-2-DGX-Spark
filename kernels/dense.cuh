// Each warp covers R consecutive 32-row tiles. The matrix
// dimensions and layer boundaries are multiples of R for all selected R.
#define N2_DENSE_K(ID, R, NT, RES) \
extern "C" __global__ void __launch_bounds__(128,RES) n2_attn_q_batch_t##ID( \
    const uint4* q, const uint16_t* qs, const uint4* g, const uint16_t* gs, \
    const uint4* r, const uint16_t* rs, const float* x, const uint16_t* a, const float* u, \
    float* qo, float* go, float* ro, int xs, int n) { \
    attn_q_batch<R,NT>(q,qs,g,gs,r,rs,x,a,u,qo,go,ro,xs,n); \
} \
extern "C" __global__ void __launch_bounds__(128,RES) n2_attn_kv_batch_nf4_t##ID( \
    const void* k, const uint16_t* ks, const void* v, const uint16_t* vs, \
    const float* x, float* ko, float* vo, int sl, int xs, int n) { \
    attn_kv_batch<R,NT,false>(k,ks,v,vs,x,ko,vo,sl,xs,n); \
} \
extern "C" __global__ void __launch_bounds__(128,RES) n2_attn_kv_batch_nf5_t##ID( \
    const void* k, const uint16_t* ks, const void* v, const uint16_t* vs, \
    const float* x, float* ko, float* vo, int sl, int xs, int n) { \
    attn_kv_batch<R,NT,true>(k,ks,v,vs,x,ko,vo,sl,xs,n); \
} \
extern "C" __global__ void __launch_bounds__(128,RES) n2_oproj_batch_t##ID( \
    const uint4* p, const uint16_t* s, const float* x, \
    const uint16_t* a, const float* u, float* o, int n) { \
    oproj_batch<R,NT>(p,s,x,a,u,o,n); \
}
#define N2_DENSE(R, NT, RES) N2_DENSE_K(NT,R,NT,RES)
N2_DENSE(2,16,4)
#undef N2_DENSE
#undef N2_DENSE_K
