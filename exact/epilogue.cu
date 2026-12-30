// NVRTC sm_86, --std=c++17 --ftz=false. One batch, stride 1, implicit zero pad.
// X[C,T], W[C,K,M], bias[M]. One CTA covers 64 channels x L positions.
// K=2 handles two-tap polyphase upsampling. d holds stride 5 or 6.
// W is aligned to 16 bytes. Channels are contiguous in W.
template<int K,int L>
struct Tile {
    static constexpr int B = K==1 ? 8 : (L==128 && K!=3 ? 2 : (K==11 ? 3 : 4));
    static constexpr int S = K==10 ? L*5+5 : L + (K-1)*5;
    __align__(16) float ws[B*K][64];
    float xs[B][S];

    __device__ __forceinline__ void load(const float* x, const float* w,
                                          int base, int C, int T, int M, int d) {
        int tid = threadIdx.x, begin = K==10 ? blockIdx.x*L*5-3 : blockIdx.x*L - (K==2?1:(K/2)*d);
        // A lane copies four consecutive output weights at a time.
        #pragma unroll
        for (int j=0; j<B*K*16; j+=128) {
            int idx=j+tid, r=idx/16, col=(idx%16)*4;
            if (idx<B*K*16) {
                int ck=base*K+r;
                bool live=ck<C*K;
                const float* src=live ? w+ck*M+blockIdx.y*64+col : w;
                unsigned dst=static_cast<unsigned>(__cvta_generic_to_shared(&ws[r][col]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                             :: "r"(dst),"l"(src),"r"(live?16:0) : "memory");
            }
        }
        // Variable row pitch on X. Include both halos, reuse samples across taps.
        #pragma unroll
        for (int j=0; j<B*S; j+=128) {
            int idx=j+tid, r=idx/S, col=idx%S;
            if (idx<B*S) {
                int t=begin+col, c=base+r;
                bool live=c<C && (unsigned)t<(unsigned)T;
                const float* src=live ? x+c*T+t : x;
                unsigned dst=static_cast<unsigned>(__cvta_generic_to_shared(&xs[r][col]));
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
                             :: "r"(dst),"l"(src),"r"(live?4:0) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
};

template<int K,int L>
__device__ __forceinline__ void direct(const float* __restrict__ x,
                                      const float* __restrict__ w,
                                      const float* __restrict__ bias,
                                      float* __restrict__ out,
                                      int C, int T, int M, int d) {
    __shared__ Tile<K,L> tiles[2];
    constexpr int B = Tile<K,L>::B;
    const int tx=threadIdx.x%16, oc=4*(threadIdx.x/16);
    float acc[8][8]={};
    tiles[0].load(x,w,0,C,T,M,d);
    #pragma unroll 1
    for (int base=0; base<C; base+=B) {
        int p=(base/B)&1;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (base+B<C) tiles[p^1].load(x,w,base+B,C,T,M,d);
        #pragma unroll 1
        for (int c=0; c<B; ++c) {
            if (base+c>=C) break;
            #pragma unroll
            for (int k=0; k<K; ++k) {
                const float* row=&tiles[p].ws[c*K+k][oc];
                float4 lo=*reinterpret_cast<const float4*>(row);
                float4 hi=*reinterpret_cast<const float4*>(row+32);
                float a[8]={lo.x,lo.y,lo.z,lo.w,hi.x,hi.y,hi.z,hi.w};
                float b[8];
                #pragma unroll
                for (int j=0;j<L/16;++j) b[j]=tiles[p].xs[c][K==10 ? (tx+16*j)*5+k : tx+16*j+(K==2?(1-k):d*k)];
                #pragma unroll
                for (int i=0;i<8;++i) {
                    #pragma unroll
                    for (int j=0;j<L/16;++j) acc[i][j]=__fmaf_rn(a[i],b[j],acc[i][j]);
                }
            }
        }
    }
    #pragma unroll
    for (int i=0;i<8;++i) {
        int m=blockIdx.y*64+oc+i%4+32*(i/4);
        int stride=K==2?d:1;
        int ch=m/stride;
        int phase=m%stride;
        float a=bias[ch];
        #pragma unroll
        for (int j=0;j<L/16;++j) {
            int t=blockIdx.x*L+tx+16*j;
            if (K==2) {
                int n=stride*(T+1)-2*(stride/2);
                int at=t*stride+phase-stride/2;
                if((unsigned)at<(unsigned)n) out[ch*n+at]=__fadd_rn(acc[i][j],a);
            } else if(K==10) {
                int n=(T+1)/5;
                if(t<n) out[m*n+t]=__fadd_rn(acc[i][j],a);
            } else if (t<T) out[m*T+t]=__fadd_rn(acc[i][j],a);
        }
    }
}


#define CONV(K,L) extern "C" __global__ void conv##K##_##L(const float* x,const float* w, \
    const float* bias,float* out,int C,int T,int M,int dilation) { \
        direct<K,L>(x,w,bias,out,C,T,M,dilation); \
}
CONV(1,64)
CONV(2,64)
CONV(3,32)
CONV(3,96)
CONV(7,96)
CONV(11,96)
CONV(10,32)
CONV(3,128)
CONV(7,128)
CONV(11,128)

// F0 and energy stride-two filters, paired time/frequency transforms.
// Layout is [1,C,T]. A filter accumulates in source-channel / tap order.
extern "C" __global__ void edges(const float* x, const float* w, const float* b,
                                float* y, int T, int C, int kind, int U){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float acc=0.f;
    if(kind==1){
        if(i>=U)return;
        for(int k=0;k<3;k++){
            int t=i*2+k-1;
            acc=__fmaf_rn((unsigned)t<(unsigned)T?x[t]:0.f,w[k],acc);
        }
        y[i]=__fadd_rn(acc,b[0]);
    } else if(kind==2){
        if(i>=42*U)return;
        int t=(i%U)*10; int m=i/U;
        #pragma unroll
        for(int k=0;k<40;k++)acc=__fmaf_rn(x[t+k],w[40*m+k],acc);
        y[i]=acc;
    } else {
        if(i>=U)return;
        int t=i/10, r=i%10;
        for(int c=0;c<C;c++){
            #pragma unroll
            for(int j=0;j<4;j++) {
                float v=(unsigned)(t-j)<(unsigned)T?x[c*T+t-j]:0.f;
                acc=__fmaf_rn(v,w[40*c+10*j+r],acc);
            }
        }
        y[i]=acc;
    }
}

// Separate rounding after each arithmetic operation follows the input graph.
extern "C" __global__ void point(const float *x, const float *scale, const float *offset,
    const float *alpha, const float *beta, float *y,int T,int N) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<N){
        int c=i/T;
        float v=__fadd_rn(__fmul_rn(x[i],scale[c]),offset[c]);
        float s=sinf(__fmul_rn(v,alpha[c]));
        volatile float exponent=2.f;
        float sq=powf(s,exponent);
        y[i]=__fadd_rn(v,__fmul_rn(sq,beta[c]));
    }
}

__device__ __forceinline__ float act(float x,float scale,float offset,float alpha,float beta,float exponent){
    float v=__fadd_rn(__fmul_rn(x,scale),offset);
    float s=sinf(__fmul_rn(v,alpha));
    float sq=powf(s,exponent);
    return __fadd_rn(v,__fmul_rn(sq,beta));
}
struct Data{
    const float* in[15];
    float *out[3];
    int C,T,d;
    float exponent;
};
extern "C" __global__ void point1(Data r){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<r.C*r.T){
        int c=i/r.T;
        r.out[0][i]=act(r.in[0][i],r.in[1][c],r.in[2][c],r.in[3][c],r.in[4][c],r.exponent);
    }
}
extern "C" __global__ void point3(Data r){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<r.C*r.T){
        int j=blockIdx.z*5,c=i/r.T;
        r.out[blockIdx.z][i]=act(r.in[j][i],r.in[j+1][c],r.in[j+2][c],r.in[j+3][c],r.in[j+4][c],r.exponent);
    }
}
template<int K,int L>
struct MergedTile {
    static constexpr int B = K==3?4:2;
    static constexpr int S = K==10 ? L*5+5 : L + (K-1)*5;
    __align__(16) float ws[B*K][64];
    float xs[B][S];

    __device__ __forceinline__ void load(const float* x, const float* w,
                                          int base, int C, int T, int M, int d) {
        int tid = threadIdx.x, begin = K==10 ? blockIdx.x*L*5-3 : blockIdx.x*L - (K==2?1:(K/2)*d);
        // A lane copies four consecutive output weights at a time.
        #pragma unroll
        for (int j=0; j<B*K*16; j+=128) {
            int idx=j+tid, r=idx/16, col=(idx%16)*4;
            if (idx<B*K*16) {
                int ck=base*K+r;
                bool live=ck<C*K;
                const float* src=live ? w+ck*M+blockIdx.y*64+col : w;
                unsigned dst=static_cast<unsigned>(__cvta_generic_to_shared(&ws[r][col]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                             :: "r"(dst),"l"(src),"r"(live?16:0) : "memory");
            }
        }
        // Variable row pitch on X. Include both halos, reuse samples across taps.
        #pragma unroll
        for (int j=0; j<B*S; j+=128) {
            int idx=j+tid, r=idx/S, col=idx%S;
            if (idx<B*S) {
                int t=begin+col, c=base+r;
                bool live=c<C && (unsigned)t<(unsigned)T;
                const float* src=live ? x+c*T+t : x;
                unsigned dst=static_cast<unsigned>(__cvta_generic_to_shared(&xs[r][col]));
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
                             :: "r"(dst),"l"(src),"r"(live?4:0) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
};

template<int K,int L,int mode>
__device__ __forceinline__ void merged(const float* __restrict__ x,
                                      const float* __restrict__ w,
                                      const float* __restrict__ bias,
                                      float* __restrict__ out,
                                      int C,int T,int M,int d, const float *skip, const float *g, const float *offset,
          const float *alpha, const float *beta, float *second, float exponent) {
    extern __shared__ __align__(16) unsigned char work[];
    auto *tiles=reinterpret_cast<MergedTile<K,L>*>(work);
    constexpr int B = MergedTile<K,L>::B;
    const int tx=threadIdx.x%16, oc=4*(threadIdx.x/16);
    float acc[8][8]={};
    tiles[0].load(x,w,0,C,T,M,d);
    #pragma unroll 1
    for (int base=0; base<C; base+=B) {
        int p=(base/B)&1;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (base+B<C) tiles[p^1].load(x,w,base+B,C,T,M,d);
        #pragma unroll
        for (int c=0; c<B; ++c) {
            if (base+c>=C) break;
            #pragma unroll
            for (int k=0; k<K; ++k) {
                const float* row=&tiles[p].ws[c*K+k][oc];
                float4 lo=*reinterpret_cast<const float4*>(row);
                float4 hi=*reinterpret_cast<const float4*>(row+32);
                float a[8]={lo.x,lo.y,lo.z,lo.w,hi.x,hi.y,hi.z,hi.w};
                float b[8];
                #pragma unroll
                for (int j=0;j<L/16;++j) b[j]=tiles[p].xs[c][K==10 ? (tx+16*j)*5+k : tx+16*j+(K==2?(1-k):d*k)];
                #pragma unroll
                for (int i=0;i<8;++i) {
                    #pragma unroll
                    for (int j=0;j<L/16;++j) acc[i][j]=__fmaf_rn(a[i],b[j],acc[i][j]);
                }
            }
        }
    }
    #pragma unroll
    for (int i=0;i<8;++i) {
        int m=blockIdx.y*64+oc+i%4+32*(i/4);
        int stride=K==2?d:1;
        int ch=m/stride;
        int phase=m%stride;
        float a=bias[ch];
        #pragma unroll
        for (int j=0;j<L/16;++j) {
            int t=blockIdx.x*L+tx+16*j;
            if(t<T){
                int idx=m*T+t;
                float v=__fadd_rn(acc[i][j],a);
                if constexpr(mode==1 || mode==3)v=__fadd_rn(v,skip[idx]);
                if constexpr(mode==3)second[idx]=v;
                if constexpr(mode>=2)v=act(v,g[m],offset[m],alpha[m],beta[m],exponent);
                out[idx]=v;
            }
        }
    }
}
extern "C" __global__ void trip0_64(Data r){
    if(blockIdx.z==0)merged<11,64,0>(r.in[6],r.in[7],r.in[8],r.out[2],r.C,r.T,r.C,r.d,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,r.exponent);
    else if(blockIdx.z==1)merged<7,64,0>(r.in[3],r.in[4],r.in[5],r.out[1],r.C,r.T,r.C,r.d,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,r.exponent);
    else if(blockIdx.z==2)merged<3,64,0>(r.in[0],r.in[1],r.in[2],r.out[0],r.C,r.T,r.C,r.d,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,r.exponent);
}
extern "C" __global__ void trip1_64(Data r){
    if(blockIdx.z==0)merged<11,64,1>(r.in[8],r.in[9],r.in[10],r.out[2],r.C,r.T,r.C,r.d,r.in[11],nullptr,nullptr,nullptr,nullptr,nullptr,r.exponent);
    else if(blockIdx.z==1)merged<7,64,1>(r.in[4],r.in[5],r.in[6],r.out[1],r.C,r.T,r.C,r.d,r.in[7],nullptr,nullptr,nullptr,nullptr,nullptr,r.exponent);
    else if(blockIdx.z==2)merged<3,64,1>(r.in[0],r.in[1],r.in[2],r.out[0],r.C,r.T,r.C,r.d,r.in[3],nullptr,nullptr,nullptr,nullptr,nullptr,r.exponent);
}
extern "C" __global__ void trip0_80(Data r){
    if(blockIdx.z==0)merged<11,80,0>(r.in[6],r.in[7],r.in[8],r.out[2],r.C,r.T,r.C,r.d,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,r.exponent);
    else if(blockIdx.z==1)merged<7,80,0>(r.in[3],r.in[4],r.in[5],r.out[1],r.C,r.T,r.C,r.d,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,r.exponent);
    else if(blockIdx.z==2)merged<3,80,0>(r.in[0],r.in[1],r.in[2],r.out[0],r.C,r.T,r.C,r.d,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,r.exponent);
}
extern "C" __global__ void trip1_80(Data r){
    if(blockIdx.z==0)merged<11,80,1>(r.in[8],r.in[9],r.in[10],r.out[2],r.C,r.T,r.C,r.d,r.in[11],nullptr,nullptr,nullptr,nullptr,nullptr,r.exponent);
    else if(blockIdx.z==1)merged<7,80,1>(r.in[4],r.in[5],r.in[6],r.out[1],r.C,r.T,r.C,r.d,r.in[7],nullptr,nullptr,nullptr,nullptr,nullptr,r.exponent);
    else if(blockIdx.z==2)merged<3,80,1>(r.in[0],r.in[1],r.in[2],r.out[0],r.C,r.T,r.C,r.d,r.in[3],nullptr,nullptr,nullptr,nullptr,nullptr,r.exponent);
}
extern "C" __global__ void trip0_96(Data r){
    if(blockIdx.z==0)merged<11,96,0>(r.in[6],r.in[7],r.in[8],r.out[2],r.C,r.T,r.C,r.d,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,r.exponent);
    else if(blockIdx.z==1)merged<7,96,0>(r.in[3],r.in[4],r.in[5],r.out[1],r.C,r.T,r.C,r.d,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,r.exponent);
    else if(blockIdx.z==2)merged<3,96,0>(r.in[0],r.in[1],r.in[2],r.out[0],r.C,r.T,r.C,r.d,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,r.exponent);
}
extern "C" __global__ void trip1_96(Data r){
    if(blockIdx.z==0)merged<11,96,1>(r.in[8],r.in[9],r.in[10],r.out[2],r.C,r.T,r.C,r.d,r.in[11],nullptr,nullptr,nullptr,nullptr,nullptr,r.exponent);
    else if(blockIdx.z==1)merged<7,96,1>(r.in[4],r.in[5],r.in[6],r.out[1],r.C,r.T,r.C,r.d,r.in[7],nullptr,nullptr,nullptr,nullptr,nullptr,r.exponent);
    else if(blockIdx.z==2)merged<3,96,1>(r.in[0],r.in[1],r.in[2],r.out[0],r.C,r.T,r.C,r.d,r.in[3],nullptr,nullptr,nullptr,nullptr,nullptr,r.exponent);
}
extern "C" __global__ void trip0_112(Data r){
    if(blockIdx.z==0)merged<11,112,0>(r.in[6],r.in[7],r.in[8],r.out[2],r.C,r.T,r.C,r.d,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,r.exponent);
    else if(blockIdx.z==1)merged<7,112,0>(r.in[3],r.in[4],r.in[5],r.out[1],r.C,r.T,r.C,r.d,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,r.exponent);
    else if(blockIdx.z==2)merged<3,112,0>(r.in[0],r.in[1],r.in[2],r.out[0],r.C,r.T,r.C,r.d,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,r.exponent);
}
extern "C" __global__ void trip1_112(Data r){
    if(blockIdx.z==0)merged<11,112,1>(r.in[8],r.in[9],r.in[10],r.out[2],r.C,r.T,r.C,r.d,r.in[11],nullptr,nullptr,nullptr,nullptr,nullptr,r.exponent);
    else if(blockIdx.z==1)merged<7,112,1>(r.in[4],r.in[5],r.in[6],r.out[1],r.C,r.T,r.C,r.d,r.in[7],nullptr,nullptr,nullptr,nullptr,nullptr,r.exponent);
    else if(blockIdx.z==2)merged<3,112,1>(r.in[0],r.in[1],r.in[2],r.out[0],r.C,r.T,r.C,r.d,r.in[3],nullptr,nullptr,nullptr,nullptr,nullptr,r.exponent);
}
extern "C" __global__ void trip0_128(Data r){
    if(blockIdx.z==0)merged<11,128,0>(r.in[6],r.in[7],r.in[8],r.out[2],r.C,r.T,r.C,r.d,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,r.exponent);
    else if(blockIdx.z==1)merged<7,128,0>(r.in[3],r.in[4],r.in[5],r.out[1],r.C,r.T,r.C,r.d,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,r.exponent);
    else if(blockIdx.z==2)merged<3,128,0>(r.in[0],r.in[1],r.in[2],r.out[0],r.C,r.T,r.C,r.d,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,r.exponent);
}
extern "C" __global__ void trip1_128(Data r){
    if(blockIdx.z==0)merged<11,128,1>(r.in[8],r.in[9],r.in[10],r.out[2],r.C,r.T,r.C,r.d,r.in[11],nullptr,nullptr,nullptr,nullptr,nullptr,r.exponent);
    else if(blockIdx.z==1)merged<7,128,1>(r.in[4],r.in[5],r.in[6],r.out[1],r.C,r.T,r.C,r.d,r.in[7],nullptr,nullptr,nullptr,nullptr,nullptr,r.exponent);
    else if(blockIdx.z==2)merged<3,128,1>(r.in[0],r.in[1],r.in[2],r.out[0],r.C,r.T,r.C,r.d,r.in[3],nullptr,nullptr,nullptr,nullptr,nullptr,r.exponent);
}
extern "C" __global__ void merge1_7_96(Data r){
    merged<7,96,1>(r.in[0],r.in[1],r.in[2],r.out[0],r.C,r.T,r.C,r.d,r.in[3],nullptr,nullptr,nullptr,nullptr,r.out[1],r.exponent);
}
extern "C" __global__ void merge1_11_96(Data r){
    merged<11,96,1>(r.in[0],r.in[1],r.in[2],r.out[0],r.C,r.T,r.C,r.d,r.in[3],nullptr,nullptr,nullptr,nullptr,r.out[1],r.exponent);
}
extern "C" __global__ void merge1_7_128(Data r){
    merged<7,128,1>(r.in[0],r.in[1],r.in[2],r.out[0],r.C,r.T,r.C,r.d,r.in[3],nullptr,nullptr,nullptr,nullptr,r.out[1],r.exponent);
}
extern "C" __global__ void merge1_11_128(Data r){
    merged<11,128,1>(r.in[0],r.in[1],r.in[2],r.out[0],r.C,r.T,r.C,r.d,r.in[3],nullptr,nullptr,nullptr,nullptr,r.out[1],r.exponent);
}
// NVRTC sm_86, --std=c++17 --ftz=false. One batch, stride 1, implicit zero pad.
// X[C,T], W[C,K,M], bias[M]. One CTA covers 64 channels x L positions.
// K=2 handles two-tap polyphase upsampling. d holds stride 5 or 6.
// W is aligned to 16 bytes. Channels are contiguous in W.
template<int K,int L>
struct v2Tile {
    static constexpr int B = 12;
    static constexpr int S = K==10 ? L*5+5 : L + (K-1)*5;
    __align__(16) float ws[B*K][64];
    float xs[B][S];

    __device__ __forceinline__ void load(const float* x, const float* w,
                                          int base, int C, int T, int M, int d) {
        int tid = threadIdx.x, begin = K==10 ? blockIdx.x*L*5-3 : blockIdx.x*L - (K==2?1:(K/2)*d);
        // A lane copies four consecutive output weights at a time.
        #pragma unroll
        for (int j=0; j<B*K*16; j+=128) {
            int idx=j+tid, r=idx/16, col=(idx%16)*4;
            if (idx<B*K*16) {
                int ck=base*K+r;
                bool live=ck<C*K;
                const float* src=live ? w+ck*M+blockIdx.y*64+col : w;
                unsigned dst=static_cast<unsigned>(__cvta_generic_to_shared(&ws[r][col]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                             :: "r"(dst),"l"(src),"r"(live?16:0) : "memory");
            }
        }
        // Variable row pitch on X. Include both halos, reuse samples across taps.
        #pragma unroll
        for (int j=0; j<B*S; j+=128) {
            int idx=j+tid, r=idx/S, col=idx%S;
            if (idx<B*S) {
                int t=begin+col, c=base+r;
                bool live=c<C && (unsigned)t<(unsigned)T;
                const float* src=live ? x+c*T+t : x;
                unsigned dst=static_cast<unsigned>(__cvta_generic_to_shared(&xs[r][col]));
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
                             :: "r"(dst),"l"(src),"r"(live?4:0) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
};

template<int K,int L>
__device__ __forceinline__ void v2direct(const float* __restrict__ x,
                                      const float* __restrict__ w,
                                      const float* __restrict__ bias,
                                      float* __restrict__ out,
                                      int C, int T, int M, int d) {
    __shared__ v2Tile<K,L> tiles[2];
    constexpr int B = v2Tile<K,L>::B;
    const int tx=threadIdx.x%16, oc=4*(threadIdx.x/16);
    float acc[8][8]={};
    tiles[0].load(x,w,0,C,T,M,d);
    #pragma unroll 1
    for (int base=0; base<C; base+=B) {
        int p=(base/B)&1;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (base+B<C) tiles[p^1].load(x,w,base+B,C,T,M,d);
        #pragma unroll
        for (int c=0; c<B; ++c) {
            if (base+c>=C) break;
            #pragma unroll
            for (int k=0; k<K; ++k) {
                const float* row=&tiles[p].ws[c*K+k][oc];
                float4 lo=*reinterpret_cast<const float4*>(row);
                float4 hi=*reinterpret_cast<const float4*>(row+32);
                float a[8]={lo.x,lo.y,lo.z,lo.w,hi.x,hi.y,hi.z,hi.w};
                float b[8];
                #pragma unroll
                for (int j=0;j<L/16;++j) b[j]=tiles[p].xs[c][K==10 ? (tx+16*j)*5+k : tx+16*j+(K==2?(1-k):d*k)];
                #pragma unroll
                for (int i=0;i<8;++i) {
                    #pragma unroll
                    for (int j=0;j<L/16;++j) acc[i][j]=__fmaf_rn(a[i],b[j],acc[i][j]);
                }
            }
        }
    }
    #pragma unroll
    for (int i=0;i<8;++i) {
        int m=blockIdx.y*64+oc+i%4+32*(i/4);
        int stride=K==2?d:1;
        int ch=m/stride;
        int phase=m%stride;
        float a=bias[ch];
        #pragma unroll
        for (int j=0;j<L/16;++j) {
            int t=blockIdx.x*L+tx+16*j;
            if (K==2) {
                int n=stride*(T+1)-2*(stride/2);
                int at=t*stride+phase-stride/2;
                if((unsigned)at<(unsigned)n) out[ch*n+at]=__fadd_rn(acc[i][j],a);
            } else if(K==10) {
                int n=(T+1)/5;
                if(t<n) out[m*n+t]=__fadd_rn(acc[i][j],a);
            } else if (t<T) out[m*T+t]=__fadd_rn(acc[i][j],a);
        }
    }
}


extern "C" __global__ void lead32(const float *x,const float *w,const float *bias,float *out,int C,int T,int M,int d) {
    v2direct<3,32>(x,w,bias,out,C,T,M,d);
}
extern "C" __global__ void lead48(const float *x,const float *w,const float *bias,float *out,int C,int T,int M,int d) {
    v2direct<3,48>(x,w,bias,out,C,T,M,d);
}


extern "C" __global__ void window3(Data r){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=r.C*r.T)return;
    int t=i%r.T, c=i/r.T;
    const float *x=r.in[0],*w=r.in[1]+c*6,*b=r.in[2]+c*2;
    float a=t>0?x[i-1]:0.f,y=x[i],z=t+1<r.T?x[i+1]:0.f;
    #pragma unroll
    for(int j=0;j<2;j++){
        float v=__fmaf_rn(a,w[j],0.f);
        v=__fmaf_rn(y,w[j+2],v);
        v=__fmaf_rn(z,w[j+4],v);
        r.out[0][2*i+j]=__fadd_rn(v,b[j]);
    }
}
extern "C" __global__ void blend(Data r){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=r.C*r.T)return;
    float v=__fadd_rn(__fadd_rn(r.in[0][i],r.in[1][i]),r.in[2][i]);
    v=__fdiv_rn(v,3.f);
    r.out[0][i]=v>0.f ? v:__fmul_rn(v,r.d==1?0.1f:0.01f);
}
