// Round/clamp exactly as np.clip(float32,-1,1)*32767 -> rint -> int16.
// Linux x86_64, AVX2. No fast-math and no contraction.
#include <immintrin.h>
#include <cstdint>
#include <cstddef>
#include <cmath>
extern "C" int convert(const float* x,int16_t* y,size_t n){
    if(_MM_GET_ROUNDING_MODE()!=_MM_ROUND_NEAREST)return -1;
    const auto lo=_mm256_set1_ps(-1.f),hi=_mm256_set1_ps(1.f),k=_mm256_set1_ps(32767.f);
    const auto exp=_mm256_set1_epi32(0x7f800000);
    auto bad=_mm256_setzero_si256();
    size_t i=0;
    for(;i+16<=n;i+=16){
        auto block=[&](const float* p){
            auto a=_mm256_loadu_ps(p);
            auto bits=_mm256_and_si256(_mm256_castps_si256(a),exp);
            bad=_mm256_or_si256(bad,_mm256_cmpeq_epi32(bits,exp));
            a=_mm256_min_ps(hi,_mm256_max_ps(lo,a));
            return _mm256_cvtps_epi32(_mm256_mul_ps(k,a));
        };
        auto left=block(x+i);
        auto right=block(x+i+8);
        auto z=_mm256_permute4x64_epi64(_mm256_packs_epi32(left,right),0xd8);
        _mm256_storeu_si256((__m256i*)(y+i),z);
    }
    if(!_mm256_testz_si256(bad,bad))return -2;
    for(;i<n;i++){
        if(!std::isfinite(x[i]))return -2;
        float z=x[i]<-1.f?-1.f:x[i]>1.f?1.f:x[i];
        y[i]=int16_t(std::nearbyintf(z*32767.f));
    }
    return 0;
}
