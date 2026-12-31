// Contiguous 128-channel Hadamard, vertical MAD L15, FP32 scales.
// 3 matrices per expert, each with 262144 label bytes and 32768 scale bytes.
namespace u2 {
constexpr unsigned msize=294912;
__device__ __forceinline__ float value(unsigned stream,unsigned shift) {
    unsigned h=((stream>>shift)&32767u)*0xB5297Bu+0x2545F491u;
    const unsigned v=h&0x3f3f3f3fu;
    return float(int((v*0x01010101u)>>24)-126);
}
__device__ __forceinline__ float4 fwht(float4 a) {
    const unsigned lane=threadIdx.x&31;
    const float ab=a.x+a.y,ba=a.x-a.y,cd=a.z+a.w,dc=a.z-a.w;
    float v[4]={ab+cd,ba+dc,ab-cd,ba-dc};
    #pragma unroll
    for(int bit=1;bit<32;bit*=2) {
        #pragma unroll
        for(int j=0;j<4;j++) {
            float other=__shfl_xor(v[j],bit,32);
            v[j]=(lane&bit)?other-v[j]:other+v[j];
        }
    }
    return make_float4(v[0]/128,v[1]/128,v[2]/128,v[3]/128);
}

template<bool down>
__global__ void rotate(Plan p,const float* input,float* gu,float* rot) {
    constexpr unsigned K=down?512:2048;
    const unsigned c=blockIdx.x*128+threadIdx.x;
    for(int g=blockIdx.y;g<*p.count;g+=gridDim.y) {
        for(int e=p.start[g];e<p.start[g+1];e++) {
            const float* src=down?gu+e*1024:input+Index(p.tok[e])*2048;
            float4 a=reinterpret_cast<const float4*>(src)[c];
            if constexpr(down) {
                float4 b=reinterpret_cast<const float4*>(src+512)[c];
                a.x=(a.x/(1+expf(-a.x)))*b.x;
                a.y=(a.y/(1+expf(-a.y)))*b.y;
                a.z=(a.z/(1+expf(-a.z)))*b.z;
                a.w=(a.w/(1+expf(-a.w)))*b.w;
            }
            reinterpret_cast<float4*>(rot+Index(e)*K)[c]=fwht(a);
        }
    }
}

template<int K,int waves>
__global__ void apply(Plan p,const float* rot,float* output) {
    const unsigned lane=threadIdx.x&31,wave=threadIdx.x>>5;
    const unsigned group=K==2048?blockIdx.x%64:blockIdx.x;
    const unsigned prev=(group&~15u)|((group+15)&15u);
    const unsigned off=K==2048?blockIdx.x/64:2;
    __shared__ float partial[waves][8];
    for(int g=blockIdx.y;g<*p.count;g+=gridDim.y) {
        const auto* mat=reinterpret_cast<const unsigned char*>(p.ptr[g])+off*msize;
        const auto* scales=reinterpret_cast<const float*>(mat+262144);
        const auto* packed=reinterpret_cast<const ushort4*>(mat);
        for(int e=p.start[g];e<p.start[g+1];e++) {
            auto* x=reinterpret_cast<const float4*>(rot+Index(e)*K);
            float acc[8]={};
            #pragma unroll
            for(unsigned b=wave;b<K/128;b+=waves) {
                unsigned c=b*32+lane;
                float4 v=x[c];
                ushort4 a=packed[prev*(K/4)+c],z=packed[group*(K/4)+c];
                unsigned x0=(unsigned(a.x)<<16)|z.x,x1=(unsigned(a.y)<<16)|z.y;
                unsigned x2=(unsigned(a.z)<<16)|z.z,x3=(unsigned(a.w)<<16)|z.w;
                #pragma unroll
                for(unsigned j=0;j<8;j++){
                    unsigned s=14-2*j;
                    float dot=v.x*value(x0,s)+v.y*value(x1,s)+v.z*value(x2,s)+v.w*value(x3,s);
                    acc[j]+=dot*scales[(group*8+j)*(K/128)+b];
                }
            }
            #pragma unroll
            for(int j=0;j<8;j++){
                #pragma unroll
                for(int d=16;d;d/=2)acc[j]+=__shfl_down(acc[j],d,32);
                if(lane==0)partial[wave][j]=acc[j];
            }
            __syncthreads();
            if(threadIdx.x<8){
                float sum=0;
                #pragma unroll
                for(int w=0;w<waves;w++)sum+=partial[w][lane];
                Index base=K==2048?Index(e)*1024:Index(p.dst[e])*2048;
                output[base+blockIdx.x*8+lane]=sum;
            }
            __syncthreads();
        }
    }
}

template<int K>
__global__ void expand(const unsigned char* blob,uint16_t* out){
    constexpr bool gu=K==2048;
    const unsigned row=blockIdx.x,r=gu?row/2:row;
    const unsigned lane=threadIdx.x&31;
    unsigned b=blockIdx.y*4+threadIdx.x/32;
    const auto* mat=blob+(gu?row&1:2)*msize;
    const auto* scales=reinterpret_cast<const float*>(mat+262144);
    const auto* packed=reinterpret_cast<const ushort4*>(mat);
    const unsigned g=r/8,prev=(g&~15u)|((g+15)&15u);
    const unsigned col=b*32+lane,s=14-2*(r&7);
    float sc=scales[r*(K/128)+b];
    ushort4 a=packed[prev*(K/4)+col],z=packed[g*(K/4)+col];
    float4 v=fwht(make_float4(value((unsigned(a.x)<<16)|z.x,s)*sc,value((unsigned(a.y)<<16)|z.y,s)*sc,
                              value((unsigned(a.z)<<16)|z.z,s)*sc,value((unsigned(a.w)<<16)|z.w,s)*sc));
    reinterpret_cast<ushort4*>(out)[row*(K/4)+col]=make_ushort4(
        __half_as_ushort(__float2half_rn(v.x)),__half_as_ushort(__float2half_rn(v.y)),
        __half_as_ushort(__float2half_rn(v.z)),__half_as_ushort(__float2half_rn(v.w)));
}

inline hipError_t run(Plan p,const float* input,float* gu,float* out,unsigned cap,unsigned gy,hipStream_t st) {
    float* rot=gu+Index(cap)*1024;
    rotate<false><<<dim3(4,gy),128,0,st>>>(p,input,gu,rot);
    hipError_t status=hipGetLastError();
    if(status!=hipSuccess)return status;
    apply<2048,8><<<dim3(128,gy),256,0,st>>>(p,rot,gu);
    if((status=hipGetLastError())!=hipSuccess)return status;
    rotate<true><<<dim3(1,gy),128,0,st>>>(p,input,gu,rot);
    if((status=hipGetLastError())!=hipSuccess)return status;
    apply<512,4><<<dim3(256,gy),128,0,st>>>(p,rot,out);
    return hipGetLastError();
}
} // namespace u2

hipError_t dequant_u2(const void* blob,uint16_t* gu,uint16_t* down,void* stream) {
    if(!blob || !gu || !down)return hipErrorInvalidValue;
    auto cs=static_cast<hipStream_t>(stream);
    u2::expand<2048><<<dim3(1024,4),128,0,cs>>>(static_cast<const unsigned char*>(blob),gu);
    hipError_t status=hipGetLastError();
    if(status!=hipSuccess)return status;
    u2::expand<512><<<dim3(2048,1),128,0,cs>>>(static_cast<const unsigned char*>(blob),down);
    return hipGetLastError();
}
