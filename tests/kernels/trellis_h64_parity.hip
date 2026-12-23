#include "circular.h"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

namespace {
void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(1);
    }
}
void check(hipError_t status) {
    if (status != hipSuccess) require(false, hipGetErrorString(status));
}
template<class T> struct Device {
    T* p;
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    explicit Device(size_t n) { check(hipMalloc(reinterpret_cast<void**>(&p), n*sizeof(T))); }
    ~Device() { check(hipFree(p)); }
    void upload(const T* src, size_t n) {
        check(hipMemcpy(p, src, n*sizeof(T), hipMemcpyHostToDevice));
    }
    void read(T* dst, size_t n) {
        check(hipMemcpy(dst, p, n*sizeof(T), hipMemcpyDeviceToHost));
    }
};

// Serial reference from experiments/trellis_hip/study_decode.cpp. Reconstruct
// positive binary16 scales exactly without requiring host F16C instructions.
void reference(const unsigned char* src, const float* levels, unsigned rows,
               unsigned width, float* dst) {
    const unsigned stride = width/64;
    for (unsigned r=0; r<rows; ++r, dst+=width) {
        for (unsigned b=0; b<stride; ++b, src+=18) {
            const unsigned h = src[0] + 256u*src[1], e = h>>10;
            require(h && h<0x7c00, "invalid reference scale");
            const float scale = (e ? (1024+(h&1023))*float(1u<<(e-1)) : float(h))/16777216.f;
            auto code = [&](unsigned i) { return (src[2+i/4]>>(2*(i%4)))&3u; };
            unsigned state = 0;
            for (unsigned i=59; i<64; ++i) state = (state<<2)|code(i);
            double tmp[64];
            for (unsigned i=0; i<64; ++i) {
                state = ((state<<2)|code(i))&4095;
                tmp[i] = scale*levels[state]; // FP32 product before the FP64 transform
            }
            for (unsigned s=1; s<64; s*=2)
                for (unsigned i=0; i<64; i+=2*s)
                    for (unsigned j=i; j<i+s; ++j) {
                        const double a=tmp[j], b2=tmp[j+s];
                        tmp[j]=a+b2;
                        tmp[j+s]=a-b2;
                    }
            for (unsigned j=0; j<64; ++j) {
                const unsigned k=j*stride+b+1;
                const bool neg=((k*2654435761u)^(k*k*2246822519u))>>31;
                dst[k-1]=float(tmp[j]*(neg ? -0.125 : 0.125));
            }
        }
    }
}

unsigned random_word() {
    static unsigned s = 0x4ab25e63u;
    s ^= s<<13;
    s ^= s>>17;
    s ^= s<<5;
    return s;
}
float sample() { return (int(random_word()>>8)-8388608)/8388608.f; }
double magnitude(double v) { return v<0 ? -v : v; }

void run(unsigned rows, unsigned width, const float* levels, const float* table, bool bench) {
    const unsigned n=rows*width;
    std::vector<unsigned char> blocks(n/64*18);
    std::vector<float> x(width), expected(n), decoded(n);
    for (auto& v : x) v=sample();
    for (unsigned i=0; i<blocks.size(); i+=18) {
        const unsigned scale=i ? 0x2400+random_word()%0x1800 : 1;
        blocks[i]=scale&255;
        blocks[i+1]=scale>>8;
        for (unsigned j=2; j<18; ++j) blocks[i+j]=random_word()&255;
    }
    reference(blocks.data(), levels, rows, width, expected.data());
    Device<unsigned char> packed(blocks.size());
    Device<float> input(width), output(n), y(rows);
    Device<unsigned> invalid(1);
    packed.upload(blocks.data(), blocks.size());
    input.upload(x.data(), width);
    auto invoke = [&](bool dot, unsigned m, unsigned k) {
        return dot ? trellis_h64::gemv(packed.p,table,m,k,input.p,y.p,invalid.p,nullptr)
                   : trellis_h64::decode(packed.p,table,m,k,output.p,invalid.p,nullptr);
    };
    auto launch = [&](bool dot, unsigned expected_flag) {
        check(hipMemset(invalid.p,0,sizeof(unsigned)));
        check(invoke(dot,rows,width));
        unsigned flag;
        invalid.read(&flag,1);
        require(flag==expected_flag, dot ? "GEMV scale flag" : "decode scale flag");
    };
    launch(false,0);
    output.read(decoded.data(),n);
    for (unsigned i=0; i<n; ++i) {
        if (std::memcmp(&expected[i],&decoded[i],sizeof(float))) {
            std::fprintf(stderr,"decode [%u,%u] CPU=%.9g HIP=%.9g\n",i/width,i%width,expected[i],decoded[i]);
            require(false,"FP32 bit mismatch");
        }
    }
    launch(true,0);
    std::vector<float> actual(rows);
    y.read(actual.data(),rows);
    double worst=0, relative=0;
    for (unsigned r=0; r<rows; ++r) {
        double sum=0;
        for (unsigned i=0; i<width; ++i) sum+=double(expected[r*width+i])*x[i];
        const double err=magnitude(actual[r]-sum);
        if (!(err<=1e-7 + 1e-7*magnitude(sum))) {
            std::fprintf(stderr,"gemv [%u] CPU=%.17g HIP=%.9g\n",r,sum,actual[r]);
            require(false,"GEMV tolerance exceeded");
        }
        if (err>worst) worst=err;
        if (sum!=0 && err/magnitude(sum)>relative) relative=err/magnitude(sum);
    }
    std::printf("width=%u rows=%u bitwise_fp32=%u gemv=%u max_abs_error=%.9g max_rel_error=%.9g\n",
                width,rows,n,rows,worst,relative);
    if (bench && (width==512 || width==2048)) {
        hipEvent_t start,stop;
        check(hipEventCreate(&start));
        check(hipEventCreate(&stop));
        for (bool dot : {false,true}) {
            for (int i=0;i<20;++i) check(invoke(dot,rows,width));
            check(hipEventRecord(start));
            constexpr int reps=200;
            for (int i=0;i<reps;++i) check(invoke(dot,rows,width));
            check(hipEventRecord(stop));
            check(hipEventSynchronize(stop));
            float ms=0;
            check(hipEventElapsedTime(&ms,start,stop));
            require(ms>0,"invalid HIP event interval");
            const double us=1000.*ms/reps;
            std::printf("%s mean_us=%.3f packed_payload_GB_s=%.3f\n",
                        dot ? "gemv" : "decode",us,blocks.size()/(us*1000.));
        }
        check(hipEventDestroy(stop));
        check(hipEventDestroy(start));
    }
    if (width!=512) return;
    for (bool dot : {false,true}) {
        for (unsigned k : {0u,63u,65u})
            require(invoke(dot,rows,k)==hipErrorInvalidValue,"accepted invalid width");
        require(invoke(dot,0,width)==hipErrorInvalidValue,"accepted zero rows");
    }
    for (unsigned h : {0u,0x8000u,0x7c00u,0x7e00u,0xbc00u}) {
        blocks[blocks.size()-18]=h&255;
        blocks[blocks.size()-17]=h>>8;
        packed.upload(blocks.data(),blocks.size());
        launch(false,1);
        launch(true,1);
    }
    std::puts("decode + gemv rejected zero rows, widths 0/63/65 and last-block scales +0/-0/+Inf/NaN/-1");
}
} // namespace

int main(int argc, char** argv) {
    const bool bench=argc>1 && std::strcmp(argv[argc-1],"--bench")==0;
    if (bench) --argc;
    require(argc<=2,"usage: trellis_h64_parity [levels.f32le] [--bench]");
    float levels[4096];
    if (argc==2) {
        std::ifstream file(argv[1],std::ios::binary);
        require(file.is_open(),"cannot open level table");
        file.read(reinterpret_cast<char*>(levels),sizeof(levels));
        require(file && file.peek()==std::ifstream::traits_type::eof() && !file.bad(),
                "expected exactly 4096 FP32 levels");
    } else {
        for (float& v : levels) v=sample();
    }
    bool pos=false, neg=false;
    for (float v : levels) {
        require(v-v==0,"non-finite table entry");
        pos |= v>0;
        neg |= v<0;
    }
    require(pos && neg,"expected a signed level table");
    int device;
    hipDeviceProp_t props{};
    check(hipGetDevice(&device));
    check(hipGetDeviceProperties(&props,device));
    std::printf("GPU=%s arch=%s levels=%s GEMV FP64 reference atol=rtol=1e-7\n",
                props.name,props.gcnArchName,argc==2 ? argv[1] : "synthetic");
    Device<float> table(4096);
    table.upload(levels,4096);
    run(65536,64,levels,table.p,bench); // reuse one workgroup across rows
    run(7,576,levels,table.p,bench);    // nine blocks split across eight waves
    run(2048,512,levels,table.p,bench);
    run(512,2048,levels,table.p,bench);
    std::puts("PASS");
}
