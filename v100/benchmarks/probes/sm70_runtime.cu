// R14 standalone research probe. No model weights, no Tela source changes.
// Build with CUDA 12.4, -arch=sm_70 -lcublas -lcublasLt -lcuda.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

static void ck(cudaError_t x, const char* what) {
    if (x != cudaSuccess) throw std::runtime_error(std::string(what)+": "+cudaGetErrorString(x));
}
static void ck(cublasStatus_t x, const char* what) {
    if (x != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(what)+": cublas status "+std::to_string(int(x)));
}
static void ck(CUresult x, const char* what) {
    if (x != CUDA_SUCCESS) {
        const char* n=nullptr; cuGetErrorName(x,&n);
        throw std::runtime_error(std::string(what)+": "+(n?n:"driver error"));
    }
}
#define CK(x) ck((x),#x)
template<class T> struct Buf {
    T* p=nullptr;
    explicit Buf(size_t n) { CK(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T))); }
    ~Buf(){ if(p) cudaFree(p); }
    Buf(const Buf&)=delete;
    Buf& operator=(const Buf&)=delete;
};
struct Handle {
    cublasHandle_t h=nullptr;
    Handle(){CK(cublasCreate(&h));}
    ~Handle(){if(h)cublasDestroy(h);}
};
struct Lt {
    cublasLtHandle_t h=nullptr;
    cublasLtMatmulDesc_t d=nullptr;
    cublasLtMatrixLayout_t a=nullptr,b=nullptr,c=nullptr;
    cublasLtMatmulPreference_t p=nullptr;
    ~Lt(){if(p)cublasLtMatmulPreferenceDestroy(p);if(c)cublasLtMatrixLayoutDestroy(c);
      if(b)cublasLtMatrixLayoutDestroy(b);if(a)cublasLtMatrixLayoutDestroy(a);
      if(d)cublasLtMatmulDescDestroy(d);if(h)cublasLtDestroy(h);}
};
struct Event {
    cudaEvent_t e=nullptr;
    Event(){CK(cudaEventCreate(&e));}
    ~Event(){if(e)cudaEventDestroy(e);}
};
__host__ __device__ float val(size_t i, uint32_t seed) {
    uint32_t x=uint32_t(i)^seed; x^=x>>16; x*=0x7feb352du;
    x^=x>>15; x*=0x846ca68bu; x^=x>>16;
    return (int(x&255)-128)/128.0f;
}
__global__ void fill(__half* a,size_t n,uint32_t seed,bool big){
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<n)a[i]=__float2half_rn(big?(seed==7?128.f:1.f):val(i,seed));
}
__global__ void explicit_wmma(const __half* a,const __half* b,float* c){
    using namespace nvcuda::wmma;
    fragment<matrix_a,16,16,16,__half,row_major> af;
    fragment<matrix_b,16,16,16,__half,col_major> bf;
    fragment<accumulator,16,16,16,float> cf;
    fill_fragment(cf,0.f); load_matrix_sync(af,a,16);load_matrix_sync(bf,b,16);
    mma_sync(cf,af,bf,cf);store_matrix_sync(c,cf,16,mem_row_major);
}
static bool wmma_check(){
    Buf<__half> a(256),b(256);Buf<float> c(256);
    fill<<<1,256>>>(a.p,256,3,true);fill<<<1,256>>>(b.p,256,3,true);
    explicit_wmma<<<1,32>>>(a.p,b.p,c.p);CK(cudaGetLastError());
    std::vector<float> out(256);CK(cudaMemcpy(out.data(),c.p,1024,cudaMemcpyDeviceToHost));
    bool ok=std::all_of(out.begin(),out.end(),[](float x){return x==16.f;});
    printf("WMMA explicit m16n16k16 all-ones: %s output=%g\n",ok?"PASS":"FAIL",out[0]);return ok;
}
template<class F> static double timing(F f,int reps){
    f();f();CK(cudaDeviceSynchronize());Event a,b;CK(cudaEventRecord(a.e));
    for(int i=0;i<reps;i++)f();CK(cudaEventRecord(b.e));CK(cudaEventSynchronize(b.e));
    float ms=0;CK(cudaEventElapsedTime(&ms,a.e,b.e));return ms/reps;
}
static bool validate(const float* c,int m,int n,int k,bool big,const char* backend){
    double worst=0,ss=0,rr=0;bool finite=true;
    // 32 deterministic sampled output cells; not full matrix validation.
    for(int t=0;t<32;t++){
        int i=(t*127+3)%m,j=(t*431+17)%n;float got;
        CK(cudaMemcpy(&got,c+size_t(i)*n+j,sizeof(got),cudaMemcpyDeviceToHost));
        double ref=0;
        for(int q=0;q<k;q++)ref+=big?128.0:double(val(size_t(i)*k+q,7))*val(size_t(j)*k+q,19);
        finite&=std::isfinite(got);double err=std::abs(got-ref);
        worst=std::max(worst,err);ss+=err*err;rr+=ref*ref;
        if(t==0&&big)printf("%s FP32-range sample=%g expected=%g\n",backend,got,ref);
    }
    double rel=std::sqrt(ss/std::max(rr,1e-30));
    bool ok=finite&&worst<0.02&&rel<1e-4;
    printf("%s numeric %s M=%d N=%d K=%d sampled=32 max_abs=%.9g rel_l2=%.9g\n",backend,ok?"PASS":"FAIL",m,n,k,worst,rel);return ok;
}
static bool gemm(int m,int n,int k,bool big){
    Buf<__half> w(size_t(n)*k),x(size_t(m)*k);
    Buf<float> y(size_t(m)*n);
    fill<<<(size_t(n)*k+255)/256,256>>>(w.p,size_t(n)*k,19,big);
    fill<<<(size_t(m)*k+255)/256,256>>>(x.p,size_t(m)*k,7,big);CK(cudaGetLastError());
    Handle h; CK(cublasSetMathMode(h.h,static_cast<cublasMath_t>(CUBLAS_TENSOR_OP_MATH|CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION)));
    float a=1,b=0;
    auto ex=[&]{CK(cublasGemmEx(h.h,CUBLAS_OP_T,CUBLAS_OP_N,n,m,k,&a,w.p,CUDA_R_16F,k,x.p,CUDA_R_16F,k,&b,y.p,CUDA_R_32F,n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));};
    double ms=timing(ex,8);printf("GemmEx M=%d N=%d K=%d %.4f ms %.2f TFLOPS\n",m,n,k,ms,2.0*m*n*k/ms/1e9);
    bool ok=validate(y.p,m,n,k,big,"GemmEx");
    // Use same column-major descriptors as GemmEx. No fused bias in this probe.
    Lt lt;CK(cublasLtCreate(&lt.h));
    CK(cublasLtMatmulDescCreate(&lt.d,CUBLAS_COMPUTE_32F,CUDA_R_32F));
    cublasOperation_t ta=CUBLAS_OP_T,tb=CUBLAS_OP_N;
    CK(cublasLtMatmulDescSetAttribute(lt.d,CUBLASLT_MATMUL_DESC_TRANSA,&ta,sizeof(ta)));
    CK(cublasLtMatmulDescSetAttribute(lt.d,CUBLASLT_MATMUL_DESC_TRANSB,&tb,sizeof(tb)));
    CK(cublasLtMatrixLayoutCreate(&lt.a,CUDA_R_16F,k,n,k));
    CK(cublasLtMatrixLayoutCreate(&lt.b,CUDA_R_16F,k,m,k));
    CK(cublasLtMatrixLayoutCreate(&lt.c,CUDA_R_32F,n,m,n));
    CK(cublasLtMatmulPreferenceCreate(&lt.p));
    size_t wsbytes=32ull<<20;Buf<unsigned char> ws(wsbytes);
    CK(cublasLtMatmulPreferenceSetAttribute(lt.p,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&wsbytes,sizeof(wsbytes)));
    cublasLtMatmulHeuristicResult_t candidates[16]{};
    int found=0;
    cublasStatus_t st=cublasLtMatmulAlgoGetHeuristic(lt.h,lt.d,lt.a,lt.b,lt.c,lt.c,lt.p,16,candidates,&found);
    if(st!=CUBLAS_STATUS_SUCCESS||found==0){
        printf("Lt NO_ALGO M=%d N=%d K=%d status=%d found=%d; GemmEx fallback remains\n",m,n,k,int(st),found);return ok;
    }
    bool ran=false;
    for(int i=0;i<found;i++){
        auto& cand=candidates[i];if(cand.state!=CUBLAS_STATUS_SUCCESS||cand.workspaceSize>wsbytes)continue;
        auto call=[&]{return cublasLtMatmul(lt.h,lt.d,&a,w.p,lt.a,x.p,lt.b,&b,y.p,lt.c,y.p,lt.c,&cand.algo,ws.p,wsbytes,0);};
        auto first=call();if(first!=CUBLAS_STATUS_SUCCESS){printf("Lt candidate %d rejected status=%d\n",i,int(first));continue;}
        uint64_t flags=0;size_t written=0;
        auto cap=cublasLtMatmulAlgoCapGetAttribute(&cand.algo,CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,&flags,sizeof(flags),&written);
        ms=timing([&]{CK(call());},8);
        printf("Lt M=%d N=%d K=%d %.4f ms %.2f TFLOPS candidate=%d workspace=%zu numerical_flags=0x%llx cap_status=%d bytes=%zu\n",m,n,k,ms,2.0*m*n*k/ms/1e9,i,cand.workspaceSize,(unsigned long long)flags,int(cap),written);
        ok=validate(y.p,m,n,k,big,"Lt")&&ok;ran=true;break;
    }
    if(!ran)printf("Lt NO_RUNNABLE_ALGO; GemmEx fallback remains\n");
    return ok;
}
static bool vmm(int dev){
    CK(cudaSetDevice(dev));CK(cudaFree(nullptr));
    CUdevice d;CK(cuDeviceGet(&d,dev));int supported=0;
    CK(cuDeviceGetAttribute(&supported,CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED,d));
    if(!supported){printf("VMM GPU%d UNSUPPORTED attribute=0\n",dev);return false;}
    CUmemAllocationProp prop{};prop.type=CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type=CU_MEM_LOCATION_TYPE_DEVICE;prop.location.id=dev;
    size_t gran=0;CK(cuMemGetAllocationGranularity(&gran,&prop,CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    size_t va=((48ull<<30)+gran-1)/gran*gran;
    CUdeviceptr p=0;CUmemGenericAllocationHandle handle=0;
    bool reserved=false,created=false,mapped=false,ok=false;
    try{
        CK(cuMemAddressReserve(&p,va,gran,0,0));reserved=true;
        CK(cuMemCreate(&handle,gran,&prop,0));created=true;
        CK(cuMemMap(p,gran,0,handle,0));mapped=true;
        CUmemAccessDesc access{};access.location=prop.location;access.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        CK(cuMemSetAccess(p,gran,&access,1));
        uint32_t in=0x12340000u+dev,out=0;
        CK(cudaMemcpy(reinterpret_cast<void*>(p),&in,sizeof(in),cudaMemcpyHostToDevice));
        CK(cudaMemcpy(&out,reinterpret_cast<void*>(p),sizeof(out),cudaMemcpyDeviceToHost));
        ok=in==out;
        printf("VMM GPU%d %s granularity=%zu reserved=%zu physical=%zu value=0x%x\n",dev,ok?"PASS":"FAIL",gran,va,gran,out);
    }catch(const std::exception& e){printf("VMM GPU%d FAIL %s\n",dev,e.what());}
    if(mapped)ok=(cuMemUnmap(p,gran)==CUDA_SUCCESS)&&ok;
    if(created)ok=(cuMemRelease(handle)==CUDA_SUCCESS)&&ok;
    if(reserved)ok=(cuMemAddressFree(p,va)==CUDA_SUCCESS)&&ok;
    return ok;
}
int main(){
    try{
        CK(cuInit(0));int count=0;CK(cudaGetDeviceCount(&count));
        printf("devices=%d\n",count);if(count!=6){fprintf(stderr,"Expected six visible devices; aborting probe\n");return 2;}
        bool ok=true;
        for(int i=0;i<count;i++){cudaDeviceProp p{};CK(cudaGetDeviceProperties(&p,i));if(p.major!=7||p.minor!=0){fprintf(stderr,"Unexpected GPU arch\n");return 2;}
            printf("GPU%d %s sm_%d%d memory=%zu\n",i,p.name,p.major,p.minor,p.totalGlobalMem);}
        printf("P2P capability (not a transfer benchmark):\n");
        for(int i=0;i<count;i++){printf("GPU%d",i);for(int j=0;j<count;j++){int v=0;if(i!=j)CK(cudaDeviceCanAccessPeer(&v,i,j));printf(" %d",i==j?-1:v);}puts("");}
        for(int i=0;i<count;i++){try{ok=vmm(i)&&ok;}catch(const std::exception& e){printf("VMM GPU%d FAIL %s\n",i,e.what());ok=false;}}
        CK(cudaSetDevice(0));ok=wmma_check()&&ok;
        ok=gemm(128,256,1024,true)&&ok;
        for(int m:{1024,4096}){
            ok=gemm(m,21504,5376,false)&&ok;
            ok=gemm(m,5376,7168,false)&&ok;
            ok=gemm(m,28672,5376,false)&&ok;
            ok=gemm(m,5376,14336,false)&&ok;
        }
        printf("OVERALL %s (standalone synthetic probe only)\n",ok?"PASS":"FAIL");return ok?0:1;
    }catch(const std::exception& e){fprintf(stderr,"FAIL: %s\n",e.what());return 1;}
}
