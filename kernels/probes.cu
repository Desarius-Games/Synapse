#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublasLt.h>
#include <cmath>
#include <cstdio>
#include <cstdint>

#define CUDA(call) do { cudaError_t s = (call); if (s != cudaSuccess) { \
    fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(s)); return int(s); } } while (0)
#define LT(call) do { cublasStatus_t s = (call); if (s != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr, "%s: cuBLASLt status %d\n", #call, int(s)); return 10000+int(s); } } while (0)

struct Device {
    float *p = nullptr;
    ~Device() { if (p) { cudaFree(p); } }
    cudaError_t init(size_t count) { return cudaMalloc(&p, count*sizeof(float)); }
};
struct Descriptors {
    cublasLtHandle_t handle = nullptr;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, y = nullptr;
    ~Descriptors() {
        if (a) { cublasLtMatrixLayoutDestroy(a); }
        if (b) { cublasLtMatrixLayoutDestroy(b); }
        if (y) { cublasLtMatrixLayoutDestroy(y); }
        if (op) { cublasLtMatmulDescDestroy(op); }
        if (handle) { cublasLtDestroy(handle); }
    }
};

__global__ void scale_vec(float *d, size_t n) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { d[i] = __bfloat162float(__float2bfloat16(d[i])) * 2.0f + 1.0f; }
}

extern "C" int syn_gpu_probe(float *v, size_t n) {
    if (n != 1003) { return -1; }
    cudaDeviceProp p{};
    int driver, runtime;
    size_t avail, total;
    CUDA(cudaGetDeviceProperties(&p, 0));
    CUDA(cudaDriverGetVersion(&driver));
    CUDA(cudaRuntimeGetVersion(&runtime));
    CUDA(cudaMemGetInfo(&avail, &total));
    printf("GPU %s sm_%d%d runtime=%d driver_api=%d cuBLASLt=%zu free=%zu total=%zu\n",
           p.name,p.major,p.minor,runtime,driver,cublasLtGetVersion(),avail,total);
    Device d;
    CUDA(d.init(n));
    CUDA(cudaMemcpy(d.p,v,n*4,cudaMemcpyHostToDevice));
    scale_vec<<<(n+255)/256,256>>>(d.p,n);
    CUDA(cudaGetLastError());
    CUDA(cudaDeviceSynchronize());
    CUDA(cudaMemcpy(v,d.p,n*4,cudaMemcpyDeviceToHost));
    return 0;
}

// Row-major Y[M,N] = X[M,K] @ W[N,K]^T, expressed as Y^T for cuBLASLt
extern "C" int syn_gpu_mm(const float *x,size_t nx,const float *w,size_t nw,float *y,size_t ny,
                          uint64_t m,uint64_t n,uint64_t k) {
    if (!m || !n || !k || m>65536 || n>200000 || k>65536 || nx!=m*k || nw!=n*k || ny!=n*m) { return -1; }
    Device dx,dw,dy;
    CUDA(dx.init(nx)); CUDA(dw.init(nw)); CUDA(dy.init(ny));
    CUDA(cudaMemcpy(dx.p,x,nx*4,cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(dw.p,w,nw*4,cudaMemcpyHostToDevice));
    Descriptors d;
    LT(cublasLtCreate(&d.handle));
    LT(cublasLtMatmulDescCreate(&d.op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
    const auto trans = CUBLAS_OP_T;
    LT(cublasLtMatmulDescSetAttribute(d.op,CUBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));
    LT(cublasLtMatrixLayoutCreate(&d.a,CUDA_R_32F,k,n,k));
    LT(cublasLtMatrixLayoutCreate(&d.b,CUDA_R_32F,k,m,k));
    LT(cublasLtMatrixLayoutCreate(&d.y,CUDA_R_32F,n,m,n));
    const float alpha=1, beta=0;
    LT(cublasLtMatmul(d.handle,d.op,&alpha,dw.p,d.a,dx.p,d.b,&beta,dy.p,d.y,dy.p,d.y,nullptr,nullptr,0,nullptr));
    CUDA(cudaDeviceSynchronize());
    CUDA(cudaMemcpy(y,dy.p,ny*4,cudaMemcpyDeviceToHost));
    return 0;
}
