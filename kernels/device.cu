#include <cstring>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublasLt.h>
#include <cstdio>
#include <cstdint>
#include <cmath>

using U = uint64_t;
#define CHECK(call) do { cudaError_t s_=(call); if(s_!=cudaSuccess) { \
    fprintf(stderr,"%s: %s\n",#call,cudaGetErrorString(s_)); return int(s_); } } while(0)
#define BLAS(call) do { auto s_=(call); if(s_!=CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr,"%s: %d\n",#call,int(s_)); return 10000+int(s_); } } while(0)

// One stream. All offsets are in float elements, slot zero is reserved
struct Pool {
    float *data = nullptr;
    bool eager_order = false;
    U size = 0;
    void *workspace = nullptr;
    static constexpr size_t workspace_bytes = 32u<<20;
    cublasLtHandle_t handle = nullptr;
    ~Pool() {
        if (workspace) { cudaFree(workspace); }
        if (handle) { cublasLtDestroy(handle); }
        if (data) { cudaFree(data); }
    }
};
extern "C" int syn_gpu_open(U n, U *out) {
    // Bound the single static arena separately from the driver and GEMM workspace.
    U limit_mib=12288;
    if (const char *env=std::getenv("SYNAPSE_ARENA_MIB")) {
        char *end=nullptr;
        limit_mib=std::strtoull(env,&end,10);
        if (!*env || *end || !limit_mib || limit_mib>26624) { return -3; }
    }
    if (!n || n>(limit_mib<<18)) { return -1; }
    size_t available=0,total=0;
    CHECK(cudaMemGetInfo(&available,&total));
    if (available<n*4+Pool::workspace_bytes+(512ull<<20)) { return -4; }
    Pool *p = new Pool;
    *out = reinterpret_cast<U>(p);
    p->size = n;
    CHECK(cudaMalloc(&p->data,n*4));
    CHECK(cudaMalloc(&p->workspace,Pool::workspace_bytes));
    CHECK(cudaMemset(p->data,0,n*4));
    BLAS(cublasLtCreate(&p->handle));
    return 0;
}
extern "C" void syn_gpu_close(Pool *p) { delete p; }
extern "C" void syn_gpu_eager_order(Pool *p) { p->eager_order=true; }
extern "C" int syn_gpu_put(Pool *p,U at,const float *src,U count) {
    if (!at || at>p->size || count>p->size-at) { return -1; }
    CHECK(cudaMemcpy(p->data+at,src,count*4,cudaMemcpyHostToDevice));
    return 0;
}
extern "C" int syn_gpu_get(Pool *p,U at,float *dst,U count) {
    if (!at || at>p->size || count>p->size-at) { return -1; }
    CHECK(cudaMemcpy(dst,p->data+at,count*4,cudaMemcpyDeviceToHost));
    return 0;
}
extern "C" int syn_gpu_clear(Pool *p,U at,U count) {
    if (!at || at>p->size || count>p->size-at) { return -1; }
    CHECK(cudaMemset(p->data+at,0,count*4));
    return 0;
}
extern "C" int syn_gpu_sync() { CHECK(cudaDeviceSynchronize()); return 0; }

struct Layouts {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t x = nullptr, w = nullptr, y = nullptr;
    ~Layouts() {
        if (op) { cublasLtMatmulDescDestroy(op); }
        if (x) { cublasLtMatrixLayoutDestroy(x); }
        if (w) { cublasLtMatrixLayoutDestroy(w); }
        if (y) { cublasLtMatrixLayoutDestroy(y); }
    }
};
extern "C" int syn_gpu_gemm(Pool *p,U a,U b,U c,U m,U n,U k,U flags) {
    const bool bf = (flags&8)!=0;
    const auto dtype = bf ? CUDA_R_16BF : CUDA_R_32F;
    const U pack = bf ? 2 : 1;
    if (flags>15 || !m || !n || !k || m>65536 || k>200000 || n>200000 ||
        !a || !b || !c || a>p->size || b>p->size || c>p->size ||
        m*k>pack*(p->size-a) || k*n>pack*(p->size-b) || m*n>p->size-c) { return -1; }
    Layouts d;
    const auto tx = (flags&1) ? CUBLAS_OP_T : CUBLAS_OP_N;
    const auto tw = (flags&2) ? CUBLAS_OP_T : CUBLAS_OP_N;
    BLAS(cublasLtMatmulDescCreate(&d.op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
    BLAS(cublasLtMatmulDescSetAttribute(d.op,CUBLASLT_MATMUL_DESC_TRANSA,&tw,sizeof(tw)));
    BLAS(cublasLtMatmulDescSetAttribute(d.op,CUBLASLT_MATMUL_DESC_TRANSB,&tx,sizeof(tx)));
    BLAS(cublasLtMatrixLayoutCreate(&d.x,dtype,tx?m:k,tx?k:m,tx?m:k));
    BLAS(cublasLtMatrixLayoutCreate(&d.w,dtype,tw?k:n,tw?n:k,tw?k:n));
    BLAS(cublasLtMatrixLayoutCreate(&d.y,CUDA_R_32F,n,m,n));
    float alpha=1, beta=(flags&4)?1:0;
    BLAS(cublasLtMatmul(p->handle,d.op,&alpha,p->data+b,d.w,p->data+a,d.x,
                        &beta,p->data+c,d.y,p->data+c,d.y,nullptr,p->workspace,Pool::workspace_bytes,nullptr));
    return 0;
}

static constexpr int B = 128;
__device__ int index1() { return blockIdx.x*blockDim.x+threadIdx.x; }
#include "eager.cuh"

__global__ void pointwise(int op, int size, int cols, const float *x,const float *b,
                          float *y, float *dx, float *db, const float *dy, float factor,bool ordered) {
    int i=index1();
    if (i>=size) { return; }
    int j=i%cols;
    float z=x[i], value=0, grad=0;
    if (op==1) { value=z+b[j]; grad=1; }
    if (op==2) { value=z*b[j]; grad=b[j]; }
    if (op==3) { value=z*factor; grad=factor; }
    if (op==4) {
        float t=tanhf(0.7978845608f*z*(1.f+0.044715f*z*z));
        value=z*0.5f*(1.f+t);
        grad=0.5f*(1.f+t)+0.5f*z*(1.f-t*t)*0.7978845608f*(1.f+0.134145f*z*z);
    }
    if (op==5) {
        float p=1.f/(1.f+expf(-z));
        if (dy && ordered) {
            if (dx) { dx[i]+=dy[i]*p*fmaf(z,1.f-p,1.f); }
            return;
        }
        value=z/(1.f+expf(-z));
        grad=p*(1.f+z*(1.f-p));
    }
    if (!dy) { y[i]=value; return; }
    if (dx) { dx[i]+=dy[i]*grad; }
    if (db && i<cols) {
        float total=0;
        for (int k=i;k<size;k+=cols) { total+=dy[k]*(op==1?1.f:x[k]); }
        db[i]+=total;
    }
}

__device__ float block_sum(float value, float *parts) {
    parts[threadIdx.x]=value;
    __syncthreads();
    for (int step=B/2;step>0;step/=2) {
        if (threadIdx.x<step) { parts[threadIdx.x]+=parts[threadIdx.x+step]; }
        __syncthreads();
    }
    float result=parts[0];
    __syncthreads();
    return result;
}

__global__ void norm(int d,bool rms,const float *x,float *y,const float *dy,float *dx) {
    __shared__ float parts[B];
    int begin=blockIdx.x*d, end=begin+d;
    float mean=0, sq=0, sum=0, prod=0;
    if (!rms) {
        for(int i=begin+threadIdx.x;i<end;i+=B) { mean+=x[i]; }
        mean=block_sum(mean,parts)/d;
    }
    for(int i=begin+threadIdx.x;i<end;i+=B) { float z=x[i]-mean; sq+=z*z; }
    float inv=rsqrtf(block_sum(sq,parts)/d+(rms?1.e-6f:1.e-5f));
    if (dy) {
        for(int i=begin+threadIdx.x;i<end;i+=B) {
            if (!rms) { sum+=dy[i]; }
            prod+=dy[i]*y[i];
        }
        if (!rms) { sum=block_sum(sum,parts); }
        prod=block_sum(prod,parts);
    }
    for(int i=begin+threadIdx.x;i<end;i+=B) {
        if (dy) { dx[i]+=inv*(dy[i]-(sum+y[i]*prod)/d); }
        else { y[i]=(x[i]-mean)*inv; }
    }
}

__global__ void rotate(int size,int width,int head,const float *x,float *y,bool backward,int first=0) {
    int i=index1();
    if (i>=size) { return; }
    int half=head/2, spot=i%head;
    float theta=(first+i/width)*powf(1e6f,-float(spot%half)/half);
    float v=x[i]*cosf(theta)+(spot<half?-x[i+half]:x[i-half])*sinf(backward?-theta:theta);
    if (backward) { y[i]+=v; } else { y[i]=v; }
}
__global__ void gather(int rows,int cols,int vocab,const float *ids,const float *x,float *y,
                       const float *dy,float *dx) {
    int i=index1();
    if (!dy && i<rows*cols) { y[i]=x[int(ids[i/cols])*cols+i%cols]; }
    if (dy && i<vocab*cols) {
        float sum=0;
        for (int j=0;j<rows;j++) { if(int(ids[j])==i/cols) { sum+=dy[j*cols+i%cols]; } }
        dx[i]+=sum;
    }
}

// One thread per causal row and query head, gradients shared across GQA groups
__global__ void probabilities(int t,int d,int kv,int h,const float *q,const float *k,
        const float *v,float *p,const float *dy,float *ds) {
    int r=index1();
    if (r>=t*(d/h)) { return; }
    int i=r/(d/h), group=(r%(d/h))/(d/kv);
    float maxval=-INFINITY, scale=1.f/sqrtf(float(h)), sum=0;
    for (int j=0;j<=i;j++) {
        float dot=0;
        for (int a=0;a<h;a++) {
            int b=j*kv+group*h+a;
            dot=dy?fmaf(dy[r*h+a],v[b],dot):fmaf(q[r*h+a],k[b],dot);
        }
        if (dy) { ds[r*t+j]=dot; sum+=dot*p[r*t+j]; }
        else { p[r*t+j]=dot*scale; maxval=fmaxf(maxval,dot*scale); }
    }
    if (!dy) {
        for(int j=0;j<=i;j++) { sum+=(p[r*t+j]=expf(p[r*t+j]-maxval)); }
    }
    for (int j=0;j<=i;j++) {
        if (dy) { ds[r*t+j]=scale*p[r*t+j]*(ds[r*t+j]-sum); }
        else { p[r*t+j]/=sum; }
    }
}
__global__ void mix(int t,int d,int kv,int h,const float *q,const float *k,const float *v,
         float *y,const float *p,const float *dy,float *dq,float *dk,float *dv,const float *ds) {
    int a=index1();
    if (a>=t*d) { return; }
    int group=(a%d/h)/(d/kv);
    float sum=0;
    for (int j=0;j<=a/d;j++) {
        int b=j*kv+group*h+a%h;
        sum=dy?fmaf(ds[(a/h)*t+j],k[b],sum):fmaf(p[(a/h)*t+j],v[b],sum);
    }
    if (!dy) { y[a]=sum; return; }
    dq[a]+=sum;
    if (!dk || a>=t*kv) { return; }
    float sk=0, sv=0;
    for (int i=a/kv;i<t;i++) {
        for (int g=0;g<d/kv;g++) {
            int b=i*d+((a%kv/h)*(d/kv)+g)*h+a%h;
            int idx=b/h*t+a/kv;
            sk+=ds[idx]*q[b]; sv+=p[idx]*dy[b];
        }
    }
    dk[a]+=sk; dv[a]+=sv;
}

// Batched, column-major views for each independent KV head in one GQA group
struct View {
    float *data;
    int rows, cols, ld;
    int64_t stride;
    cublasStatus_t layout(cublasLtMatrixLayout_t *out, int count) const {
        auto result=cublasLtMatrixLayoutCreate(out,CUDA_R_32F,rows,cols,ld);
        if (result!=CUBLAS_STATUS_SUCCESS) { return result; }
        result=cublasLtMatrixLayoutSetAttribute(*out,CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,&count,sizeof(count));
        if (result!=CUBLAS_STATUS_SUCCESS) { return result; }
        return cublasLtMatrixLayoutSetAttribute(*out,CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,&stride,sizeof(stride));
    }
};

static int heads_mm(Pool *pool,int count,View a,View b,View c,bool ta,bool tb,float beta) {
    Layouts d;
    auto left=ta?CUBLAS_OP_T:CUBLAS_OP_N, right=tb?CUBLAS_OP_T:CUBLAS_OP_N;
    BLAS(cublasLtMatmulDescCreate(&d.op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
    BLAS(cublasLtMatmulDescSetAttribute(d.op,CUBLASLT_MATMUL_DESC_TRANSA,&left,sizeof(left)));
    BLAS(cublasLtMatmulDescSetAttribute(d.op,CUBLASLT_MATMUL_DESC_TRANSB,&right,sizeof(right)));
    BLAS(a.layout(&d.x,count));
    BLAS(b.layout(&d.w,count));
    BLAS(c.layout(&d.y,count));
    const float one=1.0f;
    BLAS(cublasLtMatmul(pool->handle,d.op,&one,a.data,d.x,b.data,d.w,&beta,c.data,d.y,
                        c.data,d.y,nullptr,pool->workspace,Pool::workspace_bytes,nullptr));
    return 0;
}

// Scores use [query head, query token, key token]. Explicitly zero the future triangle
__global__ void causal_rows(int t,float scale,float *p,float *ds,int rows,int first) {
    __shared__ float part[B];
    const int row=blockIdx.x, last=first+row%rows, lane=threadIdx.x;
    const int base=row*t;
    float sum=0;
    if (ds) {
        for(int j=lane;j<=last;j+=B) { sum+=p[base+j]*ds[base+j]; }
        sum=block_sum(sum,part);
        for(int j=lane;j<t;j+=B) {
            ds[base+j]=j<=last?scale*p[base+j]*(ds[base+j]-sum):0.f;
        }
    } else {
        float high=-INFINITY;
        for(int j=lane;j<=last;j+=B) { high=fmaxf(high,p[base+j]); }
        part[lane]=high;
        __syncthreads();
        for(int k=B/2;k;k/=2) {
            if (lane<k) { part[lane]=fmaxf(part[lane],part[lane+k]); }
            __syncthreads();
        }
        high=part[0];
        __syncthreads();
        for(int j=lane;j<=last;j+=B) {
            float value=expf((p[base+j]-high)*scale);
            p[base+j]=value;
            sum+=value;
        }
        sum=block_sum(sum,part);
        for(int j=lane;j<t;j+=B) { p[base+j]=j<=last?p[base+j]/sum:0.f; }
    }
}

#include "cache.cuh"

static int grouped_attention(Pool *pool,int t,int d,int kv,int h,float *q,float *k,float *v,
         float *y,float *p,float *dy,float *dq,float *dk,float *dv,float *ds) {
    if (t>4096 || kv<=0 || h<=0 || kv%h || d%kv || d/h>32 || !p || !k || !v ||
        !y || (dy && (!dq || !dk || !dv || !ds))) { return -1; }
    const int groups=d/kv, count=kv/h;
    auto keys=[&](float *ptr) -> View { return {ptr,h,t,kv,h}; };
    auto query=[&](float *ptr,int g) -> View { return {ptr+g*h,h,t,d,groups*h}; };
    auto scores=[&](float *ptr,int g) -> View { return {ptr+g*t*t,t,t,t,groups*t*t}; };
    for(int g=0;g<groups;g++) {
        int rc=heads_mm(pool,count,keys(dy?v:k),query(dy?dy:q,g),scores(dy?ds:p,g),true,false,0);
        if (rc) { return rc; }
    }
    causal_rows<<<t*(d/h),B>>>(t,1.f/sqrtf(float(h)),p,dy?ds:nullptr,t,0);
    CHECK(cudaGetLastError());
    for(int g=0;g<groups;g++) {
        int rc=heads_mm(pool,count,keys(dy?k:v),scores(dy?ds:p,g),query(dy?dq:y,g),false,false,dy?1:0);
        if (rc) { return rc; }
        if (dy) {
            rc=heads_mm(pool,count,query(q,g),scores(ds,g),keys(dk),false,true,1);
            if (rc) { return rc; }
            rc=heads_mm(pool,count,query(dy,g),scores(p,g),keys(dv),false,true,1);
            if (rc) { return rc; }
        }
    }
    return 0;
}

__global__ void ce(int rows,int n,const float *scores,const float *labels,int count,float *loss,float *dx) {
    int r=index1();
    if (r>=rows) { return; }
    int target=int(labels[r]);
    loss[r]=0;
    if (target<0) { return; }
    float mx=-INFINITY, sum=0;
    for(int i=0;i<n;i++) { mx=fmaxf(mx,scores[r*n+i]); }
    for(int i=0;i<n;i++) { sum+=(dx[r*n+i]=expf(scores[r*n+i]-mx)); }
    loss[r]=((mx-scores[r*n+target])+logf(sum))/count;
    for(int i=0;i<n;i++) { dx[r*n+i]=(dx[r*n+i]/sum-float(i==target))/count; }
}

// Each block owns one supervised row. All threads take the same mask branch
template<int Threads>
__global__ void parallel_ce(int n,const float *scores,const float *labels,int count,float *loss,float *dx) {
    __shared__ float part[Threads];
    int row=blockIdx.x, t=threadIdx.x, target=int(labels[row]);
    if (target<0) {
        if (t==0) { loss[row]=0; }
        return;
    }
    int start=row*n;
    float high=-INFINITY;
    for (int j=t;j<n;j+=Threads) { high=fmaxf(high,scores[start+j]); }
    part[t]=high;
    __syncthreads();
    for (int k=Threads/2;k;k/=2) {
        if (t<k) { part[t]=fmaxf(part[t],part[t+k]); }
        __syncthreads();
    }
    high=part[0];
    __syncthreads();
    float sum=0;
    for (int j=t;j<n;j+=Threads) {
        float e=expf(scores[start+j]-high);
        dx[start+j]=e;
        sum+=e;
    }
    part[t]=sum;
    __syncthreads();
    for (int k=Threads/2;k;k/=2) {
        if (t<k) { part[t]+=part[t+k]; }
        __syncthreads();
    }
    sum=part[0];
    if (t==0) { loss[row]=((high-scores[start+target])+logf(sum))/count; }
    for (int j=t;j<n;j+=Threads) { dx[start+j]=(dx[start+j]/sum-float(j==target))/count; }
}
__global__ void sgd(int n,float *x,const float *dx,float lr) {
    int i=index1();
    if (i<n) { x[i]-=lr*dx[i]; }
}

__global__ void adam(int n,float *x,const float *dx,float *m,float *v,
                     float correction,float root,float keep,int *invalid,bool ordered) {
    int i=index1();
    if (i>=n) { return; }
    float g=dx[i];
    if (ordered) {
        m[i]=fmaf(.1f,g-m[i],m[i]);
        v[i]=fmaf(.001f,g*g,.999f*v[i]);
        x[i]=fmaf(-correction,m[i]/(sqrtf(v[i])*root+1e-4f),x[i]*keep);
    } else {
        m[i]+=0.1f*(g-m[i]);
        v[i]=0.999f*v[i]+0.001f*g*g;
        x[i]=x[i]*keep-correction*m[i]/(sqrtf(v[i])/root+1e-4f);
    }
    if (!isfinite(x[i]) || !isfinite(m[i]) || !isfinite(v[i])) { atomicExch(invalid,1); }
}

struct Args {
    U op, rows, cols, extra, head;
    U x, b, c, y, dx, db, dc, dy, tmp, aux;
    float factor, root, keep;
};
extern "C" int syn_gpu_launch(Pool *p,const Args *a) {
    auto at = [&](U off) -> float* { return off ? p->data+off : nullptr; };
    int rows=a->rows,d=a->cols,e=a->extra,h=a->head,n=rows*d;
    float *x=at(a->x),*b=at(a->b),*c=at(a->c),*y=at(a->y),*dx=at(a->dx),
          *db=at(a->db),*dc=at(a->dc),*dy=at(a->dy),*tmp=at(a->tmp),*aux=at(a->aux);
    if (!x || n<=0 || rows>32768 || d>200000) { return -1; }
    switch(a->op) {
    case 1: case 2: case 3: case 4: case 5:
        pointwise<<<(n+B-1)/B,B>>>(a->op,n,e,x,b,y,dx,db,dy,a->factor,p->eager_order); break;
    case 6: case 7:
        if (p->eager_order) {
            if (a->op!=7 || rows>128 || (dy && rows!=128) || d!=3584) { return -1; }
            eager::warp_norm<<<rows,32>>>(x,y,dy,dx); break;
        }
        norm<<<rows,B>>>(d,a->op==7,x,y,dy,dx); break;
    case 8:
        if (p->eager_order) {
            if (rows!=128 || (d!=3584 && d!=512) || h!=128) { return -1; }
            eager::rotary<<<n/128,128>>>(d,dy?dy:x,dy?dx:y,dy!=nullptr); break;
        }
        rotate<<<(n+B-1)/B,B>>>(n,d,h,dy?dy:x,dy?dx:y,dy!=nullptr); break;
    case 9:
        gather<<<((dy?e*d:n)+B-1)/B,B>>>(rows,d,e,b,x,y,dy,dx); break;
    case 10:
        if (p->eager_order) {
            if (rows!=128 || d!=3584 || e!=512 || h!=128 || !b || !c || !tmp ||
                !y || (dy && (!aux || !dx || !db || !dc))) { return -1; }
            eager::warp_scores<<<n/h,32>>>(x,b,c,tmp,dy,aux);
            CHECK(cudaGetLastError());
            if (dy) {
                eager::shared_kv<<<rows*e/B,B>>>(x,tmp,dy,aux,db,dc);
                CHECK(cudaGetLastError());
            }
            mix<<<n/B,B>>>(rows,d,e,h,x,b,c,y,tmp,dy,dx,nullptr,nullptr,aux); break;
        }
        if (rows>512) { return grouped_attention(p,rows,d,e,h,x,b,c,y,tmp,dy,dx,db,dc,aux); }
        probabilities<<<(n/h+B-1)/B,B>>>(rows,d,e,h,x,b,c,tmp,dy,aux);
        CHECK(cudaGetLastError());
        mix<<<(n+B-1)/B,B>>>(rows,d,e,h,x,b,c,y,tmp,dy,dx,db,dc,aux); break;
    case 11:
        ce<<<(rows+B-1)/B,B>>>(rows,d,x,b,e,y,dx); break;
    case 12:
        adam<<<(n+B-1)/B,B>>>(n,x,dx,b,c,a->factor,a->root,a->keep,reinterpret_cast<int*>(tmp),p->eager_order); break;
    case 13:
        if (p->eager_order) {
            if (d!=152064 || rows!=128 || e<1 || e>rows) { return -1; }
            eager::log_ce<<<rows,1024>>>(x,b,e,y,dx);
            CHECK(cudaGetLastError());
            eager::mean_ce<<<1,32>>>(y,e); break;
        }
        // Bound serial accumulation error on large vocabularies
        if (d>=4096) { parallel_ce<1024><<<rows,1024>>>(d,x,b,e,y,dx); }
        else { parallel_ce<B><<<rows,B>>>(d,x,b,e,y,dx); }
        break;
    case 14:
        sgd<<<(n+B-1)/B,B>>>(n,x,dx,a->factor); break;
    case 15:
        if (dy || !y || a->extra>4096 || rows+e>4096 ||
            !((h==128 && (d==3584 || d==512)) || (h==64 && (d==896 || d==128)))) { return -1; }
        if (p->eager_order) {
            if (h!=128 || rows+e>128) { return -1; }
            eager::rotary<<<n/128,128>>>(d,x,y,false,e); break;
        }
        rotate<<<(n+B-1)/B,B>>>(n,d,h,x,y,false,e); break;
    default: return -1;
    }
    CHECK(cudaGetLastError());
    return 0;
}

// Synapse NF4 v1. Offsets are measured in 32-bit arena slots, packet lengths in bytes.
// The pinned Qwen projections are whole multiples of 256 groups of 64 elements.
extern "C" int syn_gpu_packet(Pool *p,U at,const uint8_t *data,U bytes,U verify) {
    if (!at || at>=p->size || !bytes || bytes>(p->size-at)*4) { return -1; }
    if (!verify) {
        CHECK(cudaMemcpy(p->data+at,data,bytes,cudaMemcpyHostToDevice));
        return 0;
    }
    uint8_t tmp[262144];
    for(U pos=0;pos<bytes;pos+=sizeof(tmp)) {
        const U n=bytes-pos<sizeof(tmp)?bytes-pos:sizeof(tmp);
        CHECK(cudaMemcpy(tmp,reinterpret_cast<uint8_t*>(p->data+at)+pos,n,cudaMemcpyDeviceToHost));
        if (memcmp(tmp,data+pos,n)!=0) { return -2; }
    }
    return 0;
}

extern "C" int syn_gpu_bytes(Pool *p,U at,uint8_t *dst,U bytes) {
    if (!at || at>=p->size || !bytes || bytes>(p->size-at)*4) { return -1; }
    CHECK(cudaMemcpy(dst,p->data+at,bytes,cudaMemcpyDeviceToHost));
    return 0;
}

struct Nf4View {
    const float *dict;
    const float *packet;
    const uint8_t *groups;
    const uint8_t *codes;
    __device__ float scale(int block) const {
        return packet[0]+dict[16+groups[block]]*packet[1+(block>>8)];
    }
    __device__ float get(int i) const {
        const int byte=codes[i>>1];
        return dict[(i&1)?byte&15:byte>>4]*scale(i>>6);
    }
};
static Nf4View nf4_view(const float *packet,const float *dict,U n) {
    auto groups=reinterpret_cast<const uint8_t*>(packet+1+n/16384);
    return {dict,packet,groups,groups+n/64};
}
__global__ void expand_nf4(Nf4View w,float *dst,int pairs) {
    const int j=index1();
    if (j>=pairs) { return; }
    const int byte=w.codes[j];
    const float scale=w.scale(j>>5);
    dst[j*2]=scale*w.dict[byte>>4];
    dst[j*2+1]=scale*w.dict[byte&15];
}
extern "C" int syn_gpu_expand(Pool *p,U packet,U dict,U dst,U n) {
    if (!n || n%16384 || n>67895296 || !packet || !dict || !dst ||
        packet+1+n/16384+n/256+n/8>p->size || dict+272>p->size || dst+n>p->size) { return -1; }
    expand_nf4<<<(n/2+255)/256,256>>>(nf4_view(p->data+packet,p->data+dict,n),p->data+dst,n/2);
    CHECK(cudaGetLastError());
    return 0;
}

__global__ void bf_cast(const float *src,__nv_bfloat16 *dst,int n) {
    const int i=index1();
    if (i<n) { dst[i]=__float2bfloat16_rn(src[i]); }
}
extern "C" int syn_gpu_round_bf(Pool *p,U src,U dst,U n) {
    if (!src || !dst || !n || n>4096*18944 || src>=p->size || dst>=p->size ||
        n>p->size-src || (n+1)/2>p->size-dst) { return -1; }
    bf_cast<<<(n+255)/256,256>>>(p->data+src,reinterpret_cast<__nv_bfloat16*>(p->data+dst),n);
    CHECK(cudaGetLastError());
    return 0;
}

__global__ void expand_nf4_bf(Nf4View w,__nv_bfloat162 *dst,int pairs) {
    const int j=index1();
    if (j>=pairs) { return; }
    const int byte=w.codes[j];
    const float scale=w.scale(j>>5);
    dst[j]=__floats2bfloat162_rn(scale*w.dict[byte>>4],scale*w.dict[byte&15]);
}
extern "C" int syn_gpu_expand_bf(Pool *p,U packet,U dict,U dst,U n) {
    if (!n || n%16384 || n>67895296 || !packet || !dict || !dst ||
        packet>=p->size || dict>=p->size || dst>=p->size ||
        1+n/16384+n/256+n/8>p->size-packet || 272>p->size-dict || n/2>p->size-dst) { return -1; }
    expand_nf4_bf<<<(n/2+255)/256,256>>>(nf4_view(p->data+packet,p->data+dict,n),
        reinterpret_cast<__nv_bfloat162*>(p->data+dst),n/2);
    CHECK(cudaGetLastError());
    return 0;
}
