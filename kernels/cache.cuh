#pragma once

// Each block owns a query row and head and reads only its causal prefix
// K is already rotated at the absolute position, V is stored unchanged
__global__ void cached_gqa(int first,int d,int kv,int h,int capacity,bool ordered,
        const float *q,const float *keys,const float *values,float *dst) {
    extern __shared__ float scores[];
    __shared__ float parts[B];
    const int r=blockIdx.x, lane=threadIdx.x, end=first+r/(d/h)+1;
    const int group=(r%(d/h))/(d/kv);
    const float scale=1.f/sqrtf(float(h));
    float high=-INFINITY;
    for (int j=lane;j<end;j+=B) {
        float dot=0;
        for (int a=0;a<h;a++) { dot=fmaf(q[r*h+a],keys[j*kv+group*h+a],dot); }
        float score=capacity>512?dot:dot*scale;
        scores[j]=score;
        high=fmaxf(high,score);
    }
    parts[lane]=high;
    __syncthreads();
    for (int step=B/2;step;step/=2) {
        if (lane<step) { parts[lane]=fmaxf(parts[lane],parts[lane+step]); }
        __syncthreads();
    }
    high=parts[0];
    __syncthreads();
    float sum=0;
    for (int j=lane;j<end;j+=B) {
        float z=scores[j]-high;
        scores[j]=expf(capacity>512?z*scale:z);
        sum+=scores[j];
    }
    __syncthreads();
    // Match the softmax reduction of each full-context backend
    if (capacity>512) {
        sum=block_sum(sum,parts);
    } else {
        if (ordered && lane<32) {
            sum=0;
            for (int j=lane;j<end;j+=32) { sum+=scores[j]; }
            sum=eager::total32(sum);
            if (!lane) { parts[0]=sum; }
        } else if (!ordered && !lane) {
            sum=0;
            for (int j=0;j<end;j++) { sum+=scores[j]; }
            parts[0]=sum;
        }
        __syncthreads();
        sum=parts[0];
    }
    for (int j=lane;j<end;j+=B) { scores[j]/=sum; }
    __syncthreads();
    if (lane<h) {
        float result=0;
        for (int j=0;j<end;j++) { result=fmaf(scores[j],values[j*kv+group*h+lane],result); }
        dst[r*h+lane]=result;
    }
}

struct CacheArgs {
    U rows,first,capacity,width,kv,head,q,k,v,dst,cache,scratch;
};

// Rectangular prefill uses the entire valid prefix as keys and only the new queries
// Process one query from each KV head at a time, then reuse the same score tile
static int prefill_gqa(Pool *pool,const CacheArgs *a,float *keys,float *values) {
    const int d=a->width, kv=a->kv, h=a->head, m=a->rows, t=a->first+m;
    const int groups=d/kv, count=kv/h;
    auto memory=[&](float *ptr) -> View { return {ptr,h,t,kv,h}; };
    auto query=[&](U ptr,int group) -> View { return {pool->data+ptr+group*h,h,m,d,groups*h}; };
    View tile{pool->data+a->scratch,t,m,t,t*m};
    for (int group=0;group<groups;group++) {
        int rc=heads_mm(pool,count,memory(keys),query(a->q,group),tile,true,false,0);
        if (rc) { return rc; }
        causal_rows<<<m*count,B>>>(t,1.f/sqrtf(float(h)),tile.data,nullptr,m,a->first);
        CHECK(cudaGetLastError());
        rc=heads_mm(pool,count,memory(values),tile,query(a->dst,group),false,false,0);
        if (rc) { return rc; }
    }
    return 0;
}

extern "C" int syn_gpu_cached_attention(Pool *p,const CacheArgs *a) {
    if (!p || !a || !a->rows || a->rows>512 || a->capacity>4096 || a->first>=a->capacity ||
        a->rows>a->capacity-a->first) { return -1; }
    bool big=a->width==3584 && a->kv==512 && a->head==128;
    if (!big && !(a->width==896 && a->kv==128 && a->head==64)) { return -1; }
    if (p->eager_order && (!big || a->capacity!=128)) { return -1; }
    U size=a->rows*a->kv, stride=a->capacity*a->kv;
    auto fits=[&](U off,U count) { return off && off<=p->size && count<=p->size-off; };
    if (!fits(a->q,a->rows*a->width) || !fits(a->dst,a->rows*a->width) ||
        !fits(a->k,size) || !fits(a->v,size) || !fits(a->cache,2*stride)) { return -1; }
    const bool tiled=a->capacity>512 && a->rows>1;
    if (tiled && !fits(a->scratch,a->rows*(a->first+a->rows)*(a->kv/a->head))) { return -1; }
    float *keys=p->data+a->cache, *values=keys+stride;
    U start=a->first*a->kv;
    CHECK(cudaMemcpyAsync(keys+start,p->data+a->k,size*sizeof(float),cudaMemcpyDeviceToDevice));
    CHECK(cudaMemcpyAsync(values+start,p->data+a->v,size*sizeof(float),cudaMemcpyDeviceToDevice));
    if (tiled) { return prefill_gqa(p,a,keys,values); }
    cached_gqa<<<a->rows*(a->width/a->head),B,a->capacity*sizeof(float)>>>(
        a->first,a->width,a->kv,a->head,a->capacity,p->eager_order,p->data+a->q,keys,values,p->data+a->dst);
    CHECK(cudaGetLastError());
    return 0;
}
