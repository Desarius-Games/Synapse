#pragma once

// Short-context Qwen7. One stream, FP32 reductions and no materialized copies of K/V
namespace eager {
__device__ float total32(float x) {
    for (int j=16;j;j/=2) { x+=__shfl_xor_sync(0xffffffff,x,j); }
    return x;
}

// Reduce four independent column streams in each lane before the warp reduction
__global__ void warp_norm(const float *x,float *y,const float *dy,float *dx) {
    const int base=blockIdx.x*3584, lane=threadIdx.x;
    float squares[4]={}, dot[4]={};
    for (int j=base+lane*4;j<base+3584;j+=128) {
        for (int r=0;r<4;r++) {
            squares[r]+=x[j+r]*x[j+r];
            if (dy) { dot[r]+=dy[j+r]*x[j+r]; }
        }
    }
    float inv=rsqrtf(total32(squares[0]+squares[1]+squares[2]+squares[3])*(1.f/3584.f)+1.e-6f);
    float grad=0;
    if (dy) {
        grad=total32(dot[0]+dot[1]+dot[2]+dot[3])*(-0.5f*(inv*inv*inv))*(1.f/3584.f);
    }
    for (int i=base+lane;i<base+3584;i+=32) {
        if (dy) { dx[i]+=dy[i]*inv; dx[i]+=grad*(2.f*x[i]); }
        else { y[i]=x[i]*inv; }
    }
}

// One warp per causal row, four scores per lane including zeroed future entries
__global__ void warp_scores(const float *q,const float *k,const float *v,float *p,
                            const float *dy,float *ds) {
    const int r=blockIdx.x, row=r/28, head=r%28, lane=threadIdx.x;
    const float scale=1.f/sqrtf(128.f);
    float data[4], m=-INFINITY, sum=0;
    for (int i=0;i<4;i++) {
        int col=lane+i*32;
        float dot=0;
        if (col<=row) {
            for(int d=0;d<128;d++) {
                int off=col*512+(head/7)*128+d;
                dot=fmaf((dy?dy:q)[r*128+d],(dy?v:k)[off],dot);
            }
        }
        if (dy) {
            data[i]=dot*p[r*128+col];
            sum+=data[i];
        } else {
            data[i]=col<=row?dot*scale:-INFINITY;
            m=fmaxf(m,data[i]);
        }
    }
    if (!dy) {
        for (int j=16;j;j/=2) { m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,j)); }
        for (int i=0;i<4;i++) { data[i]=expf(data[i]-m); sum+=data[i]; }
    }
    sum=total32(sum);
    for (int i=0;i<4;i++) {
        int idx=r*128+lane+i*32;
        if (dy) { ds[idx]=fmaf(-p[idx],sum,data[i])*scale; }
        else { p[idx]=data[i]/sum; }
    }
}

// FP32 reciprocals of 1000000^(i/64) with the CPU rounding of the pinned model
// Generated independently of weights, examples and training by tests/mixed_ops.py
__device__ __constant__ float inv_freq[64]={
    1.f, 0.805842221f, 0.649381638f, 0.523299158f,
    0.421696514f, 0.339820832f, 0.273841977f, 0.220673397f,
    0.177827939f, 0.143301263f, 0.115478203f, 0.0930572003f,
    0.0749894157f, 0.0604296438f, 0.0486967526f, 0.0392418988f,
    0.0316227786f, 0.0254829675f, 0.0205352511f, 0.0165481716f,
    0.0133352149f, 0.0107460786f, 0.00865964312f, 0.00697830599f,
    0.00562341325f, 0.00453158375f, 0.00365174143f, 0.00294272718f,
    0.00237137382f, 0.00191095285f, 0.00153992651f, 0.00124093785f,
    0.00100000005f, 0.000805842225f, 0.000649381662f, 0.000523299095f,
    0.000421696488f, 0.000339820836f, 0.000273841957f, 0.000220673421f,
    0.00017782794f, 0.000143301266f, 0.000115478193f, 9.3057206e-05f,
    7.49894243e-05f, 6.04296365e-05f, 4.86967547e-05f, 3.92418988e-05f,
    3.16227743e-05f, 2.54829665e-05f, 2.05352499e-05f, 1.65481706e-05f,
    1.33352141e-05f, 1.07460783e-05f, 8.65964375e-06f, 6.97830637e-06f,
    5.62341347e-06f, 4.53158373e-06f, 3.65174128e-06f, 2.94272718e-06f,
    2.37137374e-06f, 1.91095296e-06f, 1.53992653e-06f, 1.24093776e-06f,
};
__global__ void rotary(int width,const float *x,float *y,bool backward,int first=0) {
    int i=index1(), spot=i%128;
    float theta=(first+i/width)*inv_freq[spot%64];
    float v=x[i]*cosf(theta)+(spot<64?-x[i+64]:x[i-64])*sinf(backward?-theta:theta);
    if (backward) { y[i]+=v; } else { y[i]=v; }
}

// Each query head first gets its own reduction over tokens, then add the seven GQA contributions
__global__ void shared_kv(const float *q,const float *p,const float *dy,const float *ds,
                          float *dk,float *dv) {
    const int a=index1(), col=a/512, head=a%512/128;
    float keys[4]={}, values[4]={};
    for (int g=0;g<7;g++) {
        float sk=0,sv=0;
        for (int row=col;row<128;row++) {
            int r=(row*28+head*7+g)*128;
            sk=fmaf(ds[r+col],q[r+a%128],sk);
            sv=fmaf(p[r+col],dy[r+a%128],sv);
        }
        keys[g%4]+=sk;
        values[g%4]+=sv;
    }
    dk[a]+=keys[0]+keys[1]+keys[2]+keys[3];
    dv[a]+=values[0]+values[1]+values[2]+values[3];
}

__device__ float total1024(float x,float *warps) {
    const int t=threadIdx.x;
    x=total32(x);
    if (t%32==0) { warps[t/32]=x; }
    __syncthreads();
    if (t<32) {
        float s=total32(warps[t]);
        if (!t) { warps[0]=s; }
    }
    __syncthreads();
    return warps[0];
}

// Four consecutive columns per lane, with the short tail distributed across lanes
// The caller clears the gradient buffer, so ignored rows have zero derivative
__global__ void log_ce(const float *z,const float *labels,int valid,float *loss,float *dx) {
    constexpr int n=152064, end=n/4096*4096;
    const int t=threadIdx.x,row=blockIdx.x,label=int(labels[row]);
    if (label<0) { if (!t) { loss[row]=0; } return; }
    __shared__ float peaks[1024],sums[32];
    z+=row*n;
    dx+=row*n;
    float high=-INFINITY;
    for(int j=t;j<n;j+=1024) { high=fmaxf(z[j],high); }
    peaks[t]=high;
    __syncthreads();
    for (int j=512;j;j/=2) {
        if(t<j) { peaks[t]=fmaxf(peaks[t],peaks[t+j]); }
        __syncthreads();
    }
    high=peaks[0];
    float sum=0;
    for (int j=t*4;j<end;j+=4096) {
        for(int i=0;i<4;i++) { sum+=expf(z[j+i]-high); }
    }
    for (int j=end+t;j<n;j+=1024) { sum+=expf(z[j]-high); }
    float ls=logf(total1024(sum,sums)), factor=1.f/valid;
    if (!t) { loss[row]=ls-(z[label]-high); }
    for (int j=t;j<n;j+=1024) {
        dx[j]=fmaf(expf((z[j]-high)-ls),factor,j==label?-factor:0.f);
    }
}

// Feed the scalar to the existing host loss reader and clear the remaining slots
__global__ void mean_ce(float *loss,int valid) {
    int t=threadIdx.x;
    float v=total32(loss[t]+loss[t+32]+loss[t+64]+loss[t+96]);
    for (int j=t;j<128;j+=32) { loss[j]=j==0?v/valid:0.f; }
}

} // namespace eager
