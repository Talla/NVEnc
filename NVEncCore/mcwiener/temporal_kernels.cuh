// FP32 MCWiener tile helpers: mirror indexing, coarse motion gather and the S1 guided chroma filter.
__device__ int mirror_index(int x, int n) {
    if (n == 1) return 0;
    int period = 2 * (n - 1), r = x % period;
    if (r < 0) r += period;
    return min(r, period - r);
}

// The 16 native samples span at most ten consecutive quarter-guide
// indices, including the two half-pixel maps on a subsampled axis.
struct TileAxisWeights {
    int first, count;
    float weights[10];
};

__global__ void tile_axis_weights(TileAxisWeights* table,int tiles,int size,int subsampling,int jitter) {
    const int tile=blockIdx.x*256+threadIdx.x;
    if(tile>=tiles) return;
    const int native=size/subsampling,guide=size/4;
    int first=guide,last=-1;
    int indices[32];
    float values[32];
    int count=0;
    for(int k=0;k<16;++k) {
        const int x=mirror_index(tile*8-16-jitter+k,native);
        const float fx=(x+.5f)*subsampling-.5f;
        const int lo=int(fx),hi=min(size-1,lo+1);
        const float fraction=fx-lo;
        for(int j=0;j<(subsampling==1?1:2);++j) {
            const float q=fmaxf(0.f,.25f*((j?hi:lo)+.5f)-.5f);
            const int a=int(q),b=min(guide-1,a+1);
            const float blend=j?fraction:1.f-fraction;
            indices[count]=a;
            values[count++]=blend*(1.f-(q-a));
            // Store the lower weight. The upper weight is reconstructed
            // from the exact blend and lower value below.
            first=min(first,a);
            last=max(last,b);
        }
    }
    TileAxisWeights result{};
    result.first=first;
    result.count=last-first+1;
    const float blend=subsampling==1?1.f:.5f;
    for(int j=0;j<count;++j) {
        const int a=indices[j],b=min(guide-1,a+1);
        result.weights[a-first]+=values[j]/16.f;
        result.weights[b-first]+=(blend-values[j])/16.f;
    }
    table[tile]=result;
}

__global__ void tile_vectors_weighted(const float* flow,float* out,int h,int w,int nx,int count,
                                      const TileAxisWeights* yw,const TileAxisWeights* xw,
                                      float scaleX,float scaleY) {
    const int tile=blockIdx.x*256+threadIdx.x;
    if(tile>=count) return;
    const auto& y=yw[tile/nx];
    const auto& x=xw[tile%nx];
    float vx=0,vy=0;
    for(int row=0;row<y.count;++row) {
        float hx=0,hy=0;
        const int offset=(y.first+row)*w+x.first;
        for(int col=0;col<x.count;++col) {
            hx+=x.weights[col]*flow[offset+col];
            hy+=x.weights[col]*flow[h*w+offset+col];
        }
        vx+=y.weights[row]*hx;
        vy+=y.weights[row]*hy;
    }
    out[2*tile]=vx*scaleX;
    out[2*tile+1]=vy*scaleY;
}

// Coarse motion vectors: replicate-padded piecewise-constant dense field -> avg_pool2d(4), without the dense tensors.
__global__ void coarse_gather(const float *grid, float *out, int h, int w, int oy, int ox, int ny, int nx,
                              int hc, int wc, int left) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * hc * wc) return;
    int c = i / (hc * wc), cy = (i / wc) % hc, cx = i % wc;
    float sum = 0.0f;
    for (int dy = 0; dy < 4; ++dy) {
        int r = min(max(cy * 4 + dy - left, 0), h - 1);
        int jy = min((r + oy + 16 - 4) / 8, ny - 1);
        for (int dx = 0; dx < 4; ++dx) {
            int q = min(max(cx * 4 + dx - left, 0), w - 1);
            int jx = min((q + ox + 16 - 4) / 8, nx - 1);
            sum += grid[(jy * nx + jx) * 2 + c];
        }
    }
    out[i] = sum / 16.0f;
}

// S1 box filter pieces: 9x9 replicate-pad avg_pool2d sums in row-major order, divided by 81 (same as _box).
#define S1R 4
#define S1BX 32
#define S1BY 8
#define S1TW (S1BX + 2 * S1R)
#define S1TH (S1BY + 2 * S1R)
__device__ __forceinline__ void s1_load(const float *src, float *tile, int h, int w, int x0, int y0) {
    for (int j = threadIdx.y * S1BX + threadIdx.x; j < S1TW * S1TH; j += S1BX * S1BY) {
        int ty = j / S1TW, tx = j % S1TW;
        int y = min(max(y0 + ty - S1R, 0), h - 1), x = min(max(x0 + tx - S1R, 0), w - 1);
        tile[j] = src[y * w + x];
    }
}
__global__ void s1_ab(const float *g, const float *c, const float *eps, float *a_out, float *b_out, int h, int w) {
    __shared__ float tg[S1TH * S1TW], tc[S1TH * S1TW];
    int x0 = blockIdx.x * S1BX, y0 = blockIdx.y * S1BY;
    s1_load(g, tg, h, w, x0, y0); s1_load(c, tc, h, w, x0, y0);
    __syncthreads();
    int x = x0 + threadIdx.x, y = y0 + threadIdx.y;
    if (x >= w || y >= h) return;
    float sg = 0, sc = 0, sgc = 0, sgg = 0;
    for (int dy = 0; dy < 9; ++dy)
        for (int dx = 0; dx < 9; ++dx) {
            int j = (threadIdx.y + dy) * S1TW + threadIdx.x + dx;
            float gv = tg[j], cv = tc[j];
            sg += gv; sc += cv; sgc += gv * cv; sgg += gv * gv;
        }
    float mg = sg / 81.0f, mc = sc / 81.0f;
    float cov = sgc / 81.0f - mg * mc, var = sgg / 81.0f - mg * mg;
    float a = cov / fmaxf(var + eps[0], 1e-30f);
    a_out[y * w + x] = a;
    b_out[y * w + x] = mc - a * mg;
}
__global__ void s1_q(const float *a, const float *b, const float *g, const float *c, const float *thr,
                     float *out, int h, int w) {
    __shared__ float ta[S1TH * S1TW], tb[S1TH * S1TW];
    int x0 = blockIdx.x * S1BX, y0 = blockIdx.y * S1BY;
    s1_load(a, ta, h, w, x0, y0); s1_load(b, tb, h, w, x0, y0);
    __syncthreads();
    int x = x0 + threadIdx.x, y = y0 + threadIdx.y;
    if (x >= w || y >= h) return;
    float sa = 0, sb = 0;
    for (int dy = 0; dy < 9; ++dy)
        for (int dx = 0; dx < 9; ++dx) {
            int j = (threadIdx.y + dy) * S1TW + threadIdx.x + dx;
            sa += ta[j]; sb += tb[j];
        }
    float q = (sa / 81.0f) * g[y * w + x] + sb / 81.0f;
    float cv = c[y * w + x];
    out[y * w + x] = fabsf(q - cv) > thr[0] ? cv : q;
}

// Separable 9-tap horizontal and vertical sums for both chroma planes.
template<bool Moments>
__global__ void s1_separable(const float* guide,const float* c0,const float* c1,const float* params,
                             const float* a,const float* b,float* out0,float* out1,int h,int w) {
    constexpr int channels=Moments?6:4, horizontalSize=S1TH*S1BX;
    __shared__ float tiles[Moments?3:4][S1TH*S1TW];
    __shared__ float horizontal[channels][horizontalSize];
    const int x0=blockIdx.x*S1BX,y0=blockIdx.y*S1BY;
    const int tid=threadIdx.y*S1BX+threadIdx.x;
    const int n=h*w;
    if constexpr(Moments) {
        s1_load(guide,tiles[0],h,w,x0,y0);
        s1_load(c0,tiles[1],h,w,x0,y0);
        s1_load(c1,tiles[2],h,w,x0,y0);
    } else {
        s1_load(a,tiles[0],h,w,x0,y0);
        s1_load(b,tiles[1],h,w,x0,y0);
        s1_load(a+n,tiles[2],h,w,x0,y0);
        s1_load(b+n,tiles[3],h,w,x0,y0);
    }
    __syncthreads();
    for(int j=tid;j<horizontalSize;j+=S1BX*S1BY) {
        const int base=j/S1BX*S1TW+j%S1BX;
        float sum[channels]={};
        #pragma unroll
        for(int dx=0;dx<9;++dx) {
            const int k=base+dx;
            const float g=tiles[0][k],u=tiles[1][k],v=tiles[2][k];
            sum[0]+=g;
            sum[1]+=u;
            sum[2]+=v;
            if constexpr(Moments) {
                sum[3]+=g*g;
                sum[4]+=g*u;
                sum[5]+=g*v;
            } else {
                sum[3]+=tiles[3][k];
            }
        }
        #pragma unroll
        for(int ch=0;ch<channels;++ch) horizontal[ch][j]=sum[ch];
    }
    __syncthreads();
    const int x=x0+threadIdx.x,y=y0+threadIdx.y;
    if(x>=w||y>=h) return;
    float mean[channels];
    #pragma unroll
    for(int ch=0;ch<channels;++ch) {
        float total=0;
        #pragma unroll
        for(int dy=0;dy<9;++dy) total+=horizontal[ch][tid+dy*S1BX];
        mean[ch]=total/81.f;
    }
    const int i=y*w+x;
    if constexpr(Moments) {
        const float var=mean[3]-mean[0]*mean[0];
        const float slope0=(mean[4]-mean[0]*mean[1])/fmaxf(var+params[0],1e-30f);
        const float slope1=(mean[5]-mean[0]*mean[2])/fmaxf(var+params[1],1e-30f);
        out0[i]=slope0;
        out0[i+n]=slope1;
        out1[i]=mean[1]-slope0*mean[0];
        out1[i+n]=mean[2]-slope1*mean[0];
    } else {
        const float g=guide[i],cv0=c0[i],cv1=c1[i];
        const float q0=mean[0]*g+mean[1],q1=mean[2]*g+mean[3];
        out0[i]=fabsf(q0-cv0)>params[0]?cv0:q0;
        out1[i]=fabsf(q1-cv1)>params[1]?cv1:q1;
    }
}

EXPORT int dl_coarse_gather(const float *grid, float *out, int h, int w, int oy, int ox, int ny, int nx,
                            int hc, int wc, int left, int device, void *stream) {
    cudaError_t status = cudaSuccess; // Native: preserve the caller-owned NVEnc CUDA context.
    if (status != cudaSuccess) return (int)status;
    coarse_gather<<<(2 * hc * wc + 255) / 256, 256, 0, (cudaStream_t)stream>>>(grid, out, h, w, oy, ox, ny, nx, hc, wc, left);
    return (int)cudaGetLastError();
}
EXPORT int dl_s1_guided(const float *g, const float *c, const float *eps, const float *thr, float *a, float *b,
                        float *out, int h, int w, int device, void *stream) {
    cudaError_t status = cudaSuccess; // Native: preserve the caller-owned NVEnc CUDA context.
    if (status != cudaSuccess) return (int)status;
    dim3 block(S1BX, S1BY), grid((w + S1BX - 1) / S1BX, (h + S1BY - 1) / S1BY);
    s1_ab<<<grid, block, 0, (cudaStream_t)stream>>>(g, c, eps, a, b, h, w);
    s1_q<<<grid, block, 0, (cudaStream_t)stream>>>(a, b, g, c, thr, out, h, w);
    return (int)cudaGetLastError();
}

#include "mcw_j4_kernels.cuh"
