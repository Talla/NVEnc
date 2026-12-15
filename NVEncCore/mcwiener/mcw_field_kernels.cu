// MCWiener box-mode fit kernels: tile scale (z2), exact row lower-median and FP32 box-filtered IRLS.
// No fast math, preserve sqrt/divide/square Tukey expression.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cmath>
#ifdef _WIN32
#define DL_EXPORT __declspec(dllexport)
#else
#define DL_EXPORT __attribute__((visibility("default")))
#endif

// Per-tile squared residual to the 5x5 lower median (field.scale_ratio, M=None, P=2), FP64, no contraction.
// NaN where the tile is invalid or z2 is not finite; the caller takes the nanmedian per pair exactly as Torch does.
// Bitonic compare/exchange network for 25 finite values and seven +inf pads.
__device__ double median25_network(const double* values) {
    double tmp[32];
    #pragma unroll
    for(int i=0;i<32;++i) tmp[i]=i<25?values[i]:CUDART_INF;
    #pragma unroll
    for(int width=2;width<=32;width*=2) {
        #pragma unroll
        for(int step=width/2;step>0;step/=2) {
            #pragma unroll
            for(int i=0;i<32;++i) {
                const int other=i^step;
                if(other>i) {
                    const double a=tmp[i],b=tmp[other];
                    const bool swap=(i&width)?a<b:a>b;
                    tmp[i]=swap?b:a;
                    tmp[other]=swap?a:b;
                }
            }
        }
    }
    return tmp[12];
}
template<bool UseNetwork=false>
__global__ void scale_z2_kernel(const double* Y,const double* W,const double* S,double* z2,int ny,int nx){
 const int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,b=blockIdx.z;
 if(x>=nx||y>=ny)return;
 const int N=ny*nx,pos=y*nx+x;
 double v0[25],v1[25];int n=0;
  bool finite=true;
 for(int dy=-2;dy<=2;++dy)for(int dx=-2;dx<=2;++dx){
  const int yy=y+dy,xx=x+dx;
  if(yy>=0&&yy<ny&&xx>=0&&xx<nx&&W[b*N+yy*nx+xx]>0.0){v0[n]=Y[(b*2)*N+yy*nx+xx];v1[n]=Y[(b*2+1)*N+yy*nx+xx];if constexpr(UseNetwork) finite &= isfinite(v0[n])&&isfinite(v1[n])&&isfinite(W[b*N+yy*nx+xx]);++n;}
 }
 double res=CUDART_NAN;
 if(W[b*N+pos]>0.0&&n>0){
  const int k=(n-1)/2;double med[2];
  for(int a=0;a<2;++a){
   const double* v=a?v1:v0;med[a]=0.0;
    if constexpr(UseNetwork) {
     if(n==25&&finite){med[a]=median25_network(v);continue;}
    }
   for(int i=0;i<n;++i){int l=0,le=0;for(int j=0;j<n;++j){l+=v[j]<v[i];le+=v[j]<=v[i];}if(l<=k&&k<le){med[a]=v[i];break;}}
  }
  const double r0=__dsub_rn(Y[(b*2)*N+pos],med[0]),r1=__dsub_rn(Y[(b*2+1)*N+pos],med[1]);
  const double sg=S[b*N+pos];
  res=__ddiv_rn(__dadd_rn(__dmul_rn(r0,r0),__dmul_rn(r1,r1)),__dmul_rn(sg,sg));
  if(!isfinite(res))res=CUDART_NAN;
 }
 z2[b*N+pos]=res;
}

static void launch_box_scale_z2(const double* Y,const double* W,const double* S,
                                double* z2,int B,int ny,int nx,cudaStream_t stream) {
    const dim3 block(16,8),grid((nx+15)/16,(ny+7)/8,B);
    scale_z2_kernel<true><<<grid,block,0,stream>>>(Y,W,S,z2,ny,nx);
}

// ---------------------------------------------------------------------------
// Exact FP64 row lower-median (robust stage 2). Matches torch.median(dim) (nanmode 0: any NaN -> NaN) and
// torch.nanmedian(dim) (nanmode 1: NaN ignored, all-NaN -> NaN) on CUDA: element k=(n_valid-1)/2 of the ascending order,
// ordering by the monotone 64-bit key in which -0 < +0 (as torch's radixSelect). Radix select, 8 passes of 8 bits, one block per row.
__device__ __forceinline__ unsigned long long dl_d2key(double d){const unsigned long long u=(unsigned long long)__double_as_longlong(d);return (u>>63)?~u:(u|0x8000000000000000ULL);}
__device__ __forceinline__ double dl_key2d(unsigned long long k){const unsigned long long u=(k>>63)?(k&0x7FFFFFFFFFFFFFFFULL):~k;return __longlong_as_double((long long)u);}

__global__ void row_median_kernel(const double* x,double* out,int n,long long rs,long long cs,int nanmode){
 __shared__ unsigned hist[256];__shared__ unsigned long long prefix;__shared__ int nnan,kk;
 const double* row=x+blockIdx.x*rs;
 if(threadIdx.x==0){nnan=0;prefix=0;}
 __syncthreads();
 int ln=0;
 for(int i=threadIdx.x;i<n;i+=blockDim.x)ln+=isnan(row[i*cs]);
 if(ln)atomicAdd(&nnan,ln);
 __syncthreads();
 if(nnan>0&&nanmode==0||nnan==n){if(threadIdx.x==0)out[blockIdx.x]=CUDART_NAN;return;}
 if(threadIdx.x==0)kk=(n-nnan-1)/2;
 for(int pass=0;pass<8;++pass){
  const int shift=56-8*pass;
  for(int b=threadIdx.x;b<256;b+=blockDim.x)hist[b]=0;
  __syncthreads();
  const unsigned long long pre=prefix;
  for(int i=threadIdx.x;i<n;i+=blockDim.x){
   const double v=row[i*cs];
   if(isnan(v))continue;
   const unsigned long long k=dl_d2key(v);
   if(pass==0||(k>>(shift+8))==(pre>>(shift+8)))atomicAdd(&hist[(unsigned)((k>>shift)&255ULL)],1u);
  }
  __syncthreads();
  if(threadIdx.x==0){
   int k=kk;unsigned digit=255;
   for(unsigned b=0;b<256;++b){if(k<(int)hist[b]){digit=b;break;}k-=(int)hist[b];}
   kk=k;prefix|=((unsigned long long)digit)<<shift;
  }
  __syncthreads();
 }
 if(threadIdx.x==0)out[blockIdx.x]=dl_key2d(prefix);
}

extern "C" DL_EXPORT int dl_mcw_row_median(const double* x,double* out,int rows,int n,long long rs,long long cs,int nanmode,void* stream){
 if(rows<1||n<1||rows>65535)return int(cudaErrorInvalidValue);
 row_median_kernel<<<rows,512,0,(cudaStream_t)stream>>>(x,out,n,rs,cs,nanmode);
 return int(cudaGetLastError());
}

constexpr int medianChunkSize=2048;
struct BoxMedianState {
    unsigned long long prefix;
    int rank;
    int nanCount;
};
template<bool First>
__global__ void box_median_histogram(const double* x,int n,long long rs,long long cs,
                                     const BoxMedianState* state,unsigned* histograms,int* nanCounts,int shift) {
    __shared__ unsigned hist[256];
    __shared__ int nanCount;
    const int row=blockIdx.y,chunk=blockIdx.x,tid=threadIdx.x;
    const int slot=row*gridDim.x+chunk,start=chunk*medianChunkSize;
    const double* values=x+row*rs;
    hist[tid]=0;
    if(tid==0) nanCount=0;
    __syncthreads();
    int localNaNs=0;
    const int end=min(n,start+medianChunkSize);
    for(int i=start+tid;i<end;i+=256) {
        const double value=values[i*cs];
        if(isnan(value)) {
            if constexpr(First) ++localNaNs;
        } else {
            const auto key=dl_d2key(value);
            bool accept=true;
            if constexpr(!First) accept=(key>>(shift+8))==(state[row].prefix>>(shift+8));
            if(accept) {
                const unsigned digit=(key>>shift)&255;
                const unsigned group=__match_any_sync(__activemask(),digit);
                if((tid&31)==__ffs(group)-1) atomicAdd(&hist[digit],__popc(group));
            }
        }
    }
    if constexpr(First) if(localNaNs) atomicAdd(&nanCount,localNaNs);
    __syncthreads();
    histograms[slot*256+tid]=hist[tid];
    if constexpr(First) if(tid==0) nanCounts[slot]=nanCount;
}
__global__ void box_median_merge(const unsigned* histograms,const int* nanCounts,BoxMedianState* states,
                                 double* out,int n,int chunks,int pass,int nanmode) {
    __shared__ unsigned totals[256];
    const int row=blockIdx.x,digit=threadIdx.x,start=row*chunks;
    unsigned count=0;
    for(int j=0;j<chunks;++j) count+=histograms[(start+j)*256+digit];
    totals[digit]=count;
    __syncthreads();
    if(digit!=0) return;
    auto& state=states[row];
    if(pass==0) {
        int nanCount=0;
        for(int j=0;j<chunks;++j) nanCount+=nanCounts[start+j];
        state={0,(n-nanCount-1)/2,nanCount};
    }
    if((!nanmode&&state.nanCount)||state.nanCount==n) {
        if(pass==7) out[row]=CUDART_NAN;
        return;
    }
    int rank=state.rank;
    for(int j=0;j<256;++j) {
        if(rank<(int)totals[j]) {
            state.prefix|=(unsigned long long)j<<(56-8*pass);
            state.rank=rank;
            break;
        }
        rank-=totals[j];
    }
    if(pass==7) out[row]=dl_key2d(state.prefix);
}

// K8.4 opt-in box-filtered fits (FP32 envelope), global-translation initialisation: the residual field starts at 0.
// Per iteration: own-position Tukey weight (x tile confidence), zero-padded (2r+1)^2 box sums of w, w*v0, w*v1 as exact
// separable direct window sums (fixed order, no atomics), prev = num/den where den>1e-12; final zero-weight -> raw residual Y.
// Scratch: P3 (B,3,N) weights, H (B,3,N) row sums, prev (B,2,N) floats (zeroed here) = 8*B*N floats; good (B,N) bytes.
__global__ void boxfit_weights(const double* Y,const double* W,const double* inv,const float* prev,float* P3,int B,int N){
 for(long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;i<(long long)B*N;i+=(long long)gridDim.x*blockDim.x){
  const int b=(int)(i/N),pos=(int)(i%N);
  const float v0=(float)Y[(long long)b*2*N+pos],v1=(float)Y[((long long)b*2+1)*N+pos];
  const float p0=prev[(long long)b*2*N+pos],p1=prev[((long long)b*2+1)*N+pos];
  const float d0=v0-p0,d1=v1-p1;
  float q=1.0f-(d0*d0+d1*d1)*(float)inv[i];q=q<0.0f?0.0f:q;
  const float wt=(float)W[pos]*(q*q);
  P3[(long long)b*3*N+pos]=wt;P3[((long long)b*3+1)*N+pos]=wt*v0;P3[((long long)b*3+2)*N+pos]=wt*v1;
 }
}
__global__ void boxfit_rows(const float* P3,float* H,int B,int ny,int nx,int r){
 const int N=ny*nx;
 for(long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;i<(long long)B*3*N;i+=(long long)gridDim.x*blockDim.x){
  const int x=(int)(i%nx);const long long row=i-x;float s=0.f;
  const int lo=x-r<0?0:x-r,hi=x+r>=nx?nx-1:x+r;
  for(int xx=lo;xx<=hi;++xx)s+=P3[row+xx];
  H[i]=s;
 }
}
__global__ void boxfit_cols_update(const float* H,const double* Y,float* prev,unsigned char* good,double* out,int B,int ny,int nx,int r,int last){
 const int N=ny*nx;
 for(long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;i<(long long)B*N;i+=(long long)gridDim.x*blockDim.x){
  const int b=(int)(i/N),pos=(int)(i%N),y=pos/nx,x=pos%nx;
  const int lo=y-r<0?0:y-r,hi=y+r>=ny?ny-1:y+r;
  float d=0.f,n0=0.f,n1=0.f;
  const float* h=H+(long long)b*3*N;
  for(int yy=lo;yy<=hi;++yy){const int o=yy*nx+x;d+=h[o];n0+=h[N+o];n1+=h[2*N+o];}
  const bool g=d>1e-12f;
  float* p=prev+(long long)b*2*N;
  if(g){p[pos]=n0/d;p[N+pos]=n1/d;}
  if(last){
   good[i]=g;
   out[(long long)b*2*N+pos]=g?(double)p[pos]:Y[(long long)b*2*N+pos];
   out[((long long)b*2+1)*N+pos]=g?(double)p[N+pos]:Y[((long long)b*2+1)*N+pos];
  }
 }
}
extern "C" DL_EXPORT int dl_mcw_boxfit_f32(const double* Y,const double* W,const double* inv,double* out,float* scratch,unsigned char* good,
 int B,int ny,int nx,int r,int iters,void* stream){
 if(B<1||ny<1||nx<1||r<0||r>24||iters<1)return int(cudaErrorInvalidValue);
 cudaStream_t s=(cudaStream_t)stream;const long long N=(long long)ny*nx;
 float* P3=scratch;float* H=scratch+3*B*N;float* prev=scratch+6*B*N;
 if(cudaMemsetAsync(prev,0,sizeof(float)*2*B*N,s)!=cudaSuccess)return int(cudaGetLastError());
 const int T=256;
 const int g1=(int)((B*N+T-1)/T),g3=(int)((3*B*N+T-1)/T);
 for(int it=0;it<iters;++it){
  boxfit_weights<<<g1,T,0,s>>>(Y,W,inv,prev,P3,B,(int)N);
  boxfit_rows<<<g3,T,0,s>>>(P3,H,B,ny,nx,r);
  boxfit_cols_update<<<g1,T,0,s>>>(H,Y,prev,good,out,B,ny,nx,r,it==iters-1);
 }
 return int(cudaGetLastError());
}
