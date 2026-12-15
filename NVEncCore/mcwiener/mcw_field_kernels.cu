// Experimental MCWiener deg0/P2 FP64 IRLS: direct neighbors, original Torch median.
// No fast math, preserve sqrt/divide/square Tukey expression. Reduction order
// differs from Torch einsum and requires explicit candidate/output validation.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cmath>
#ifdef _WIN32
#define DL_EXPORT __declspec(dllexport)
#else
#define DL_EXPORT __attribute__((visibility("default")))
#endif

template<bool Algebra>
__global__ void field_constant(const double* Y,const double* W,const double* S,
 const double* M,const double* G,const double* init,const bool* finite,double* out,const double* inverse,
 int B,int P,int ny,int nx,int r,int iters,double prior,double c) {
 const int center=blockIdx.x, N=ny*nx,b=center/N,pos=center%N,y=pos/nx,x=pos%nx;
 const int side=2*r+1,K=side*side;
 __shared__ double vals[4][128];
 __shared__ double bx,by; __shared__ bool good;
 if(threadIdx.x==0){bx=init[center*2];by=init[center*2+1];good=false;}
 __syncthreads();
 const double rootm=sqrt(M[b]);
 for(int it=0;it<iters;++it){
  double sw=0,sx=0,sy=0,sbase=0;
  for(int j=threadIdx.x;j<K;j+=blockDim.x){
   int yy=y+j/side-r,xx=x+j%side-r;
   bool inside=yy>=0&&yy<ny&&xx>=0&&xx<nx;
   int idx=b*N+yy*nx+xx;
   double v0=inside?Y[(b*P)*N+yy*nx+xx]:0;
   double v1=inside?Y[(b*P+1)*N+yy*nx+xx]:0;
   double base=(inside?W[idx]:0)*G[j];
   double sigma=inside?S[idx]:1;
   double dx=v0-bx,dy=v1-by;
   double norm=dx*dx+dy*dy;
   double squared;
   if constexpr(Algebra){
    double inv=inside?inverse[idx]:1.0/((c*rootm)*(c*rootm));
    // Exceptional reciprocal underflow/overflow or nonfinite residuals retain
    // the original sqrt/divide/square behavior. No epsilon/floor is introduced.
    if(isfinite(inv)&&inv>0.0&&isfinite(norm))squared=(norm<0.0?0.0:norm)*inv;
    else {double z=sqrt((norm<0.0?0.0:norm))/(c*sigma*rootm);squared=z*z;}
   }else{double z=sqrt((norm<0.0?0.0:norm))/(c*sigma*rootm);squared=z*z;}
   double q=1.0-squared; q=q<0.0?0.0:q; double wt=base*(q*q);
   sw+=wt;sx+=wt*v0;sy+=wt*v1;sbase+=base;
  }
  vals[0][threadIdx.x]=sw;vals[1][threadIdx.x]=sx;vals[2][threadIdx.x]=sy;vals[3][threadIdx.x]=sbase;
  __syncthreads();
  for(int d=64;d;d/=2){if(threadIdx.x<d){for(int q=0;q<4;++q)vals[q][threadIdx.x]+=vals[q][threadIdx.x+d];}__syncthreads();}
  if(threadIdx.x==0){double a=vals[0][0]+vals[3][0]*prior;good=a>1e-12;
   if(good&&finite[center]){bx=vals[1][0]/a;by=vals[2][0]/a;}}
  __syncthreads();
 }
 if(threadIdx.x==0){out[(b*P)*N+pos]=good&&finite[center]?bx:Y[(b*P)*N+pos];out[(b*P+1)*N+pos]=good&&finite[center]?by:Y[(b*P+1)*N+pos];}
}
extern "C" DL_EXPORT int dl_mcw_field_constant(const double* Y,const double* W,const double* S,
 const double* M,const double* G,const double* init,const bool* finite,double* out,const double* inverse,
 int B,int P,int ny,int nx,int r,int iters,int algebra,double prior,double c,void* stream){
 if(algebra)field_constant<true><<<B*ny*nx,128,0,(cudaStream_t)stream>>>(Y,W,S,M,G,init,finite,out,inverse,B,P,ny,nx,r,iters,prior,c);
 else field_constant<false><<<B*ny*nx,128,0,(cudaStream_t)stream>>>(Y,W,S,M,G,init,finite,out,inverse,B,P,ny,nx,r,iters,prior,c);
 return (int)cudaGetLastError();
}

// ---------------------------------------------------------------------------
// tiled_fp32 backend. One launch per radius covers all pairs (grid z) and all IRLS iterations. A block
// loads its (B+2r)^2 neighbour tile (FP32 values) into shared memory once; one warp owns one centre at a time.
// The median initializer is the exact lower median by bisection on order-preserving float keys. Build uses --fmad=false.
__device__ __forceinline__ unsigned dl_f2key(float f){if(f==0.f)return 0x80000000u;unsigned u=__float_as_uint(f);return u^((u>>31)?0xFFFFFFFFu:0x80000000u);}
__device__ __forceinline__ float dl_key2f(unsigned k){unsigned u=k^((k>>31)?0x80000000u:0xFFFFFFFFu);return __uint_as_float(u);}

// (float)(w*g) with the FP64 multiply and the double->float rounding (RNE) done as 1 DMUL + integer ops: the FP64 pipe is
// 1/64 rate on this GPU and the generic conversion is a second FP64-pipe op per neighbour. Out-of-range results take the generic path.
__device__ __forceinline__ float dl_base_f(double w,double g){
 const double d=__dmul_rn(w,g);
 const unsigned long long u=(unsigned long long)__double_as_longlong(d);
 const unsigned hi=(unsigned)(u>>32),lo=(unsigned)u,e=(hi>>20)&0x7FFu;
 if(e==0u&&(((hi&0xFFFFFu)|lo)==0u))return __uint_as_float(hi&0x80000000u);
 if(e-897u>253u)return (float)d;
 const unsigned m=((hi&0xFFFFFu)<<3)|(lo>>29),rem=lo&0x1FFFFFFFu;
 unsigned f=(hi&0x80000000u)|((e-896u)<<23)|m;
 if(rem>0x10000000u||(rem==0x10000000u&&(m&1u)))++f;
 return __uint_as_float(f);
}

// Phase 0: median + IRLS fused. Phase 1: median only -> medbuf (bx,by,fin). Phase 2: IRLS from medbuf (radius 24, where
// the per-lane key array and the hoisted base array do not fit one register allocation).
// F32 (field_backend "tiled_fp32", FP32-rounding class): the neighbour weight base is float(W)*float(G) as one FP32 multiply
// (W held as float in shared memory, G32 = float Gaussian table); no FP64 arithmetic in the centre loop. F32=false is the
// unchanged tiled_fp32_exact kernel ((float)(W*G) rounded from the FP64 product).
template<int Phase,bool Hoist,int R,int BX,int BY,int NW,bool F32=false,bool RS=false>
__global__ void __launch_bounds__(NW*32,1) field_tiled(const double* Y,const double* W,const double* S,
 const double* M,const double* G,const double* inverse,double* out,float4* medbuf,int ny,int nx,int iters,double prior,double c,const float* G32=nullptr){
 constexpr int TW=BX+2*R,TH=BY+2*R,T=TW*TH,side=2*R+1,K=side*side,KPL=(K+31)/32,BPL=(K+127)/128;
 // CUB BlockRadixSort layout of the current median kernel (threads x items per thread)
 constexpr int CT=R>=6?128:(R==3?64:32),CI=R==24?20:(R==12?5:(R==6?2:1));
 extern __shared__ __align__(16) unsigned char smem_raw[];
 // F32: one float4 (v0,v1,inverse scale,float(W)) per neighbour tile position, so the IRLS reads a neighbour with one LDS.128.
 double* sW=(double*)smem_raw; float4* sp=(float4*)smem_raw;
 float* sv0=(float*)(smem_raw+size_t(T)*sizeof(double)); float* sv1=sv0+T; float* sinv=sv1+T;
 unsigned char* sok=F32?(unsigned char*)(sp+T):(unsigned char*)(sinv+T);
 // RS (median_select "radix"): 256-bin histogram per warp after the tile arrays (16-byte aligned).
 unsigned* hist=(unsigned*)(smem_raw+((size_t(T)*(F32?sizeof(float4)+1:sizeof(double)+3*sizeof(float)+1)+15)&~size_t(15)))+(threadIdx.x>>5)*256;
 auto ld0=[&](int e)->float{if constexpr(F32)return sp[e].x;else return sv0[e];};
 auto ld1=[&](int e)->float{if constexpr(F32)return sp[e].y;else return sv1[e];};
 const int b=blockIdx.z,N=ny*nx,x0=blockIdx.x*BX,y0=blockIdx.y*BY;
 const double rootm=sqrt(M[b]);
 const float outside_inv=(float)(1.0/((c*rootm)*(c*rootm)));
 for(int e=threadIdx.x;e<T;e+=NW*32){
  const int yy=y0+e/TW-R,xx=x0+e%TW-R;
  if(yy>=0&&yy<ny&&xx>=0&&xx<nx){
   const int p=yy*nx+xx;
   const double w=W[b*N+p];
   if constexpr(F32)sp[e]=make_float4((float)Y[(b*2)*N+p],(float)Y[(b*2+1)*N+p],(float)inverse[b*N+p],(float)w);
   else{sv0[e]=(float)Y[(b*2)*N+p];sv1[e]=(float)Y[(b*2+1)*N+p];sW[e]=w;sinv[e]=(float)inverse[b*N+p];}
   sok[e]=w>0.0;
  }else{
   if constexpr(F32)sp[e]=make_float4(0.f,0.f,outside_inv,0.f);
   else{sv0[e]=0.f;sv1[e]=0.f;sW[e]=0.0;sinv[e]=outside_inv;}
   sok[e]=0;
  }
 }
 __syncthreads();
 const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
 for(int ci=warp;ci<BX*BY;ci+=NW){
  const int cy=ci/BX,cx=ci%BX,y=y0+cy,x=x0+cx;
  if(y>=ny||x>=nx)continue;
  const int pos=y*nx+x,c0=cy*TW+cx; // smem index of neighbour j: c0 + j + (j/side)*(TW-side)
  float bx=0.f,by=0.f;bool fin=true;
  if constexpr(Phase==2){const float4 mv=medbuf[b*N+pos];bx=mv.x;by=mv.y;fin=mv.z>0.5f;}
  if constexpr(Phase!=2){
  // ---- exact lower median of valid (W>0) neighbours, per component
  unsigned key[KPL];int cnt=0;
  #pragma unroll
  for(int i=0;i<KPL;++i){
   const int j=lane+32*i;unsigned k=0xFFFFFFFFu;
   if(j<K){const int e=c0+j+(j/side)*(TW-side);if(sok[e]){k=dl_f2key(ld0(e));++cnt;}}
   key[i]=k;
  }
  cnt=__reduce_add_sync(0xFFFFFFFFu,cnt);
  fin=cnt>0;
  if(fin){
   const int kth=(cnt-1)/2;
   #pragma unroll
   for(int axis=0;axis<2;++axis){
    if(axis==1){
     #pragma unroll
     for(int i=0;i<KPL;++i){
      const int j=lane+32*i;
      if(key[i]!=0xFFFFFFFFu){const int e=c0+j+(j/side)*(TW-side);key[i]=dl_f2key(ld1(e));}
     }
    }
    unsigned lo=0xFFFFFFFFu,hi=0u;
    if constexpr(RS){ // kth smallest valid key by four 8-bit radix passes (same key the bisection returns)
     lo=0u;int rank=kth;
     #pragma unroll
     for(int pass=0;pass<4;++pass){
      const int shift=24-8*pass;
      #pragma unroll
      for(int q=0;q<8;++q)hist[lane+32*q]=0u;
      __syncwarp();
      #pragma unroll
      for(int i=0;i<KPL;++i){
       const unsigned k=key[i];
       bool take=k!=0xFFFFFFFFu;
       if(pass>0)take=take&&((k>>(shift+8))==(lo>>(shift+8)));
       if(take)atomicAdd(hist+((k>>shift)&255u),1u);
      }
      __syncwarp();
      unsigned b8[8],sum=0u;
      #pragma unroll
      for(int q=0;q<8;++q){b8[q]=hist[lane*8+q];sum+=b8[q];}
      unsigned incl=sum;
      #pragma unroll
      for(int d=1;d<32;d<<=1){const unsigned v=__shfl_up_sync(0xFFFFFFFFu,incl,d);if(lane>=d)incl+=v;}
      const unsigned owner=__ffs(__ballot_sync(0xFFFFFFFFu,incl>(unsigned)rank))-1u;
      unsigned digit=0u,before=0u;
      if(lane==owner){
       unsigned run=incl-sum;
       #pragma unroll
       for(int q=0;q<8;++q){if(run+b8[q]<=(unsigned)rank)run+=b8[q];else{digit=owner*8u+q;before=run;break;}}
      }
      digit=__shfl_sync(0xFFFFFFFFu,digit,owner);before=__shfl_sync(0xFFFFFFFFu,before,owner);
      lo|=digit<<shift;rank-=(int)before;
      __syncwarp();
     }
    }else{
    #pragma unroll
    for(int i=0;i<KPL;++i)if(key[i]!=0xFFFFFFFFu){lo=min(lo,key[i]);hi=max(hi,key[i]);}
    lo=__reduce_min_sync(0xFFFFFFFFu,lo);hi=__reduce_max_sync(0xFFFFFFFFu,hi);
    while(lo<hi){
     const unsigned mid=lo+((hi-lo)>>1);int cc=0;
     #pragma unroll
     for(int i=0;i<KPL;++i)cc+=key[i]<=mid;
     cc=__reduce_add_sync(0xFFFFFFFFu,cc);
     if(cc>kth)hi=mid;else lo=mid+1;
    }
    }
    float med=dl_key2f(lo);
    if(lo==0x80000000u){ // zero class: reproduce the sign CUB's stable (thread,item)-ordered sort leaves at this rank
     int below=0;
     #pragma unroll
     for(int i=0;i<KPL;++i)below+=key[i]<0x80000000u;
     below=__reduce_add_sync(0xFFFFFFFFu,below);
     const int g=kth-below;
     int plo=0,phi=CT*CI-1;
     while(plo<phi){
      const int mid=(plo+phi)>>1;int cc=0;
      #pragma unroll
      for(int i=0;i<KPL;++i){const int j=lane+32*i;cc+=(key[i]==0x80000000u)&&((j%CT)*CI+j/CT<=mid);}
      cc=__reduce_add_sync(0xFFFFFFFFu,cc);
      if(cc>g)phi=mid;else plo=mid+1;
     }
     const int j2=plo/CI+(plo%CI)*CT;
     const int e2=c0+j2+(j2/side)*(TW-side);
     med=axis==0?ld0(e2):ld1(e2);
    }
    if(axis==0)bx=med;else by=med;
   }
  }
  }
  if constexpr(Phase==1){if(lane==0)medbuf[b*N+pos]=make_float4(bx,by,fin?1.f:0.f,0.f);continue;}
  // ---- IRLS, identical FP32 expressions and summation structure to field_constant_float.
  // base=(float)(W*G) and its sum do not change between iterations, so they are computed once per centre
  // (same values, same summation order as the streamed kernel recomputes every iteration).
  bool good=false;
  if(fin){
   float base[Hoist?4:1][Hoist?BPL:1];float tb=0.f;
   if constexpr(Hoist){
    float sb[4]={0.f,0.f,0.f,0.f};
    #pragma unroll
    for(int i=0;i<BPL;++i){
     #pragma unroll
     for(int s=0;s<4;++s){
      const int j=lane+32*s+128*i;float bv=0.f;
      if(j<K){const int e=c0+j+(j/side)*(TW-side);if constexpr(F32)bv=sp[e].w*__ldg(G32+j);else bv=dl_base_f(sW[e],__ldg(G+j));sb[s]+=bv;}
      base[s][i]=bv;
     }
    }
    float a=(sb[0]+sb[2])+(sb[1]+sb[3]);
    #pragma unroll
    for(int d=16;d;d>>=1)a+=__shfl_down_sync(0xFFFFFFFFu,a,d);
    tb=__shfl_sync(0xFFFFFFFFu,a,0);
   }
   for(int it=0;it<iters;++it){ // iters<0 (parity tests only): median initializer alone
    float sw[4]={0.f,0.f,0.f,0.f},sx[4]={0.f,0.f,0.f,0.f},sy[4]={0.f,0.f,0.f,0.f},sb[4]={0.f,0.f,0.f,0.f};
    auto eval=[&](const int s,const int i){
      const int j=lane+32*s+128*i;
      if(j<K){
       const int jy=j/side,e=c0+j+jy*(TW-side);
       if constexpr(F32){
        // FP32 class: inverse scale finite and > 0 inside the numerical-domain gate, so no FP64 fallback; contracted FMAs.
        const float4 p=sp[e];
        const float dx=p.x-bx,dy=p.y-by;
        const float squared=__fmaf_rn(dy,dy,dx*dx)*p.z;
        float bs;
        if constexpr(Hoist)bs=base[s][i];else{bs=p.w*__ldg(G32+j);sb[s]+=bs;}
        const float q=fmaxf(1.0f-squared,0.0f);const float wt=bs*(q*q);
        sw[s]+=wt;sx[s]=__fmaf_rn(wt,p.x,sx[s]);sy[s]=__fmaf_rn(wt,p.y,sy[s]);
       }else{
       const float v0=sv0[e],v1=sv1[e];
       const float inv=sinv[e];
       const float dx=v0-bx,dy=v1-by;
       const float norm=dx*dx+dy*dy;
       float squared;
       if(isfinite(inv)&&inv>0.0f&&isfinite(norm))squared=(norm<0.0f?0.0f:norm)*inv;
       else{
        const int yy=y+jy-R,xx=x+(j-jy*side)-R;
        const double sigma=(yy>=0&&yy<ny&&xx>=0&&xx<nx)?S[b*N+yy*nx+xx]:1.0;
        const double z=sqrt((norm<0.0?0.0:norm))/(c*sigma*rootm);squared=z*z;
       }
       float bs;
       if constexpr(Hoist)bs=base[s][i];else{bs=dl_base_f(sW[e],__ldg(G+j));sb[s]+=bs;}
       float q=1.0f-squared;q=q<0.0f?0.0f:q;const float wt=bs*(q*q);
       sw[s]+=wt;sx[s]+=wt*v0;sy[s]+=wt*v1;
       }
      }
    };
    if constexpr(Hoist){ // base array in registers: fully unrolled, s-major
     #pragma unroll
     for(int s=0;s<4;++s){
      #pragma unroll
      for(int i=0;i<BPL;++i)eval(s,i);
     }
    }else{ // rolled i loop, four independent partial sums per lane (register pressure at radius 24)
     #pragma unroll 1
     for(int i=0;i<BPL;++i){
      #pragma unroll
      for(int s=0;s<4;++s)eval(s,i);
     }
    }
    float tot[4];
    #pragma unroll
    for(int q=0;q<(Hoist?3:4);++q){
     const float* part=q==0?sw:(q==1?sx:(q==2?sy:sb));
     float a=(part[0]+part[2])+(part[1]+part[3]);
     #pragma unroll
     for(int d=16;d;d>>=1)a+=__shfl_down_sync(0xFFFFFFFFu,a,d);
     tot[q]=__shfl_sync(0xFFFFFFFFu,a,0);
    }
    const float a=tot[0]+(Hoist?tb:tot[3])*(float)prior;
    good=a>1e-12;
    if(good){bx=tot[1]/a;by=tot[2]/a;}
   }
  }
  if(iters<0)good=true;
  if(lane==0){
   const bool ok=good&&fin;
   out[(b*2)*N+pos]=ok?(double)bx:Y[(b*2)*N+pos];
   out[(b*2+1)*N+pos]=ok?(double)by:Y[(b*2+1)*N+pos];
  }
 }
}

template<int Phase,bool Hoist,int R,int BX,int BY,int NW,bool F32=false,bool RS=false>
static int launch_one(const double* Y,const double* W,const double* S,const double* M,const double* G,const double* inverse,
 double* out,float4* medbuf,int B,int ny,int nx,int iters,double prior,double c,cudaStream_t stream,const float* G32=nullptr){
 constexpr int T=(BX+2*R)*(BY+2*R);
 size_t smem=F32?size_t(T)*(sizeof(float4)+1):size_t(T)*(sizeof(double)+3*sizeof(float)+1);
 if(RS)smem=((smem+15)&~size_t(15))+size_t(NW)*256*sizeof(unsigned);
 static bool configured=false;
 if(!configured){
  cudaError_t e=cudaFuncSetAttribute(field_tiled<Phase,Hoist,R,BX,BY,NW,F32,RS>,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)smem);
  if(e!=cudaSuccess)return (int)e;
  configured=true;
 }
 dim3 grid((nx+BX-1)/BX,(ny+BY-1)/BY,B); field_tiled<Phase,Hoist,R,BX,BY,NW,F32,RS><<<grid,NW*32,smem,stream>>>(Y,W,S,M,G,inverse,out,medbuf,ny,nx,iters,prior,c,G32);
 return (int)cudaGetLastError();
}

template<bool Hoist,int R,int BX,int BY,int NW,bool F32=false>
static int launch_tiled(const double* Y,const double* W,const double* S,const double* M,const double* G,const double* inverse,
 double* out,float4* medbuf,int B,int ny,int nx,int iters,double prior,double c,cudaStream_t stream,const float* G32=nullptr){
 return launch_one<0,Hoist,R,BX,BY,NW,F32>(Y,W,S,M,G,inverse,out,medbuf,B,ny,nx,iters,prior,c,stream,G32);
}

// field_backend "tiled_fp32": same kernels with the FP32 weight base float(W)*float(G32) (G32 = float Gaussian table). Additive export.
extern "C" DL_EXPORT int dl_mcw_field_tiled_f32(const double* Y,const double* W,const double* S,const double* M,const float* G32,
 const double* inverse,double* out,void* medbuf_,int B,int ny,int nx,int r,int iters,double prior,double c,void* stream){
 if(B<1||ny<1||nx<1||iters==0||B>65535)return int(cudaErrorInvalidValue);
 cudaStream_t s=(cudaStream_t)stream;float4* medbuf=(float4*)medbuf_;
 switch(r){
  case 24:{
   if(!medbuf)return int(cudaErrorInvalidValue);
   int e=launch_one<1,false,24,8,8,16,true>(Y,W,S,M,nullptr,inverse,out,medbuf,B,ny,nx,iters,prior,c,s,G32);
   if(e)return e;
   return launch_one<2,false,24,8,12,24,true>(Y,W,S,M,nullptr,inverse,out,medbuf,B,ny,nx,iters,prior,c,s,G32);
  }
  case 12:return launch_tiled<true,12,16,16,8,true>(Y,W,S,M,nullptr,inverse,out,medbuf,B,ny,nx,iters,prior,c,s,G32);
  case 6:return launch_tiled<true,6,16,16,8,true>(Y,W,S,M,nullptr,inverse,out,medbuf,B,ny,nx,iters,prior,c,s,G32);
  case 3:return launch_tiled<true,3,16,16,8,true>(Y,W,S,M,nullptr,inverse,out,medbuf,B,ny,nx,iters,prior,c,s,G32);
  case 2:return launch_tiled<true,2,16,16,8,true>(Y,W,S,M,nullptr,inverse,out,medbuf,B,ny,nx,iters,prior,c,s,G32);
  case 1:return launch_tiled<true,1,16,16,8,true>(Y,W,S,M,nullptr,inverse,out,medbuf,B,ny,nx,iters,prior,c,s,G32);
  default:return int(cudaErrorInvalidValue);
 }
}

// field_backend "tiled_fp32" with median_select "radix": radius 24 median initializer by shared-memory radix select
// (bit-identical to dl_mcw_field_tiled_f32); every other radius forwards unchanged. Additive export.
extern "C" DL_EXPORT int dl_mcw_field_tiled_f32_rs(const double* Y,const double* W,const double* S,const double* M,const float* G32,
 const double* inverse,double* out,void* medbuf_,int B,int ny,int nx,int r,int iters,double prior,double c,void* stream){
 if(r!=24)return dl_mcw_field_tiled_f32(Y,W,S,M,G32,inverse,out,medbuf_,B,ny,nx,r,iters,prior,c,stream);
 if(B<1||ny<1||nx<1||iters==0||B>65535||!medbuf_)return int(cudaErrorInvalidValue);
 cudaStream_t s=(cudaStream_t)stream;float4* medbuf=(float4*)medbuf_;
 int e=launch_one<1,false,24,8,8,16,true,true>(Y,W,S,M,nullptr,inverse,out,medbuf,B,ny,nx,iters,prior,c,s,G32);
 if(e)return e;
 return launch_one<2,false,24,8,12,24,true>(Y,W,S,M,nullptr,inverse,out,medbuf,B,ny,nx,iters,prior,c,s,G32);
}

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

extern "C" DL_EXPORT int dl_mcw_scale_z2(const double* Y,const double* W,const double* S,double* z2,int B,int ny,int nx,void* stream){
 if(B<1||ny<1||nx<1||B>65535)return int(cudaErrorInvalidValue);
 dim3 blk(16,16),grid((nx+15)/16,(ny+15)/16,B);
 scale_z2_kernel<false><<<grid,blk,0,(cudaStream_t)stream>>>(Y,W,S,z2,ny,nx);
 return int(cudaGetLastError());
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
