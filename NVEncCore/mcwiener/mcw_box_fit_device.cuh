// Device-side box-mode fit preparation (perf/mcwiener-box-device-fit, 2026-11-23).
// Included inside namespace mcw after Buf/Image. Replaces the host Huber global translation
// (same definition: lower median (n-1)/2, MAD scale max(1e-4,1.4826*MAD), weights min(1,1.345*s/max(|r|,1e-12)),
// 21 reweighting iterations and a denominator offset of 1e-9; sums use a fixed warp reduction).
static void box_row_median(ScratchPool& pool,cudaStream_t stream,const double* x,double* out,
                           int rows,int n,long long rs,long long cs,int nanmode) {
    if(n<=medianChunkSize) {
        ck((cudaError_t)dl_mcw_row_median(x,out,rows,n,rs,cs,nanmode,stream));
        return;
    }
    const int chunks=(n+medianChunkSize-1)/medianChunkSize;
    Buf<BoxMedianState> states(pool,rows);
    Buf<unsigned> histograms(pool,size_t(rows)*chunks*256);
    Buf<int> nanCounts(pool,size_t(rows)*chunks);
    const dim3 grid(chunks,rows);
    box_median_histogram<true><<<grid,256,0,stream>>>(x,n,rs,cs,states.p,histograms.p,nanCounts.p,56);
    box_median_merge<<<rows,256,0,stream>>>(histograms.p,nanCounts.p,states.p,out,n,chunks,0,nanmode);
    for(int pass=1;pass<8;++pass) {
        box_median_histogram<false><<<grid,256,0,stream>>>(x,n,rs,cs,states.p,histograms.p,nanCounts.p,56-8*pass);
        box_median_merge<<<rows,256,0,stream>>>(histograms.p,nanCounts.p,states.p,out,n,chunks,pass,nanmode);
    }
    ck(cudaGetLastError());
}
struct VecPtrs { const float* p[16]; };
struct IntList16 { int k[16]; };
constexpr int d4Count = 4;
constexpr int boxIterations = 3;

static bool mcwEnvOne(const char* name,bool fallback=false) {
    const char* value = std::getenv(name);
    return value ? std::strcmp(value, "1") == 0 : fallback;
}

static IntList16 fitTargets(const std::vector<int>& ks, bool box) {
    IntList16 targets{};
    int count = 0;
    for (int k = 0; k < int(ks.size()); ++k) {
        if (!box || std::abs(ks[k]) <= 2) targets.k[count++] = k;
    }
    return targets;
}

struct D4 {
    bool origin;
    __host__ __device__ int dof() const { return origin ? 6 : 4; }
    __host__ __device__ double rss(const double (&z)[d4Count]) const {
        const double u = (-2*z[0] - z[1] + z[2] + 2*z[3])/10;
        const double c = origin ? 0. : (z[0] + z[1] + z[2] + z[3])/4;
        const double a = z[0] - c + 2*u, b = z[1] - c + u;
        const double d = z[2] - c - u, e = z[3] - c - 2*u;
        return a*a + b*b + d*d + e*e;
    }
    __host__ __device__ double shrink(double s2, double ac, double floor, double tex) const {
        const double nu = dof();
        return fmax(1e-6, (nu*fmax(1e-6,s2) + 8*ac/fmax(floor,tex))/(nu+8));
    }
};

static VecPtrs fitVectors(const std::vector<Buf<float>>& v, IntList16 targets, int count) {
    VecPtrs vp{};
    for (int b = 0; b < count; ++b) vp.p[b] = v[targets.k[b]].p;
    return vp;
}
__global__ void huber_gather(VecPtrs vp,const int* sel,int S,int rows,double* y){
    long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(i>=static_cast<long long>(rows)*S)return;
    int series=int(i/S),s=int(i%S),k=series>>1,ax=series&1;y[i]=double(vp.p[k][2*sel[s]+ax]);
}
__global__ void huber_dev_init(const double* y,const double* med0,double* dev,int S,int rows){
    long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(i>=static_cast<long long>(rows)*S)return;
    dev[i]=fabs(y[i]-med0[i/S]);
}
__global__ void huber_step(const double* y,const double* mad,double* beta,int S){
    __shared__ double snum[8],sden[8];
    const int r=blockIdx.x,tid=threadIdx.x;
    const double* yy=y+(long long)r*S;
    const double b=beta[r];
    const double thresh=1.345*fmax(1e-4,1.4826*mad[r]);
    double num=0.0,den=0.0;
    for(int j=tid;j<S;j+=256){
        double yj=yy[j];
        double w=fmin(1.0,thresh/fmax(fabs(yj-b),1e-12));
        num+=w*yj;
        den+=w;
    }
    #pragma unroll
    for(int off=16;off>0;off>>=1){
        num+=__shfl_down_sync(0xffffffffu,num,off);
        den+=__shfl_down_sync(0xffffffffu,den,off);
    }
    int lane=tid&31,warp=tid>>5;
    if(lane==0){snum[warp]=num;sden[warp]=den;}
    __syncthreads();
    if(tid<32){
        double vn=tid<8?snum[tid]:0.0;
        double vd=tid<8?sden[tid]:0.0;
        #pragma unroll
        for(int off=4;off>0;off>>=1){
            vn+=__shfl_down_sync(0xffffffffu,vn,off);
            vd+=__shfl_down_sync(0xffffffffu,vd,off);
        }
        if(tid==0)beta[r]=vn/(vd+1e-9);
    }
}
__global__ void huber_partial(const double* y,const double* mad,const double* beta,
                              double2* partials,int S){
    __shared__ double snum[8],sden[8];
    const int r=blockIdx.y,tid=threadIdx.x;
    const int start=blockIdx.x*medianChunkSize,end=min(S,start+medianChunkSize);
    const double* yy=y+(long long)r*S;
    const double b=beta[r];
    const double thresh=1.345*fmax(1e-4,1.4826*mad[r]);
    double num=0.0,den=0.0;
    for(int j=start+tid;j<end;j+=256){
        double yj=yy[j];
        double w=fmin(1.0,thresh/fmax(fabs(yj-b),1e-12));
        num+=w*yj;
        den+=w;
    }
    #pragma unroll
    for(int off=16;off>0;off>>=1){
        num+=__shfl_down_sync(0xffffffffu,num,off);
        den+=__shfl_down_sync(0xffffffffu,den,off);
    }
    int lane=tid&31,warp=tid>>5;
    if(lane==0){snum[warp]=num;sden[warp]=den;}
    __syncthreads();
    if(tid<32){
        double vn=tid<8?snum[tid]:0.0;
        double vd=tid<8?sden[tid]:0.0;
        #pragma unroll
        for(int off=4;off>0;off>>=1){
            vn+=__shfl_down_sync(0xffffffffu,vn,off);
            vd+=__shfl_down_sync(0xffffffffu,vd,off);
        }
        if(tid==0)partials[r*gridDim.x+blockIdx.x]=make_double2(vn,vd);
    }
}
__global__ void huber_finalize(const double2* partials,double* beta,int chunks,int rows) {
    const int row=threadIdx.x;
    if(row>=rows) return;
    double num=0,den=0;
    for(int j=0;j<chunks;++j) {
        const double2 v=partials[row*chunks+j];
        num+=v.x;
        den+=v.y;
    }
    beta[row]=num/(den+1e-9);
}
static Buf<double> huber_translations_device(ScratchPool& pool,cudaStream_t stream,
        VecPtrs vp,int count,const int* selected,int size,bool parallel) {
    const int rows = 2*count;
    const size_t samples = size_t(rows)*size;
    Buf<double> y(pool,samples),dev(pool,samples),beta(pool,rows),mad(pool,rows);
    const int gridSize = int((samples+255)/256);
    huber_gather<<<gridSize,256,0,stream>>>(vp,selected,size,rows,y.p);
    if(parallel) box_row_median(pool,stream,y.p,beta.p,rows,size,size,1,1);
    else ck((cudaError_t)dl_mcw_row_median(y.p,beta.p,rows,size,size,1,1,stream));
    huber_dev_init<<<gridSize,256,0,stream>>>(y.p,beta.p,dev.p,size,rows);
    if(parallel) box_row_median(pool,stream,dev.p,mad.p,rows,size,size,1,1);
    else ck((cudaError_t)dl_mcw_row_median(dev.p,mad.p,rows,size,size,1,1,stream));
    if(parallel&&size>medianChunkSize) {
        const int chunks=(size+medianChunkSize-1)/medianChunkSize;
        const dim3 grid(chunks,rows);
        Buf<double2> partials(pool,size_t(rows)*chunks);
        for(int it=0;it<21;++it) {
            huber_partial<<<grid,256,0,stream>>>(y.p,mad.p,beta.p,partials.p,size);
            huber_finalize<<<1,32,0,stream>>>(partials.p,beta.p,chunks,rows);
        }
    } else {
        for(int it=0;it<21;++it) huber_step<<<rows,256,0,stream>>>(y.p,mad.p,beta.p,size);
    }
    return beta;
}

__global__ void box_inner_tex(const double* tex,int nx,int N,int h,int w,int oy,int ox,unsigned char* inner,double* inner_tex){
    int j=blockIdx.x*blockDim.x+threadIdx.x;if(j>=N)return;
    int x=(j%nx)*8-8-ox,y=(j/nx)*8-8-oy;
    unsigned char ok=(x>=32&&w-x>=32&&y>=32&&h-y>=32)?1:0;
    inner[j]=ok;
    const double nan=__longlong_as_double(0x7ff8000000000000LL);
    inner_tex[j]=ok?tex[j]:nan;
}
__global__ void box_select_sel(const double* tex,const unsigned char* inner,const double* tm_ptr,int N,unsigned char* selMask){
    int j=blockIdx.x*blockDim.x+threadIdx.x;if(j>=N)return;
    unsigned char ok=(inner[j]&&tex[j]>=*tm_ptr)?1:0;
    selMask[j]=ok;
}
__global__ void box_s2(VecPtrs vp,const double* g,int N,D4 fit,double* s2) {
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=N) return;
    double rss=0.;
    for(int ax=0;ax<2;++ax) {
        double z[d4Count];
        #pragma unroll
        for(int b=0;b<d4Count;++b) z[b]=double(vp.p[b][2*j+ax])-g[2*b+ax];
        rss+=fit.rss(z);
    }
    s2[j]=rss/fit.dof();
}
__global__ void box_mark(const double* tex,const double* s2,const unsigned char* sel,const unsigned char* inner,int N,double* ta,double* va,double* fa,double* fb){
    int j=blockIdx.x*blockDim.x+threadIdx.x;if(j>=N)return;const double nan=__longlong_as_double(0x7ff8000000000000LL);
    ta[j]=sel[j]?tex[j]:nan;va[j]=(sel[j]&&tex[j]>0)?s2[j]*tex[j]:nan;fa[j]=inner[j]?s2[j]:nan;fb[j]=inner[j]?fmax(1.,tex[j]):nan;
}
__global__ void box_prep(VecPtrs vp,int B,D4 fit,const double* g,const double* tex,const double* s2,const unsigned char* inner,int N,double ac,double floorv,double* dy,double* dw,double* ds,double* sharedW,int* flag){
    int j=blockIdx.x*blockDim.x+threadIdx.x;if(j>=N)return;
    double s2c=fit.shrink(s2[j],ac,floorv,tex[j]),sig=sqrt(s2c),wgt=inner[j]?1/s2c:0.;
    sharedW[j]=wgt;int bad=0;
    bad|=!(isfinite(wgt)&&(wgt==0||(wgt>=1e-12&&wgt<=1e6)));bad|=!(isfinite(sig)&&sig>=1e-3&&sig<=1e6);
    for(int b=0;b<B;++b){
        dw[b*(long long)N+j]=wgt;ds[b*(long long)N+j]=sig;
        for(int ax=0;ax<2;++ax){double y=double(vp.p[b][2*j+ax])-g[2*b+ax];dy[(b*2+ax)*(long long)N+j]=y;bad|=!(isfinite(y)&&fabs(y)<=1e6);}
    }
    if(bad)atomicOr(flag,1);
}
__global__ void box_m(const double* med,int B,double twoLog2,double* m,int* flag){
    int b=threadIdx.x;if(b>=B)return;double md=isfinite(med[b])?med[b]:1.;double v=fmax(.05,md/twoLog2);m[b]=v;
    if(!(isfinite(v)&&v>=.05&&v<=1e20))atomicOr(flag,1);
}
__global__ void box_inv(const double* ds,const double* m,int B,int N,double* inv){
    long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(i>=(long long)B*N)return;int b=int(i/N),j=int(i%N);
    double scale=(4.685*ds[b*(long long)N+j])*sqrt(m[b]);inv[i]=1/(scale*scale);
}
__global__ void box_cand(const double* out,const double* g,int B,int N,float* cand){
    long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(i>=(long long)B*N)return;int b=int(i/N),j=int(i%N);
    for(int ax=0;ax<2;++ax)cand[(long long)b*2*N+2*j+ax]=float(out[(b*2+ax)*(long long)N+j]+g[2*b+ax]);
}
// E layout: (pair * (R+1) + candidate) * N + tile. Slot zero is raw.
constexpr int fitRadii[] = {24,12,6,3,2,1};
constexpr int boxRadiusCount = 3;
static int boxRadius(int candidate) {
    static const int last = mcwEnvOne("MCW_BOX_LAST_R1",false) ? 1 : 2;
    const int radii[] = {24,6,last};
    return radii[candidate];
}
constexpr int fitRadiusCount = sizeof(fitRadii)/sizeof(fitRadii[0]);
struct CandPtrs {
    const float* p[fitRadiusCount];
    int count=fitRadiusCount;
};
__global__ void box_select(CandPtrs cp,VecPtrs vp,IntList16 targets,int B,int N,const float* E,const unsigned char* inner,double thr,unsigned char* choiceOut,int apply){
    long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(i>=(long long)B*N)return;int b=int(i/N),j=int(i%N),k=targets.k[b];
    float* vv=const_cast<float*>(vp.p[k]);
    float c0x=cp.p[0][(long long)b*2*N+2*j],c0y=cp.p[0][(long long)b*2*N+2*j+1];
    if(!inner[j]){if(choiceOut)choiceOut[(long long)b*N+j]=255;if(apply){vv[2*j]=c0x;vv[2*j+1]=c0y;}return;}
    const int stride=cp.count+1;const float* e=E+(long long)b*stride*N+j;float best=e[0];for(int c=1;c<cp.count+1;++c)best=fminf(best,e[(long long)c*N]);
    int choice=0;for(int c=1;c<cp.count+1;++c)if((double(e[(long long)c*N])-double(best))*255<=thr){choice=c;break;}
    if(choiceOut)choiceOut[(long long)b*N+j]=(unsigned char)choice;
    if(choice&&apply){vv[2*j]=cp.p[choice-1][(long long)b*2*N+2*j];vv[2*j+1]=cp.p[choice-1][(long long)b*2*N+2*j+1];}
}
// ---- fix 4: all candidates of all pairs in one launch; reference spectrum once per tile; block reductions instead of
// 256-term serial sums per thread (FP32 summation order differs from `score`; same formulas otherwise). ----
struct PairPtrs { const float* nb[16]; const float* v0[16]; };
// exact!=0: sequential float sum in index order on one thread (bit-identical to the 256-term loops of `score`);
// exact==0: warp-shuffle tree (differs from `score` at FP32 rounding level; flips ~1e-5 of the tile choices).
__device__ __forceinline__ float score_block_sum(float x,float* red,float* ex,int exact){
    if(exact){
        ex[threadIdx.x]=x;__syncthreads();
        if(threadIdx.x==0){float s=0;
#pragma unroll 16
            for(int i=0;i<256;++i)s+=ex[i];red[0]=s;}
        __syncthreads();float r=red[0];__syncthreads();return r;
    }
    for(int o=16;o;o>>=1)x+=__shfl_xor_sync(0xffffffffu,x,o);
    if((threadIdx.x&31)==0)red[threadIdx.x>>5]=x;
    __syncthreads();float s=0;for(int i=0;i<8;++i)s+=red[i];__syncthreads();return s;
}
__global__ void __launch_bounds__(256) tile_texture_fused(const float* in,const float* win,VarModel vm,double* texture_out,int h,int w,int oy,int ox,int nx){
    __shared__ float2 b[272],tmp[272],tw[15];__shared__ float red[8];
    __shared__ float s_vscale,s_pt;__shared__ int s_j0,s_j1;
    const int tile=blockIdx.x,tid=threadIdx.x,idx=(tid>>4)*17+(tid&15);
    if(tid<15)tw[tid]=MCW_TW[tid];
    if(tid==0){float vs,pt;int j0,j1;mcw_load_var_tile(vm,tile,vs,j0,j1,pt);s_vscale=vs;s_pt=pt;s_j0=j0;s_j1=j1;}
    int y=mirror_index(tile/nx*8-16-oy+(tid>>4),h),x=mirror_index(tile%nx*8-16-ox+(tid&15),w);
    float val=in[y*w+x],wtid=win[tid];
    float m=val*wtid;
    #pragma unroll
    for(int o=16;o>0;o>>=1)m+=__shfl_xor_sync(0xffffffffu,m,o);
    if((tid&31)==0)red[tid>>5]=m;
    __syncthreads();
    float mean=0.f;
    #pragma unroll
    for(int k=0;k<8;++k)mean+=red[k];
    b[idx]=make_float2((val-mean/64.f)*wtid,0.f);
    __syncthreads();
    mcw_fft16_shared(b,tmp,tw,0,1.f);
    float2 sp=b[idx];
    float z=tid?(sp.x*sp.x+sp.y*sp.y):0.f;
    float var_i=tid?(mcw_eval_var_bin(vm.shape,tid,s_vscale,s_j0,s_j1,s_pt)*0.125f):0.f;
    float diff=z-var_i;
    #pragma unroll
    for(int o=16;o>0;o>>=1)diff+=__shfl_down_sync(0xffffffffu,diff,o);
    if((tid&31)==0)red[tid>>5]=diff;
    __syncthreads();
    if(tid<32){
        float v=tid<8?red[tid]:0.f;
        #pragma unroll
        for(int o=4;o>0;o>>=1)v+=__shfl_down_sync(0xffffffffu,v,o);
        if(tid==0)texture_out[tile]=double(v);
    }
}
template<bool Box>
__global__ void __launch_bounds__(256, Box ? 6 : 1) score_multi(const float* ref,PairPtrs pp,CandPtrs cp,int B,const float* win,float* E,int h,int w,int oy,int ox,int nx,int N,int exact,VarModel vm){
    __shared__ float2 b[272],tmp[272],tw[15];__shared__ float red[8],ex[256];
    __shared__ float s_vscale,s_pt;__shared__ int s_j0,s_j1;
    const int tile=blockIdx.x,tid=threadIdx.x,idx=(tid>>4)*17+(tid&15);
    if constexpr (Box) {
        const int x=tile%nx*8-8-ox,y=tile/nx*8-8-oy;
        if(x<32||w-x<32||y<32||h-y<32) return;
    }
    if(tid<15)tw[tid]=MCW_TW[tid];
    if(tid==0){float vs,pt;int j0,j1;mcw_load_var_tile(vm,tile,vs,j0,j1,pt);s_vscale=vs;s_pt=pt;s_j0=j0;s_j1=j1;}
    const int fx0=tid&15,fy0=tid>>4;const int fx=fx0>=8?fx0-16:fx0,fy=fy0>=8?fy0-16:fy0;
    const float wtid=win[tid];
    const int ty=tile/nx*8-16-oy+(tid>>4),tx=tile%nx*8-16-ox+(tid&15);
    float2 s0;
    {
        int y=max(-96,min(h+95,ty)),x=max(-96,min(w+95,tx));float val=ref[mirror_index(y,h)*w+mirror_index(x,w)];
        float mean=score_block_sum(val*wtid,red,ex,exact);
        b[idx]=make_float2((val-mean/64.f)*wtid,0);__syncthreads();mcw_fft16_shared(b,tmp,tw,0,1);s0=b[idx];__syncthreads();
    }
    const float var_i=mcw_eval_var_bin(vm.shape,tid,s_vscale,s_j0,s_j1,s_pt);
    const float vden=2*fmaxf(var_i/8.f,1e-12f);
    for(int bb=0;bb<B;++bb){
        int has_z=0,last_rx=0,last_ry=0;
        float2 z_cached=make_float2(0.f,0.f);
        for(int c=0;c<cp.count+1;++c){
            const float* vec=c==0?pp.v0[bb]:cp.p[c-1]+(size_t)bb*2*N;
            const float vx=vec[2*tile],vy=vec[2*tile+1];const float rx=nearbyintf(vx),ry=nearbyintf(vy);
            const int irx=(int)rx,iry=(int)ry;
            if(!has_z||irx!=last_rx||iry!=last_ry){
                int y=max(-96,min(h+95,ty+iry)),x=max(-96,min(w+95,tx+irx));float val=pp.nb[bb][mirror_index(y,h)*w+mirror_index(x,w)];
                float mean=score_block_sum(val*wtid,red,ex,exact);
                b[idx]=make_float2((val-mean/64.f)*wtid,0);__syncthreads();mcw_fft16_shared(b,tmp,tw,0,1);z_cached=b[idx];__syncthreads();
                last_rx=irx;last_ry=iry;has_z=1;
            }
            float2 z=z_cached;
            float angle=2*float(3.14159265358979323846)/16*(fx*(vx-rx)+fy*(vy-ry)),sn,cs;__sincosf(angle,&sn,&cs);
            float dx=s0.x-(z.x*cs-z.y*sn),dy=s0.y-(z.x*sn+z.y*cs);
            float q=tid?(dx*dx+dy*dy)/vden:0;float sum=score_block_sum(q,red,ex,exact);
            if(tid==0)E[((size_t)bb*(cp.count+1)+c)*N+tile]=sum/255.f;
        }
    }
}


struct ScoreShift {
    int x,y,group,duplicate;
    float dx,dy;
};

__global__ void __launch_bounds__(256, 6) score_grouped(const float* ref,PairPtrs pp,CandPtrs cp,int B,
            const float* win,float* E,int h,int w,int oy,int ox,int nx,int N,VarModel vm) {
    const int tile=blockIdx.x,tid=threadIdx.x;
    const int originX=tile%nx*8-16-ox,originY=tile/nx*8-16-oy;
    const int cx=originX+8,cy=originY+8;
    if(cx<32||w-cx<32||cy<32||h-cy<32) return;

    __shared__ float2 buf[272],tmp[272],tw[15],phaseX[16],phaseY[16];
    __shared__ float red[8],vscale,pt,energies[fitRadiusCount+1];
    __shared__ int j0,j1;
    __shared__ ScoreShift shifts[fitRadiusCount+1];
    const int xbin=tid&15,ybin=tid>>4,idx=ybin*17+xbin;
    const int tx=originX+xbin,ty=originY+ybin;
    if(tid<15) tw[tid]=MCW_TW[tid];
    if(tid==0) mcw_load_var_tile(vm,tile,vscale,j0,j1,pt);
    const float weight=win[tid];
    const float val=ref[mirror_index(ty,h)*w+mirror_index(tx,w)];
    const float mean=score_block_sum(val*weight,red,nullptr,0);
    buf[idx]=make_float2((val-mean/64.f)*weight,0);
    __syncthreads();
    mcw_fft16_shared(buf,tmp,tw,0,1);
    const float2 reference=buf[idx];
    __syncthreads();
    const float denom=2*fmaxf(mcw_eval_var_bin(vm.shape,tid,vscale,j0,j1,pt)/8.f,1e-12f);
    const int stride=cp.count+1;
    for(int pair=0;pair<B;++pair) {
        if(tid<stride) {
            const float* v=tid?cp.p[tid-1]+size_t(pair)*2*N:pp.v0[pair];
            const float vx=v[2*tile],vy=v[2*tile+1],rx=nearbyintf(vx),ry=nearbyintf(vy);
            shifts[tid]={int(rx),int(ry),tid,tid,vx-rx,vy-ry};
        }
        __syncthreads();
        if(tid==0) {
            for(int c=1;c<stride;++c) {
                auto& shift=shifts[c];
                for(int prev=0;prev<c;++prev) {
                    const auto& prior=shifts[prev];
                    if(prior.x!=shift.x||prior.y!=shift.y) continue;
                    shift.group=prior.group;
                    if(prior.dx==shift.dx&&prior.dy==shift.dy) {
                        shift.duplicate=prev;
                        break;
                    }
                }
            }
        }
        __syncthreads();
        for(int group=0;group<stride;++group) {
            if(shifts[group].group!=group) continue;
            const int y=max(-96,min(h+95,ty+shifts[group].y));
            const int x=max(-96,min(w+95,tx+shifts[group].x));
            const float v=pp.nb[pair][mirror_index(y,h)*w+mirror_index(x,w)];
            const float m=score_block_sum(v*weight,red,nullptr,0);
            buf[idx]=make_float2((v-m/64.f)*weight,0);
            __syncthreads();
            mcw_fft16_shared(buf,tmp,tw,0,1);
            const float2 z=buf[idx];
            __syncthreads();
            for(int c=group;c<stride;++c) {
                if(shifts[c].group!=group) continue;
                if(shifts[c].duplicate==c) {
                    if(tid<32) {
                        const int bin=tid&15,frequency=bin<8?bin:bin-16;
                        const float delta=tid<16?shifts[c].dx:shifts[c].dy;
                        float sn,cs;
                        __sincosf((2.f*3.14159265358979323846f/16.f)*frequency*delta,&sn,&cs);
                        (tid<16?phaseX:phaseY)[bin]=make_float2(cs,sn);
                    }
                    __syncthreads();
                    const float2 px=phaseX[xbin],py=phaseY[ybin];
                    const float cs=px.x*py.x-px.y*py.y,sn=px.x*py.y+px.y*py.x;
                    const float dx=reference.x-(z.x*cs-z.y*sn),dy=reference.y-(z.x*sn+z.y*cs);
                    const float energy=score_block_sum(tid?(dx*dx+dy*dy)/denom:0,red,nullptr,0);
                    if(tid==0) energies[c]=energy/255.f;
                }
                if(tid==0) E[(size_t(pair)*stride+c)*N+tile]=energies[shifts[c].duplicate];
            }
        }
        __syncthreads();
    }
}

static void launch_box_score(const float* ref,PairPtrs pp,CandPtrs cp,int B,const float* win,float* E,
                            int h,int w,int oy,int ox,int nx,int N,VarModel vm,bool fast,cudaStream_t stream) {
    const bool exact=std::getenv("MCW_SCORE_EXACT")!=nullptr;
    const char* scorer=std::getenv("MCW_BOX_SCORE");
    const bool multi=scorer?std::strcmp(scorer,"multi")==0:false;
    if(!fast) score_multi<false><<<N,256,0,stream>>>(ref,pp,cp,B,win,E,h,w,oy,ox,nx,N,exact,vm);
    else if(exact||multi) score_multi<true><<<N,256,0,stream>>>(ref,pp,cp,B,win,E,h,w,oy,ox,nx,N,exact,vm);
    else score_grouped<<<N,256,0,stream>>>(ref,pp,cp,B,win,E,h,w,oy,ox,nx,N,vm);
}
