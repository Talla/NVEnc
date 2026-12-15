// Box-mode fit with device-resident preparation and candidate selection (perf/mcwiener-box-device-fit).
// Returns false (no state changed except scratch) when the FP32 domain check fails, so the legacy path can take the FP64 route.
bool Engine::Impl::fit_box_device(std::vector<Buf<float>>& v,const std::vector<int>& ks,Source& ref,int oy,int ox){
    int nx=(w+16+ox)/8+1,ny=(h+16+oy)/8+1,N=nx*ny;
    Buf<float> lvl(scratchPool,N);Buf<double> texture(scratchPool,N),innerTex(scratchPool,N),dTm(scratchPool,1);
    means<<<blocks(N),256,0,stream>>>(ref.image[0].b.p,lvl.p,h,w,oy,ox,nx,N);
    VarModel vm{lvl.p,xp[0].p,fp[0].p,int(xp[0].n),psdLv[0].p,int(psdLv[0].n),shapes[0].p};
    tile_texture_fused<<<N,256,0,stream>>>(ref.image[0].b.p,win.p,vm,texture.p,h,w,oy,ox,nx);
    Buf<unsigned char> dInner(scratchPool,N),dSel(scratchPool,N);
    Buf<int> dSelIdx(scratchPool,N),dSelCount(scratchPool,1);
    box_inner_tex<<<blocks(N),256,0,stream>>>(texture.p,nx,N,h,w,oy,ox,dInner.p,innerTex.p);
    box_row_median(scratchPool,stream,innerTex.p,dTm.p,1,N,N,1,1);
    box_select_sel<<<blocks(N),256,0,stream>>>(texture.p,dInner.p,dTm.p,N,dSel.p);
    // Preserve tile order so Huber's FP64 reduction is repeatable.
    const thrust::counting_iterator<int> tileIndices(0);
    size_t selectBytes = 0;
    ck(cub::DeviceSelect::Flagged(nullptr,selectBytes,tileIndices,dSel.p,dSelIdx.p,dSelCount.p,N,stream));
    Buf<unsigned char> selectScratch(scratchPool,selectBytes);
    ck(cub::DeviceSelect::Flagged(selectScratch.p,selectBytes,tileIndices,dSel.p,dSelIdx.p,dSelCount.p,N,stream));
    int S=dSelCount.get(1,stream)[0];
    if(S<=0)return false;
    Buf<double> dg=huber_translations_device_gpu(scratchPool,stream,v,dSelIdx.p,S);
    VecPtrs vp;for(int k=0;k<16;++k)vp.p[k]=v[k].p;IntList16 kl;for(int k=0;k<16;++k)kl.k[k]=ks[k];
    double K=16,sum2=0,sum4=0;for(int k:ks){sum2+=k*k;sum4+=double(k)*k*k*k;}double det=K*sum4-sum2*sum2;
    Buf<double> s2(scratchPool,N),ta(scratchPool,N),va(scratchPool,N),fa(scratchPool,N),fb(scratchPool,N),meds(scratchPool,4);
    box_s2<<<blocks(N),256,0,stream>>>(vp,kl,dg.p,N,K,sum2,sum4,det,s2.p);
    box_mark<<<blocks(N),256,0,stream>>>(texture.p,s2.p,dSel.p,dInner.p,N,ta.p,va.p,fa.p,fb.p);
    double* arrs[4]={va.p,fa.p,fb.p,ta.p};for(int a=0;a<4;++a)box_row_median(scratchPool,stream,arrs[a],meds.p+a,1,N,N,1,1);
    auto mv=meds.get(4,stream);double ac=std::isnan(mv[0])?mv[1]*mv[2]:mv[0],floorv=.05*std::max(1e-9,mv[3]);
    std::vector<int> targets;for(int i=0;i<16;++i)if(std::abs(ks[i])<=2)targets.push_back(i);int B=int(targets.size());IntList16 tl{};for(int b=0;b<B;++b)tl.k[b]=targets[b];
    Buf<double> dy(scratchPool,size_t(B)*2*N),dw(scratchPool,size_t(B)*N),ds(scratchPool,size_t(B)*N),sharedW(scratchPool,N),dz(scratchPool,size_t(B)*N),mm(scratchPool,B),mmed(scratchPool,B),dinv(scratchPool,size_t(B)*N);Buf<int> flag(scratchPool,1);
    ck(cudaMemsetAsync(flag.p,0,sizeof(int),stream));
    box_prep<<<blocks(N),256,0,stream>>>(vp,tl,B,dg.p,texture.p,s2.p,dInner.p,N,ac,floorv,dy.p,dw.p,ds.p,sharedW.p,flag.p);
    launch_box_scale_z2(dy.p,dw.p,ds.p,dz.p,B,ny,nx,stream);
    box_row_median(scratchPool,stream,dz.p,mmed.p,B,N,N,1,1);
    box_m<<<1,32,0,stream>>>(mmed.p,B,2*std::log(2.),mm.p,flag.p);
    box_inv<<<blocks(B*N),256,0,stream>>>(ds.p,mm.p,B,N,dinv.p);
    if(flag.get(1,stream)[0])return false;
    CandPtrs cp{};cp.count=boxRadiusCount;const int R=cp.count,stride=R+1;std::vector<Buf<float>> cand(R);
    for(int c=0;c<R;++c){
        Buf<double> out(scratchPool,size_t(B)*2*N);Buf<float> scratch(scratchPool,size_t(8)*B*N);Buf<unsigned char> good(scratchPool,size_t(B)*N);
        ck((cudaError_t)dl_mcw_boxfit_f32(dy.p,sharedW.p,dinv.p,out.p,scratch.p,good.p,B,ny,nx,boxRadii[c],boxIterations,stream));
        cand[c].size(scratchPool,size_t(B)*2*N);box_cand<<<blocks(B*N),256,0,stream>>>(out.p,dg.p,tl,B,N,cand[c].p);
    }
    Buf<float> E(scratchPool,size_t(B)*stride*N);
    for(int c=0;c<R;++c)cp.p[c]=cand[c].p;
    PairPtrs pp{};for(int b=0;b<B;++b){int k=tl.k[b];pp.nb[b]=ring[(ref.index+ks[k])%17].image[0].b.p;pp.v0[b]=v[k].p;}
    launch_box_score(ref.image[0].b.p,pp,cp,B,win.p,E.p,h,w,oy,ox,nx,N,vm,stream);
    const double thr=-2*std::log(.001);
    box_select<<<blocks(B*N),256,0,stream>>>(cp,vp,tl,B,N,E.p,dInner.p,thr);
    refined+=B;ck(cudaGetLastError());return true;
}
