// J4: fused main reconstruction with an in-kernel 16x16 complex FFT (FP32-envelope class).
// Included from temporal_kernels.cuh; uses its mirror_index and EXPORT.

// Radix-2 DIT, FP32. Twiddles: stage 0 (len 2) 1 value, stage 1 (len 4) 2, stage 2 (len 8) 4, stage 3 (len 16) 8.
__constant__ float2 MCW_TW[15] = {
    {1.0f, 0.0f},
    {1.0f, 0.0f},
    {6.123234262925839e-17f, -1.0f},
    {1.0f, 0.0f},
    {0.7071067690849304f, -0.7071067690849304f},
    {6.123234262925839e-17f, -1.0f},
    {-0.7071067690849304f, -0.7071067690849304f},
    {1.0f, 0.0f},
    {0.9238795042037964f, -0.3826834261417389f},
    {0.7071067690849304f, -0.7071067690849304f},
    {0.3826834261417389f, -0.9238795042037964f},
    {6.123234262925839e-17f, -1.0f},
    {-0.3826834261417389f, -0.9238795042037964f},
    {-0.7071067690849304f, -0.7071067690849304f},
    {-0.9238795042037964f, -0.3826834261417389f}};

__constant__ int MCW_TW_OFF[4] = {0, 1, 3, 7};

// 1D periodic 16-point Hann window: 0.5 - 0.5*cos(2*pi*i/16). 2D window = MCW_HANN1D[y] * MCW_HANN1D[x].
__constant__ float MCW_HANN1D[16] = {
    0.0f, 0.03806023374435663f, 0.1464466094067262f, 0.3086582838174551f,
    0.5f, 0.6913417161825449f, 0.8535533905932737f, 0.9619397662556434f,
    1.0f, 0.9619397662556434f, 0.8535533905932737f, 0.6913417161825449f,
    0.5f, 0.3086582838174551f, 0.1464466094067262f, 0.03806023374435663f
};

// Exact normalized 2D DFT of 16x16 periodic Hann window (W / W_00): purely real, nonzero on only 9/256 bins.
__device__ __forceinline__ float mcw_hann_basis(int tid) {
    int fy = tid >> 4, fx = tid & 15;
    float wy = (fy == 0) ? 1.0f : ((fy == 1 || fy == 15) ? -0.5f : 0.0f);
    float wx = (fx == 0) ? 1.0f : ((fx == 1 || fx == 15) ? -0.5f : 0.0f);
    return wy * wx;
}

__device__ __forceinline__ int mcw_bitrev4(int x) {
    return ((x & 1) << 3) | ((x & 2) << 1) | ((x & 4) >> 1) | ((x & 8) >> 3);
}

// One 16-point FFT per 16-lane group; lane l holds the bit-reversed input on entry and X[l] on exit.
__device__ __forceinline__ float2 mcw_fft16_reg(float2 v, int l, const float2 *tw, int inverse) {
    #pragma unroll
    for (int stage = 0; stage < 4; ++stage) {
        int half = 1 << stage;
        float2 other = make_float2(__shfl_xor_sync(0xffffffffu, v.x, half, 16),
                                   __shfl_xor_sync(0xffffffffu, v.y, half, 16));
        float2 w = tw[MCW_TW_OFF[stage] + (l & (half - 1))];
        if (inverse) w.y = -w.y;
        bool up = (l & half) != 0;
        float2 b = up ? v : other, a = up ? other : v;
        float tr = w.x * b.x - w.y * b.y;
        float ti = w.x * b.y + w.y * b.x;
        v.x = up ? a.x - tr : a.x + tr;
        v.y = up ? a.y - ti : a.y + ti;
    }
    return v;
}

// Separable 16x16 complex FFT of one tile per thread block (256 threads, one sample each).
// Row stride 17 (one padding column) keeps the transpose and bit-reversed accesses bank-conflict free.
// Entry: buf[y*17+x]. Exit: buf[k_y*17+k_x] with torch fft2 ordering and `scale` applied.
__device__ __forceinline__ void mcw_fft16_shared(float2 *buf, float2 *tmp, const float2 *tw, int inverse, float scale) {
    int tid = threadIdx.x, row = tid >> 4, l = tid & 15;
    float2 v = mcw_fft16_reg(buf[row * 17 + mcw_bitrev4(l)], l, tw, inverse);
    tmp[l * 17 + row] = v;                     // transpose: rows of tmp are columns of buf
    __syncthreads();
    float2 w = mcw_fft16_reg(tmp[row * 17 + mcw_bitrev4(l)], l, tw, inverse);
    buf[l * 17 + row] = make_float2(w.x * scale, w.y * scale);
    __syncthreads();
}

__global__ void mcw_fft16_kernel(const float2 *in, float2 *out, int count, int inverse) {
    __shared__ float2 buf[272], tmp[272], tw[15];
    int tile = blockIdx.x, tid = threadIdx.x, idx = (tid >> 4) * 17 + (tid & 15);
    if (tid < 15) tw[tid] = MCW_TW[tid];
    buf[idx] = in[tile * 256 + tid];
    __syncthreads();
    mcw_fft16_shared(buf, tmp, tw, inverse, inverse ? 1.0f / 256.0f : 1.0f);
    out[tile * 256 + tid] = buf[idx];
}

struct MainArgs { const float *img[16]; const long long *shift[16]; const float *frac[16]; int k; };

// Clamp under an integer shift, mirror index otherwise (scaled-strength path; see mcw_gather_window_c).
__device__ __forceinline__ void mcw_gather_window(const float *img, const long long *sh, const float *win,
                                                 int tile, int tid, int h, int w, int oy, int ox, int nx, float2 *buf) {
    int y = (tile / nx) * 8 - 16 - oy + (tid >> 4);
    int x = (tile % nx) * 8 - 16 - ox + (tid & 15);
    if (sh) {
        long long dx = sh[2 * tile], dy = sh[2 * tile + 1];
        x = dx > (long long)w - 1 - x ? w - 1 : dx < -(long long)x ? 0 : x + (int)dx;
        y = dy > (long long)h - 1 - y ? h - 1 : dy < -(long long)y ? 0 : y + (int)dy;
    } else {
        x = mirror_index(x, w); y = mirror_index(y, h);
    }
    buf[(tid >> 4) * 17 + (tid & 15)] = make_float2(img[y * w + x] * win[tid], 0.0f);
}

struct VarModel {
    const float *lvl;
    const float *xp;
    const float *fp;
    int n_nlf;
    const float *psd_lv;
    int n_psd;
    const float *shape;
};

__device__ __forceinline__ void mcw_load_var_tile(const VarModel &vm, int tile, float &v_scale, int &j0, int &j1, float &pt) {
    float x = __ldg(vm.lvl + tile);
    float v;
    float x0 = __ldg(vm.xp), xlast = __ldg(vm.xp + vm.n_nlf - 1);
    if (x >= xlast) {
        v = __ldg(vm.fp + vm.n_nlf - 1);
    } else if (x <= x0) {
        v = __ldg(vm.fp);
    } else {
        int lo = 0, hi = vm.n_nlf - 1;
        while (lo + 1 < hi) {
            int mid = (lo + hi) >> 1;
            if (__ldg(vm.xp + mid) < x) lo = mid; else hi = mid;
        }
        float xl = __ldg(vm.xp + lo), xh = __ldg(vm.xp + hi);
        float fl = __ldg(vm.fp + lo), fh = __ldg(vm.fp + hi);
        float t = fminf(1.0f, fmaxf(0.0f, (x - xl) / (xh - xl)));
        v = fl + t * (fh - fl);
    }
    v_scale = (v * v * 8.0f) * 36.0f;
    j0 = 0; j1 = 0; pt = 0.0f;
    if (vm.n_psd > 1) {
        float p0 = __ldg(vm.psd_lv), plast = __ldg(vm.psd_lv + vm.n_psd - 1);
        if (x >= plast) {
            j0 = j1 = vm.n_psd - 1;
        } else if (x > p0) {
            int lo = 0, hi = vm.n_psd - 1;
            while (lo + 1 < hi) {
                int mid = (lo + hi) >> 1;
                if (__ldg(vm.psd_lv + mid) < x) lo = mid; else hi = mid;
            }
            float pl = __ldg(vm.psd_lv + lo), ph = __ldg(vm.psd_lv + hi);
            float den = ph - pl;
            pt = den > 0.0f ? fminf(1.0f, fmaxf(0.0f, (x - pl) / den)) : 0.0f;
            j0 = lo; j1 = hi;
        }
    }
}

__device__ __forceinline__ float mcw_eval_var_bin(const float *shape, int tid, float v_scale, int j0, int j1, float pt) {
    float s0 = __ldg(shape + j0 * 256 + tid);
    float s = (j0 == j1) ? s0 : (s0 + pt * (__ldg(shape + j1 * 256 + tid) - s0));
    return v_scale * s;
}

__device__ __forceinline__ void mcw_gather_window_c(const float *img, const long long *sh,
                                                   int tile, int tid, int h, int w, int oy, int ox, int nx, float2 *buf) {
    int ry = tid >> 4, rx = tid & 15;
    int y = (tile / nx) * 8 - 16 - oy + ry;
    int x = (tile % nx) * 8 - 16 - ox + rx;
    if (sh) {
        long long dx = sh[2 * tile], dy = sh[2 * tile + 1];
        x = dx > (long long)w - 1 - x ? w - 1 : dx < -(long long)x ? 0 : x + (int)dx;
        y = dy > (long long)h - 1 - y ? h - 1 : dy < -(long long)y ? 0 : y + (int)dy;
    } else {
        x = mirror_index(x, w); y = mirror_index(y, h);
    }
    buf[ry * 17 + rx] = make_float2(img[y * w + x] * (MCW_HANN1D[ry] * MCW_HANN1D[rx]), 0.0f);
}

// F5: 3x3 circular in-tile smoothing of picture power (pest="a", DC excluded and unchanged).
__device__ __forceinline__ float mcw_smooth_bins(float power, int tid, float *pbuf) {
    pbuf[tid] = (tid == 0) ? 0.0f : power;
    __syncthreads();
    if (tid == 0) return power;
    int fy = tid >> 4, fx = tid & 15;
    float psum = 0.0f;
    #pragma unroll
    for (int oy_s = -1; oy_s <= 1; ++oy_s) {
        int sy_i = ((fy + oy_s) & 15) << 4;
        #pragma unroll
        for (int ox_s = -1; ox_s <= 1; ++ox_s) {
            psum += pbuf[sy_i + ((fx + ox_s) & 15)];
        }
    }
    bool touches_dc = ((fy <= 1 || fy == 15) && (fx <= 1 || fx == 15));
    return psum * (touches_dc ? (1.0f / 8.0f) : (1.0f / 9.0f));
}

// The same for two values per bin in one pass.
__device__ __forceinline__ float2 mcw_smooth_bins(float2 power, int tid, float2 *pbuf) {
    const int ry = tid >> 4, rx = tid & 15;
    pbuf[tid] = tid ? power : make_float2(0.0f, 0.0f);
    __syncthreads();
    if (tid == 0) return power;
    float2 sum = make_float2(0.0f, 0.0f);
    #pragma unroll
    for (int dy = -1; dy <= 1; ++dy) {
        #pragma unroll
        for (int dx = -1; dx <= 1; ++dx) {
            const float2 p = pbuf[((ry + dy) & 15) * 16 + ((rx + dx) & 15)];
            sum.x += p.x;
            sum.y += p.y;
        }
    }
    const float inv = ((ry <= 1 || ry == 15) && (rx <= 1 || rx == 15)) ? 1.0f / 8.0f : 1.0f / 9.0f;
    return make_float2(sum.x * inv, sum.y * inv);
}

#include "mcw_texture_kernels.cuh"

// Consecutive tiles handled by one thread block; saves block starts, and neighbouring tiles share reads.
constexpr int MCW_TILE_RUN = 4;
__host__ __device__ constexpr int mcw_tile_runs(int count) { return (count + MCW_TILE_RUN - 1) / MCW_TILE_RUN; }

// Kernel A: per tile, gather + window + FFT the reference and every aligned neighbour, merge in the
// per-neighbour order, write M (optional), n and the inverse-transformed real windowed tile.
// Neighbours is the loop count if known when compiling (0: a.k); the usual four then unroll.
template<bool Texture, int Neighbours>
__global__ void __launch_bounds__(256, 6) mcw_main_merge(const float *ref, MainArgs a,
                              float noise_factor, float inv_cnt, float cnt_f, int divide,
                              float2 *M, float *n, float *out, int count, int h, int w, int oy, int ox, int nx,
                              VarModel vm, TextureOut texture = {}) {
    __shared__ float2 buf[272], tmp[272], tw[15];
    __shared__ float s_vscale, s_pt;
    __shared__ int s_j0, s_j1;
    int tid = threadIdx.x, idx = (tid >> 4) * 17 + (tid & 15);
    if (tid < 15) tw[tid] = MCW_TW[tid];
    for (int tile = blockIdx.x * MCW_TILE_RUN; tile < min(count, int(blockIdx.x + 1) * MCW_TILE_RUN); ++tile) {
        int i = tile * 256 + tid;
        if (tid == 0) {
            float vs, pt; int j0, j1;
            mcw_load_var_tile(vm, tile, vs, j0, j1, pt);
            s_vscale = vs; s_pt = pt; s_j0 = j0; s_j1 = j1;
        }
        mcw_gather_window_c(ref, nullptr, tile, tid, h, w, oy, ox, nx, buf);
        __syncthreads();
        mcw_fft16_shared(buf, tmp, tw, 0, 1.0f);
        float2 r = buf[idx], acc = r, outer = r, inner = make_float2(0.0f, 0.0f);
        if constexpr (Texture) outer.x -= buf[0].x * mcw_hann_basis(tid);
        float nn = 1.0f;
        float var_i = mcw_eval_var_bin(vm.shape, tid, s_vscale, s_j0, s_j1, s_pt);
        float nv = noise_factor * var_i;
        for (int k = 0; k < (Neighbours ? Neighbours : a.k); ++k) {
            if (Texture || k > 0) __syncthreads(); // Every thread has consumed the previous DC bin.
            mcw_gather_window_c(a.img[k], a.shift[k], tile, tid, h, w, oy, ox, nx, buf);
            __syncthreads();
            mcw_fft16_shared(buf, tmp, tw, 0, 1.0f);
            float2 z = buf[idx];
            int fx = tid & 15, fy = tid >> 4;
            if (fx >= 8) fx -= 16;
            if (fy >= 8) fy -= 16;
            float angle = (2.0f * 3.14159265358979323846f / 16) *
                          (fx * a.frac[k][2 * tile] + fy * a.frac[k][2 * tile + 1]);
            float s, c; __sincosf(angle, &s, &c);
            // Centred alignment: anchor the Hann-shaped brightness, ramp the detail only.
            // Exact Hann DFT basis W/W_00 is purely real and nonzero on only 9/256 bins.
            float wb = mcw_hann_basis(tid);
            float2 detail;
            if (wb != 0.0f) {
                float2 z0 = buf[0];
                float bx = z0.x * wb, by = z0.y * wb;
                float ex = z.x - bx, ey = z.y - by;
                detail = make_float2(ex * c - ey * s, ex * s + ey * c);
                z = make_float2(detail.x + bx, detail.y + by);
            } else {
                z = detail = make_float2(z.x * c - z.y * s, z.x * s + z.y * c);
            }
            float dx = z.x - r.x, dy = z.y - r.y, d2 = dx * dx + dy * dy;
            float d2p = fmaxf(0.0f, d2 - nv * 0.125f);
            float al = d2p / fmaxf(d2p + nv, 1e-30f);
            acc = make_float2(acc.x + z.x + al * (r.x - z.x), acc.y + z.y + al * (r.y - z.y));
            nn += 1.0f - al;
            if constexpr (Texture) { // Neighbours arrive as -2, -1, +1, +2.
                float2 &half = (k == 0 || k == 3) ? outer : inner;
                half = make_float2(half.x + detail.x, half.y + detail.y);
            }
        }
        float2 m = divide ? make_float2(acc.x / cnt_f, acc.y / cnt_f)
                          : make_float2(acc.x * inv_cnt, acc.y * inv_cnt);
        if (M) M[i] = m;
        // Store the cleanup leftover variance (0.625*var_i)/nn directly in n[i] so mcw_main_wiener
        // skips all VarModel/D1 lookups and the division.
        n[i] = (0.625f * var_i) / nn;
        __syncthreads(); // Preserve the shared DC bin until all readers finish.
        if constexpr (Texture)
            mcw_texture_measure(make_float2(outer.x / 3.0f, outer.y / 3.0f), make_float2(inner.x / 2.0f, inner.y / 2.0f),
                                m, n[i], tile, tid, texture);
        buf[idx] = m;
        __syncthreads();
        mcw_fft16_shared(buf, tmp, tw, 1, 1.0f / 256.0f);
        out[i] = buf[idx].x;
    }
}

// Project temporary registers only. Wiener consumes the original complex merge state.
__device__ __forceinline__ float2 mcw_pair_inverse(float2 cb,float2 cr,int idx,int partner,
        float2* buf,float2* tmp,const float2* tw) {
    __syncthreads();
    buf[idx]=cb;
    tmp[idx]=cr;
    __syncthreads();
    const float2 cbj=buf[partner],crj=tmp[partner];
    const float ux=0.5f*(cb.x+cbj.x),uy=0.5f*(cb.y-cbj.y);
    const float vx=0.5f*(cr.x+crj.x),vy=0.5f*(cr.y-crj.y);
    __syncthreads();
    buf[idx]=make_float2(ux-vy,uy+vx);
    __syncthreads();
    mcw_fft16_shared(buf,tmp,tw,1,1.0f/256.0f);
    return buf[idx];
}

// Kernel B: re-tile the pilot, FFT, apply the centred Wiener, inverse FFT.
// Optional affine background (coarse Y): reads merged spatial tile from `out` (written by mcw_main_merge)
// and pilot spatial tile before FFT, eliminating any extra IFFT.
template<bool Texture>
__global__ void __launch_bounds__(256, 6) mcw_main_wiener(const float2 *M, const float *n,
                               const float *pilot, float *out, int count,
                               int h, int w, int oy, int ox, int nx,
                               const float2 *aff_sx = nullptr, const float2 *aff_sy = nullptr,
                               float aff_cx = 8.0f, float aff_cy = 8.0f, float aff_inv_norm = 0.0f,
                               TextureClean texture = {}) {
    __shared__ float2 buf[272], tmp[272], tw[15];
    __shared__ float red[4][8];
    int tid = threadIdx.x, idx = (tid >> 4) * 17 + (tid & 15);
    if (tid < 15) tw[tid] = MCW_TW[tid];
    float left = 0.0f, middle = 0.0f, right = 0.0f; // Texture: columns of three tiles, moved along with the run.
    float2 pending = make_float2(0.0f, 0.0f);       // Texture: spectrum of the previous tile's difference.
    for (int tile = blockIdx.x * MCW_TILE_RUN; tile < min(count, int(blockIdx.x + 1) * MCW_TILE_RUN); ++tile) {
        int i = tile * 256 + tid;
        mcw_gather_window_c(pilot, nullptr, tile, tid, h, w, oy, ox, nx, buf);
        float pt_val = buf[idx].x;
        float msx = 0.0f, msy = 0.0f, psx = 0.0f, psy = 0.0f;
        if (aff_sx) {
            float mt_val = out[i];
            float qx = float(tid & 15) - aff_cx;
            float qy = float(tid >> 4) - aff_cy;
            float s0 = mt_val * qx, s1 = mt_val * qy, s2 = pt_val * qx, s3 = pt_val * qy;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                s0 += __shfl_down_sync(0xffffffffu, s0, off);
                s1 += __shfl_down_sync(0xffffffffu, s1, off);
                s2 += __shfl_down_sync(0xffffffffu, s2, off);
                s3 += __shfl_down_sync(0xffffffffu, s3, off);
            }
            int lane = tid & 31, warp = tid >> 5;
            if (lane == 0) { red[0][warp] = s0; red[1][warp] = s1; red[2][warp] = s2; red[3][warp] = s3; }
            __syncthreads();
            if (tid < 32) {
                float v0 = tid < 8 ? red[0][tid] : 0.0f;
                float v1 = tid < 8 ? red[1][tid] : 0.0f;
                float v2 = tid < 8 ? red[2][tid] : 0.0f;
                float v3 = tid < 8 ? red[3][tid] : 0.0f;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    v0 += __shfl_down_sync(0xffffffffu, v0, off);
                    v1 += __shfl_down_sync(0xffffffffu, v1, off);
                    v2 += __shfl_down_sync(0xffffffffu, v2, off);
                    v3 += __shfl_down_sync(0xffffffffu, v3, off);
                }
                if (tid == 0) {
                    red[0][0] = v0 * aff_inv_norm;
                    red[1][0] = v1 * aff_inv_norm;
                    red[2][0] = v2 * aff_inv_norm;
                    red[3][0] = v3 * aff_inv_norm;
                }
            }
            __syncthreads();
            msx = red[0][0]; msy = red[1][0]; psx = red[2][0]; psy = red[3][0];
        } else {
            __syncthreads();
        }
        mcw_fft16_shared(buf, tmp, tw, 0, 1.0f);
        float2 p = buf[idx];
        float b = mcw_hann_basis(tid);
        float bgx = 0.0f, bgy = 0.0f, pbx = 0.0f, pby = 0.0f;
        if (b != 0.0f) {
            bgx = M[tile * 256].x * b;
            pbx = buf[0].x * b;
        }
        if (aff_sx) {
            float2 sx = aff_sx[tid], sy = aff_sy[tid];
            bgx += msx * sx.x + msy * sy.x;
            bgy += msx * sx.y + msy * sy.y;
            pbx += psx * sx.x + psy * sy.x;
            pby += psx * sx.y + psy * sy.y;
        }
        float dx = p.x - pbx, dy = p.y - pby;
        float power = dx * dx + dy * dy;
        float signal = 0.0f;
        if constexpr (Texture) {
            const int tx = tile % nx, ty = tile / nx;
            const bool start = tx == 0 || tile % MCW_TILE_RUN == 0;
            left = start ? mcw_texture_column(texture.common, tx - 1, ty, tid, nx, texture.ny) : middle;
            middle = start ? mcw_texture_column(texture.common, tx, ty, tid, nx, texture.ny) : right;
            right = mcw_texture_column(texture.common, tx + 1, ty, tid, nx, texture.ny);
            const float2 both = mcw_smooth_bins(make_float2(power, mcw_texture_average(left, middle, right, tx, ty, nx, texture.ny)), tid, tmp);
            power = both.x;
            signal = both.y;
        } else {
            power = mcw_smooth_bins(power, tid, reinterpret_cast<float *>(tmp));
        }
        // Cleanup strength 5: n[i] already holds (0.625 * var_i) / nn from mcw_main_merge.
        float cvar = n[i];
        float g = power / fmaxf(power + cvar, 1e-30f);
        float2 m = M[i];
        float ex = m.x - bgx, ey = m.y - bgy;
        __syncthreads(); // Ensure pbuf (aliased with tmp) and pilot DC bin are done before IFFT.
        buf[idx] = make_float2(bgx + ex * g, bgy + ey * g);
        __syncthreads();
        mcw_fft16_shared(buf, tmp, tw, 1, 1.0f / 256.0f);
        out[i] = buf[idx].x;
        if constexpr (Texture) {
            const float change = mcw_texture_gain(signal, texture.state->noiseScale * MCW_TEXTURE_LEFTOVER * cvar) - g;
            const float2 difference = make_float2(ex * change, ey * change);
            // The tiles are real, so two of them share one inverse transform.
            if ((tile & 1) || tile == count - 1) {
                const bool pair = tile & 1;
                const int partner = ((-(tid >> 4)) & 15) * 17 + ((-tid) & 15);
                const float2 pixels = mcw_pair_inverse(difference, pair ? pending : make_float2(0.0f, 0.0f), idx, partner, buf, tmp, tw);
                texture.difference[i] = pixels.x;
                if (pair) texture.difference[i - 256] = pixels.y;
            } else {
                pending = difference;
            }
        }
    }
}

// Paired chroma uses the same motion and window for co-located Cb and Cr tiles.
__device__ __forceinline__ float2 mcw_pair_gather(const float* cb,const float* cr,
        const long long* shift,int tile,int x,int y,int w,int h,float window) {
    if (shift) {
        const long long dx=shift[2*tile],dy=shift[2*tile+1];
        x=dx>(long long)w-1-x?w-1:dx<-(long long)x?0:x+int(dx);
        y=dy>(long long)h-1-y?h-1:dy<-(long long)y?0:y+int(dy);
    } else {
        x=mirror_index(x,w);
        y=mirror_index(y,h);
    }
    const int i=y*w+x;
    return make_float2(cb[i]*window,cr[i]*window);
}

__device__ __forceinline__ void mcw_pair_unpack(float2 z,float2 partner,float2& cb,float2& cr) {
    cb=make_float2(0.5f*(z.x+partner.x),0.5f*(z.y-partner.y));
    cr=make_float2(0.5f*(z.y+partner.y),0.5f*(partner.x-z.x));
}

__device__ __forceinline__ void mcw_pair_accumulate(float2 z,float dc,float wb,float sn,float cs,
        float2 ref,float nv,float2& acc,float& nn) {
    if(wb!=0.0f) {
        const float bg=dc*wb,bgy=0.0f;
        const float x=z.x-bg,y=z.y-bgy;
        z=make_float2(x*cs-y*sn+bg,x*sn+y*cs+bgy);
    } else {
        z=make_float2(z.x*cs-z.y*sn,z.x*sn+z.y*cs);
    }
    const float dx=z.x-ref.x,dy=z.y-ref.y;
    const float d2p=fmaxf(0.0f,dx*dx+dy*dy-nv*0.125f);
    const float al=d2p/fmaxf(d2p+nv,1e-30f);
    acc=make_float2(acc.x+z.x+al*(ref.x-z.x),acc.y+z.y+al*(ref.y-z.y));
    nn+=1.0f-al;
}

struct PairMainArgs {
    MainArgs motion;
    const float* cr[16];
};

template<int Neighbours>
__global__ void __launch_bounds__(256,5) mcw_main_merge_pair(const float* cb,const float* cr,
        PairMainArgs a,VarModel cbModel,VarModel crModel,float2 noise,float invCount,float count,int divide,
        float2* cbM,float2* crM,float* cbN,float* crN,float* cbTiles,float* crTiles,
        int tileCount,int h,int w,int oy,int ox,int nx) {
    __shared__ float2 buf[272],tmp[272],tw[15];
    __shared__ float vs[2],pt[2];
    __shared__ int j0[2],j1[2];
    const int tid=threadIdx.x,ry=tid>>4,rx=tid&15,idx=ry*17+rx;
    const int partner=((-ry)&15)*17+((-rx)&15);
    const float window=MCW_HANN1D[ry]*MCW_HANN1D[rx];
    if(tid<15) tw[tid]=MCW_TW[tid];
    for (int tile = blockIdx.x * MCW_TILE_RUN; tile < min(tileCount, int(blockIdx.x + 1) * MCW_TILE_RUN); ++tile) {
        const int i=tile*256+tid,y=tile/nx*8-16-oy+ry,x=tile%nx*8-16-ox+rx;
        if(tid==0) mcw_load_var_tile(cbModel,tile,vs[0],j0[0],j1[0],pt[0]);
        if(tid==1) mcw_load_var_tile(crModel,tile,vs[1],j0[1],j1[1],pt[1]);
        buf[idx]=mcw_pair_gather(cb,cr,nullptr,tile,x,y,w,h,window);
        __syncthreads();
        mcw_fft16_shared(buf,tmp,tw,0,1.0f);
        float2 cbRef,crRef;
        mcw_pair_unpack(buf[idx],buf[partner],cbRef,crRef);
        float2 cbAcc=cbRef,crAcc=crRef;
        float cbNn=1.0f,crNn=1.0f;
        const float cbVar=mcw_eval_var_bin(cbModel.shape,tid,vs[0],j0[0],j1[0],pt[0]);
        const float crVar=mcw_eval_var_bin(crModel.shape,tid,vs[1],j0[1],j1[1],pt[1]);
        const float cbNv=noise.x*cbVar,crNv=noise.y*crVar;
        const float wb=mcw_hann_basis(tid);
        const int fx=rx<8?rx:rx-16,fy=ry<8?ry:ry-16;
        for(int k=0;k<(Neighbours?Neighbours:a.motion.k);++k) {
            __syncthreads(); // All partner and DC reads, including those before neighbour zero.
            buf[idx]=mcw_pair_gather(a.motion.img[k],a.cr[k],a.motion.shift[k],tile,x,y,w,h,window);
            __syncthreads();
            mcw_fft16_shared(buf,tmp,tw,0,1.0f);
            float2 cbZ,crZ;
            mcw_pair_unpack(buf[idx],buf[partner],cbZ,crZ);
            const float2 dc=wb!=0.0f?buf[0]:make_float2(0.0f,0.0f);
            const float* frac=a.motion.frac[k]+2*tile;
            float sn,cs;
            __sincosf((2.0f*3.14159265358979323846f/16)*(fx*frac[0]+fy*frac[1]),&sn,&cs);
            mcw_pair_accumulate(cbZ,dc.x,wb,sn,cs,cbRef,cbNv,cbAcc,cbNn);
            mcw_pair_accumulate(crZ,dc.y,wb,sn,cs,crRef,crNv,crAcc,crNn);
        }
        const float2 u=divide?make_float2(cbAcc.x/count,cbAcc.y/count):make_float2(cbAcc.x*invCount,cbAcc.y*invCount);
        const float2 v=divide?make_float2(crAcc.x/count,crAcc.y/count):make_float2(crAcc.x*invCount,crAcc.y*invCount);
        cbM[i]=u;
        crM[i]=v;
        cbN[i]=(0.625f*cbVar)/cbNn;
        crN[i]=(0.625f*crVar)/crNn;
        const float2 pixels=mcw_pair_inverse(u,v,idx,partner,buf,tmp,tw);
        cbTiles[i]=pixels.x;
        crTiles[i]=pixels.y;
    }
}

__device__ __forceinline__ float2 mcw_pair_clean(float2 m,float bg,float var,float power) {
    const float g=power/fmaxf(power+var,1e-30f);
    return make_float2(bg+(m.x-bg)*g,m.y*g);
}

__global__ void __launch_bounds__(256,6) mcw_main_wiener_pair(const float2* cbM,const float2* crM,
        const float* cbN,const float* crN,const float* cbPilot,const float* crPilot,
        float* cbTiles,float* crTiles,int count,int h,int w,int oy,int ox,int nx) {
    __shared__ float2 buf[272],tmp[272],tw[15];
    const int tid=threadIdx.x,ry=tid>>4,rx=tid&15,idx=ry*17+rx;
    const int partner=((-ry)&15)*17+((-rx)&15);
    if(tid<15) tw[tid]=MCW_TW[tid];
    for (int tile = blockIdx.x * MCW_TILE_RUN; tile < min(count, int(blockIdx.x + 1) * MCW_TILE_RUN); ++tile) {
        const int i=tile*256+tid,y=tile/nx*8-16-oy+ry,x=tile%nx*8-16-ox+rx;
        buf[idx]=mcw_pair_gather(cbPilot,crPilot,nullptr,tile,x,y,w,h,MCW_HANN1D[ry]*MCW_HANN1D[rx]);
        __syncthreads();
        mcw_fft16_shared(buf,tmp,tw,0,1.0f);
        float2 cb,cr;
        mcw_pair_unpack(buf[idx],buf[partner],cb,cr);
        const float wb=mcw_hann_basis(tid);
        const float2 dc=wb!=0.0f?buf[0]:make_float2(0.0f,0.0f);
        const float u=cb.x-wb*dc.x,v=cr.x-wb*dc.y;
        float2 power=make_float2(u*u+cb.y*cb.y,v*v+cr.y*cr.y);
        power=mcw_smooth_bins(power,tid,tmp);
        const float cbBg=wb!=0.0f?cbM[tile*256].x*wb:0.0f;
        const float crBg=wb!=0.0f?crM[tile*256].x*wb:0.0f;
        const float2 pixels=mcw_pair_inverse(mcw_pair_clean(cbM[i],cbBg,cbN[i],power.x),
            mcw_pair_clean(crM[i],crBg,crN[i],power.y),idx,partner,buf,tmp,tw);
        cbTiles[i]=pixels.x;
        crTiles[i]=pixels.y;
    }
}

// Deterministic overlap-add of real windowed tiles: same gather as mcw_fold.
__device__ __forceinline__ float mcw_fold_pixel(const float *tiles, int y, int x, int oy, int ox, int nx) {
    int py = y + 16 + oy, px = x + 16 + ox;
    int ty = py / 8, tx = px / 8;
    float value = 0;
    #pragma unroll
    for (int dy = 0; dy <= 1; ++dy) {
        #pragma unroll
        for (int dx = 0; dx <= 1; ++dx) {
            int tile = (ty - dy) * nx + tx - dx;
            int bin = (py - (ty - dy) * 8) * 16 + px - (tx - dx) * 8;
            value += tiles[tile * 256 + bin];
        }
    }
    return value;
}

__global__ void mcw_fold_real(const float *tiles, float *out, int h, int w, int oy, int ox, int nx) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < h * w) out[i] = mcw_fold_pixel(tiles, i / w, i % w, oy, ox, nx);
}

// The same image with mirrored borders, as band_pad would make it.
__global__ void mcw_fold_padded(const float *tiles, float *out, int h, int w, int hp, int wp, int pad, int oy, int ox, int nx) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hp * wp) out[i] = mcw_fold_pixel(tiles, mirror_index(i / wp - pad, h), mirror_index(i % wp - pad, w), oy, ox, nx);
}
