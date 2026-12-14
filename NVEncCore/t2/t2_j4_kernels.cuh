// J4: fused main reconstruction with an in-kernel 16x16 complex FFT (FP32-envelope class).
// Included from temporal_kernels.cuh; uses its mirror_index and EXPORT.

// Radix-2 DIT, FP32. Twiddles: stage 0 (len 2) 1 value, stage 1 (len 4) 2, stage 2 (len 8) 4, stage 3 (len 16) 8.
__constant__ float2 T2_TW[15] = {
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

__constant__ int T2_TW_OFF[4] = {0, 1, 3, 7};

// 1D periodic 16-point Hann window: 0.5 - 0.5*cos(2*pi*i/16). 2D window = T2_HANN1D[y] * T2_HANN1D[x].
__constant__ float T2_HANN1D[16] = {
    0.0f, 0.03806023374435663f, 0.1464466094067262f, 0.3086582838174551f,
    0.5f, 0.6913417161825449f, 0.8535533905932737f, 0.9619397662556434f,
    1.0f, 0.9619397662556434f, 0.8535533905932737f, 0.6913417161825449f,
    0.5f, 0.3086582838174551f, 0.1464466094067262f, 0.03806023374435663f
};

// Exact normalized 2D DFT of 16x16 periodic Hann window (W / W_00): purely real, nonzero on only 9/256 bins.
__device__ __forceinline__ float t2_hann_basis(int tid) {
    int fy = tid >> 4, fx = tid & 15;
    float wy = (fy == 0) ? 1.0f : ((fy == 1 || fy == 15) ? -0.5f : 0.0f);
    float wx = (fx == 0) ? 1.0f : ((fx == 1 || fx == 15) ? -0.5f : 0.0f);
    return wy * wx;
}

__device__ __forceinline__ int t2_bitrev4(int x) {
    return ((x & 1) << 3) | ((x & 2) << 1) | ((x & 4) >> 1) | ((x & 8) >> 3);
}

// One 16-point FFT per 16-lane group; lane l holds the bit-reversed input on entry and X[l] on exit.
__device__ __forceinline__ float2 t2_fft16_reg(float2 v, int l, const float2 *tw, int inverse) {
    #pragma unroll
    for (int stage = 0; stage < 4; ++stage) {
        int half = 1 << stage;
        float2 other = make_float2(__shfl_xor_sync(0xffffffffu, v.x, half, 16),
                                   __shfl_xor_sync(0xffffffffu, v.y, half, 16));
        float2 w = tw[T2_TW_OFF[stage] + (l & (half - 1))];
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
__device__ __forceinline__ void t2_fft16_shared(float2 *buf, float2 *tmp, const float2 *tw, int inverse, float scale) {
    int tid = threadIdx.x, row = tid >> 4, l = tid & 15;
    float2 v = t2_fft16_reg(buf[row * 17 + t2_bitrev4(l)], l, tw, inverse);
    tmp[l * 17 + row] = v;                     // transpose: rows of tmp are columns of buf
    __syncthreads();
    float2 w = t2_fft16_reg(tmp[row * 17 + t2_bitrev4(l)], l, tw, inverse);
    buf[l * 17 + row] = make_float2(w.x * scale, w.y * scale);
    __syncthreads();
}

__global__ void t2_fft16_kernel(const float2 *in, float2 *out, int count, int inverse) {
    __shared__ float2 buf[272], tmp[272], tw[15];
    int tile = blockIdx.x, tid = threadIdx.x, idx = (tid >> 4) * 17 + (tid & 15);
    if (tid < 15) tw[tid] = T2_TW[tid];
    buf[idx] = in[tile * 256 + tid];
    __syncthreads();
    t2_fft16_shared(buf, tmp, tw, inverse, inverse ? 1.0f / 256.0f : 1.0f);
    out[tile * 256 + tid] = buf[idx];
}

struct MainArgs { const float *img[16]; const long long *shift[16]; const float *frac[16]; int k; };

// Same sample selection as t2_extract_c: clamp under an integer shift, mirror index otherwise.
__device__ __forceinline__ void t2_gather_window(const float *img, const long long *sh, const float *win,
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

__device__ __forceinline__ void t2_load_var_tile(const VarModel &vm, int tile, float &v_scale, int &j0, int &j1, float &pt) {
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

__device__ __forceinline__ float t2_eval_var_bin(const float *shape, int tid, float v_scale, int j0, int j1, float pt) {
    float s0 = __ldg(shape + j0 * 256 + tid);
    float s = (j0 == j1) ? s0 : (s0 + pt * (__ldg(shape + j1 * 256 + tid) - s0));
    return v_scale * s;
}

__device__ __forceinline__ void t2_gather_window_c(const float *img, const long long *sh,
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
    buf[ry * 17 + rx] = make_float2(img[y * w + x] * (T2_HANN1D[ry] * T2_HANN1D[rx]), 0.0f);
}

// Kernel A: per tile, gather + window + FFT the reference and every aligned neighbour, merge in the
// t2_merge_multi order, write M (optional), n and the inverse-transformed real windowed tile.
__global__ void __launch_bounds__(256, 6) t2_main_merge(const float *ref, const float *win, const float *var, MainArgs a,
                              float noise_factor, float inv_cnt, float cnt_f, int divide,
                              const float2 *ws, int centered, float w00,
                              float2 *M, float *n, float *out, int h, int w, int oy, int ox, int nx,
                              VarModel vm = {}) {
    __shared__ float2 buf[272], tmp[272], tw[15];
    __shared__ float s_vscale, s_pt;
    __shared__ int s_j0, s_j1;
    int tile = blockIdx.x, tid = threadIdx.x, i = tile * 256 + tid, idx = (tid >> 4) * 17 + (tid & 15);
    if (tid < 15) tw[tid] = T2_TW[tid];
    if (tid == 0 && !var) {
        float vs, pt; int j0, j1;
        t2_load_var_tile(vm, tile, vs, j0, j1, pt);
        s_vscale = vs; s_pt = pt; s_j0 = j0; s_j1 = j1;
    }
    t2_gather_window_c(ref, nullptr, tile, tid, h, w, oy, ox, nx, buf);
    __syncthreads();
    t2_fft16_shared(buf, tmp, tw, 0, 1.0f);
    float2 r = buf[idx], acc = r;
    float nn = 1.0f;
    float var_i = var ? var[i] : t2_eval_var_bin(vm.shape, tid, s_vscale, s_j0, s_j1, s_pt);
    float nv = noise_factor * var_i;
    for (int k = 0; k < a.k; ++k) {
        if (k > 0) __syncthreads(); // Every thread has consumed the previous DC bin.
        t2_gather_window_c(a.img[k], a.shift[k], tile, tid, h, w, oy, ox, nx, buf);
        __syncthreads();
        t2_fft16_shared(buf, tmp, tw, 0, 1.0f);
        float2 z = buf[idx];
        int fx = tid & 15, fy = tid >> 4;
        if (fx >= 8) fx -= 16;
        if (fy >= 8) fy -= 16;
        float angle = (2.0f * 3.14159265358979323846f / 16) *
                      (fx * a.frac[k][2 * tile] + fy * a.frac[k][2 * tile + 1]);
        float s, c; __sincosf(angle, &s, &c);
        if (centered) {
            // Exact Hann DFT basis W/W_00 is purely real and nonzero on only 9/256 bins.
            float wb = t2_hann_basis(tid);
            if (wb != 0.0f) {
                float2 z0 = buf[0];
                float bx = z0.x * wb, by = z0.y * wb;
                float ex = z.x - bx, ey = z.y - by;
                z = make_float2(ex * c - ey * s + bx, ex * s + ey * c + by);
            } else {
                z = make_float2(z.x * c - z.y * s, z.x * s + z.y * c);
            }
        } else {
            z = make_float2(z.x * c - z.y * s, z.x * s + z.y * c);
        }
        float dx = z.x - r.x, dy = z.y - r.y, d2 = dx * dx + dy * dy;
        float d2p = fmaxf(0.0f, d2 - nv * 0.125f);
        float al = d2p / fmaxf(d2p + nv, 1e-30f);
        acc = make_float2(acc.x + z.x + al * (r.x - z.x), acc.y + z.y + al * (r.y - z.y));
        nn += 1.0f - al;
    }
    float2 m = divide ? make_float2(acc.x / cnt_f, acc.y / cnt_f)
                      : make_float2(acc.x * inv_cnt, acc.y * inv_cnt);
    if (M) M[i] = m;
    // When using fused VarModel (var == nullptr), store cleanup leftover variance (0.625*var_i)/nn directly in n[i]
    // so t2_main_wiener skips all VarModel/D1 lookups and division.
    n[i] = var ? nn : ((0.625f * var_i) / nn);
    __syncthreads(); // Preserve the shared DC bin until all readers finish.
    buf[idx] = m;
    __syncthreads();
    t2_fft16_shared(buf, tmp, tw, 1, 1.0f / 256.0f);
    out[i] = buf[idx].x;
}

// Kernel B: re-tile the pilot, FFT, apply the centered Wiener of t2_wiener_centered, inverse FFT.
// Optional affine background (coarse Y): reads merged spatial tile from `out` (written by t2_main_merge)
// and pilot spatial tile before FFT, eliminating any extra IFFT.
__global__ void __launch_bounds__(256, 6) t2_main_wiener(const float2 *M, const float *var, const float *n, const float2 *basis,
                               const float *pilot, const float *win, float *out,
                               int h, int w, int oy, int ox, int nx,
                               const float2 *aff_sx = nullptr, const float2 *aff_sy = nullptr,
                               float aff_cx = 8.0f, float aff_cy = 8.0f, float aff_inv_norm = 0.0f,
                               VarModel vm = {}) {
    __shared__ float2 buf[272], tmp[272], tw[15];
    __shared__ float red[4][8];
    int tile = blockIdx.x, tid = threadIdx.x, i = tile * 256 + tid, idx = (tid >> 4) * 17 + (tid & 15);
    if (tid < 15) tw[tid] = T2_TW[tid];
    t2_gather_window_c(pilot, nullptr, tile, tid, h, w, oy, ox, nx, buf);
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
    t2_fft16_shared(buf, tmp, tw, 0, 1.0f);
    float2 p = buf[idx];
    float b = t2_hann_basis(tid);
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
    // F5: 3x3 circular in-tile smoothing of picture power (pest="a", DC excluded and unchanged).
    float *pbuf = reinterpret_cast<float *>(tmp);
    pbuf[tid] = (tid == 0) ? 0.0f : power;
    __syncthreads();
    if (tid != 0) {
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
        power = psum * (touches_dc ? (1.0f / 8.0f) : (1.0f / 9.0f));
    }
    // Cleanup strength 5: when var == nullptr, n[i] already holds (0.625 * var_i) / nn from t2_main_merge.
    float cvar = var ? ((0.625f * var[i]) / n[i]) : n[i];
    float g = power / fmaxf(power + cvar, 1e-30f);
    float2 m = M[i];
    float ex = m.x - bgx, ey = m.y - bgy;
    __syncthreads(); // Ensure pbuf (aliased with tmp) and pilot DC bin are done before IFFT.
    buf[idx] = make_float2(bgx + ex * g, bgy + ey * g);
    __syncthreads();
    t2_fft16_shared(buf, tmp, tw, 1, 1.0f / 256.0f);
    out[i] = buf[idx].x;
}

// Deterministic overlap-add of real windowed tiles: same gather as t2_fold.
__global__ void t2_fold_real(const float *tiles, float *out, int h, int w, int oy, int ox, int nx) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= h * w) return;
    int py = i / w + 16 + oy, px = i % w + 16 + ox;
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
    out[i] = value;
}

EXPORT int dl_t2_fft16(const float2 *in, float2 *out, int count, int inverse, int device, void *stream) {
    cudaError_t status = cudaSuccess; // Native: preserve the caller-owned NVEnc CUDA context.
    if (status != cudaSuccess) return (int)status;
    t2_fft16_kernel<<<count, 256, 0, (cudaStream_t)stream>>>(in, out, count, inverse);
    return (int)cudaGetLastError();
}

EXPORT int dl_t2_main_merge(const float *ref, const float *win, const float *var, const MainArgs *args,
                            float noise_factor, float inv_cnt, float cnt_f, int divide,
                            const float2 *ws, int centered, float w00, float2 *M, float *n, float *out,
                            int tiles, int h, int w, int oy, int ox, int nx, int device, void *stream) {
    cudaError_t status = cudaSuccess; // Native: preserve the caller-owned NVEnc CUDA context.
    if (status != cudaSuccess) return (int)status;
    t2_main_merge<<<tiles, 256, 0, (cudaStream_t)stream>>>(ref, win, var, *args, noise_factor, inv_cnt, cnt_f,
                                                           divide, ws, centered, w00, M, n, out, h, w, oy, ox, nx);
    return (int)cudaGetLastError();
}

EXPORT int dl_t2_main_wiener(const float2 *M, const float *var, const float *n, const float2 *basis,
                             const float *pilot, const float *win, float *out, int tiles,
                             int h, int w, int oy, int ox, int nx, int device, void *stream) {
    cudaError_t status = cudaSuccess; // Native: preserve the caller-owned NVEnc CUDA context.
    if (status != cudaSuccess) return (int)status;
    t2_main_wiener<<<tiles, 256, 0, (cudaStream_t)stream>>>(M, var, n, basis, pilot, win, out, h, w, oy, ox, nx);
    return (int)cudaGetLastError();
}

EXPORT int dl_t2_fold_real(const float *tiles, float *out, int h, int w, int oy, int ox, int nx,
                           int device, void *stream) {
    cudaError_t status = cudaSuccess; // Native: preserve the caller-owned NVEnc CUDA context.
    if (status != cudaSuccess) return (int)status;
    t2_fold_real<<<(h * w + 255) / 256, 256, 0, (cudaStream_t)stream>>>(tiles, out, h, w, oy, ox, nx);
    return (int)cudaGetLastError();
}

// Additive capability marker: old DLLs must retain the scalar-host fallback.
EXPORT int dl_t2_main_device_dc() { return 1; }
