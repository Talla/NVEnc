// MCWiener nondefault lab-c ratio path; used_by: mcw_native.cu
// rules: stock J4 body except explicitly scaled merge ratio; default path unchanged.
template<bool Texture, int Neighbours>
__global__ void mcw_main_merge_scaled(const float *ref, const float *win, MainArgs a,
                              float noise_factor, double strength, float inv_cnt, float cnt_f, int divide,
                              const float2 *ws,
                              float2 *M, float *n, float *out, int h, int w, int oy, int ox, int nx,
                              VarModel vm, TextureOut texture = {}) {
    // The exact window DC stays on the device.
    const float w00 = ws[0].x;
    __shared__ float2 buf[272], tmp[272], tw[15];
    __shared__ float s_vscale, s_pt;
    __shared__ int s_j0, s_j1;
    int tile = blockIdx.x, tid = threadIdx.x, i = tile * 256 + tid, idx = (tid >> 4) * 17 + (tid & 15);
    if (tid < 15) tw[tid] = MCW_TW[tid];
    if (tid == 0) {
        float vs, pt; int j0, j1;
        mcw_load_var_tile(vm, tile, vs, j0, j1, pt);
        s_vscale = vs; s_pt = pt; s_j0 = j0; s_j1 = j1;
    }
    mcw_gather_window(ref, nullptr, win, tile, tid, h, w, oy, ox, nx, buf);
    __syncthreads();
    mcw_fft16_shared(buf, tmp, tw, 0, 1.0f);
    float2 r = buf[idx], acc = r, outer = r, inner = make_float2(0.0f, 0.0f);
    if constexpr (Texture) outer.x -= buf[0].x * mcw_hann_basis(tid);
    float nn = 1.0f;
    float var_i = mcw_eval_var_bin(vm.shape, tid, s_vscale, s_j0, s_j1, s_pt);
    double base_nv = double(noise_factor) * double(var_i);
    double noise = base_nv * strength;
    double e_sub = base_nv * 0.125;
    int fx = tid & 15, fy = tid >> 4;
    if (fx >= 8) fx -= 16;
    if (fy >= 8) fy -= 16;
    for (int k = 0; k < (Neighbours ? Neighbours : a.k); ++k) {
        if (Texture || k > 0) __syncthreads(); // Every thread has consumed the previous DC bin.
        mcw_gather_window(a.img[k], a.shift[k], win, tile, tid, h, w, oy, ox, nx, buf);
        __syncthreads();
        mcw_fft16_shared(buf, tmp, tw, 0, 1.0f);
        float2 z = buf[idx], z0 = buf[0];
        float angle = (2.0f * 3.14159265358979323846f / 16) *
                      (fx * a.frac[k][2 * tile] + fy * a.frac[k][2 * tile + 1]);
        float s, c; __sincosf(angle, &s, &c);
        float2 detail;
        {
            // Centred alignment: anchor the Hann-shaped brightness, ramp the detail only.
            float cx = z0.x / w00, cy = z0.y / w00;
            float2 wb = ws[tid];
            float bx = cx * wb.x - cy * wb.y, by = cx * wb.y + cy * wb.x;
            float ex = z.x - bx, ey = z.y - by;
            detail = make_float2(ex * c - ey * s, ex * s + ey * c);
            z = make_float2(detail.x + bx, detail.y + by);
        }
        float dx = z.x - r.x, dy = z.y - r.y, d2 = dx * dx + dy * dy;
        // Public strength is lab c, not the fixed variance multiplier8.
        // Compute only this ratio in FP64 for nondefault values. Overflow of
        // a nonnegative noise product yields the exact limiting weight0;
        // default1 uses the original production launcher, bit-for-bit.
        double d2p = fmax(0.0, double(d2) - e_sub);
        float al = float(d2p / fmax(d2p + noise, double(1e-30f)));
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
    n[i] = (0.625f * var_i) / nn;
    __syncthreads(); // Preserve the shared DC bin until all readers finish.
    if constexpr (Texture)
        mcw_texture_measure(make_float2(outer.x / 3.0f, outer.y / 3.0f), make_float2(inner.x / 2.0f, inner.y / 2.0f),
                            m, n[i], tile, tid, tmp, texture);
    buf[idx] = m;
    __syncthreads();
    mcw_fft16_shared(buf, tmp, tw, 1, 1.0f / 256.0f);
    out[i] = buf[idx].x;
}

