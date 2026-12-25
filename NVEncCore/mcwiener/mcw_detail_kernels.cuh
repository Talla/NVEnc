// Main-luma detail add-back, candidate K; used_by: mcw_native.cu (only when detail is on).
// rules: reads pilot/count/control, never writes them; four pilot grids shifted by 0/4 pixels;
// delta = mean of G*(fold(K)-control), band-limited, joined to Y after the coarse recombine.
// Lab reference: denoise-lab mcwiener-five-knee-2026-12-25/knee.py (arm K).

// The 92 unique half-plane bins with radius in [.125,.50) cycles/pixel.
__constant__ unsigned char MCW_DETAIL_BINS[92] = {
    2,3,4,5,6,7,18,19,20,21,22,23,25,26,27,28,29,30,32,33,34,35,36,37,38,39,41,42,43,44,45,46,
    47,48,49,50,51,52,53,54,55,57,58,59,60,61,62,63,64,65,66,67,68,69,70,74,75,76,77,78,79,80,81,82,
    83,84,85,86,90,91,92,93,94,95,96,97,98,99,100,101,107,108,109,110,111,112,113,114,115,125,126,127};

__device__ __forceinline__ float mcw_smoothstep(float x) {
    x = fminf(1.0f, fmaxf(0.0f, x));
    return x * x * (3.0f - 2.0f * x);
}

// One shifted grid: oy/ox are the engine jitter minus the grid offset (may be negative, gather mirrors).
// count holds 5u on the unshifted grid (same nx/ny); u is read at tile+dy/2, +dx/2 (dy,dx in {0,1}), edges clamped.
__global__ void __launch_bounds__(256, 6) mcw_detail_k_tiles(const float *pilot, const float *count, float *tiles, float *gate,
                                                            int h, int w, int oy, int ox, int nx, int ny, int dy, int dx) {
    __shared__ float2 buf[272], tmp[272], tw[15];
    __shared__ float middle[2];
    const int tile = blockIdx.x, tid = threadIdx.x, idx = (tid >> 4) * 17 + (tid & 15);
    if (tid < 15) tw[tid] = MCW_TW[tid];
    mcw_gather_window_c(pilot, nullptr, tile, tid, h, w, oy, ox, nx, buf);
    __syncthreads();
    mcw_fft16_shared(buf, tmp, tw, 0, 1.0f);
    const float2 z = buf[idx];
    const float basis = mcw_hann_basis(tid);
    const float bg = basis != 0.0f ? buf[0].x * basis : 0.0f;
    const float ex = z.x - bg, ey = z.y;
    float power = ex * ex + ey * ey;
    float *s = reinterpret_cast<float *>(tmp);
    s[tid] = tid ? power : 0.0f;
    __syncthreads();
    const int fy = tid >> 4, fx = tid & 15;
    if (tid != 0) {
        float sum = 0.0f;
        #pragma unroll
        for (int j = -1; j <= 1; ++j) {
            #pragma unroll
            for (int i = -1; i <= 1; ++i) sum += s[(((fy + j) & 15) << 4) + ((fx + i) & 15)];
        }
        const bool touches_dc = (fy <= 1 || fy == 15) && (fx <= 1 || fx == 15);
        power = sum * (touches_dc ? (1.0f / 8.0f) : (1.0f / 9.0f));
    }
    const int ty = tile / nx, tx = tile % nx, y1 = min(ty + dy, ny - 1), x1 = min(tx + dx, nx - 1);
    const float u = (count[(ty * nx + tx) * 256 + tid] + count[(ty * nx + x1) * 256 + tid] +
                     count[(y1 * nx + tx) * 256 + tid] + count[(y1 * nx + x1) * 256 + tid]) * 0.05f;
    const float safe_u = fmaxf(u, 1e-30f);
    __syncthreads(); // Smoothing reads done before the ratios overwrite them.
    s[tid] = power / safe_u;
    __syncthreads();
    if (tid < 92) { // Median of 92: the two middle ranks, ties broken by position.
        const float v = s[MCW_DETAIL_BINS[tid]];
        int rank = 0;
        for (int k = 0; k < 92; ++k) {
            const float other = s[MCW_DETAIL_BINS[k]];
            rank += other < v || (other == v && k < tid);
        }
        if (rank == 45) middle[0] = v;
        if (rank == 46) middle[1] = v;
    }
    __syncthreads();
    if (tid == 0) gate[tile] = mcw_smoothstep((0.5f * (middle[0] + middle[1]) - 4.0f) * 0.25f);
    const float ky = float(fy < 8 ? fy : fy - 16), kx = float(fx < 8 ? fx : fx - 16);
    const float radius = sqrtf(ky * ky + kx * kx) * 0.0625f;
    const float boost = 1.20f + 0.05f * mcw_smoothstep((radius - 0.1875f) * 16.0f);
    const float k = fminf(1.0f, boost * power / (power + 5.0f * safe_u));
    buf[idx] = make_float2(bg + ex * k, ey * k);
    __syncthreads();
    mcw_fft16_shared(buf, tmp, tw, 1, 1.0f / 256.0f);
    tiles[tile * 256 + tid] = buf[idx].x;
}

// Overlap-add the K tiles and the Hann-folded gate, accumulate a quarter of G*(K-control).
__global__ void mcw_detail_fold(const float *tiles, const float *gate, const float *control, float *delta,
                                int h, int w, int oy, int ox, int nx, int first) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= h * w) return;
    const int py = i / w + 16 + oy, px = i % w + 16 + ox;
    const int ty = py / 8, tx = px / 8;
    float value = 0.0f, g = 0.0f;
    #pragma unroll
    for (int dy = 0; dy <= 1; ++dy) {
        #pragma unroll
        for (int dx = 0; dx <= 1; ++dx) {
            const int tile = (ty - dy) * nx + tx - dx;
            const int by = py - (ty - dy) * 8, bx = px - (tx - dx) * 8;
            value += tiles[tile * 256 + by * 16 + bx];
            g += gate[tile] * (MCW_HANN1D[by] * MCW_HANN1D[bx]);
        }
    }
    const float d = 0.25f * g * (value - control[i]);
    delta[i] = first ? d : delta[i] + d;
}

// Radial band on the unpadded R2C half plane, including the 1/(h*w) normalisation.
__global__ void mcw_detail_band(float2 *spectrum, int h, int w) {
    const int i = blockIdx.x * 256 + threadIdx.x, pitch = w / 2 + 1;
    if (i >= h * pitch) return;
    const int y = i / pitch, x = i % pitch;
    const float fy = float(y < (h + 1) / 2 ? y : y - h) / h, fx = float(x) / w;
    const float r = hypotf(fy, fx);
    const float v = mcw_smoothstep((r - 0.10f) / 0.025f) * mcw_smoothstep((0.5f - r) / 0.05f) / (float(h) * w);
    spectrum[i].x *= v;
    spectrum[i].y *= v;
}

// tiles: nx*ny*256, gate: nx*ny, delta: h*w; all ordered on the caller's stream.
static void mcw_detail_delta(const float *pilot, const float *count, const float *control, float *tiles, float *gate,
                             float *delta, int h, int w, int oy, int ox, int nx, int ny, cudaStream_t stream) {
    for (int grid = 0; grid < 4; ++grid) {
        const int dy = grid >> 1, dx = grid & 1, sy = oy - 4 * dy, sx = ox - 4 * dx;
        mcw_detail_k_tiles<<<nx * ny, 256, 0, stream>>>(pilot, count, tiles, gate, h, w, sy, sx, nx, ny, dy, dx);
        mcw_detail_fold<<<(h * w + 255) / 256, 256, 0, stream>>>(tiles, gate, control, delta, h, w, sy, sx, nx, grid == 0);
    }
}

// Band-limit delta in place; spectrum is h*(w/2+1), plans are h x w R2C and C2R on the same stream.
static cufftResult mcw_detail_bandpass(float *delta, float2 *spectrum, cufftHandle forward, cufftHandle inverse,
                                       int h, int w, cudaStream_t stream) {
    const cufftResult status = cufftExecR2C(forward, delta, spectrum);
    if (status != CUFFT_SUCCESS) return status;
    mcw_detail_band<<<(h * (w / 2 + 1) + 255) / 256, 256, 0, stream>>>(spectrum, h, w);
    return cufftExecC2R(inverse, spectrum, delta);
}
