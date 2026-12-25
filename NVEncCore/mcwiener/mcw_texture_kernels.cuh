// Texture detection for the main luma cleanup (`texture=on`, lab candidate F2).
// Included from mcw_j4_kernels.cuh; the noise factor and the launches are in mcw_texture_impl.cuh.
// The five merged frames are split into two groups with independent noise: A = frames -2, 0, +2 and B = -1, +1.
// What A and B have in common, Re(A conj B), is picture; averaged over 3x3 bins and 3x3 tiles it replaces the
// pilot's own power in the Wiener gain, so faint texture is no longer mistaken for leftover noise.

constexpr float MCW_TEXTURE_GAMMA = 0.6f;             // cleanup strength; larger removes more grain and more faint texture
constexpr float MCW_TEXTURE_CALIBRATION_GAMMA = 0.3f; // gamma at which the noise factor makes flat areas as clean as texture=off
constexpr float MCW_TEXTURE_LEFTOVER = 0.2f;          // n[] holds the expected leftover noise times the cleanup strength 5
constexpr int MCW_TEXTURE_STEPS = 8;
constexpr int MCW_TEXTURE_SAMPLES = 4096;             // flat tiles measured per frame, spread evenly over the picture
constexpr int MCW_TEXTURE_MEMORY = 24;                // frames; about one second, too slow to be seen as pumping
constexpr double MCW_TEXTURE_FLAT_LIMIT = 1.5;        // merged / measured noise power; 1 is pure noise. Chosen on ten real clips
constexpr double MCW_TEXTURE_NOISE_FLOOR = 0.25;      // measured / expected noise; below it the picture is clipped, black or synthetic

struct TextureSteps { float factor[MCW_TEXTURE_STEPS]; };
struct TextureTile { float merged, noise, model; };   // summed over the bins at or above 0.125 cycles/pixel
struct TextureSums { float cleaned, textured[MCW_TEXTURE_STEPS]; };
struct TextureOut { float *common; TextureTile *tiles; };
struct TextureState { double logFactor; int frames; float noiseScale; }; // running noise factor; noiseScale = cleanup gamma * factor
struct TextureClean { const float *common; const TextureState *state; float *difference; int ny; }; // difference = textured - ordinary tile

// Bins at or above 0.125 cycles/pixel. The tile's brightness lies entirely in the nine bins below.
__device__ __forceinline__ bool mcw_texture_band(int tid) {
    int fy = tid >> 4, fx = tid & 15;
    if (fy >= 8) fy -= 16;
    if (fx >= 8) fx -= 16;
    return fx * fx + fy * fy >= 4;
}

// Sum over the 256 threads of a tile; the result is valid in thread 0.
__device__ __forceinline__ float mcw_texture_sum(float v, int tid, float *warps) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if ((tid & 31) == 0) warps[tid >> 5] = v;
    __syncthreads();
    if (tid == 0) for (int warp = 1; warp < 8; ++warp) v += warps[warp];
    __syncthreads();
    return v;
}

// Merge kernel, one tile: store the common power of the two groups and the tile's merged, measured and expected noise power.
// a and b are the group means without the tile's brightness.
__device__ __forceinline__ void mcw_texture_measure(float2 a, float2 b, float2 merged, float n,
                                                    int tile, int tid, float2 *tmp, TextureOut out) {
    __shared__ TextureTile warps[8];
    out.common[tile * 256 + tid] = mcw_smooth_bins(a.x * b.x + a.y * b.y, tid, reinterpret_cast<float *>(tmp));
    const float dx = a.x - b.x, dy = a.y - b.y;
    // White noise v per frame gives A-B the power v(1/3 + 1/2) and the five-frame mean v/5: ratio 6/25.
    TextureTile sums = {};
    if (mcw_texture_band(tid))
        sums = {merged.x * merged.x + merged.y * merged.y, (dx * dx + dy * dy) * (6.0f / 25.0f), MCW_TEXTURE_LEFTOVER * n};
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sums.merged += __shfl_down_sync(0xffffffffu, sums.merged, off);
        sums.noise += __shfl_down_sync(0xffffffffu, sums.noise, off);
        sums.model += __shfl_down_sync(0xffffffffu, sums.model, off);
    }
    if ((tid & 31) == 0) warps[tid >> 5] = sums;
    __syncthreads();
    if (tid) return;
    for (int warp = 1; warp < 8; ++warp) {
        sums.merged += warps[warp].merged;
        sums.noise += warps[warp].noise;
        sums.model += warps[warp].model;
    }
    out.tiles[tile] = sums;
}

// Common power of one bin summed over up to three tiles above each other; zero outside the grid.
__device__ __forceinline__ float mcw_texture_column(const float *common, int tx, int ty, int tid, int nx, int ny) {
    if (tx < 0 || tx >= nx) return 0.0f;
    const float *bin = common + (ty * nx + tx) * 256 + tid;
    float sum = *bin;
    if (ty > 0) sum += bin[-256 * nx];
    if (ty < ny - 1) sum += bin[256 * nx];
    return sum;
}

// Average over the 3x3 neighbouring tiles (fewer at the edge of the grid) from three such columns.
__device__ __forceinline__ float mcw_texture_signal(float left, float middle, float right, int tx, int ty, int nx, int ny) {
    const int columns = 1 + (tx > 0) + (tx < nx - 1), rows = 1 + (ty > 0) + (ty < ny - 1);
    return fmaxf((left + middle + right) / (columns * rows), 0.0f);
}

__device__ __forceinline__ float mcw_texture_gain(float signal, float noise) {
    return signal / fmaxf(signal + noise, 1e-30f);
}

// Tiles whose 3x3 neighbourhood holds little more than noise. The outer three rows and columns contain mirrored picture.
struct TextureFlat {
    const TextureTile *tiles;
    int nx, ny;
    __device__ bool operator()(int tile) const {
        const int y = tile / nx, x = tile % nx;
        if (y < 3 || y >= ny - 3 || x < 3 || x >= nx - 3) return false;
        double merged = 0, noise = 0, model = 0;
        for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
            const TextureTile t = tiles[(y + dy) * nx + x + dx];
            merged += t.merged; noise += t.noise; model += t.model;
        }
        return noise > MCW_TEXTURE_NOISE_FLOOR * model && merged <= MCW_TEXTURE_FLAT_LIMIT * noise;
    }
};

// For a sample of the flat tiles: power left by the ordinary cleanup and by texture detection at every noise factor step.
__global__ void mcw_texture_calibrate(const int *flat, const int *flat_count, const float2 *M, const float *n, const float *common,
                                      const float *pilot, int h, int w, int oy, int ox,
                                      TextureSteps steps, TextureSums *out, int nx, int ny) {
    const int count = *flat_count, block = blockIdx.x;
    if (block >= count) return;
    __shared__ float2 buf[272], tmp[272], tw[15];
    __shared__ float warps[8];
    const int tile = flat[count > MCW_TEXTURE_SAMPLES ? int((long long)block * count / MCW_TEXTURE_SAMPLES) : block];
    const int tid = threadIdx.x, i = tile * 256 + tid, idx = (tid >> 4) * 17 + (tid & 15);
    if (tid < 15) tw[tid] = MCW_TW[tid];
    // The ordinary cleanup of this tile as in mcw_main_wiener.
    mcw_gather_window_c(pilot, nullptr, tile, tid, h, w, oy, ox, nx, buf);
    __syncthreads();
    mcw_fft16_shared(buf, tmp, tw, 0, 1.0f);
    const float2 p = buf[idx], m = M[i];
    const float dx = p.x - buf[0].x * mcw_hann_basis(tid);
    const float g = mcw_texture_gain(mcw_smooth_bins(dx * dx + p.y * p.y, tid, reinterpret_cast<float *>(tmp)), n[i]);
    __syncthreads();
    buf[idx] = make_float2(m.x * g, m.y * g);
    __syncthreads();
    // Only the real part of the cleaned tile is used, which is the Hermitian part of its spectrum.
    const float2 mirrored = buf[((-(tid >> 4)) & 15) * 17 + ((-tid) & 15)];
    const float2 c = make_float2(0.5f * (m.x * g + mirrored.x), 0.5f * (m.y * g - mirrored.y));
    const bool band = mcw_texture_band(tid);
    const float left = mcw_texture_sum(band ? c.x * c.x + c.y * c.y : 0.0f, tid, warps);
    if (tid == 0) out[block].cleaned = left;
    const int tx = tile % nx, ty = tile / nx;
    const float signal = mcw_texture_signal(mcw_texture_column(common, tx - 1, ty, tid, nx, ny), mcw_texture_column(common, tx, ty, tid, nx, ny),
                                            mcw_texture_column(common, tx + 1, ty, tid, nx, ny), tx, ty, nx, ny);
    const float power = band ? m.x * m.x + m.y * m.y : 0.0f;
    for (int j = 0; j < MCW_TEXTURE_STEPS; ++j) {
        const float g = mcw_texture_gain(signal, MCW_TEXTURE_CALIBRATION_GAMMA * steps.factor[j] * MCW_TEXTURE_LEFTOVER * n[i]);
        const float sum = mcw_texture_sum(power * g * g, tid, warps);
        if (tid == 0) out[block].textured[j] = sum;
    }
}

// Sum over the 256 threads of the block; the result is valid in thread 0.
__device__ __forceinline__ double mcw_texture_total(double v, double *warps) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if ((threadIdx.x & 31) == 0) warps[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) for (int warp = 1; warp < 8; ++warp) v += warps[warp];
    __syncthreads();
    return v;
}

// One block. Finds the factor at which texture detection leaves as much power as the ordinary cleanup (more factor, less
// power) and averages it in the log domain: plain mean of the first frames, then an exponential average.
__global__ void mcw_texture_update(const TextureSums *tiles, const int *flat_count, int min_count, TextureSteps steps, TextureState *state) {
    __shared__ double warps[8];
    const int count = *flat_count, samples = min(count, MCW_TEXTURE_SAMPLES);
    if (count < min_count) return;
    double cleaned = 0, textured[MCW_TEXTURE_STEPS] = {};
    for (int s = threadIdx.x; s < samples; s += 256) {
        cleaned += tiles[s].cleaned;
        for (int j = 0; j < MCW_TEXTURE_STEPS; ++j) textured[j] += tiles[s].textured[j];
    }
    cleaned = mcw_texture_total(cleaned, warps);
    for (int j = 0; j < MCW_TEXTURE_STEPS; ++j) textured[j] = mcw_texture_total(textured[j], warps);
    if (threadIdx.x) return;
    const float *step = steps.factor;
    int j = 0;
    while (j < MCW_TEXTURE_STEPS && textured[j] > cleaned) ++j;
    double measured = log(double(step[min(j, MCW_TEXTURE_STEPS - 1)]));
    if (j > 0 && j < MCW_TEXTURE_STEPS) {
        const double above = sqrt(textured[j - 1]), below = sqrt(textured[j]);
        const double t = (above - sqrt(cleaned)) / (above - below), start = log(double(step[j - 1]));
        measured = start + t * (measured - start);
    }
    ++state->frames;
    state->logFactor += (measured - state->logFactor) / min(state->frames, MCW_TEXTURE_MEMORY);
    state->noiseScale = float(MCW_TEXTURE_GAMMA * exp(state->logFactor));
}

