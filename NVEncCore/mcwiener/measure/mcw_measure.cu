#include "mcw_measure.h"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
#include <cufft.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace mcw::measure {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr int kLevelBins = 64;
constexpr double kCentralRadius = 0.5;
constexpr int kPsdTile = 32;
constexpr int kPsdStep = 16;
constexpr int kPsdHalfCols = kPsdTile / 2 + 1; // 17
constexpr int kPsdHalfBins = kPsdTile * kPsdHalfCols; // 544
constexpr int kTileBatch = 2048;
constexpr int kMinBinCount = 2000;
constexpr int kCorrCrop = 768;
constexpr int kCorrPad = 32;
constexpr const char* kPlaneNames[3] = { "Y", "Cb", "Cr" };
constexpr int kMaxCorrLag = 24;
constexpr int kMaxBlocks = 512;        // grid cap of grid_blocks(); one fixed-order partial per block
constexpr double kCarryFloor = 0.1;     // smallest (N - c_N) / N accepted by the carry-over corrections
constexpr double kCorrMinThr = 0.01;

constexpr int kMinFitFrames = 20;
constexpr int kMinValFrames = 15;
constexpr double kNoiseTol = 0.10;
constexpr double kFailPixelShare = 0.10;
constexpr double kSpectrumCorrMin = 0.95;
constexpr double kShapeDevMax = 0.05;

constexpr double kDriftWarn = 0.05;
constexpr double kFlickerWarn = 0.01;
constexpr double kClipWarn = 0.01;
constexpr double kClipFail = 0.05;
constexpr double kCrushWarn = 0.01;
constexpr double kCrushFail = 0.25;
constexpr double kDarkMedianWarnTv = 0.08;
constexpr double kDarkMedianWarnPc = 0.02;
constexpr double kFlatnessWarn8Bit = 2.0;
constexpr double kFlatnessFail8Bit = 6.0;
constexpr double kHeterogeneityRatioWarn = 3.0;
constexpr double kHeterogeneitySigmaWarn = 3.0;
constexpr double kCoverLo = 0.12;
constexpr double kCoverHi = 0.70;
constexpr double kLevelSame = 0.03;

inline void ck(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("mcw_measure CUDA error: ") + cudaGetErrorString(e));
}

inline void fk(cufftResult e) {
    if (e != CUFFT_SUCCESS) throw std::runtime_error("mcw_measure cuFFT error " + std::to_string(int(e)));
}

template <class T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;

    DevBuf() = default;
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : ptr(o.ptr), count(o.count) { o.ptr = nullptr; o.count = 0; }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr; count = o.count;
            o.ptr = nullptr; o.count = 0;
        }
        return *this;
    }

    void alloc(size_t n) {
        if (n <= count && ptr) return;
        reset();
        if (n > 0) {
            ck(cudaMalloc(&ptr, n * sizeof(T)));
            count = n;
        }
    }

    void zero(size_t n, cudaStream_t s) {
        if (n > 0) ck(cudaMemsetAsync(ptr, 0, n * sizeof(T), s));
    }

    void put(const std::vector<T>& v, cudaStream_t s) {
        alloc(v.size());
        if (!v.empty()) ck(cudaMemcpyAsync(ptr, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice, s));
    }

    std::vector<T> get(size_t n, cudaStream_t s) const {
        std::vector<T> out(n);
        if (n > 0) {
            ck(cudaMemcpyAsync(out.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost, s));
            ck(cudaStreamSynchronize(s));
        }
        return out;
    }

    void reset() noexcept {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
        }
        count = 0;
    }
};

// -------------------- Device helpers & kernels --------------------

__device__ __forceinline__ unsigned read_code(const PlaneView& v, int y, int x) {
    const char* row = reinterpret_cast<const char*>(v.ptr) + size_t(y) * v.pitch;
    const int idx = x * v.step;
    const unsigned raw = (v.bytes == 1)
        ? static_cast<unsigned>(reinterpret_cast<const uint8_t*>(row)[idx])
        : static_cast<unsigned>(reinterpret_cast<const uint16_t*>(row)[idx]);
    return raw >> v.shift;
}

__device__ __forceinline__ double read_norm(const PlaneView& v, int y, int x) {
    const unsigned code = read_code(v, y, x);
    const double inv_max = 1.0 / double((1u << v.bits) - 1u);
    return double(code) * inv_max;
}

// Both reductions reuse one static shared array per call site. The entry barrier keeps a slow warp that still
// reads sm[0] of the previous call from racing with the next call's writes.
__device__ __forceinline__ double block_reduce_sum_f64(double val) {
    __shared__ double sm[8];
    __syncthreads();
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, off);
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) sm[warp] = val;
    __syncthreads();
    double out = 0.0;
    if (warp == 0) {
        out = (lane < 8) ? sm[lane] : 0.0;
        for (int off = 4; off > 0; off >>= 1) {
            out += __shfl_down_sync(0xffffffffu, out, off);
        }
        if (lane == 0) sm[0] = out;
    }
    __syncthreads();
    return sm[0];
}

__device__ __forceinline__ unsigned long long block_reduce_sum_u64(unsigned long long val) {
    __shared__ unsigned long long sm[8];
    __syncthreads();
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, off);
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) sm[warp] = val;
    __syncthreads();
    unsigned long long out = 0;
    if (warp == 0) {
        out = (lane < 8) ? sm[lane] : 0ull;
        for (int off = 4; off > 0; off >>= 1) {
            out += __shfl_down_sync(0xffffffffu, out, off);
        }
        if (lane == 0) sm[0] = out;
    }
    __syncthreads();
    return sm[0];
}

// Fixed-order second stage for the per-block partials: thread s sums part[s * kMaxBlocks + b] for b < nblocks in
// block order, so every double sum is reproducible (no floating-point atomics). acc != 0 adds to out (cross-frame sums).
__global__ void reduce_partials_kernel(const double* part, int nblocks, double* out, int acc) {
    const double* row = part + size_t(threadIdx.x) * kMaxBlocks;
    double s = 0.0;
    for (int b = 0; b < nblocks; ++b) s += row[b];
    out[threadIdx.x] = acc ? out[threadIdx.x] + s : s;
}

__global__ void y_full_sum_kernel(PlaneView v, double* part) {
    double s = 0.0;
    const int n = v.width * v.height;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        s += read_norm(v, i / v.width, i % v.width);
    }
    double bsum = block_reduce_sum_f64(s);
    if (threadIdx.x == 0) part[blockIdx.x] = bsum;
}

__global__ void y_pair_diff_sq_kernel(
    PlaneView v, const uint8_t* prev_packed, double m_cur, double m_prev, double* part) {
    double s = 0.0;
    const int n = v.width * v.height;
    const double inv_max = 1.0 / double((1u << v.bits) - 1u);
    const uint16_t* prev_u16 = reinterpret_cast<const uint16_t*>(prev_packed);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const double cur = read_norm(v, i / v.width, i % v.width);
        const unsigned pcode = (v.bytes == 1) ? static_cast<unsigned>(prev_packed[i]) : static_cast<unsigned>(prev_u16[i]);
        const double prev = double(pcode) * inv_max;
        const double d = (cur - m_cur) - (prev - m_prev);
        s += d * d;
    }
    double bsum = block_reduce_sum_f64(s);
    if (threadIdx.x == 0) part[blockIdx.x] = bsum;
}

__global__ void pack_plane_u8_kernel(PlaneView v, uint8_t* out) {
    const int n = v.width * v.height;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        out[i] = static_cast<uint8_t>(read_code(v, i / v.width, i % v.width));
    }
}

__global__ void pack_plane_u16_kernel(PlaneView v, uint16_t* out) {
    const int n = v.width * v.height;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        out[i] = static_cast<uint16_t>(read_code(v, i / v.width, i % v.width));
    }
}

__global__ void y_qa_central_sum_kernel(
    PlaneView v, const uint8_t* central_mask,
    unsigned top_code, unsigned bot_code,
    double* part, unsigned long long* out_clip_cnt, unsigned long long* out_crush_cnt) {
    double fs = 0.0, cs = 0.0;
    unsigned long long cc = 0, cr = 0;
    const int n = v.width * v.height;
    const double inv_max = 1.0 / double((1u << v.bits) - 1u);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const unsigned code = read_code(v, i / v.width, i % v.width);
        const double x = double(code) * inv_max;
        fs += x;
        if (central_mask[i]) cs += x;
        if (code >= top_code) ++cc;
        if (code <= bot_code) ++cr;
    }
    double bfs = block_reduce_sum_f64(fs);
    double bcs = block_reduce_sum_f64(cs);
    unsigned long long bcc = block_reduce_sum_u64(cc);
    unsigned long long bcr = block_reduce_sum_u64(cr);
    if (threadIdx.x == 0) {
        part[blockIdx.x] = bfs;                 // slot 0: full-frame sum
        part[kMaxBlocks + blockIdx.x] = bcs;    // slot 1: central sum
        atomicAdd(out_clip_cnt, bcc);
        atomicAdd(out_crush_cnt, bcr);
    }
}

__global__ void plane_central_sum_kernel(PlaneView v, const uint8_t* central_mask, double* part) {
    double cs = 0.0;
    const int n = v.width * v.height;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        if (central_mask[i]) {
            cs += read_norm(v, i / v.width, i % v.width);
        }
    }
    double bcs = block_reduce_sum_f64(cs);
    if (threadIdx.x == 0) part[blockIdx.x] = bcs;
}

__global__ void welford_update_kernel(PlaneView v, double m_t, double* mean_u, double* M2_u, int n_frames) {
    const int n = v.width * v.height;
    const double inv_n = 1.0 / double(n_frames);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const double u = read_norm(v, i / v.width, i % v.width) - m_t;
        const double old_mu = mean_u[i];
        const double delta = u - old_mu;
        const double mu = old_mu + delta * inv_n;
        mean_u[i] = mu;
        M2_u[i] += delta * (u - mu);
    }
}

__global__ void extract_tiles_frame_kernel(
    PlaneView v, double m_t, const int2* corners, const double* hann32, double* out_tiles) {
    const int tile = blockIdx.x;
    const int tid = threadIdx.x; // 256 threads
    const int2 c = corners[tile];
    __shared__ double s_vals[1024];
    __shared__ double s_mean;
    double local_sum = 0.0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int pix = tid + k * 256;
        const int ly = pix >> 5;
        const int lx = pix & 31;
        const double val = read_norm(v, c.y + ly, c.x + lx) - m_t;
        s_vals[pix] = val;
        local_sum += val;
    }
    const double tsum = block_reduce_sum_f64(local_sum);
    if (tid == 0) s_mean = tsum / 1024.0;
    __syncthreads();
    const double m = s_mean;
    double* dst = out_tiles + size_t(tile) * 1024;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int pix = tid + k * 256;
        dst[pix] = (s_vals[pix] - m) * hann32[pix];
    }
}

__global__ void extract_tiles_f64_kernel(
    const double* img, int w, const int2* corners, const double* hann32, double* out_tiles) {
    const int tile = blockIdx.x;
    const int tid = threadIdx.x;
    const int2 c = corners[tile];
    __shared__ double s_vals[1024];
    __shared__ double s_mean;
    double local_sum = 0.0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int pix = tid + k * 256;
        const int ly = pix >> 5;
        const int lx = pix & 31;
        const double val = img[(c.y + ly) * w + (c.x + lx)];
        s_vals[pix] = val;
        local_sum += val;
    }
    const double tsum = block_reduce_sum_f64(local_sum);
    if (tid == 0) s_mean = tsum / 1024.0;
    __syncthreads();
    const double m = s_mean;
    double* dst = out_tiles + size_t(tile) * 1024;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int pix = tid + k * 256;
        dst[pix] = (s_vals[pix] - m) * hann32[pix];
    }
}

__global__ void accum_fft_sum_kernel(const cufftDoubleComplex* z, cufftDoubleComplex* sum_fft, int count) {
    const int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        sum_fft[i].x += z[i].x;
        sum_fft[i].y += z[i].y;
    }
}

__global__ void accum_power_bins_kernel(const cufftDoubleComplex* z, int n_tiles, double* sum_power_bins) {
    const int bin = blockIdx.x; // 0..543
    double s = 0.0;
    for (int t = threadIdx.x; t < n_tiles; t += blockDim.x) {
        const cufftDoubleComplex c = z[size_t(t) * kPsdHalfBins + bin];
        s += c.x * c.x + c.y * c.y;
    }
    double bsum = block_reduce_sum_f64(s);
    if (threadIdx.x == 0) sum_power_bins[bin] += bsum;
}

__global__ void combine_nps_bins_kernel(
    const cufftDoubleComplex* z_ubar, const cufftDoubleComplex* sum_fft_chunk,
    int n_tiles, int k_frames, double* sum_power_bins) {
    const int bin = blockIdx.x; // 0..543
    double s = 0.0;
    for (int t = threadIdx.x; t < n_tiles; t += blockDim.x) {
        const cufftDoubleComplex zu = z_ubar[size_t(t) * kPsdHalfBins + bin];
        const cufftDoubleComplex sf = sum_fft_chunk[size_t(t) * kPsdHalfBins + bin];
        const double zu2 = zu.x * zu.x + zu.y * zu.y;
        const double cross = zu.x * sf.x + zu.y * sf.y;
        s += double(k_frames) * zu2 - 2.0 * cross;
    }
    double bsum = block_reduce_sum_f64(s);
    if (threadIdx.x == 0) sum_power_bins[bin] += bsum;
}

__device__ __forceinline__ int reflect_idx(int i, int n) {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i;
        if (i >= n) i = 2 * n - 2 - i;
    }
    return i;
}

__global__ void crop_reflect_pad_kernel(
    PlaneView v, int y0, int x0, int ch, int cw, int pad_y, int pad_x, int hp, int wp, double* out_pad) {
    const int n = hp * wp;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int py = i / wp;
        const int px = i % wp;
        const int iy = reflect_idx(py - pad_y, ch);
        const int ix = reflect_idx(px - pad_x, cw);
        out_pad[i] = read_norm(v, y0 + iy, x0 + ix);
    }
}

__global__ void apply_hf_tf_kernel(cufftDoubleComplex* spec, const double* tf, int n) {
    const int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const double g = tf[i];
        spec[i].x *= g;
        spec[i].y *= g;
    }
}

__global__ void extract_hf_and_stats_kernel(
    const double* pad_out, int wp, int pad_y, int pad_x, int ch, int cw, double inv_area,
    float* h_prev, double* h_mean, double* h_M2, double* part, int t_idx) {
    double diff_sum = 0.0;
    const int n = ch * cw;
    const double inv_n = 1.0 / double(t_idx + 1);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int y = i / cw;
        const int x = i % cw;
        // Match bands.py .astype(np.float32) before float64 difference/variance
        const float cur_f32 = static_cast<float>(pad_out[(y + pad_y) * wp + (x + pad_x)] * inv_area);
        const double cur = static_cast<double>(cur_f32);
        const double old_mu = h_mean[i];
        const double delta = cur - old_mu;
        const double mu = old_mu + delta * inv_n;
        h_mean[i] = mu;
        h_M2[i] += delta * (cur - mu);
        if (t_idx > 0) {
            const double d = cur - static_cast<double>(h_prev[i]);
            diff_sum += d * d;
        }
        h_prev[i] = cur_f32;
    }
    if (t_idx > 0) {
        double bsum = block_reduce_sum_f64(diff_sum);
        if (threadIdx.x == 0) part[blockIdx.x] = bsum;
    }
}

__global__ void sum_f64_array_kernel(const double* a, int n, double* part) {
    double s = 0.0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        s += a[i];
    }
    double bsum = block_reduce_sum_f64(s);
    if (threadIdx.x == 0) part[blockIdx.x] = bsum;
}

__global__ void sum_f64_crop_kernel(const double* a, int w, int y0, int x0, int ch, int cw, double* part) {
    double s = 0.0;
    const size_t c_npix = size_t(ch) * cw;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < c_npix; i += size_t(gridDim.x) * blockDim.x) {
        const int y = int(i / cw);
        const int x = int(i % cw);
        s += a[size_t(y0 + y) * w + (x0 + x)];
    }
    double bsum = block_reduce_sum_f64(s);
    if (threadIdx.x == 0) part[blockIdx.x] = bsum;
}

__global__ void full_band_lag_kernel(
    PlaneView v, double m_t, int y0, int x0, int ch, int cw,
    int win_t, int active_lags, float* corr_ring, double* part) {
    const size_t c_npix = size_t(ch) * cw;
    const int slot_cur = win_t % (kMaxCorrLag + 1);
    double local_lag[kMaxCorrLag];
    for (int k = 0; k < active_lags; ++k) local_lag[k] = 0.0;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < c_npix; i += size_t(gridDim.x) * blockDim.x) {
        const int y = int(i / cw);
        const int x = int(i % cw);
        const float cur_f32 = static_cast<float>(read_norm(v, y0 + y, x0 + x) - m_t);
        const double cur = static_cast<double>(cur_f32);
        corr_ring[size_t(slot_cur) * c_npix + i] = cur_f32;
        for (int k = 0; k < active_lags; ++k) {
            const int slot_prev = (win_t - (k + 1)) % (kMaxCorrLag + 1);
            const double prev = static_cast<double>(corr_ring[size_t(slot_prev) * c_npix + i]);
            const double d = cur - prev;
            local_lag[k] += d * d;
        }
    }
    for (int k = 0; k < active_lags; ++k) {
        const double bsum = block_reduce_sum_f64(local_lag[k]);
        if (threadIdx.x == 0) part[size_t(k) * kMaxBlocks + blockIdx.x] = bsum;
    }
}

// Per-level-bin variance statistics. Deterministic: the pixels of one 256-pixel round are binned into shared
// memory first, then thread b (< kLevelBins) adds the entries of its bin in pixel order; the per-block bin sums go
// to part_nlf[bin * kMaxBlocks + block] and are summed in block order by reduce_partials_kernel.
// Requires blockDim.x == 256.
__global__ void nlf_bin_kernel(
    const double* mean_u_y, double mean_m_y, const double* M2_p, const uint8_t* central_p,
    int h_y, int w_y, int h_p, int w_p, int sx, int sy, int n_frames,
    double* part_nlf, unsigned long long* out_nlf_cnt,
    double* part_cvar, unsigned long long* out_central_cnt) {
    __shared__ double s_sum[kLevelBins];
    __shared__ unsigned long long s_cnt[kLevelBins];
    __shared__ int s_bin[256];
    __shared__ double s_val[256];
    if (threadIdx.x < kLevelBins) {
        s_sum[threadIdx.x] = 0.0;
        s_cnt[threadIdx.x] = 0ull;
    }
    __syncthreads();

    double cvar = 0.0;
    unsigned long long ccnt = 0ull;
    const int n = h_p * w_p;
    const double inv_nm1 = 1.0 / double(max(n_frames - 1, 1));
    const double inv_sub = 1.0 / double(sx * sy);
    const int stride = gridDim.x * blockDim.x;

    for (int base = blockIdx.x * blockDim.x; base < n; base += stride) {
        const int i = base + threadIdx.x;
        int bin = -1;
        double var_px = 0.0;
        if (i < n && central_p[i]) {
            const int y = i / w_p;
            const int x = i % w_p;
            double lv = 0.0;
            if (sx == 1 && sy == 1) {
                lv = mean_u_y[y * w_y + x] + mean_m_y;
            } else {
                double acc = 0.0;
                for (int dy = 0; dy < sy; ++dy) {
                    for (int dx = 0; dx < sx; ++dx) {
                        acc += mean_u_y[(y * sy + dy) * w_y + (x * sx + dx)];
                    }
                }
                lv = acc * inv_sub + mean_m_y;
            }
            bin = static_cast<int>(floor(lv * double(kLevelBins)));
            if (bin < 0) bin = 0;
            if (bin >= kLevelBins) bin = kLevelBins - 1;
            var_px = M2_p[i] * inv_nm1;
            cvar += var_px;
            ++ccnt;
        }
        s_bin[threadIdx.x] = bin;
        s_val[threadIdx.x] = var_px;
        __syncthreads();
        if (threadIdx.x < kLevelBins) {
            double a = s_sum[threadIdx.x];
            unsigned long long c = s_cnt[threadIdx.x];
            for (int j = 0; j < 256; ++j) {
                if (s_bin[j] == int(threadIdx.x)) {
                    a += s_val[j];
                    ++c;
                }
            }
            s_sum[threadIdx.x] = a;
            s_cnt[threadIdx.x] = c;
        }
        __syncthreads();
    }
    if (threadIdx.x < kLevelBins) {
        part_nlf[size_t(threadIdx.x) * kMaxBlocks + blockIdx.x] = s_sum[threadIdx.x];
        if (s_cnt[threadIdx.x] > 0) atomicAdd(&out_nlf_cnt[threadIdx.x], s_cnt[threadIdx.x]);
    }
    double bcvar = block_reduce_sum_f64(cvar);
    unsigned long long bccnt = block_reduce_sum_u64(ccnt);
    if (threadIdx.x == 0) {
        part_cvar[blockIdx.x] = bcvar;
        atomicAdd(out_central_cnt, bccnt);
    }
}

__global__ void y_flatness_hp17_kernel(
    const double* mean_u_y, double mean_m_y, const double* M2_y, const uint8_t* central_y,
    int h, int w, int n_frames, double* part, float* out_central_levels, float* out_central_sigmas,
    const int* central_indices, int n_central) {
    double hp_sq = 0.0;
    const double inv_nm1 = 1.0 / double(max(n_frames - 1, 1));
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < n_central; k += gridDim.x * blockDim.x) {
        const int idx = central_indices[k];
        const int y = idx / w;
        const int x = idx % w;
        const double center_val = (mean_u_y[idx] + mean_m_y) * 255.0;
        double box = 0.0;
        for (int dy = -8; dy <= 8; ++dy) {
            const int yy = max(0, min(h - 1, y + dy));
            for (int dx = -8; dx <= 8; ++dx) {
                const int xx = max(0, min(w - 1, x + dx));
                box += (mean_u_y[yy * w + xx] + mean_m_y) * 255.0;
            }
        }
        const double hp = center_val - box / 289.0;
        hp_sq += hp * hp;
        out_central_levels[k] = static_cast<float>(mean_u_y[idx] + mean_m_y);
        out_central_sigmas[k] = static_cast<float>(sqrt(M2_y[idx] * inv_nm1) * 255.0);
    }
    double bsum = block_reduce_sum_f64(hp_sq);
    if (threadIdx.x == 0) part[blockIdx.x] = bsum;
}

// -------------------- Host math helpers --------------------

int grid_blocks(size_t n, int cap = 512) {
    int b = int((n + 255) / 256);
    return std::max(1, std::min(b, cap));
}

struct SettleResult {
    int total = 0;
    int by_mean = 0;
    int by_noise = 0;
};

double median_vec(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return (v.size() % 2 == 1)
        ? v[v.size() / 2]
        : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
}

SettleResult settled_skip(const std::vector<double>& means, const std::vector<double>& pair_rms,
                          double tol_mean, double tol_noise, int margin) {
    SettleResult r;
    const int k = int(means.size());
    if (k >= 8) {
        const double ref = median_vec(std::vector<double>(means.begin() + k / 2, means.end()));
        if (ref > 0.0) {
            int last_off = -1;
            for (int i = 0; i < k; ++i) {
                if (std::abs(means[i] - ref) > tol_mean * ref) last_off = i;
            }
            if (last_off >= 0 && last_off < k / 2) {
                r.by_mean = last_off + 1 + margin;
            }
        }
    }
    const int kp = int(pair_rms.size());
    if (kp >= 8) {
        const double ref_n = median_vec(std::vector<double>(pair_rms.begin() + kp / 2, pair_rms.end()));
        if (ref_n > 0.0) {
            int last_off = -1;
            for (int i = 0; i < kp; ++i) {
                if (std::abs(pair_rms[i] - ref_n) > tol_noise * ref_n) last_off = i;
            }
            if (last_off >= 0 && last_off < kp / 2) {
                // pair_rms[i] compares frames (i, i + 1), so frame i + 2 is the first settled index.
                r.by_noise = last_off + 2 + margin;
            }
        }
    }
    r.total = std::max(r.by_mean, r.by_noise);
    return r;
}

double soft_lowpass(double f, double edge, double width_oct = 0.5) {
    const double lo = edge * std::pow(2.0, -width_oct * 0.5);
    const double hi = edge * std::pow(2.0, width_oct * 0.5);
    if (f <= lo) return 1.0;
    if (f >= hi) return 0.0;
    const double t = (std::log2(f) - std::log2(lo)) / (std::log2(hi) - std::log2(lo));
    return 0.5 + 0.5 * std::cos(kPi * t);
}

double round4(double v) {
    return std::round(v * 10000.0) / 10000.0;
}

void validate_frame(const FrameView& v, int w, int h, int sx, int sy) {
    for (int p = 0; p < 3; ++p) {
        const auto& a = v.plane[p];
        const int pw = w / (p ? sx : 1);
        const int ph = h / (p ? sy : 1);
        if (!a.ptr || a.width != pw || a.height != ph || (a.bytes != 1 && a.bytes != 2) ||
            (a.step != 1 && a.step != 2) || a.bits < 1 || a.bits > 16 || a.shift < 0 ||
            a.bits + a.shift > a.bytes * 8 || a.pitch < size_t(pw) * a.bytes * a.step) {
            throw std::runtime_error("mcw_measure: invalid plane descriptor");
        }
    }
}

void check_qa(const WindowQA& qa, double level_median, double sigma_y,
              std::vector<std::string>& errors, std::vector<std::string>& warnings) {
    auto add_unique = [](std::vector<std::string>& dst, const std::string& msg) {
        if (std::find(dst.begin(), dst.end(), msg) == dst.end()) dst.push_back(msg);
    };
    char buf[256];
    if (qa.clipped > kClipFail) {
        std::snprintf(buf, sizeof(buf), "clipped (%.1f pct of luma samples at white limit)", qa.clipped * 100.0);
        add_unique(errors, buf);
    } else if (qa.clipped > kClipWarn) {
        std::snprintf(buf, sizeof(buf), "clipping (%.1f pct of luma samples at white limit)", qa.clipped * 100.0);
        add_unique(warnings, buf);
    }
    if (qa.crushed > kCrushFail) {
        std::snprintf(buf, sizeof(buf), "too dark / crushed blacks (%.1f pct of luma samples at black limit)", qa.crushed * 100.0);
        add_unique(errors, buf);
    } else if (qa.crushed > kCrushWarn) {
        std::snprintf(buf, sizeof(buf), "crushed blacks (%.1f pct of luma samples at black limit)", qa.crushed * 100.0);
        add_unique(warnings, buf);
    }
    const double dark_thr = qa.is_limited_range ? kDarkMedianWarnTv : kDarkMedianWarnPc;
    if (level_median < dark_thr) {
        std::snprintf(buf, sizeof(buf), "clip is very dark (median luma %.4f < %.2f)", level_median, dark_thr);
        add_unique(warnings, buf);
    }
    if (sigma_y <= 0.0) {
        add_unique(errors, "zero luma temporal variance (constant or frozen frames)");
    }
    if (qa.hp17_std_8bit > kFlatnessFail8Bit) {
        std::snprintf(buf, sizeof(buf), "not flat enough (spatial high-pass std %.2f > %.1f 8-bit units)", qa.hp17_std_8bit, kFlatnessFail8Bit);
        add_unique(errors, buf);
    } else if (qa.hp17_std_8bit > kFlatnessWarn8Bit) {
        std::snprintf(buf, sizeof(buf), "moderate spatial structure (high-pass std %.2f 8-bit units)", qa.hp17_std_8bit);
        add_unique(warnings, buf);
    }
    if (qa.y_sigma_p99_8bit > kHeterogeneityRatioWarn * std::max(qa.y_sigma_p50_8bit, 0.5) &&
        qa.y_sigma_p99_8bit > kHeterogeneitySigmaWarn) {
        std::snprintf(buf, sizeof(buf), "non-uniform temporal variance (p99=%.2f vs median=%.2f; possible motion/shake)",
                      qa.y_sigma_p99_8bit, qa.y_sigma_p50_8bit);
        add_unique(warnings, buf);
    }
    if (qa.drift > kDriftWarn) {
        std::snprintf(buf, sizeof(buf), "brightness drift %.1f pct", qa.drift * 100.0);
        add_unique(warnings, buf);
    }
    if (qa.flicker > kFlickerWarn) {
        std::snprintf(buf, sizeof(buf), "flicker detected (%.2f pct frame-to-frame luma variation; per-frame mean removed)", qa.flicker * 100.0);
        add_unique(warnings, buf);
    }
}

struct PlaneGeo {
    int h = 0, w = 0, sx = 1, sy = 1;
    int n_central = 0;
    std::vector<uint8_t> central_host;
    std::vector<int> central_indices_host;
    std::vector<int2> corners_host;
    int ch = 0, cw = 0, y0 = 0, x0 = 0, pad_y = 0, pad_x = 0, hp = 0, wp = 0;

    DevBuf<uint8_t> central_dev;
    DevBuf<int> central_indices_dev;
    DevBuf<int2> corners_dev;
    DevBuf<double> mean_u, M2_u;
    DevBuf<cufftDoubleComplex> sum_fft;
    DevBuf<double> sum_power_bins;
    DevBuf<double> hf_tf, h_pad, h_mean, h_M2;
    DevBuf<float> h_prev;
    DevBuf<cufftDoubleComplex> h_spec;
    DevBuf<float> corr_ring;
    DevBuf<double> corr_diff_acc;
    cufftHandle plan_hf_fwd = 0, plan_hf_inv = 0;
    cufftHandle plan_nps_batch = 0, plan_nps_rem = 0;
    int nps_rem = 0;

    ~PlaneGeo() {
        if (plan_hf_fwd) cufftDestroy(plan_hf_fwd);
        if (plan_hf_inv) cufftDestroy(plan_hf_inv);
        if (plan_nps_batch) cufftDestroy(plan_nps_batch);
        if (plan_nps_rem) cufftDestroy(plan_nps_rem);
    }

    void init(int H, int W, int SX, int SY, cudaStream_t stream) {
        h = H; w = W; sx = SX; sy = SY;
        const size_t npix = size_t(h) * w;
        central_host.assign(npix, 0);
        const double cy = (h - 1) * 0.5, cx = (w - 1) * 0.5;
        const double half_diag = std::hypot(cy, cx);
        int min_y = h, max_y = -1, min_x = w, max_x = -1;
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                if (std::hypot(y - cy, x - cx) / half_diag <= kCentralRadius) {
                    central_host[size_t(y) * w + x] = 1;
                    central_indices_host.push_back(y * w + x);
                    min_y = std::min(min_y, y); max_y = std::max(max_y, y);
                    min_x = std::min(min_x, x); max_x = std::max(max_x, x);
                }
            }
        }
        n_central = int(central_indices_host.size());
        if (max_y >= min_y && max_x >= min_x) {
            for (int y = min_y; y <= max_y + 1 - kPsdTile; y += kPsdStep) {
                for (int x = min_x; x <= max_x + 1 - kPsdTile; x += kPsdStep) {
                    bool ok = true;
                    for (int dy = 0; dy < kPsdTile && ok; ++dy) {
                        for (int dx = 0; dx < kPsdTile; ++dx) {
                            if (!central_host[size_t(y + dy) * w + (x + dx)]) { ok = false; break; }
                        }
                    }
                    if (ok) corners_host.push_back(make_int2(x, y));
                }
            }
        }

        central_dev.put(central_host, stream);
        if (!central_indices_host.empty()) central_indices_dev.put(central_indices_host, stream);
        if (!corners_host.empty()) corners_dev.put(corners_host, stream);
        mean_u.alloc(npix);
        M2_u.alloc(npix);
        if (!corners_host.empty()) {
            sum_fft.alloc(corners_host.size() * kPsdHalfBins);
            sum_power_bins.alloc(kPsdHalfBins);
            int n2[2] = { kPsdTile, kPsdTile };
            int inembed[2] = { kPsdTile, kPsdTile };
            int onembed[2] = { kPsdTile, kPsdHalfCols };
            const int k_tiles = int(corners_host.size());
            const int batch_n = std::min(k_tiles, kTileBatch);
            fk(cufftPlanMany(&plan_nps_batch, 2, n2, inembed, 1, kPsdTile * kPsdTile,
                             onembed, 1, kPsdTile * kPsdHalfCols, CUFFT_D2Z, batch_n));
            nps_rem = k_tiles % batch_n;
            if (nps_rem > 0) {
                fk(cufftPlanMany(&plan_nps_rem, 2, n2, inembed, 1, kPsdTile * kPsdTile,
                                 onembed, 1, kPsdTile * kPsdHalfCols, CUFFT_D2Z, nps_rem));
            }
        }

        // HF crop
        const int target_h = kCorrCrop / sy;
        const int target_w = kCorrCrop / sx;
        ch = std::min(target_h, h);
        cw = std::min(target_w, w);
        y0 = std::max(0, h / 2 - ch / 2);
        x0 = std::max(0, w / 2 - cw / 2);
        pad_y = std::min(kCorrPad, ch - 1);
        pad_x = std::min(kCorrPad, cw - 1);
        hp = ch + 2 * pad_y;
        wp = cw + 2 * pad_x;
        const int half_w = wp / 2 + 1;
        std::vector<double> tf_host(size_t(hp) * half_w);
        for (int y = 0; y < hp; ++y) {
            const double fy = double(y < (hp + 1) / 2 ? y : y - hp) / double(hp) / double(sy);
            for (int x = 0; x < half_w; ++x) {
                const double fx = double(x) / double(wp) / double(sx);
                const double f = std::hypot(fx, fy);
                tf_host[size_t(y) * half_w + x] = 1.0 - soft_lowpass(f, 0.25);
            }
        }
        hf_tf.put(tf_host, stream);
        h_pad.alloc(size_t(hp) * wp);
        h_spec.alloc(size_t(hp) * half_w);
        h_prev.alloc(size_t(ch) * cw);
        h_mean.alloc(size_t(ch) * cw);
        h_M2.alloc(size_t(ch) * cw);
        corr_ring.alloc(size_t(kMaxCorrLag + 1) * ch * cw);
        corr_diff_acc.alloc(kMaxCorrLag);
        fk(cufftPlan2d(&plan_hf_fwd, hp, wp, CUFFT_D2Z));
        fk(cufftPlan2d(&plan_hf_inv, hp, wp, CUFFT_Z2D));
    }

    void reset_window(cudaStream_t stream) {
        const size_t npix = size_t(h) * w;
        mean_u.zero(npix, stream);
        M2_u.zero(npix, stream);
        if (!corners_host.empty()) {
            sum_fft.zero(corners_host.size() * kPsdHalfBins, stream);
            sum_power_bins.zero(kPsdHalfBins, stream);
        }
        const size_t c_npix = size_t(ch) * cw;
        h_prev.zero(c_npix, stream);
        h_mean.zero(c_npix, stream);
        h_M2.zero(c_npix, stream);
        corr_ring.zero(size_t(kMaxCorrLag + 1) * c_npix, stream);
        corr_diff_acc.zero(kMaxCorrLag, stream);
    }
};

struct BufferedFrame {
    std::vector<uint8_t> bytes;
};

} // namespace

struct Measurer::Impl {
    int width = 0, height = 0, sx = 1, sy = 1, bit_depth = 8;
    std::string chroma;
    MeasureConfig cfg;
    double fps = 25.0;
    unsigned top_code = 255, bot_code = 0;

    std::array<PlaneGeo, 3> geo;
    DevBuf<double> hann32_dev;
    double hann32_wnorm = 1.0;
    DevBuf<double> tile_real_scratch;
    DevBuf<cufftDoubleComplex> tile_fft_scratch;
    DevBuf<double> scalar_d;
    DevBuf<double> part_dev, nlf_part_dev;   // per-block partials of the fixed-order reductions
    DevBuf<unsigned long long> scalar_u64;
    DevBuf<double> nlf_sum_dev;
    DevBuf<unsigned long long> nlf_cnt_dev;
    DevBuf<float> y_central_levels_dev, y_central_sigmas_dev;
    DevBuf<uint8_t> stage_dev;
    std::array<size_t, 3> plane_bytes_compact{};
    size_t frame_bytes_compact = 0;

    // Probe state
    int probe_max = 0;
    bool probe_done = false;
    std::vector<double> probe_means;
    std::vector<double> probe_pair_rms;
    DevBuf<uint8_t> probe_prev_y;
    std::vector<BufferedFrame> probe_buf;

    // Schedule after probe
    int skipped = 0;
    int skipped_by_mean = 0;
    int skipped_by_noise = 0;
    int usable = 0;
    int fit_n = 0;
    int val_start = 0;
    int val_n = 0;
    int64_t total_received = 0;

    // Active window accumulator
    bool inited = false;
    int win_t = 0;
    int win_psd_frames = 0;
    double mean_m_acc[3] = { 0.0, 0.0, 0.0 };
    std::vector<double> qa_y_means;
    double qa_clip_acc = 0.0;
    double qa_crush_acc = 0.0;

    bool has_fit = false;
    WindowResult fit_res;
    bool has_val = false;
    WindowResult val_res;
    bool finalized = false;

    Impl(int w, int h, int SX, int SY, int bd, const std::string& ch, const MeasureConfig& c)
        : width(w), height(h), sx(SX), sy(SY), bit_depth(bd), chroma(ch), cfg(c) {
        fps = (cfg.fps > 0.0) ? cfg.fps : 25.0;
        const unsigned maxcode = (1u << bit_depth) - 1u;
        if (cfg.is_limited_range && bit_depth >= 8) {
            top_code = 235u << (bit_depth - 8);
            bot_code = 16u << (bit_depth - 8);
        } else {
            top_code = maxcode;
            bot_code = 0u;
        }
        const int bpp = (bit_depth > 8) ? 2 : 1;
        for (int p = 0; p < 3; ++p) {
            const int pw = width / (p ? sx : 1);
            const int ph = height / (p ? sy : 1);
            plane_bytes_compact[p] = size_t(pw) * ph * bpp;
            frame_bytes_compact += plane_bytes_compact[p];
        }
        const size_t max_host_bytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;
        int want_probe = (cfg.probe_seconds > 0.0) ? int(std::llrint(cfg.probe_seconds * fps)) : 0;
        if (cfg.expected_frames > 0 && cfg.expected_frames < want_probe) {
            want_probe = int(cfg.expected_frames);
        }
        const size_t probe_bytes = size_t(want_probe) * frame_bytes_compact;
        if (probe_bytes > max_host_bytes) {
            const double max_s = double(max_host_bytes / std::max<size_t>(1, frame_bytes_compact)) / fps;
            std::ostringstream oss;
            oss << "the start-transient probe would buffer " << want_probe << " frames (" << std::fixed << std::setprecision(1)
                << double(probe_bytes) / (1024.0 * 1024.0 * 1024.0) << " GiB host memory) at " << width << "x" << height
                << ", above the " << double(max_host_bytes) / (1024.0 * 1024.0 * 1024.0) << " GiB limit; use probe_seconds<="
                << std::setprecision(2) << max_s << " (or probe_seconds=0 to disable the probe)";
            throw std::runtime_error(oss.str());
        }
        probe_max = want_probe;
        if (probe_max == 0) {
            probe_done = true;
            compute_schedule(cfg.expected_frames, false);
        }
    }

    void ensure_init(cudaStream_t stream) {
        if (inited) return;
        for (int p = 0; p < 3; ++p) {
            geo[p].init(height / (p ? sy : 1), width / (p ? sx : 1), p ? sx : 1, p ? sy : 1, stream);
        }
        for (int p = 0; p < 3; ++p) {
            if (geo[p].corners_host.empty()) {
                throw std::runtime_error(std::string("mcw_measure: plane ") + kPlaneNames[p] + " (" + std::to_string(geo[p].w) + "x" +
                                         std::to_string(geo[p].h) + ") has no " + std::to_string(kPsdTile) + "x" + std::to_string(kPsdTile) +
                                         " noise-spectrum tile inside its central region; the frame is too small to measure");
            }
        }
        std::vector<double> w1(kPsdTile), hann(kPsdTile * kPsdTile);
        for (int i = 0; i < kPsdTile; ++i) w1[i] = 0.5 - 0.5 * std::cos(2.0 * kPi * i / double(kPsdTile));
        double wn = 0.0;
        for (int y = 0; y < kPsdTile; ++y) {
            for (int x = 0; x < kPsdTile; ++x) {
                const double v = w1[y] * w1[x];
                hann[y * kPsdTile + x] = v;
                wn += v * v;
            }
        }
        hann32_wnorm = wn;
        hann32_dev.put(hann, stream);

        size_t max_tiles = 0;
        for (int p = 0; p < 3; ++p) max_tiles = std::max(max_tiles, geo[p].corners_host.size());
        const size_t batch_tiles = std::min<size_t>(max_tiles, kTileBatch);
        if (batch_tiles > 0) {
            tile_real_scratch.alloc(batch_tiles * 1024);
            tile_fft_scratch.alloc(batch_tiles * kPsdHalfBins);
        }
        scalar_d.alloc(4);
        part_dev.alloc(size_t(kLevelBins) * kMaxBlocks);
        nlf_part_dev.alloc(size_t(kLevelBins) * kMaxBlocks);
        scalar_u64.alloc(4);
        nlf_sum_dev.alloc(kLevelBins);
        nlf_cnt_dev.alloc(kLevelBins);
        y_central_levels_dev.alloc(geo[0].n_central);
        y_central_sigmas_dev.alloc(geo[0].n_central);
        stage_dev.alloc(frame_bytes_compact);
        reset_window(stream);
        inited = true;
    }

    // Second stage of a fixed-order reduction: out[s] (+)= sum over blocks of part_dev[s][b].
    void reduce(int nblocks, int nslots, double* out, bool acc, cudaStream_t stream) {
        reduce_partials_kernel<<<1, nslots, 0, stream>>>(part_dev.ptr, nblocks, out, acc ? 1 : 0);
    }

    void reset_window(cudaStream_t stream) {
        for (int p = 0; p < 3; ++p) geo[p].reset_window(stream);
        win_t = 0;
        win_psd_frames = 0;
        for (int p = 0; p < 3; ++p) mean_m_acc[p] = 0.0;
        qa_y_means.clear();
        qa_clip_acc = 0.0;
        qa_crush_acc = 0.0;
    }

    // Plans the fit / validation windows. total_avail is only a hint from the container (frame count of the input
    // after trim): it may shorten the plan, but it never produces a "too short" error by itself. Only the number of
    // frames that really arrived (at_eos) decides that.
    void compute_schedule(int64_t total_avail, bool at_eos) {
        const int max_usable = std::max(1, int(std::llrint(cfg.max_seconds * fps)));
        const int min_frames = std::max(kMinFitFrames, int(std::llrint(cfg.min_seconds * fps)));
        if (at_eos) {
            usable = int(std::min<int64_t>(max_usable, std::max<int64_t>(0, total_received - skipped)));
            if (usable < min_frames) {
                std::ostringstream oss;
                oss << (cfg.source_name.empty() ? "clip" : cfg.source_name)
                    << ": too short (" << usable << " usable frames / " << (usable / fps)
                    << "s < " << cfg.min_seconds << "s minimum after skipping " << skipped << " transient frames)";
                throw std::runtime_error(oss.str());
            }
        } else {
            usable = max_usable;
            if (total_avail > 0) {
                const int64_t hint = std::max<int64_t>(0, total_avail - skipped);
                // A hint below the minimum is not trusted: the real length is checked at EOS.
                if (hint >= min_frames) usable = int(std::min<int64_t>(max_usable, hint));
            }
        }
        fit_n = int(std::llrint(cfg.fit_fraction * usable));
        fit_n = std::max(fit_n, std::min(kMinFitFrames, usable));
        const int gap_n = std::max(2, int(std::llrint(0.2 * fps)));
        val_start = fit_n + gap_n;
        val_n = usable - val_start;
        if (fit_n < kMinFitFrames && at_eos) {
            throw std::runtime_error("fit window too short (< 20 frames)");
        }
    }

    void accumulate_frame(const FrameView& fv, cudaStream_t stream) {
        scalar_d.zero(4, stream);
        scalar_u64.zero(4, stream);
        {
            const int nb = grid_blocks(size_t(geo[0].h) * geo[0].w);
            y_qa_central_sum_kernel<<<nb, 256, 0, stream>>>(
                fv.plane[0], geo[0].central_dev.ptr, top_code, bot_code,
                part_dev.ptr, scalar_u64.ptr + 0, scalar_u64.ptr + 1);
            reduce(nb, 2, scalar_d.ptr + 0, false, stream);
        }
        for (int p = 1; p < 3; ++p) {
            const int nb = grid_blocks(size_t(geo[p].h) * geo[p].w);
            plane_central_sum_kernel<<<nb, 256, 0, stream>>>(fv.plane[p], geo[p].central_dev.ptr, part_dev.ptr);
            reduce(nb, 1, scalar_d.ptr + 1 + p, false, stream);
        }

        auto sums = scalar_d.get(4, stream);
        auto cnts = scalar_u64.get(2, stream);
        scalar_d.zero(3, stream);
        const double y_full_mean = sums[0] / double(size_t(geo[0].h) * geo[0].w);
        qa_y_means.push_back(y_full_mean);
        qa_clip_acc += double(cnts[0]) / double(size_t(geo[0].h) * geo[0].w);
        qa_crush_acc += double(cnts[1]) / double(size_t(geo[0].h) * geo[0].w);

        const int cur_n = win_t + 1;
        const bool do_psd = (win_t % cfg.psd_every == 0);
        if (do_psd) ++win_psd_frames;

        for (int p = 0; p < 3; ++p) {
            const double m_t = sums[1 + p] / double(geo[p].n_central);
            mean_m_acc[p] += m_t;
            const size_t npix = size_t(geo[p].h) * geo[p].w;
            welford_update_kernel<<<grid_blocks(npix), 256, 0, stream>>>(
                fv.plane[p], m_t, geo[p].mean_u.ptr, geo[p].M2_u.ptr, cur_n);

            if (do_psd && !geo[p].corners_host.empty()) {
                const int k_tiles = int(geo[p].corners_host.size());
                for (int off = 0; off < k_tiles; off += kTileBatch) {
                    const int chunk = std::min(kTileBatch, k_tiles - off);
                    cufftHandle plan = (chunk == kTileBatch || k_tiles < kTileBatch) ? geo[p].plan_nps_batch : geo[p].plan_nps_rem;
                    fk(cufftSetStream(plan, stream));
                    extract_tiles_frame_kernel<<<chunk, 256, 0, stream>>>(
                        fv.plane[p], m_t, geo[p].corners_dev.ptr + off, hann32_dev.ptr, tile_real_scratch.ptr);
                    fk(cufftExecD2Z(plan, tile_real_scratch.ptr, tile_fft_scratch.ptr));
                    accum_fft_sum_kernel<<<grid_blocks(size_t(chunk) * kPsdHalfBins, 2048), 256, 0, stream>>>(
                        tile_fft_scratch.ptr, geo[p].sum_fft.ptr + size_t(off) * kPsdHalfBins, chunk * kPsdHalfBins);
                    accum_power_bins_kernel<<<kPsdHalfBins, 256, 0, stream>>>(
                        tile_fft_scratch.ptr, chunk, geo[p].sum_power_bins.ptr);
                }
            }

            // Full-band lag differences for carry-over variance correction
            auto& g = geo[p];
            const int active_lags = std::min(win_t, kMaxCorrLag);
            const int nb_crop = grid_blocks(size_t(g.ch) * g.cw);
            full_band_lag_kernel<<<nb_crop, 256, 0, stream>>>(
                fv.plane[p], m_t, g.y0, g.x0, g.ch, g.cw,
                win_t, active_lags, g.corr_ring.ptr, part_dev.ptr);
            if (active_lags > 0) reduce(nb_crop, active_lags, g.corr_diff_acc.ptr, true, stream);

            // HF lag-1 crop
            fk(cufftSetStream(g.plan_hf_fwd, stream));
            fk(cufftSetStream(g.plan_hf_inv, stream));
            crop_reflect_pad_kernel<<<grid_blocks(size_t(g.hp) * g.wp), 256, 0, stream>>>(
                fv.plane[p], g.y0, g.x0, g.ch, g.cw, g.pad_y, g.pad_x, g.hp, g.wp, g.h_pad.ptr);
            fk(cufftExecD2Z(g.plan_hf_fwd, g.h_pad.ptr, g.h_spec.ptr));
            const int spec_n = g.hp * (g.wp / 2 + 1);
            apply_hf_tf_kernel<<<grid_blocks(spec_n, 2048), 256, 0, stream>>>(g.h_spec.ptr, g.hf_tf.ptr, spec_n);
            fk(cufftExecZ2D(g.plan_hf_inv, g.h_spec.ptr, g.h_pad.ptr));
            extract_hf_and_stats_kernel<<<nb_crop, 256, 0, stream>>>(
                g.h_pad.ptr, g.wp, g.pad_y, g.pad_x, g.ch, g.cw, 1.0 / double(g.hp * g.wp),
                g.h_prev.ptr, g.h_mean.ptr, g.h_M2.ptr, part_dev.ptr, win_t);
            if (win_t > 0) reduce(nb_crop, 1, scalar_d.ptr + p, false, stream);
        }
        if (win_t > 0) {
            auto diffs = scalar_d.get(3, stream);
            for (int p = 0; p < 3; ++p) {
                // accumulate onto hf_diff_acc via host double
                hf_diff_acc[p] += diffs[p] * 0.5 / double(size_t(geo[p].ch) * geo[p].cw);
            }
        }
        ++win_t;
    }

    double hf_diff_acc[3] = { 0.0, 0.0, 0.0 };

    WindowResult finish_window(cudaStream_t stream, int min_frames = kMinFitFrames) {
        WindowResult res;
        const int n = win_t;
        if (n < min_frames) {
            throw std::runtime_error("window has fewer than " + std::to_string(min_frames) + " frames");
        }
        res.frames = n;
        double mean_m[3] = { mean_m_acc[0] / n, mean_m_acc[1] / n, mean_m_acc[2] / n };

        double var_scale_y = 1.0;
        for (int p = 0; p < 3; ++p) {
            auto& g = geo[p];
            // Full-band carry-over correction for temporal-mean residual: E[s^2] = sigma^2 * (N - c_N) / (N - 1)
            {
                const int nb = grid_blocks(size_t(g.ch) * g.cw);
                sum_f64_crop_kernel<<<nb, 256, 0, stream>>>(g.M2_u.ptr, g.w, g.y0, g.x0, g.ch, g.cw, part_dev.ptr);
                reduce(nb, 1, scalar_d.ptr, false, stream);
            }
            const double crop_m2_sum = scalar_d.get(1, stream)[0];
            const size_t c_npix = size_t(g.ch) * g.cw;
            const double res2_full = crop_m2_sum / (double(n) * double(c_npix));
            const int max_lag = std::min(kMaxCorrLag, n / 2);
            double c_n_full = 1.0;
            if (max_lag >= 1 && res2_full > 0.0) {
                auto diff_acc = g.corr_diff_acc.get(kMaxCorrLag, stream);
                std::vector<double> vk_full(max_lag);
                for (int k = 0; k < max_lag; ++k) {
                    vk_full[k] = (diff_acc[k] * 0.5) / (double(std::max(n - (k + 1), 1)) * double(c_npix));
                }
                double sig2_full = res2_full * double(n) / double(std::max(n - 1, 1));
                for (int it = 0; it < 16; ++it) {
                    if (sig2_full <= 0.0) break;
                    std::vector<double> rhos_full(max_lag);
                    for (int k = 0; k < max_lag; ++k) {
                        rhos_full[k] = 1.0 - vk_full[k] / sig2_full;
                    }
                    int l_eff = 0;
                    for (int k = 0; k < max_lag; ++k) {
                        const double thr = std::max(kCorrMinThr, 4.0 / std::sqrt(double(std::max(1, n - (k + 1))) * double(c_npix)));
                        if (std::abs(rhos_full[k]) < thr) break;
                        l_eff = k + 1;
                    }
                    double s_rho = 0.0;
                    for (int k = 0; k < l_eff; ++k) {
                        s_rho += (1.0 - double(k + 1) / double(n)) * rhos_full[k];
                    }
                    c_n_full = 1.0 + 2.0 * s_rho;
                    sig2_full = res2_full / std::max(1.0 - c_n_full / double(n), kCarryFloor);
                }
            }
            const bool full_clamped = (double(n) - c_n_full) < kCarryFloor * double(n);
            const double denom_n = std::max(double(n) - c_n_full, kCarryFloor * double(n));
            const double var_scale = double(std::max(n - 1, 1)) / denom_n;
            const double nps_scale = double(n) / denom_n;
            if (p == 0) var_scale_y = var_scale;

            nlf_sum_dev.zero(kLevelBins, stream);
            nlf_cnt_dev.zero(kLevelBins, stream);
            scalar_d.zero(2, stream);
            scalar_u64.zero(1, stream);

            {
                const int nb = grid_blocks(size_t(g.h) * g.w);
                nlf_bin_kernel<<<nb, 256, 0, stream>>>(
                    geo[0].mean_u.ptr, mean_m[0], g.M2_u.ptr, g.central_dev.ptr,
                    geo[0].h, geo[0].w, g.h, g.w, p ? sx : 1, p ? sy : 1, n,
                    nlf_part_dev.ptr, nlf_cnt_dev.ptr, part_dev.ptr, scalar_u64.ptr + 0);
                reduce_partials_kernel<<<1, kLevelBins, 0, stream>>>(nlf_part_dev.ptr, nb, nlf_sum_dev.ptr, 0);
                reduce(nb, 1, scalar_d.ptr + 0, false, stream);
            }
            res.nlf_sum[p] = nlf_sum_dev.get(kLevelBins, stream);
            for (double& s : res.nlf_sum[p]) s *= var_scale;
            res.nlf_cnt[p] = nlf_cnt_dev.get(kLevelBins, stream);
            auto cvar = scalar_d.get(1, stream);
            auto ccnt = scalar_u64.get(1, stream);
            res.sigma_central[p] = (ccnt[0] > 0) ? (std::sqrt((cvar[0] / double(ccnt[0])) * var_scale) * 255.0) : 0.0;

            // NPS
            res.nps[p].assign(kPsdTile * kPsdTile, 0.0);
            const int k_tiles = int(g.corners_host.size());
            res.nps_tiles[p] = k_tiles * win_psd_frames;
            if (k_tiles > 0 && win_psd_frames > 0) {
                for (int off = 0; off < k_tiles; off += kTileBatch) {
                    const int chunk = std::min(kTileBatch, k_tiles - off);
                    cufftHandle plan = (chunk == kTileBatch || k_tiles < kTileBatch) ? g.plan_nps_batch : g.plan_nps_rem;
                    fk(cufftSetStream(plan, stream));
                    extract_tiles_f64_kernel<<<chunk, 256, 0, stream>>>(
                        g.mean_u.ptr, g.w, g.corners_dev.ptr + off, hann32_dev.ptr, tile_real_scratch.ptr);
                    fk(cufftExecD2Z(plan, tile_real_scratch.ptr, tile_fft_scratch.ptr));
                    combine_nps_bins_kernel<<<kPsdHalfBins, 256, 0, stream>>>(
                        tile_fft_scratch.ptr, g.sum_fft.ptr + size_t(off) * kPsdHalfBins,
                        chunk, win_psd_frames, g.sum_power_bins.ptr);
                }
                auto half_pow = g.sum_power_bins.get(kPsdHalfBins, stream);
                const double denom = double(res.nps_tiles[p]) * hann32_wnorm;
                std::vector<double> full(kPsdTile * kPsdTile, 0.0);
                for (int ky = 0; ky < kPsdTile; ++ky) {
                    for (int kx = 0; kx < kPsdTile; ++kx) {
                        const int sym_y = (kx <= 16) ? ky : ((kPsdTile - ky) % kPsdTile);
                        const int sym_x = (kx <= 16) ? kx : (kPsdTile - kx);
                        full[ky * kPsdTile + kx] = std::max(0.0, half_pow[sym_y * kPsdHalfCols + sym_x] / denom);
                    }
                }
                // fftshift
                for (int sy_i = 0; sy_i < kPsdTile; ++sy_i) {
                    for (int sx_i = 0; sx_i < kPsdTile; ++sx_i) {
                        const int src_y = (sy_i + 16) % kPsdTile;
                        const int src_x = (sx_i + 16) % kPsdTile;
                        res.nps[p][sy_i * kPsdTile + sx_i] = full[src_y * kPsdTile + src_x] * nps_scale;
                    }
                }
            }

            // HF lag-1 temporal correlation
            {
                const int nb = grid_blocks(size_t(g.ch) * g.cw);
                sum_f64_array_kernel<<<nb, 256, 0, stream>>>(g.h_M2.ptr, g.ch * g.cw, part_dev.ptr);
                reduce(nb, 1, scalar_d.ptr, false, stream);
            }
            auto hm2_sum = scalar_d.get(1, stream);
            const double res2 = hm2_sum[0] / (double(n) * double(size_t(g.ch) * g.cw));
            const double vk = hf_diff_acc[p] / double(std::max(n - 1, 1));
            double sig2 = res2 * double(n) / double(std::max(n - 1, 1));
            double rho = 0.0;
            bool hf_clamped = false;
            // Exact AR(1) sample-mean variance correction:
            // Var(xbar)/sigma^2 * n = (1+r)/(1-r) - 2*r*(1-r^n)/(n*(1-r)^2)
            for (int it = 0; it < 8; ++it) {
                if (sig2 <= 0.0) break;
                rho = 1.0 - vk / sig2;
                const double r = std::max(-0.98, std::min(0.98, rho));
                double c_n = 1.0;
                if (std::abs(r) >= 1e-6) {
                    const double omr = 1.0 - r;
                    c_n = (1.0 + r) / omr - (2.0 * r * (1.0 - std::pow(r, double(n)))) / (double(n) * omr * omr);
                }
                hf_clamped = (1.0 - c_n / double(n)) < kCarryFloor;
                sig2 = res2 / std::max(1.0 - c_n / double(n), kCarryFloor);
            }
            res.hf_rho1[p] = (sig2 > 0.0 && std::isfinite(rho)) ? rho : 0.0;
            res.carry_clamped[p] = full_clamped || hf_clamped;
        }

        // Y flatness & central percentiles
        {
            const int nb = grid_blocks(geo[0].n_central);
            y_flatness_hp17_kernel<<<nb, 256, 0, stream>>>(
                geo[0].mean_u.ptr, mean_m[0], geo[0].M2_u.ptr, geo[0].central_dev.ptr,
                geo[0].h, geo[0].w, n, part_dev.ptr,
                y_central_levels_dev.ptr, y_central_sigmas_dev.ptr,
                geo[0].central_indices_dev.ptr, geo[0].n_central);
            reduce(nb, 1, scalar_d.ptr, false, stream);
        }
        const double hp_sq = scalar_d.get(1, stream)[0];
        auto lv_vec = y_central_levels_dev.get(geo[0].n_central, stream);
        auto sig_vec = y_central_sigmas_dev.get(geo[0].n_central, stream);

        auto median_f32 = [](std::vector<float>& v) -> double {
            if (v.empty()) return 0.0;
            const size_t k = v.size() / 2;
            std::nth_element(v.begin(), v.begin() + k, v.end());
            if (v.size() % 2 == 1) return double(v[k]);
            float a = *std::max_element(v.begin(), v.begin() + k);
            return 0.5 * (double(a) + double(v[k]));
        };
        res.level_median = median_f32(lv_vec);
        const double sqrt_scale_y = std::sqrt(var_scale_y);
        const double p50 = median_f32(sig_vec) * sqrt_scale_y;
        double p99 = p50;
        if (!sig_vec.empty()) {
            const size_t idx99 = std::min(sig_vec.size() - 1, size_t(std::floor(0.99 * double(sig_vec.size() - 1))));
            std::nth_element(sig_vec.begin(), sig_vec.begin() + idx99, sig_vec.end());
            p99 = double(sig_vec[idx99]) * sqrt_scale_y;
        }

        double m_sum = 0.0, m_min = std::numeric_limits<double>::infinity(), m_max = -std::numeric_limits<double>::infinity();
        for (double v : qa_y_means) {
            m_sum += v;
            m_min = std::min(m_min, v);
            m_max = std::max(m_max, v);
        }
        const double m_mean = qa_y_means.empty() ? 0.0 : (m_sum / double(qa_y_means.size()));
        double diff_mean = 0.0, diff_m2 = 0.0;
        for (size_t i = 1; i < qa_y_means.size(); ++i) {
            const double d = qa_y_means[i] - qa_y_means[i - 1];
            const double delta = d - diff_mean;
            diff_mean += delta / double(i);
            diff_m2 += delta * (d - diff_mean);
        }
        const double diff_std = (qa_y_means.size() > 1) ? std::sqrt(diff_m2 / double(qa_y_means.size() - 1)) : 0.0;

        res.qa.mean_luma = m_mean;
        res.qa.drift = (m_mean > 0.0) ? ((m_max - m_min) / m_mean) : std::numeric_limits<double>::infinity();
        res.qa.flicker = (m_mean > 0.0) ? (diff_std / m_mean) : 0.0;
        res.qa.clipped = qa_clip_acc / double(n);
        res.qa.crushed = qa_crush_acc / double(n);
        res.qa.hp17_std_8bit = std::sqrt(hp_sq / double(std::max(1, geo[0].n_central)));
        res.qa.y_sigma_p50_8bit = p50;
        res.qa.y_sigma_p99_8bit = p99;
        res.qa.is_limited_range = cfg.is_limited_range;

        for (int p = 0; p < 3; ++p) hf_diff_acc[p] = 0.0;
        reset_window(stream);
        return res;
    }

    void route_frame(int64_t t_global, const FrameView& fv, cudaStream_t stream) {
        if (t_global < skipped || t_global >= skipped + usable) return;
        const int64_t u = t_global - skipped;
        if (u < fit_n) {
            accumulate_frame(fv, stream);
            if (u + 1 == fit_n && !has_fit) {
                fit_res = finish_window(stream);
                has_fit = true;
            }
        } else if (val_n >= kMinValFrames && u >= val_start && u < val_start + val_n) {
            accumulate_frame(fv, stream);
            if (u + 1 == val_start + val_n && !has_val) {
                val_res = finish_window(stream, kMinValFrames);
                has_val = true;
            }
        }
    }

    void replay_probe(cudaStream_t stream) {
        const int bpp = (bit_depth > 8) ? 2 : 1;
        for (int i = skipped; i < int(probe_buf.size()); ++i) {
            if (i >= skipped + usable) break;
            ck(cudaMemcpyAsync(stage_dev.ptr, probe_buf[i].bytes.data(), frame_bytes_compact, cudaMemcpyHostToDevice, stream));
            FrameView fv{};
            size_t off = 0;
            for (int p = 0; p < 3; ++p) {
                const int pw = width / (p ? sx : 1);
                const int ph = height / (p ? sy : 1);
                fv.plane[p] = PlaneView{ stage_dev.ptr + off, size_t(pw) * bpp, pw, ph, bpp, 0, bit_depth, 1 };
                off += plane_bytes_compact[p];
            }
            route_frame(i, fv, stream);
        }
        probe_buf.clear();
        probe_buf.shrink_to_fit();
    }

    void ingest(const FrameView& fv, cudaStream_t stream) {
        validate_frame(fv, width, height, sx, sy);
        ensure_init(stream);
        const int64_t t = total_received++;
        if (!probe_done) {
            const size_t y_npix = size_t(geo[0].h) * geo[0].w;
            const int nb_y = grid_blocks(y_npix);
            y_full_sum_kernel<<<nb_y, 256, 0, stream>>>(fv.plane[0], part_dev.ptr);
            reduce(nb_y, 1, scalar_d.ptr, false, stream);
            const double m_y = scalar_d.get(1, stream)[0] / double(y_npix);
            if (!probe_means.empty()) {
                y_pair_diff_sq_kernel<<<nb_y, 256, 0, stream>>>(
                    fv.plane[0], probe_prev_y.ptr, m_y, probe_means.back(), part_dev.ptr);
                reduce(nb_y, 1, scalar_d.ptr, false, stream);
                const double sum_sq = scalar_d.get(1, stream)[0];
                probe_pair_rms.push_back(std::sqrt(sum_sq / double(y_npix)));
            } else {
                probe_prev_y.alloc(plane_bytes_compact[0]);
            }
            probe_means.push_back(m_y);

            size_t off = 0;
            for (int p = 0; p < 3; ++p) {
                const size_t npix = size_t(fv.plane[p].width) * fv.plane[p].height;
                if (bit_depth > 8) {
                    pack_plane_u16_kernel<<<grid_blocks(npix), 256, 0, stream>>>(
                        fv.plane[p], reinterpret_cast<uint16_t*>(stage_dev.ptr + off));
                } else {
                    pack_plane_u8_kernel<<<grid_blocks(npix), 256, 0, stream>>>(
                        fv.plane[p], stage_dev.ptr + off);
                }
                off += plane_bytes_compact[p];
            }
            ck(cudaMemcpyAsync(probe_prev_y.ptr, stage_dev.ptr, plane_bytes_compact[0], cudaMemcpyDeviceToDevice, stream));
            BufferedFrame bf;
            bf.bytes.resize(frame_bytes_compact);
            ck(cudaMemcpyAsync(bf.bytes.data(), stage_dev.ptr, frame_bytes_compact, cudaMemcpyDeviceToHost, stream));
            ck(cudaStreamSynchronize(stream));
            probe_buf.push_back(std::move(bf));

            if (int(probe_means.size()) >= probe_max) {
                auto sr = settled_skip(probe_means, probe_pair_rms, cfg.probe_tol, cfg.probe_noise_tol, cfg.probe_margin);
                skipped = sr.total;
                skipped_by_mean = sr.by_mean;
                skipped_by_noise = sr.by_noise;
                probe_done = true;
                probe_prev_y.reset();
                compute_schedule(cfg.expected_frames, false);
                replay_probe(stream);
            }
            return;
        }
        route_frame(t, fv, stream);
    }

    ClipMeasurement finalize(cudaStream_t stream) {
        if (finalized) throw std::runtime_error("mcw_measure: finalize called twice");
        finalized = true;
        if (total_received == 0) throw std::runtime_error("mcw_measure: decoded 0 frames");
        ensure_init(stream);

        if (!probe_done) {
            auto sr = settled_skip(probe_means, probe_pair_rms, cfg.probe_tol, cfg.probe_noise_tol, cfg.probe_margin);
            skipped = sr.total;
            skipped_by_mean = sr.by_mean;
            skipped_by_noise = sr.by_noise;
            probe_done = true;
            probe_prev_y.reset();
            compute_schedule(total_received, true);
            replay_probe(stream);
        } else {
            if (!has_fit) {
                if (win_t >= kMinFitFrames) {
                    fit_n = win_t;
                    usable = fit_n;
                    fit_res = finish_window(stream);
                    has_fit = true;
                } else {
                    throw std::runtime_error((cfg.source_name.empty() ? std::string("clip") : cfg.source_name) +
                                             ": too short (the stream ended after " + std::to_string(total_received) +
                                             " frames, " + std::to_string(skipped) + " skipped as start transient; the fit window needs at least " +
                                             std::to_string(kMinFitFrames) + ")");
                }
            } else if (!has_val && win_t >= kMinValFrames) {
                val_n = win_t;
                val_res = finish_window(stream, kMinValFrames);
                has_val = true;
            }
        }

        std::vector<std::string> errors, warnings;
        if (skipped > 0) {
            const char* reason = (skipped_by_mean > 0 && skipped_by_noise > 0)
                ? "brightness and noise not settled"
                : (skipped_by_noise > 0 ? "noise not settled" : "brightness not settled");
            warnings.push_back("start transient: first " + std::to_string(skipped) + " frames skipped (" + reason + ")");
        }
        if (!has_val) {
            warnings.push_back("validation window too short (< " + std::to_string(kMinValFrames) + " frames); repeatability skipped");
        }
        if (cfg.range_unspecified) {
            warnings.push_back("colour range is not tagged in the input; assumed limited range (tv)");
        }
        auto carry_warning = [&](const WindowResult& w, const char* which) {
            std::string planes;
            for (int p = 0; p < 3; ++p) {
                if (w.carry_clamped[p]) planes += std::string(planes.empty() ? "" : ",") + kPlaneNames[p];
            }
            if (!planes.empty()) {
                warnings.push_back(std::string("carry-over correction hit its floor in the ") + which + " window (plane " + planes +
                                   "; N - c_N < " + std::to_string(int(kCarryFloor * 100.0)) + " pct of N): the noise level of this window is uncertain");
            }
        };
        carry_warning(fit_res, "fit");
        if (has_val) carry_warning(val_res, "validation");
        check_qa(fit_res.qa, fit_res.level_median, fit_res.sigma_central[0], errors, warnings);
        if (has_val) {
            check_qa(val_res.qa, val_res.level_median, val_res.sigma_central[0], errors, warnings);
        }
        if (!errors.empty()) {
            std::string msg = (cfg.source_name.empty() ? "clip" : cfg.source_name) + ": ";
            for (size_t i = 0; i < errors.size(); ++i) {
                if (i) msg += "; ";
                msg += errors[i];
            }
            throw std::runtime_error(msg);
        }

        ClipMeasurement out;
        out.file = cfg.source_name;
        out.path = cfg.source_path;
        out.detected_make = cfg.detected_make;
        out.detected_make_tag = cfg.detected_make_tag;
        out.detected_model = cfg.detected_model;
        out.detected_model_tag = cfg.detected_model_tag;
        if (!cfg.make.empty()) {
            out.make = cfg.make;
            out.make_source = "user-supplied";
        } else if (!cfg.detected_make.empty()) {
            out.make = cfg.detected_make;
            out.make_source = cfg.detected_make_tag;
        }
        if (!cfg.model.empty()) {
            out.model = cfg.model;
            out.model_source = "user-supplied";
        } else if (!cfg.detected_model.empty()) {
            out.model = cfg.detected_model;
            out.model_source = cfg.detected_model_tag;
        }
        if (!cfg.camera.empty()) {
            out.camera = cfg.camera;
            out.camera_source = "user-supplied";
        }
        out.width = width;
        out.height = height;
        out.bit_depth = bit_depth;
        out.chroma = chroma;
        out.fps = fps;
        out.color_range = cfg.is_limited_range ? "tv" : "pc";
        out.color_range_source = cfg.range_unspecified ? "unspecified->tv" : "tagged";
        out.skipped_frames = skipped;
        out.fit_start = skipped;
        out.fit_end = skipped + fit_res.frames;
        out.has_val = has_val;
        out.val_start = skipped + val_start;
        out.val_end = has_val ? (skipped + val_start + val_res.frames) : 0;
        out.fit = std::move(fit_res);
        if (has_val) out.val = std::move(val_res);
        out.warnings = std::move(warnings);
        return out;
    }
};

Measurer::Measurer(int width, int height, int sx, int sy, int bit_depth, const std::string& chroma, const MeasureConfig& cfg)
    : p(new Impl(width, height, sx, sy, bit_depth, chroma, cfg)) {
    if (width < 68 || height < 68 || (width % 4) || (height % 4)) {
        throw std::runtime_error("mcw_measure: dimensions must be >= 68 and divisible by 4");
    }
    if (!((sx == 2 && sy == 2) || (sx == 2 && sy == 1) || (sx == 1 && sy == 1))) {
        throw std::runtime_error("mcw_measure: supports YUV420/422/444 only");
    }
}

Measurer::~Measurer() = default;

void Measurer::ingest(const FrameView& frame, cudaStream_t stream) {
    p->ingest(frame, stream);
}

ClipMeasurement Measurer::finalize(cudaStream_t stream) {
    return p->finalize(stream);
}

// -------------------- JSON serialization & combine --------------------

namespace {

nlohmann::json window_to_json(const WindowResult& w) {
    nlohmann::json nlf_sum = nlohmann::json::object(), nlf_cnt = nlohmann::json::object();
    nlohmann::json nps = nlohmann::json::object(), nps_tiles = nlohmann::json::object();
    nlohmann::json hf_rho1 = nlohmann::json::object(), sig_c = nlohmann::json::object();
    for (int p = 0; p < 3; ++p) {
        const char* nm = kPlaneNames[p];
        nlf_sum[nm] = w.nlf_sum[p];
        nlf_cnt[nm] = w.nlf_cnt[p];
        nps_tiles[nm] = w.nps_tiles[p];
        hf_rho1[nm] = w.hf_rho1[p];
        sig_c[nm] = w.sigma_central[p];
        nlohmann::json mat = nlohmann::json::array();
        for (int y = 0; y < kPsdTile; ++y) {
            nlohmann::json row = nlohmann::json::array();
            for (int x = 0; x < kPsdTile; ++x) row.push_back(w.nps[p][y * kPsdTile + x]);
            mat.push_back(std::move(row));
        }
        nps[nm] = std::move(mat);
    }
    return {
        {"frames", w.frames},
        {"level_median", w.level_median},
        {"nlf_sum", nlf_sum},
        {"nlf_cnt", nlf_cnt},
        {"nps", nps},
        {"nps_tiles", nps_tiles},
        {"hf_rho1", hf_rho1},
        {"sigma_central", sig_c},
        {"qa", {
            {"mean_luma", w.qa.mean_luma},
            {"drift", std::isfinite(w.qa.drift) ? nlohmann::json(w.qa.drift) : nlohmann::json(nullptr)},
            {"flicker", w.qa.flicker},
            {"clipped", w.qa.clipped},
            {"crushed", w.qa.crushed},
            {"hp17_std_8bit", w.qa.hp17_std_8bit},
            {"y_sigma_p50_8bit", w.qa.y_sigma_p50_8bit},
            {"y_sigma_p99_8bit", w.qa.y_sigma_p99_8bit},
            {"is_limited_range", w.qa.is_limited_range},
        }},
    };
}

WindowResult window_from_json(const nlohmann::json& j, const std::string& what) {
    auto fail = [&](const std::string& msg) { throw std::runtime_error(what + ": " + msg); };
    auto finite_nonneg = [&](double v, const std::string& name) {
        if (!std::isfinite(v) || v < 0.0) fail(name + " must be a finite non-negative number");
    };
    WindowResult w;
    w.frames = j.at("frames").get<int>();
    if (w.frames < 1) fail("frames must be >= 1");
    w.level_median = j.at("level_median").get<double>();
    if (!std::isfinite(w.level_median)) fail("level_median is not finite");
    for (int p = 0; p < 3; ++p) {
        const std::string nm = kPlaneNames[p];
        const auto sum = j.at("nlf_sum").at(nm).get<std::vector<double>>();
        const auto cnt = j.at("nlf_cnt").at(nm).get<std::vector<double>>();
        if (sum.size() != size_t(kLevelBins)) fail("nlf_sum." + nm + " has " + std::to_string(sum.size()) + " entries, expected " + std::to_string(kLevelBins));
        if (cnt.size() != size_t(kLevelBins)) fail("nlf_cnt." + nm + " has " + std::to_string(cnt.size()) + " entries, expected " + std::to_string(kLevelBins));
        for (int b = 0; b < kLevelBins; ++b) {
            finite_nonneg(sum[b], "nlf_sum." + nm);
            finite_nonneg(cnt[b], "nlf_cnt." + nm);
        }
        w.nlf_sum[p] = sum;
        w.nlf_cnt[p].assign(cnt.begin(), cnt.end());
        w.nps_tiles[p] = j.at("nps_tiles").at(nm).get<int>();
        if (w.nps_tiles[p] < 0) fail("nps_tiles." + nm + " is negative");
        w.hf_rho1[p] = j.at("hf_rho1").at(nm).get<double>();
        if (!std::isfinite(w.hf_rho1[p])) fail("hf_rho1." + nm + " is not finite");
        w.sigma_central[p] = j.at("sigma_central").at(nm).get<double>();
        finite_nonneg(w.sigma_central[p], "sigma_central." + nm);
        const auto& mat = j.at("nps").at(nm);
        if (!mat.is_array() || mat.size() != size_t(kPsdTile)) fail("nps." + nm + " must have " + std::to_string(kPsdTile) + " rows");
        w.nps[p].reserve(kPsdTile * kPsdTile);
        for (const auto& row : mat) {
            if (!row.is_array() || row.size() != size_t(kPsdTile)) fail("nps." + nm + " rows must have " + std::to_string(kPsdTile) + " values");
            for (const auto& v : row) {
                const double x = v.get<double>();
                finite_nonneg(x, "nps." + nm);
                w.nps[p].push_back(x);
            }
        }
    }
    if (j.contains("qa")) {
        const auto& q = j.at("qa");
        w.qa.mean_luma = q.value("mean_luma", 0.0);
        w.qa.drift = q.at("drift").is_null() ? 0.0 : q.at("drift").get<double>();
        w.qa.flicker = q.value("flicker", 0.0);
        w.qa.clipped = q.value("clipped", 0.0);
        w.qa.crushed = q.value("crushed", 0.0);
        w.qa.hp17_std_8bit = q.value("hp17_std_8bit", 0.0);
        w.qa.y_sigma_p50_8bit = q.value("y_sigma_p50_8bit", 0.0);
        w.qa.y_sigma_p99_8bit = q.value("y_sigma_p99_8bit", 0.0);
        w.qa.is_limited_range = q.value("is_limited_range", false);
    }
    return w;
}

std::vector<double> radial_profile_16(const std::vector<double>& nps_shifted, int sx, int sy) {
    constexpr int n = kPsdTile;
    constexpr int nbins = 16;
    const double fmax = 0.5;
    std::vector<double> sum(nbins, 0.0);
    std::vector<int> cnt(nbins, 0);
    for (int y = 0; y < n; ++y) {
        const int ky = y - n / 2;
        const double fy = double(ky) / double(n) / double(sy);
        for (int x = 0; x < n; ++x) {
            const int kx = x - n / 2;
            const double fx = double(kx) / double(n) / double(sx);
            const double f = std::hypot(fx, fy);
            if (f < 0.0 || f >= fmax) continue;
            const int b = std::min(nbins - 1, int(f / (fmax / nbins)));
            sum[b] += nps_shifted[y * n + x];
            ++cnt[b];
        }
    }
    std::vector<double> out(nbins, std::numeric_limits<double>::quiet_NaN());
    for (int b = 0; b < nbins; ++b) {
        if (cnt[b] > 0) out[b] = sum[b] / double(cnt[b]);
    }
    return out;
}

std::tuple<double, double, bool> spectrum_pair(
    const std::vector<double>& a_nps, const std::vector<double>& b_nps, int sx, int sy) {
    auto va = radial_profile_16(a_nps, sx, sy);
    auto vb = radial_profile_16(b_nps, sx, sy);
    std::vector<double> xa, yb;
    for (size_t i = 0; i < va.size(); ++i) {
        if (std::isfinite(va[i]) && std::isfinite(vb[i])) {
            xa.push_back(va[i]);
            yb.push_back(vb[i]);
        }
    }
    if (xa.size() <= 3) return { std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN(), false };
    double ma = 0.0, mb = 0.0;
    for (size_t i = 0; i < xa.size(); ++i) { ma += xa[i]; mb += yb[i]; }
    ma /= double(xa.size()); mb /= double(yb.size());
    for (size_t i = 0; i < xa.size(); ++i) { xa[i] /= ma; yb[i] /= mb; }
    double mx = 0.0, my = 0.0;
    for (size_t i = 0; i < xa.size(); ++i) { mx += xa[i]; my += yb[i]; }
    mx /= double(xa.size()); my /= double(yb.size());
    double num = 0.0, vx = 0.0, vy = 0.0, rms = 0.0;
    for (size_t i = 0; i < xa.size(); ++i) {
        const double dx = xa[i] - mx, dy = yb[i] - my;
        num += dx * dy; vx += dx * dx; vy += dy * dy;
        const double d = xa[i] - yb[i];
        rms += d * d;
    }
    const double sx_std = std::sqrt(vx / double(xa.size()));
    const double sy_std = std::sqrt(vy / double(xa.size()));
    rms = std::sqrt(rms / double(xa.size()));
    double corr = (sx_std == 0.0 || sy_std == 0.0)
        ? (rms < 1e-12 ? 1.0 : 0.0)
        : (num / std::sqrt(vx * vy));
    return { corr, rms, sx_std < 0.1 };
}

} // namespace

nlohmann::json to_json(const ClipMeasurement& m) {
    auto opt_j = [](const std::string& s) -> nlohmann::json {
        return s.empty() ? nlohmann::json(nullptr) : nlohmann::json(s);
    };
    return {
        {"schema", m.schema},
        {"file", m.file},
        {"path", m.path},
        {"camera", m.camera},
        {"make", m.make},
        {"model", m.model},
        {"camera_metadata", {
            {"make", opt_j(m.make)},
            {"make_source", opt_j(m.make_source)},
            {"model", opt_j(m.model)},
            {"model_source", opt_j(m.model_source)},
            {"camera", opt_j(m.camera)},
            {"camera_source", opt_j(m.camera_source)},
            {"detected_make", opt_j(m.detected_make)},
            {"detected_make_tag", opt_j(m.detected_make_tag)},
            {"detected_model", opt_j(m.detected_model)},
            {"detected_model_tag", opt_j(m.detected_model_tag)},
        }},
        {"width", m.width},
        {"height", m.height},
        {"bit_depth", m.bit_depth},
        {"chroma", m.chroma},
        {"fps", m.fps},
        {"color_range", m.color_range},
        {"color_range_source", m.color_range_source},
        {"skipped_frames", m.skipped_frames},
        {"fit_range", {m.fit_start, m.fit_end}},
        {"val_range", m.has_val ? nlohmann::json::array({m.val_start, m.val_end}) : nlohmann::json(nullptr)},
        {"fit", window_to_json(m.fit)},
        {"val", m.has_val ? window_to_json(m.val) : nlohmann::json(nullptr)},
        {"warnings", m.warnings},
    };
}

ClipMeasurement from_json(const nlohmann::json& j, const std::string& label) {
    try {
        if (!j.is_object()) throw std::runtime_error(label + ": not a JSON object");
        if (j.value("schema", "") != "mcwiener-clip-meas/1") {
            throw std::runtime_error(label + ": unsupported clip measurement schema");
        }
        ClipMeasurement m;
        m.file = j.at("file").get<std::string>();
        m.path = j.value("path", m.file);
        m.camera = j.value("camera", "");
        m.make = j.value("make", "");
        m.model = j.value("model", "");
        if (j.contains("camera_metadata") && j.at("camera_metadata").is_object()) {
            const auto& cm = j.at("camera_metadata");
            auto opt_s = [&](const char* k) -> std::string {
                return (cm.contains(k) && cm.at(k).is_string()) ? cm.at(k).get<std::string>() : std::string();
            };
            if (m.make.empty()) m.make = opt_s("make");
            if (m.model.empty()) m.model = opt_s("model");
            if (m.camera.empty()) m.camera = opt_s("camera");
            m.make_source = opt_s("make_source");
            m.model_source = opt_s("model_source");
            m.camera_source = opt_s("camera_source");
            m.detected_make = opt_s("detected_make");
            m.detected_make_tag = opt_s("detected_make_tag");
            m.detected_model = opt_s("detected_model");
            m.detected_model_tag = opt_s("detected_model_tag");
        }
        m.width = j.at("width").get<int>();
        m.height = j.at("height").get<int>();
        m.bit_depth = j.at("bit_depth").get<int>();
        m.chroma = j.at("chroma").get<std::string>();
        m.fps = j.at("fps").get<double>();
        if (m.width < 1 || m.height < 1) throw std::runtime_error(label + ": invalid frame size");
        if (m.bit_depth < 8 || m.bit_depth > 16) throw std::runtime_error(label + ": invalid bit_depth " + std::to_string(m.bit_depth));
        if (m.chroma != "420" && m.chroma != "422" && m.chroma != "444") throw std::runtime_error(label + ": unsupported chroma format '" + m.chroma + "'");
        if (!std::isfinite(m.fps) || m.fps <= 0.0) throw std::runtime_error(label + ": invalid fps");
        m.color_range = j.value("color_range", "unspecified");
        m.color_range_source = j.value("color_range_source", "tagged");
        m.skipped_frames = j.at("skipped_frames").get<int>();
        const auto& fr = j.at("fit_range");
        if (!fr.is_array() || fr.size() != 2) throw std::runtime_error(label + ": fit_range must be [start, end]");
        m.fit_start = fr.at(0).get<int>();
        m.fit_end = fr.at(1).get<int>();
        m.fit = window_from_json(j.at("fit"), label + " fit");
        if (j.contains("val") && !j.at("val").is_null()) {
            m.has_val = true;
            const auto& vr = j.at("val_range");
            if (!vr.is_array() || vr.size() != 2) throw std::runtime_error(label + ": val_range must be [start, end]");
            m.val_start = vr.at(0).get<int>();
            m.val_end = vr.at(1).get<int>();
            m.val = window_from_json(j.at("val"), label + " val");
        }
        if (j.contains("warnings")) m.warnings = j.at("warnings").get<std::vector<std::string>>();
        return m;
    } catch (const nlohmann::json::exception& e) {
        throw std::runtime_error(label + ": " + e.what());
    }
}

nlohmann::json combine_measurements(
    const std::vector<ClipMeasurement>& measurements,
    const std::string& pp,
    const std::string& iso,
    const nlohmann::json* existing_doc,
    const std::string& camera,
    const std::string& make,
    const std::string& model,
    std::vector<std::string>* out_warnings) {
    if (measurements.empty()) throw std::runtime_error("combine requires at least one clip measurement");
    if (pp.empty() || iso.empty()) throw std::runtime_error("combine requires pp and iso");

    const auto& m0 = measurements[0];
    for (size_t i = 1; i < measurements.size(); ++i) {
        const auto& mi = measurements[i];
        if (mi.width != m0.width || mi.height != m0.height || mi.bit_depth != m0.bit_depth || mi.chroma != m0.chroma) {
            throw std::runtime_error("incompatible clip formats in combine (width, height, bit_depth, chroma must match)");
        }
    }
    int sx = 1, sy = 1;
    if (m0.chroma == "420") { sx = 2; sy = 2; }
    else if (m0.chroma == "422") { sx = 2; sy = 1; }
    else if (m0.chroma != "444") throw std::runtime_error("unsupported chroma format: " + m0.chroma);

    auto combine_wins = [&](bool use_val) {
        nlohmann::json levels = nlohmann::json::array();
        for (int i = 0; i < kLevelBins; ++i) levels.push_back((i + 0.5) / double(kLevelBins));
        nlohmann::json sigma_j = nlohmann::json::object(), count_j = nlohmann::json::object();
        std::vector<double> sig_vecs[3];
        std::vector<uint64_t> cnt_vecs[3];

        for (int p = 0; p < 3; ++p) {
            std::vector<double> sum(kLevelBins, 0.0);
            std::vector<uint64_t> cnt(kLevelBins, 0);
            for (const auto& m : measurements) {
                const auto& w = use_val ? m.val : m.fit;
                for (int b = 0; b < kLevelBins; ++b) {
                    sum[b] += w.nlf_sum[p][b];
                    cnt[b] += w.nlf_cnt[p][b];
                }
            }
            nlohmann::json sj = nlohmann::json::array(), cj = nlohmann::json::array();
            sig_vecs[p].resize(kLevelBins, std::numeric_limits<double>::quiet_NaN());
            cnt_vecs[p] = cnt;
            for (int b = 0; b < kLevelBins; ++b) {
                cj.push_back(cnt[b]);
                if (cnt[b] >= kMinBinCount) {
                    const double v = std::sqrt(sum[b] / double(cnt[b])) * 255.0;
                    if (std::isfinite(v)) {
                        const double r = round4(v);
                        sj.push_back(r);
                        sig_vecs[p][b] = r;
                    } else {
                        sj.push_back(nullptr);
                    }
                } else {
                    sj.push_back(nullptr);
                }
            }
            sigma_j[kPlaneNames[p]] = std::move(sj);
            count_j[kPlaneNames[p]] = std::move(cj);
        }

        std::vector<size_t> order(measurements.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            const double la = (use_val ? measurements[a].val.level_median : measurements[a].fit.level_median);
            const double lb = (use_val ? measurements[b].val.level_median : measurements[b].fit.level_median);
            return la < lb;
        });

        nlohmann::json psd_j = nlohmann::json::array();
        for (size_t idx : order) {
            const auto& w = use_val ? measurements[idx].val : measurements[idx].fit;
            nlohmann::json entry = { {"level", round4(w.level_median)}, {"tile", kPsdTile} };
            for (int p = 0; p < 3; ++p) {
                double mval = 0.0;
                for (double x : w.nps[p]) mval += x;
                mval = std::max(mval / double(kPsdTile * kPsdTile), 1e-30);
                nlohmann::json mat = nlohmann::json::array();
                for (int y = 0; y < kPsdTile; ++y) {
                    nlohmann::json row = nlohmann::json::array();
                    for (int x = 0; x < kPsdTile; ++x) {
                        row.push_back(round4(w.nps[p][y * kPsdTile + x] / mval));
                    }
                    mat.push_back(std::move(row));
                }
                entry[kPlaneNames[p]] = std::move(mat);
            }
            psd_j.push_back(std::move(entry));
        }

        nlohmann::json tc_j = { {"lags", {1}} };
        for (int p = 0; p < 3; ++p) {
            double rsum = 0.0;
            int rcnt = 0;
            for (const auto& m : measurements) {
                const auto& w = use_val ? m.val : m.fit;
                if (std::isfinite(w.hf_rho1[p])) { rsum += w.hf_rho1[p]; ++rcnt; }
            }
            const double mean_rho = rcnt ? round4(rsum / double(rcnt)) : 0.0;
            tc_j[kPlaneNames[p]] = {
                {"HF", {mean_rho}},
            };
        }

        nlohmann::json clips_j = nlohmann::json::array();
        for (const auto& m : measurements) {
            const auto& w = use_val ? m.val : m.fit;
            clips_j.push_back({
                {"file", m.file},
                {"frames", w.frames},
                {"level", round4(w.level_median)},
                {"sigma_central", {
                    {"Y", round4(w.sigma_central[0])},
                    {"Cb", round4(w.sigma_central[1])},
                    {"Cr", round4(w.sigma_central[2])},
                }},
            });
        }

        struct Combined {
            nlohmann::json core;
            std::vector<double> sig[3];
            std::vector<uint64_t> cnt[3];
        };
        return Combined{
            nlohmann::json{
                {"nlf", {{"levels", levels}, {"sigma", sigma_j}, {"count", count_j}}},
                {"psd", psd_j},
                {"temporal_corr", tc_j},
                {"clips", clips_j},
            },
            {sig_vecs[0], sig_vecs[1], sig_vecs[2]},
            {cnt_vecs[0], cnt_vecs[1], cnt_vecs[2]}
        };
    };

    auto fit_comb = combine_wins(false);
    int first_y = -1, last_y = -1;
    for (int p = 0; p < 3; ++p) {
        bool any = false;
        for (int b = 0; b < kLevelBins; ++b) {
            if (std::isfinite(fit_comb.sig[p][b])) {
                any = true;
                if (p == 0) {
                    if (first_y < 0) first_y = b;
                    last_y = b;
                }
            }
        }
        if (!any) {
            throw std::runtime_error(std::string("plane ") + kPlaneNames[p] + " has no NLF bins with >= 2000 samples");
        }
    }

    nlohmann::json warnings_j = nlohmann::json::array();
    auto push_warn = [&](const std::string& file, const std::string& msg) {
        warnings_j.push_back({ {"file", file.empty() ? nlohmann::json(nullptr) : nlohmann::json(file)}, {"message", msg} });
        if (out_warnings) out_warnings->push_back(file.empty() ? msg : (file + ": " + msg));
    };
    for (const auto& m : measurements) {
        for (const auto& w : m.warnings) push_warn(m.file, w);
    }

    const double half_bin = 0.5 / double(kLevelBins);
    const double lo = round4((first_y + 0.5) / double(kLevelBins) - half_bin);
    const double hi = round4((last_y + 0.5) / double(kLevelBins) + half_bin);
    if (lo > kCoverLo || hi < kCoverHi) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "measured brightness range %.2f-%.2f does not cover %.2f-%.2f", lo, hi, kCoverLo, kCoverHi);
        push_warn("", buf);
    }

    std::vector<double> sorted_lvs;
    for (const auto& m : measurements) sorted_lvs.push_back(m.fit.level_median);
    std::sort(sorted_lvs.begin(), sorted_lvs.end());
    int distinct_lv = 0;
    double last_lv = -1.0;
    for (double lv : sorted_lvs) {
        if (distinct_lv == 0 || lv - last_lv >= kLevelSame) {
            ++distinct_lv;
            last_lv = lv;
        }
    }
    if (distinct_lv < 2) {
        push_warn("", "fewer than 2 distinct brightness levels measured");
    }

    nlohmann::json rep_j = nullptr;
    bool all_have_val = true;
    for (const auto& m : measurements) all_have_val &= m.has_val;
    if (all_have_val) {
        auto val_comb = combine_wins(true);
        const double step = 255.0 / double((1u << m0.bit_depth) - 1u);
        nlohmann::json planes_j = nlohmann::json::object();
        for (int p = 0; p < 3; ++p) {
            int bins_compared = 0;
            double max_dev = 0.0;
            double w_bad = 0.0, w_tot = 0.0;
            for (int b = 0; b < kLevelBins; ++b) {
                const double a = fit_comb.sig[p][b];
                const double v = val_comb.sig[p][b];
                if (std::isfinite(a) && std::isfinite(v) && a > 0.0) {
                    ++bins_compared;
                    const double absdev = std::abs(v - a);
                    max_dev = std::max(max_dev, absdev / a);
                    const double w = double(std::min(fit_comb.cnt[p][b], val_comb.cnt[p][b]));
                    w_tot += w;
                    if (absdev > std::max(kNoiseTol * a, 0.5 * step)) w_bad += w;
                }
            }
            const double bad_frac = (w_tot > 0.0) ? (w_bad / w_tot) : 0.0;
            std::vector<double> sigc;
            for (const auto& m : measurements) sigc.push_back(m.fit.sigma_central[p]);
            std::sort(sigc.begin(), sigc.end());
            const double med_sig = (sigc.size() % 2 == 1) ? sigc[sigc.size() / 2] : 0.5 * (sigc[sigc.size() / 2 - 1] + sigc[sigc.size() / 2]);
            const bool sub_step = med_sig < step;

            bool spec_ok = true;
            double min_corr = std::numeric_limits<double>::infinity();
            bool has_corr = false;
            const int psx = p ? sx : 1;
            const int psy = p ? sy : 1;
            for (const auto& m : measurements) {
                auto [corr, shape_dev, flat] = spectrum_pair(m.fit.nps[p], m.val.nps[p], psx, psy);
                if (std::isfinite(corr)) {
                    min_corr = std::min(min_corr, corr);
                    has_corr = true;
                }
                if (sub_step || flat) {
                    spec_ok &= (corr >= kSpectrumCorrMin || shape_dev <= kShapeDevMax);
                } else {
                    spec_ok &= (corr >= kSpectrumCorrMin);
                }
            }
            const bool passed = (bins_compared > 0 && bad_frac <= kFailPixelShare && spec_ok);
            planes_j[kPlaneNames[p]] = {
                {"bins_compared", bins_compared},
                {"max_sigma_deviation", bins_compared ? nlohmann::json(max_dev) : nlohmann::json(nullptr)},
                {"failing_pixel_share", round4(bad_frac)},
                {"sub_step_noise", sub_step},
                {"min_spectrum_corr", has_corr ? nlohmann::json(min_corr) : nlohmann::json(nullptr)},
                {"pass", passed},
            };
            if (bins_compared == 0) {
                push_warn("", std::string("repeatability check: no comparable bins (") + kPlaneNames[p] + ")");
            } else if (!passed) {
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "repeatability check failed (%s: max sigma deviation %.1f pct, %.1f pct pixels outside tolerance, min spectrum corr %.4f)",
                              kPlaneNames[p], max_dev * 100.0, bad_frac * 100.0, has_corr ? min_corr : 0.0);
                push_warn("", buf);
            }
        }
        rep_j = { {"planes", planes_j} };
    }

    nlohmann::json extended = fit_comb.core;
    extended["schema"] = "denoise-lab/noise-profile-ext/1";
    extended["domain"] = {
        {"bit_depth", m0.bit_depth},
        {"chroma", m0.chroma},
        {"range", "as recorded"},
        {"level_unit", "normalised code value"},
        {"sigma_unit", "8-bit code value"},
    };

    auto resolve_id = [&](const char* label, const std::string& override_val, auto getter) -> std::string {
        std::vector<std::string> order;
        std::vector<int> counts;
        for (const auto& m : measurements) {
            const std::string v = getter(m);
            if (v.empty()) continue;
            auto it = std::find(order.begin(), order.end(), v);
            if (it == order.end()) {
                order.push_back(v);
                counts.push_back(1);
            } else {
                ++counts[size_t(it - order.begin())];
            }
        }
        std::string chosen;
        if (!override_val.empty()) {
            chosen = override_val;
        } else if (!order.empty()) {
            size_t best_i = 0;
            for (size_t i = 1; i < order.size(); ++i) {
                if (counts[i] > counts[best_i]) best_i = i;
            }
            chosen = order[best_i];
        }
        if (order.size() > 1) {
            std::string vals_list;
            for (size_t i = 0; i < order.size(); ++i) {
                if (i) vals_list += ", ";
                vals_list += order[i];
            }
            const char* how = !override_val.empty() ? "user-supplied" : "majority";
            push_warn("", std::string("clips disagree on camera ") + label + " (" + vals_list + "); using " + how + " '" + chosen + "'");
        }
        return chosen;
    };

    const std::string eff_make = resolve_id("make", make, [](const ClipMeasurement& m) { return m.make; });
    const std::string eff_model = resolve_id("model", model, [](const ClipMeasurement& m) { return m.model; });
    const std::string eff_camera = resolve_id("name", camera, [](const ClipMeasurement& m) { return m.camera; });
    std::string derived_camera = eff_camera;
    if (derived_camera.empty() && (!eff_make.empty() || !eff_model.empty())) {
        if (!eff_make.empty() && !eff_model.empty()) {
            derived_camera = (eff_model.rfind(eff_make, 0) == 0) ? eff_model : (eff_make + " " + eff_model);
        } else {
            derived_camera = eff_make.empty() ? eff_model : eff_make;
        }
    }

    nlohmann::json doc = existing_doc ? *existing_doc : nlohmann::json{
        {"camera", derived_camera.empty() ? "Unknown" : derived_camera},
        {"make", eff_make},
        {"model", eff_model},
        {"picture_profiles", nlohmann::json::object()},
    };
    // An existing profile keeps its camera identity unless the new clips name another one; say so when that happens.
    auto update_identity = [&](const char* key, const std::string& value) {
        if (value.empty()) return;
        if (doc.contains(key) && doc[key].is_string()) {
            const std::string old = doc[key].get<std::string>();
            if (!old.empty() && old != value) {
                push_warn("", std::string("existing profile ") + key + " '" + old + "' replaced by '" + value + "'");
            }
        }
        doc[key] = value;
    };
    update_identity("make", eff_make);
    update_identity("model", eff_model);
    if (!eff_camera.empty()) {
        update_identity("camera", eff_camera);
    } else if (!derived_camera.empty() && (!doc.contains("camera") || !doc["camera"].is_string() || doc["camera"].get<std::string>().empty() || doc["camera"].get<std::string>() == "Unknown")) {
        doc["camera"] = derived_camera;
    }
    if (!doc.contains("picture_profiles") || !doc["picture_profiles"].is_object()) {
        doc["picture_profiles"] = nlohmann::json::object();
    }
    auto& pps = doc["picture_profiles"];
    if (!pps.contains(pp) || !pps[pp].is_object()) {
        pps[pp] = { {"description", pp}, {"match_value", pp}, {"noise_profiles", nlohmann::json::object()} };
    }
    auto& np = pps[pp]["noise_profiles"];
    if (!np.is_object()) np = nlohmann::json::object();
    if (!np.contains(iso) || !np[iso].is_object()) np[iso] = nlohmann::json::object();

    nlohmann::json prov_clips = nlohmann::json::array();
    for (const auto& m : measurements) {
        prov_clips.push_back({
            {"file", m.file},
            {"skipped_frames", m.skipped_frames},
            {"fit_range", {m.fit_start, m.fit_end}},
            {"val_range", m.has_val ? nlohmann::json::array({m.val_start, m.val_end}) : nlohmann::json(nullptr)},
            {"level_median", round4(m.fit.level_median)},
            {"color_range", m.color_range},
            {"color_range_source", m.color_range_source},
        });
    }
    np[iso]["extended"] = std::move(extended);
    np[iso]["mcwiener_provenance"] = {
        {"measured_level_range", {lo, hi}},
        {"clips", std::move(prov_clips)},
        {"repeatability", rep_j},
        {"warnings", warnings_j},
    };
    return doc;
}

nlohmann::json read_json_file(const std::string& path, const char* what) {
    std::ifstream f(std::filesystem::path(path), std::ios::binary);
    if (!f) throw std::runtime_error(std::string("cannot open ") + what + ": " + path);
    try {
        nlohmann::json j;
        f >> j;
        return j;
    } catch (const nlohmann::json::exception& e) {
        throw std::runtime_error(path + ": not valid JSON (" + e.what() + ")");
    }
}

void write_json_atomic(const std::string& path, const nlohmann::json& j) {
    namespace fs = std::filesystem;
    const fs::path p(path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    // The temp file lives in the target directory so the final replace never crosses a volume.
    fs::path tmp = p;
    tmp += ".tmp";
    try {
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            if (!f) throw std::runtime_error("cannot open output JSON for writing: " + tmp.string());
            f << j.dump(2) << "\n";
            f.flush();
            if (!f.good()) throw std::runtime_error("failed writing JSON: " + tmp.string());
        }
#ifdef _WIN32
        if (!MoveFileExW(tmp.c_str(), p.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            throw std::runtime_error("failed replacing JSON " + p.string() + " (Windows error " + std::to_string(GetLastError()) + ")");
        }
#else
        std::error_code ec;
        fs::rename(tmp, p, ec);
        if (ec) throw std::runtime_error("failed replacing JSON " + p.string() + ": " + ec.message());
#endif
    } catch (...) {
        std::error_code ec;
        fs::remove(tmp, ec);   // never leave a half-written temp file behind; the target stays as it was
        throw;
    }
}

int run_combine_cli(
    const std::vector<std::string>& input_paths,
    const std::string& profile_path,
    const std::string& pp,
    const std::string& iso,
    const std::string& camera,
    const std::string& make,
    const std::string& model,
    std::vector<std::string>* out_warnings,
    std::string* out_error) {
    try {
        std::vector<ClipMeasurement> list;
        list.reserve(input_paths.size());
        for (const auto& ip : input_paths) {
            list.push_back(from_json(read_json_file(ip, "measurement file"), ip));
        }
        nlohmann::json existing;
        bool has_existing = false;
        if (std::filesystem::exists(std::filesystem::path(profile_path))) {
            existing = read_json_file(profile_path, "existing profile");
            has_existing = true;
        }
        auto doc = combine_measurements(list, pp, iso, has_existing ? &existing : nullptr, camera, make, model, out_warnings);
        write_json_atomic(profile_path, doc);
        return 0;
    } catch (const std::exception& e) {
        if (out_error) *out_error = e.what();
        return 1;
    }
}

} // namespace mcw::measure
