// Orchestration of texture detection; included once from mcw_native.cu.
//
// The gain needs the real leftover noise, while n[] holds the profile's expectation. Their ratio, the noise factor, differs
// from clip to clip, so it is measured: in flat tiles, texture detection at the calibration strength has to leave as much noise
// as the ordinary cleanup. One factor serves the whole picture. Each output frame uses only itself and the frames before it.
// The factor stays on the device, so a frame needs no host synchronisation.
constexpr int TEXTURE_MIN_SAMPLES = 16;          // and at least 0.1 % of the tiles; otherwise the frame is not measured
constexpr float TEXTURE_FACTOR_DEFAULT = 2.5f;   // until a flat area has been seen; typical value of the test clips
// The range limits the noise factor to 0.5 .. 8; the test clips need 0.8 to 7.4.
static const TextureSteps textureSteps = {{0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, 8.f}};

void Engine::Impl::updateTextureFactor(const Buf<float2>& M, const Buf<float>& n, const Buf<float>& common,
                                       const Buf<TextureTile>& tiles, const Image& pilot, int oy, int ox, int nx, int ny) {
    const int N = nx * ny;
    Buf<int> flat(scratchPool, N), count(scratchPool, 1);
    const thrust::counting_iterator<int> all(0);
    const TextureFlat isFlat{tiles.p, nx, ny};
    size_t bytes = 0;
    ck(cub::DeviceSelect::If(nullptr, bytes, all, flat.p, count.p, N, isFlat, stream));
    Buf<unsigned char> scratch(scratchPool, bytes);
    ck(cub::DeviceSelect::If(scratch.p, bytes, all, flat.p, count.p, N, isFlat, stream));
    Buf<TextureSums> sums(scratchPool, MCW_TEXTURE_SAMPLES);
    mcw_texture_calibrate<<<MCW_TEXTURE_SAMPLES, 256, 0, stream>>>(flat.p, count.p, M.p, n.p, common.p,
        pilot.b.p, pilot.h, pilot.w, oy, ox, textureSteps, sums.p, nx, ny);
    mcw_texture_update<<<1, 256, 0, stream>>>(sums.p, count.p, std::max(TEXTURE_MIN_SAMPLES, N / 1000), textureSteps, textureState.p);
}

// Called while the filter closes, so a failed copy only drops the entry.
std::string Engine::Impl::textureStatistics() const {
    TextureState state{};
    if (textureState.p && cudaMemcpy(&state, textureState.p, sizeof(state), cudaMemcpyDeviceToHost) != cudaSuccess) return "";
    std::ostringstream s;
    s << ", texture_frames=" << state.frames << ", texture_noise_factor=" << (state.frames ? std::exp(state.logFactor) : TEXTURE_FACTOR_DEFAULT);
    return s.str();
}
