// Orchestration of texture detection; included once from mcw_native.cu.
//
// The gain needs the real leftover noise, while n[] holds the profile's expectation. Their ratio, the noise factor, differs
// from clip to clip, so it is measured: in flat tiles, texture detection at the calibration gamma has to leave as much noise
// as the ordinary cleanup. One factor serves the whole picture. Each output frame uses only itself and the frames before it.
// The factor is averaged in the log domain: plain mean of the first frames, then an exponential average over TEXTURE_MEMORY.
constexpr int TEXTURE_MEMORY = 24;               // frames; about one second, too slow to be seen as pumping
constexpr double TEXTURE_FLAT_LIMIT = 1.5;       // merged / measured noise power; 1 is pure noise. Chosen on ten real clips
constexpr double TEXTURE_NOISE_FLOOR = 0.25;     // measured / expected noise; below it the picture is clipped, black or synthetic
constexpr size_t TEXTURE_SAMPLES = 4096;         // flat tiles measured per frame, spread evenly over the picture
constexpr size_t TEXTURE_MIN_SAMPLES = 16;       // and at least 0.1 % of the tiles; otherwise the frame is not measured
constexpr double TEXTURE_FACTOR_DEFAULT = 2.5;   // until a flat area has been seen; typical value of the test clips
// The range limits the noise factor to 0.5 .. 8; the test clips need 0.8 to 7.4.
static const TextureSteps textureSteps = {{0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, 8.f}};

// Tiles whose 3x3 neighbourhood holds little more than noise. The outer three rows and columns contain mirrored picture.
static std::vector<int> flatTiles(const std::vector<TextureTile>& tiles, int nx, int ny) {
    std::vector<int> flat;
    for (int y = 3; y < ny - 3; ++y) for (int x = 3; x < nx - 3; ++x) {
        double merged = 0, noise = 0, model = 0;
        for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
            const auto& t = tiles[(y + dy) * nx + x + dx];
            merged += t.merged; noise += t.noise; model += t.model;
        }
        if (noise > TEXTURE_NOISE_FLOOR * model && merged <= TEXTURE_FLAT_LIMIT * noise) flat.push_back(y * nx + x);
    }
    if (flat.size() < std::max(TEXTURE_MIN_SAMPLES, tiles.size() / 1000)) return {};
    if (flat.size() > TEXTURE_SAMPLES) {
        for (size_t i = 0; i < TEXTURE_SAMPLES; ++i) flat[i] = flat[i * flat.size() / TEXTURE_SAMPLES];
        flat.resize(TEXTURE_SAMPLES);
    }
    return flat;
}

// The factor at which texture detection leaves as much power as the ordinary cleanup; more factor, less power.
static double solveTextureFactor(const std::vector<TextureSums>& tiles) {
    double cleaned = 0, textured[MCW_TEXTURE_STEPS] = {};
    for (const auto& t : tiles) {
        cleaned += t.cleaned;
        for (int j = 0; j < MCW_TEXTURE_STEPS; ++j) textured[j] += t.textured[j];
    }
    const auto& step = textureSteps.factor;
    if (textured[0] <= cleaned) return step[0];
    for (int j = 1; j < MCW_TEXTURE_STEPS; ++j) if (textured[j] <= cleaned) {
        const double above = std::sqrt(textured[j - 1]), below = std::sqrt(textured[j]);
        const double t = (above - std::sqrt(cleaned)) / (above - below);
        return std::exp(std::log(step[j - 1]) + t * (std::log(step[j]) - std::log(step[j - 1])));
    }
    return step[MCW_TEXTURE_STEPS - 1];
}

void Engine::Impl::updateTextureFactor(const Buf<float2>& M, const Buf<float>& n, const Buf<float>& common,
                                       const Buf<TextureTile>& tiles, const Buf<float>& cleaned, int nx, int ny) {
    const auto flat = flatTiles(tiles.get(size_t(nx) * ny, stream), nx, ny);
    if (flat.empty()) return;
    Buf<int> ids;
    ids.put(scratchPool, flat, stream);
    Buf<TextureSums> sums(scratchPool, flat.size());
    mcw_texture_calibrate<<<int(flat.size()), 256, 0, stream>>>(ids.p, M.p, n.p, common.p, cleaned.p, textureSteps, sums.p, nx, ny);
    const double measured = solveTextureFactor(sums.get(flat.size(), stream));
    ++textureFrames;
    textureLogFactor += (std::log(measured) - textureLogFactor) / std::min(textureFrames, TEXTURE_MEMORY);
}

// `tiles` holds the ordinary cleaned tiles on entry and is reused. Returns textured minus ordinary cleanup, all frequencies.
Image Engine::Impl::textureDifference(const Buf<float2>& M, const Buf<float>& n, const Buf<float>& common,
                                      Buf<float>& tiles, int H, int W, int oy, int ox, int nx, int ny) {
    const double factor = textureFrames ? std::exp(textureLogFactor) : TEXTURE_FACTOR_DEFAULT;
    mcw_texture_clean<<<nx * ny, 256, 0, stream>>>(M.p, n.p, common.p, float(MCW_TEXTURE_GAMMA * factor), tiles.p, nx, ny);
    Image difference(scratchPool, H, W);
    mcw_fold_real<<<blocks(H * W), 256, 0, stream>>>(tiles.p, difference.b.p, H, W, oy, ox, nx);
    return difference;
}
