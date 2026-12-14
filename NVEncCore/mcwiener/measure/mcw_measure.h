#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "../../json/json.hpp"

namespace mcw::measure {

struct PlaneView {
    void* ptr = nullptr;
    size_t pitch = 0;
    int width = 0;
    int height = 0;
    int bytes = 1;
    int shift = 0;
    int bits = 8;
    int step = 1;
};

struct FrameView {
    PlaneView plane[3];
};

struct MeasureConfig {
    double max_seconds = 10.0;
    double min_seconds = 2.0;
    int psd_every = 5;
    double probe_seconds = 3.0;
    double probe_tol = 0.002;
    double probe_noise_tol = 0.05;
    int probe_margin = 2;
    double fit_fraction = 0.55;
    double fps = 25.0;
    int64_t expected_frames = 0; // 0 = unknown; a hint only, the frames that really arrive decide "too short"
    bool is_limited_range = false;
    bool range_unspecified = false; // the input did not tag its range; is_limited_range was assumed (tv)
    std::string source_name;
    std::string source_path;
    std::string camera;
    std::string make;
    std::string model;
    std::string detected_make;
    std::string detected_make_tag;
    std::string detected_model;
    std::string detected_model_tag;
};

struct WindowQA {
    double mean_luma = 0.0;
    double drift = 0.0;
    double flicker = 0.0;
    double clipped = 0.0;
    double crushed = 0.0;
    double hp17_std_8bit = 0.0;
    double y_sigma_p50_8bit = 0.0;
    double y_sigma_p99_8bit = 0.0;
    bool is_limited_range = false;
};

struct WindowResult {
    int frames = 0;
    double level_median = 0.0;
    std::vector<double> nlf_sum[3];
    std::vector<uint64_t> nlf_cnt[3];
    std::vector<double> nps[3]; // 32x32 row-major, fftshifted
    int nps_tiles[3] = { 0, 0, 0 };
    double hf_rho1[3] = { 0.0, 0.0, 0.0 };
    double sigma_central[3] = { 0.0, 0.0, 0.0 };
    bool carry_clamped[3] = { false, false, false }; // carry-over correction hit its floor (N - c_N < 10 % of N)
    WindowQA qa;
};

struct ClipMeasurement {
    std::string schema = "mcwiener-clip-meas/1";
    std::string file;
    std::string path;
    std::string camera;
    std::string make;
    std::string model;
    std::string camera_source;
    std::string make_source;
    std::string model_source;
    std::string detected_make;
    std::string detected_make_tag;
    std::string detected_model;
    std::string detected_model_tag;
    int width = 0;
    int height = 0;
    int bit_depth = 0;
    std::string chroma;
    double fps = 25.0;
    std::string color_range = "unspecified";
    std::string color_range_source = "tagged"; // "tagged" or "unspecified->tv" (untagged input assumed limited range)
    int skipped_frames = 0;
    int fit_start = 0;
    int fit_end = 0;
    bool has_val = false;
    int val_start = 0;
    int val_end = 0;
    WindowResult fit;
    WindowResult val;
    std::vector<std::string> warnings;
};

class Measurer {
public:
    Measurer(int width, int height, int sx, int sy, int bit_depth, const std::string& chroma, const MeasureConfig& cfg);
    ~Measurer();
    Measurer(const Measurer&) = delete;
    Measurer& operator=(const Measurer&) = delete;

    void ingest(const FrameView& frame, cudaStream_t stream);
    ClipMeasurement finalize(cudaStream_t stream);

private:
    struct Impl;
    std::unique_ptr<Impl> p;
};

nlohmann::json to_json(const ClipMeasurement& m);
// Throws std::runtime_error("<label>: ...") on a missing key, a wrong type, a wrong array size or a non-finite value.
ClipMeasurement from_json(const nlohmann::json& j, const std::string& label = "clip measurement");

nlohmann::json combine_measurements(
    const std::vector<ClipMeasurement>& measurements,
    const std::string& pp,
    const std::string& iso,
    const nlohmann::json* existing_doc = nullptr,
    const std::string& camera = "",
    const std::string& make = "",
    const std::string& model = "",
    std::vector<std::string>* out_warnings = nullptr);

// Reads and parses a JSON file; errors name the file.
nlohmann::json read_json_file(const std::string& path, const char* what);

// Writes <path>.tmp in the same directory, then replaces <path> in one step (MoveFileEx REPLACE_EXISTING on Windows,
// rename elsewhere). A failure leaves the previous file untouched. Concurrent writers to one profile are NOT supported
// (read-modify-write of the whole file, last writer wins); run measure/combine for one profile one at a time.
void write_json_atomic(const std::string& path, const nlohmann::json& j);

int run_combine_cli(
    const std::vector<std::string>& input_paths,
    const std::string& profile_path,
    const std::string& pp,
    const std::string& iso,
    const std::string& camera = "",
    const std::string& make = "",
    const std::string& model = "",
    std::vector<std::string>* out_warnings = nullptr,
    std::string* out_error = nullptr);

} // namespace mcw::measure
