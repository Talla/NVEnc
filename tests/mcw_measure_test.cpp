// Standalone test harness for mcw::measure::Measurer & combine_measurements.
#include "../NVEncCore/mcwiener/measure/mcw_measure.h"
#include <cuda_runtime.h>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static void ck(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(e));
}

int main(int argc, char** argv) {
    try {
        if (argc >= 2 && std::string(argv[1]) == "--combine") {
            // --combine <profile.json> <pp> <iso> <m1.json> [m2.json ...]
            if (argc < 6) throw std::runtime_error("usage: --combine <profile.json> <pp> <iso> <m1.json>...");
            std::string prof = argv[2], pp = argv[3], iso = argv[4];
            std::vector<std::string> inputs;
            for (int i = 5; i < argc; ++i) inputs.push_back(argv[i]);
            std::vector<std::string> warnings;
            std::string err;
            int rc = mcw::measure::run_combine_cli(inputs, prof, pp, iso, "SIM", "SIM", "SIM", &warnings, &err);
            for (const auto& w : warnings) std::cerr << "WARN: " << w << "\n";
            if (rc != 0) throw std::runtime_error(err);
            return 0;
        }
        // measure <raw.yuv> <w> <h> <chroma:420|422|444> <bits> <fps> <limited:0|1> <semi_high:0|1> <frames> <out.json>
        if (argc < 11) {
            throw std::runtime_error("usage: <raw.yuv> <w> <h> <chroma> <bits> <fps> <limited> <semi_high> <frames> <out.json>");
        }
        std::string raw_path = argv[1];
        int w = std::stoi(argv[2]);
        int h = std::stoi(argv[3]);
        std::string chroma = argv[4];
        int bits = std::stoi(argv[5]);
        double fps = std::stod(argv[6]);
        bool limited = std::stoi(argv[7]) != 0;
        bool semi_high = std::stoi(argv[8]) != 0;
        int nframes = std::stoi(argv[9]);
        std::string out_json = argv[10];

        int sx = 1, sy = 1;
        if (chroma == "420") { sx = 2; sy = 2; }
        else if (chroma == "422") { sx = 2; sy = 1; }
        else if (chroma != "444") throw std::runtime_error("bad chroma");

        int cw = w / sx, ch = h / sy;
        int bytes = (bits > 8) ? 2 : 1;
        size_t y_bytes = size_t(w) * h * bytes;
        size_t c_bytes = size_t(cw) * ch * bytes;
        size_t frame_bytes = y_bytes + 2 * c_bytes;

        std::ifstream fin(raw_path, std::ios::binary);
        if (!fin) throw std::runtime_error("cannot open raw file: " + raw_path);

        cudaStream_t stream = nullptr;
        ck(cudaStreamCreate(&stream), "cudaStreamCreate");

        mcw::measure::MeasureConfig cfg;
        cfg.fps = fps;
        cfg.expected_frames = nframes;
        cfg.is_limited_range = limited;
        cfg.source_name = raw_path;
        cfg.source_path = raw_path;

        mcw::measure::Measurer meas(w, h, sx, sy, bits, chroma, cfg);

        void* d_y = nullptr;
        void* d_u = nullptr;
        void* d_v = nullptr;
        size_t p_y = 0, p_u = 0, p_v = 0;
        ck(cudaMallocPitch(&d_y, &p_y, size_t(w) * bytes, h), "malloc y");
        if (semi_high) {
            ck(cudaMallocPitch(&d_u, &p_u, size_t(cw) * 2 * bytes, ch), "malloc uv");
        } else {
            ck(cudaMallocPitch(&d_u, &p_u, size_t(cw) * bytes, ch), "malloc u");
            ck(cudaMallocPitch(&d_v, &p_v, size_t(cw) * bytes, ch), "malloc v");
        }

        std::vector<uint8_t> host(frame_bytes);
        std::vector<uint8_t> uv_interleaved(semi_high ? 2 * c_bytes : 0);
        const int shift = (semi_high && bytes == 2) ? (16 - bits) : 0;

        for (int t = 0; t < nframes; ++t) {
            if (!fin.read(reinterpret_cast<char*>(host.data()), frame_bytes)) {
                throw std::runtime_error("unexpected EOF reading raw frame");
            }
            if (semi_high) {
                if (bytes == 2) {
                    std::vector<uint16_t> y_shifted(size_t(w) * h);
                    const uint16_t* src_y = reinterpret_cast<const uint16_t*>(host.data());
                    for (size_t i = 0; i < y_shifted.size(); ++i) y_shifted[i] = uint16_t(src_y[i] << shift);
                    ck(cudaMemcpy2DAsync(d_y, p_y, y_shifted.data(), size_t(w) * bytes, size_t(w) * bytes, h, cudaMemcpyHostToDevice, stream), "upload y");
                    uint16_t* dst_uv = reinterpret_cast<uint16_t*>(uv_interleaved.data());
                    const uint16_t* src_u = reinterpret_cast<const uint16_t*>(host.data() + y_bytes);
                    const uint16_t* src_v = reinterpret_cast<const uint16_t*>(host.data() + y_bytes + c_bytes);
                    for (size_t i = 0; i < size_t(cw) * ch; ++i) {
                        dst_uv[2 * i + 0] = uint16_t(src_u[i] << shift);
                        dst_uv[2 * i + 1] = uint16_t(src_v[i] << shift);
                    }
                    ck(cudaMemcpy2DAsync(d_u, p_u, uv_interleaved.data(), size_t(cw) * 2 * bytes, size_t(cw) * 2 * bytes, ch, cudaMemcpyHostToDevice, stream), "upload uv");
                } else {
                    ck(cudaMemcpy2DAsync(d_y, p_y, host.data(), size_t(w) * bytes, size_t(w) * bytes, h, cudaMemcpyHostToDevice, stream), "upload y");
                    uint8_t* dst_uv = uv_interleaved.data();
                    const uint8_t* src_u = host.data() + y_bytes;
                    const uint8_t* src_v = host.data() + y_bytes + c_bytes;
                    for (size_t i = 0; i < size_t(cw) * ch; ++i) {
                        dst_uv[2 * i + 0] = src_u[i];
                        dst_uv[2 * i + 1] = src_v[i];
                    }
                    ck(cudaMemcpy2DAsync(d_u, p_u, uv_interleaved.data(), size_t(cw) * 2 * bytes, size_t(cw) * 2 * bytes, ch, cudaMemcpyHostToDevice, stream), "upload uv");
                }
            } else {
                ck(cudaMemcpy2DAsync(d_y, p_y, host.data(), size_t(w) * bytes, size_t(w) * bytes, h, cudaMemcpyHostToDevice, stream), "upload y");
                ck(cudaMemcpy2DAsync(d_u, p_u, host.data() + y_bytes, size_t(cw) * bytes, size_t(cw) * bytes, ch, cudaMemcpyHostToDevice, stream), "upload u");
                ck(cudaMemcpy2DAsync(d_v, p_v, host.data() + y_bytes + c_bytes, size_t(cw) * bytes, size_t(cw) * bytes, ch, cudaMemcpyHostToDevice, stream), "upload v");
            }
            ck(cudaStreamSynchronize(stream), "sync upload");

            mcw::measure::FrameView fv{};
            fv.plane[0] = { d_y, p_y, w, h, bytes, shift, bits, 1 };
            if (semi_high) {
                fv.plane[1] = { d_u, p_u, cw, ch, bytes, shift, bits, 2 };
                fv.plane[2] = { static_cast<uint8_t*>(d_u) + bytes, p_u, cw, ch, bytes, shift, bits, 2 };
            } else {
                fv.plane[1] = { d_u, p_u, cw, ch, bytes, 0, bits, 1 };
                fv.plane[2] = { d_v, p_v, cw, ch, bytes, 0, bits, 1 };
            }
            meas.ingest(fv, stream);
        }

        auto res = meas.finalize(stream);
        mcw::measure::write_json_atomic(out_json, mcw::measure::to_json(res));

        cudaFree(d_y);
        cudaFree(d_u);
        if (d_v) cudaFree(d_v);
        cudaStreamDestroy(stream);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
