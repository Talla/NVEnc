#include "NVEncFilterT2Measure.h"
#include "convert_csp.h"
#include "rgy_util.h"
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <utility>

namespace {

std::pair<int, int> sampling_of(RGY_CSP csp, std::string& chroma_str) {
    auto c = RGY_CSP_CHROMA_FORMAT[csp];
    if (c == RGY_CHROMAFMT_YUV420) { chroma_str = "420"; return { 2, 2 }; }
    if (c == RGY_CHROMAFMT_YUV422) { chroma_str = "422"; return { 2, 1 }; }
    if (c == RGY_CHROMAFMT_YUV444) { chroma_str = "444"; return { 1, 1 }; }
    throw std::runtime_error("mcwiener measure supports YUV420/422/444 only");
}

bool is_semi(RGY_CSP c) {
    return c == RGY_CSP_NV12 || c == RGY_CSP_P010 || c == RGY_CSP_NV16 || c == RGY_CSP_P210;
}

int nominal_bits(const RGYFrameInfo& frame) {
    int cspBits = RGY_CSP_BIT_DEPTH[frame.csp];
    if (cspBits == 16 && frame.bitdepth >= 9 && frame.bitdepth < 16) return frame.bitdepth;
    return cspBits;
}

t2_measure::FrameView make_view(const RGYFrameInfo& frame, int bits) {
    t2_measure::FrameView out{};
    std::string dummy;
    auto ss = sampling_of(frame.csp, dummy);
    const bool sp = is_semi(frame.csp);
    const int cspBits = RGY_CSP_BIT_DEPTH[frame.csp];
    const int bytes = cspBits > 8 ? 2 : 1;
    const int shift = (bytes == 2 && cspBits == 16) ? (16 - bits) : 0;
    for (int p = 0; p < 3; ++p) {
        auto plane = getPlane(&frame, (RGY_PLANE)p);
        void* ptr = plane.ptr[0];
        size_t pitch = plane.pitch[0];
        if (sp && p) {
            auto uv = getPlane(&frame, RGY_PLANE_U);
            ptr = (void*)((char*)uv.ptr[0] + (p == 2 ? bytes : 0));
            pitch = uv.pitch[0];
        }
        out.plane[p] = {
            ptr,
            pitch,
            frame.width / (p ? ss.first : 1),
            frame.height / (p ? ss.second : 1),
            bytes,
            shift,
            bits,
            (sp && p) ? 2 : 1
        };
    }
    return out;
}

} // namespace

NVEncFilterT2Measure::NVEncFilterT2Measure() : m_bits(8), m_finalized(false), m_errors(0) {
    m_name = _T("mcwiener-measure");
}

NVEncFilterT2Measure::~NVEncFilterT2Measure() {
    close();
}

void NVEncFilterT2Measure::close() {
    m_measurer.reset();
    m_bits = 8;
    m_finalized = false;
}

RGY_ERR NVEncFilterT2Measure::init(shared_ptr<NVEncFilterParam> param, shared_ptr<RGYLog> log) {
    m_pLog = log;
    close();
    auto prm = std::dynamic_pointer_cast<NVEncFilterParamT2Measure>(param);
    if (!prm) return RGY_ERR_INVALID_PARAM;
    try {
        if (prm->t2Measure.output.empty()) {
            throw std::runtime_error("mcwiener measure requires an output path (measure=<path>)");
        }
        if (rgy_csp_has_alpha(prm->frameIn.csp) || prm->frameIn.mem_type != RGY_MEM_TYPE_GPU) {
            throw std::runtime_error("mcwiener measure requires device YUV without alpha");
        }
        if (interlaced(prm->frameIn)) {
            throw std::runtime_error("mcwiener measure requires progressive input");
        }
        if (prm->frameIn.csp != prm->frameOut.csp) {
            throw std::runtime_error("mcwiener measure must preserve input pixel format");
        }
        std::string chroma;
        auto ss = sampling_of(prm->frameIn.csp, chroma);
        m_bits = nominal_bits(prm->frameIn);

        t2_measure::MeasureConfig cfg;
        cfg.max_seconds = prm->t2Measure.maxSeconds;
        cfg.min_seconds = prm->t2Measure.minSeconds;
        cfg.psd_every = prm->t2Measure.psdEvery;
        cfg.probe_seconds = prm->t2Measure.probeSeconds;
        cfg.fit_fraction = prm->t2Measure.fitFraction;
        cfg.fps = (prm->fps.is_valid() && prm->fps.d() > 0) ? (double(prm->fps.n()) / double(prm->fps.d())) : 25.0;
        cfg.expected_frames = prm->expectedFrames;
        cfg.is_limited_range = (prm->colorRange == RGY_COLORRANGE_LIMITED);
        std::filesystem::path src_p(tchar_to_string(prm->inputFilename));
        cfg.source_path = src_p.string();
        cfg.source_name = src_p.filename().string();
        cfg.camera = tchar_to_string(prm->t2Measure.camera);
        cfg.make = tchar_to_string(prm->t2Measure.make);
        cfg.model = tchar_to_string(prm->t2Measure.model);
        cfg.detected_make = prm->detectedMake;
        cfg.detected_make_tag = prm->detectedMakeTag;
        cfg.detected_model = prm->detectedModel;
        cfg.detected_model_tag = prm->detectedModelTag;

        m_measurer.reset(new t2_measure::Measurer(
            prm->frameIn.width, prm->frameIn.height, ss.first, ss.second, m_bits, chroma, cfg));
    } catch (const std::exception& e) {
        ++m_errors;
        AddMessage(RGY_LOG_ERROR, _T("mcwiener measure: %s.\n"), char_to_tstring(e.what()).c_str());
        return RGY_ERR_INVALID_PARAM;
    }
    prm->bOutOverwrite = true;
    m_pathThrough = FILTER_PATHTHROUGH_ALL;
    m_param = param;
    setFilterInfo(prm->print());
    return RGY_ERR_NONE;
}

RGY_ERR NVEncFilterT2Measure::run_filter(const RGYFrameInfo* input, RGYFrameInfo** output, int* count, cudaStream_t stream) {
    auto prm = std::dynamic_pointer_cast<NVEncFilterParamT2Measure>(m_param);
    if (!prm || !m_measurer) return RGY_ERR_INVALID_CALL;

    const bool eos = !input || !input->ptr[0];
    try {
        if (!eos) {
            if (cmpFrameInfoCspResolution(input, &prm->frameIn) || interlaced(*input)) {
                throw std::runtime_error("mcwiener measure input format changed or became interlaced");
            }
            m_measurer->ingest(make_view(*input, m_bits), stream);
            // NVEncFilter::filter already assigned output[0] = input, *count = 1 via bOutOverwrite.
            return RGY_ERR_NONE;
        }
        *count = 0;
        output[0] = nullptr;
        if (!m_finalized) {
            m_finalized = true;
            auto meas = m_measurer->finalize(stream);
            for (const auto& w : meas.warnings) {
                AddMessage(RGY_LOG_WARN, _T("mcwiener measure: %s\n"), char_to_tstring(w).c_str());
            }
            const std::string out_path = tchar_to_string(prm->t2Measure.output);
            if (!prm->t2Measure.pp.empty() && !prm->t2Measure.iso.empty()) {
                nlohmann::json existing;
                bool has_existing = false;
                if (std::filesystem::exists(std::filesystem::path(out_path))) {
                    std::ifstream f(std::filesystem::path(out_path), std::ios::binary);
                    if (!f) throw std::runtime_error("cannot open existing profile: " + out_path);
                    f >> existing;
                    has_existing = true;
                }
                std::vector<std::string> comb_warnings;
                auto doc = t2_measure::combine_measurements(
                    { meas },
                    tchar_to_string(prm->t2Measure.pp),
                    tchar_to_string(prm->t2Measure.iso),
                    has_existing ? &existing : nullptr,
                    tchar_to_string(prm->t2Measure.camera),
                    tchar_to_string(prm->t2Measure.make),
                    tchar_to_string(prm->t2Measure.model),
                    &comb_warnings);
                for (const auto& w : comb_warnings) {
                    if (std::find(meas.warnings.begin(), meas.warnings.end(), w) == meas.warnings.end()) {
                        AddMessage(RGY_LOG_WARN, _T("mcwiener combine: %s\n"), char_to_tstring(w).c_str());
                    }
                }
                t2_measure::write_json_atomic(out_path, doc);
                AddMessage(RGY_LOG_INFO, _T("mcwiener measure: wrote profile entry %s / %s to %s\n"),
                           prm->t2Measure.pp.c_str(), prm->t2Measure.iso.c_str(), prm->t2Measure.output.c_str());
            } else {
                t2_measure::write_json_atomic(out_path, t2_measure::to_json(meas));
                AddMessage(RGY_LOG_INFO, _T("mcwiener measure: wrote clip measurement (%d fit frames, %d val frames, skipped %d) to %s\n"),
                           meas.fit_end - meas.fit_start,
                           meas.has_val ? (meas.val_end - meas.val_start) : 0,
                           meas.skipped_frames,
                           prm->t2Measure.output.c_str());
            }
        }
        return RGY_ERR_NONE;
    } catch (const std::exception& e) {
        ++m_errors;
        AddMessage(RGY_LOG_ERROR, _T("mcwiener measure: %s.\n"), char_to_tstring(e.what()).c_str());
        close();
        return RGY_ERR_INVALID_DATA_TYPE;
    }
}
