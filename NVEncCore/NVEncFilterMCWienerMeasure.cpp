#include "NVEncFilterMCWienerMeasure.h"
#include "NVEncFilterMCWienerView.h"
#include "convert_csp.h"
#include "rgy_util.h"
#include <filesystem>
#include <stdexcept>
#include <utility>

namespace {

const char *chroma_name(const std::pair<int, int>& ss) {
    if (ss.first == 2 && ss.second == 2) return "420";
    if (ss.first == 2 && ss.second == 1) return "422";
    return "444";
}

} // namespace

NVEncFilterMCWienerMeasure::NVEncFilterMCWienerMeasure() : m_bits(8), m_finalized(false), m_errors(0) {
    m_name = _T("mcwiener-measure");
}

NVEncFilterMCWienerMeasure::~NVEncFilterMCWienerMeasure() {
    close();
}

void NVEncFilterMCWienerMeasure::close() {
    m_measurer.reset();
    m_bits = 8;
    m_finalized = false;
}

RGY_ERR NVEncFilterMCWienerMeasure::init(shared_ptr<NVEncFilterParam> param, shared_ptr<RGYLog> log) {
    m_pLog = log;
    close();
    auto prm = std::dynamic_pointer_cast<NVEncFilterParamMCWienerMeasure>(param);
    if (!prm) return RGY_ERR_INVALID_PARAM;
    try {
        if (prm->mcwMeasure.output.empty()) {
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
        const auto ss = mcw_view::sampling(prm->frameIn.csp);
        const std::string chroma = chroma_name(ss);
        m_bits = mcw_view::nominal_bits(prm->frameIn);

        mcw::measure::MeasureConfig cfg;
        cfg.max_seconds = prm->mcwMeasure.maxSeconds;
        cfg.min_seconds = prm->mcwMeasure.minSeconds;
        cfg.psd_every = prm->mcwMeasure.psdEvery;
        cfg.probe_seconds = prm->mcwMeasure.probeSeconds;
        cfg.fit_fraction = prm->mcwMeasure.fitFraction;
        if (prm->fps.is_valid() && prm->fps.d() > 0) {
            cfg.fps = double(prm->fps.n()) / double(prm->fps.d());
        } else {
            cfg.fps = 25.0;
            AddMessage(RGY_LOG_WARN, _T("mcwiener measure: the input frame rate is unknown, assuming 25 fps for max_seconds, min_seconds and probe_seconds.\n"));
        }
        cfg.expected_frames = prm->expectedFrames;
        // An untagged range is read as limited (the video default), not as full range.
        cfg.range_unspecified = (prm->colorRange == RGY_COLORRANGE_UNSPECIFIED);
        cfg.is_limited_range = (prm->colorRange != RGY_COLORRANGE_FULL);
        if (cfg.range_unspecified) {
            AddMessage(RGY_LOG_WARN, _T("mcwiener measure: the colour range of the input is not tagged, assuming limited range (tv).\n"));
        }
        std::filesystem::path src_p(tchar_to_string(prm->inputFilename));
        cfg.source_path = src_p.string();
        cfg.source_name = src_p.filename().string();
        cfg.camera = tchar_to_string(prm->mcwMeasure.camera);
        cfg.make = tchar_to_string(prm->mcwMeasure.make);
        cfg.model = tchar_to_string(prm->mcwMeasure.model);
        cfg.detected_make = prm->detectedMake;
        cfg.detected_make_tag = prm->detectedMakeTag;
        cfg.detected_model = prm->detectedModel;
        cfg.detected_model_tag = prm->detectedModelTag;

        m_measurer.reset(new mcw::measure::Measurer(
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

RGY_ERR NVEncFilterMCWienerMeasure::run_filter(const RGYFrameInfo* input, RGYFrameInfo** output, int* count, cudaStream_t stream) {
    auto prm = std::dynamic_pointer_cast<NVEncFilterParamMCWienerMeasure>(m_param);
    if (!prm || !m_measurer) return RGY_ERR_INVALID_CALL;

    const bool eos = !input || !input->ptr[0];
    try {
        if (!eos) {
            if (cmpFrameInfoCspResolution(input, &prm->frameIn) || interlaced(*input)) {
                throw std::runtime_error("mcwiener measure input format changed or became interlaced");
            }
            m_measurer->ingest(mcw_view::make_frame_view<mcw::measure::FrameView>(*input, m_bits), stream);
            // NVEncFilter::filter already assigned output[0] = input, *count = 1 via bOutOverwrite.
            return RGY_ERR_NONE;
        }
        *count = 0;
        output[0] = nullptr;
        if (!m_finalized) {
            m_finalized = true;
            auto meas = m_measurer->finalize(stream);
            const std::string out_path = tchar_to_string(prm->mcwMeasure.output);
            if (!prm->mcwMeasure.pp.empty() && !prm->mcwMeasure.iso.empty()) {
                nlohmann::json existing;
                bool has_existing = false;
                if (std::filesystem::exists(std::filesystem::path(out_path))) {
                    existing = mcw::measure::read_json_file(out_path, "existing profile");
                    has_existing = true;
                }
                // combine returns the clip warnings (prefixed with the clip name) together with its own: log them once.
                std::vector<std::string> comb_warnings;
                auto doc = mcw::measure::combine_measurements(
                    { meas },
                    tchar_to_string(prm->mcwMeasure.pp),
                    tchar_to_string(prm->mcwMeasure.iso),
                    has_existing ? &existing : nullptr,
                    tchar_to_string(prm->mcwMeasure.camera),
                    tchar_to_string(prm->mcwMeasure.make),
                    tchar_to_string(prm->mcwMeasure.model),
                    &comb_warnings);
                for (const auto& w : comb_warnings) {
                    AddMessage(RGY_LOG_WARN, _T("mcwiener measure: %s\n"), char_to_tstring(w).c_str());
                }
                mcw::measure::write_json_atomic(out_path, doc);
                AddMessage(RGY_LOG_INFO, _T("mcwiener measure: wrote profile entry %s / %s to %s\n"),
                           prm->mcwMeasure.pp.c_str(), prm->mcwMeasure.iso.c_str(), prm->mcwMeasure.output.c_str());
            } else {
                for (const auto& w : meas.warnings) {
                    AddMessage(RGY_LOG_WARN, _T("mcwiener measure: %s\n"), char_to_tstring(w).c_str());
                }
                mcw::measure::write_json_atomic(out_path, mcw::measure::to_json(meas));
                AddMessage(RGY_LOG_INFO, _T("mcwiener measure: wrote clip measurement (%d fit frames, %d val frames, skipped %d) to %s\n"),
                           meas.fit_end - meas.fit_start,
                           meas.has_val ? (meas.val_end - meas.val_start) : 0,
                           meas.skipped_frames,
                           prm->mcwMeasure.output.c_str());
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
