#pragma once
#include "NVEncFilter.h"
#include "rgy_prm.h"
#include "mcwiener/measure/mcw_measure.h"

class NVEncFilterParamMCWienerMeasure : public NVEncFilterParam {
public:
    VppMCWMeasure mcwMeasure;
    rgy_rational<int> fps;
    int64_t expectedFrames = 0;
    CspColorRange colorRange = RGY_COLORRANGE_UNSPECIFIED;
    tstring inputFilename;
    std::string detectedMake;
    std::string detectedMakeTag;
    std::string detectedModel;
    std::string detectedModelTag;
    tstring print() const override { return mcwMeasure.print(); }
};

class NVEncFilterMCWienerMeasure : public NVEncFilter {
public:
    NVEncFilterMCWienerMeasure();
    ~NVEncFilterMCWienerMeasure();
    RGY_ERR init(shared_ptr<NVEncFilterParam> param, shared_ptr<RGYLog> log) override;
    uint64_t errorCount() const { return m_errors; }
    // One measurement covers the whole input: the pipeline must not drain (finalize) it for a resolution change.
    bool supportsResolutionChange() const override { return false; }
protected:
    RGY_ERR run_filter(const RGYFrameInfo* input, RGYFrameInfo** output, int* count, cudaStream_t stream) override;
    void close() override;
private:
    std::unique_ptr<mcw::measure::Measurer> m_measurer;
    int m_bits;
    bool m_finalized;
    uint64_t m_errors;
};
