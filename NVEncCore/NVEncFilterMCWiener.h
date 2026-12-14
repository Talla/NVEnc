// Native MCWiener VPP integration. used_by: NVEncCore.cpp, NVEncFilterMCWiener.cpp
// rules: retained source ownership, originating metadata, repeated EOS, per-instance state.
#pragma once
#include "NVEncFilter.h"
#include "rgy_prm.h"
#include "mcwiener/mcw_native.h"
#include <array>
class NVEncFilterParamMCWiener : public NVEncFilterParam {
public:
    VppMCW mcw;
    tstring print() const override { return mcw.print(); }
};
class NVEncFilterMCWiener : public NVEncFilter {
public:
    NVEncFilterMCWiener();
    ~NVEncFilterMCWiener();
    RGY_ERR init(shared_ptr<NVEncFilterParam> param, shared_ptr<RGYLog> log) override;
protected:
    RGY_ERR run_filter(const RGYFrameInfo *input, RGYFrameInfo **output, int *count, cudaStream_t stream) override;
    void close() override;
private:
    std::unique_ptr<mcw::Engine> m_engine;
    std::array<RGYFrameInfo,17> m_metadata;
    int64_t m_received, m_emitted;
    bool m_draining;
    uint64_t m_errors;
    bool m_fp64Logged;
};
