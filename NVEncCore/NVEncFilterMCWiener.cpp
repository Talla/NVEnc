// Native MCWiener VPP. used_by: NVEncCore.cpp; rules: explicit extended model, native geometry,
// owned FP32 ring, native-depth surfaces, delayed originating metadata and complete EOS drain.
// agent: codex-gpt-6 | 2026-11-23 | Clarify that encoding depth is chosen after the native filter.
#include "NVEncFilterMCWiener.h"
#include "rgy_util.h"
#include "convert_csp.h"
#include "NVEncFilterMCWienerView.h"
#include "mcwiener/mcw_model_loader.h"
#include <filesystem>
#include <stdexcept>

namespace {
mcw::Model loadModel(const VppMCW& prm) {
    return mcw::load_model(std::filesystem::path(prm.profile), tchar_to_string(prm.pp), tchar_to_string(prm.iso));
}
mcw::FrameView view(const RGYFrameInfo& frame) { return mcw_view::make_frame_view<mcw::FrameView>(frame); }
}
NVEncFilterMCWiener::NVEncFilterMCWiener():m_received(0),m_emitted(0),m_draining(false),m_errors(0),m_fp64Logged(false){m_name=_T("mcwiener");}
NVEncFilterMCWiener::~NVEncFilterMCWiener(){close();}
void NVEncFilterMCWiener::close(){if(m_engine)AddMessage(RGY_LOG_DEBUG,_T("MCWiener fit statistics: %s.\n"),char_to_tstring(m_engine->statistics()).c_str());m_engine.reset();m_fp64Logged=false;m_received=m_emitted=0;m_draining=false;for(auto& f:m_metadata)f=RGYFrameInfo();}
RGY_ERR NVEncFilterMCWiener::init(shared_ptr<NVEncFilterParam> param,shared_ptr<RGYLog> log){m_pLog=log;close();auto prm=std::dynamic_pointer_cast<NVEncFilterParamMCWiener>(param);if(!prm)return RGY_ERR_INVALID_PARAM;
    try{if(prm->mcw.profile.empty()||prm->mcw.pp.empty()||prm->mcw.iso.empty())throw std::runtime_error("MCWiener requires profile,pp,iso (iso is an entry selector)");auto ss=mcw_view::sampling(prm->frameIn.csp);if(rgy_csp_has_alpha(prm->frameIn.csp)||prm->frameIn.mem_type!=RGY_MEM_TYPE_GPU)throw std::runtime_error("MCWiener requires device YUV without alpha");if(interlaced(prm->frameIn))throw std::runtime_error("MCWiener requires progressive input");if(prm->frameIn.csp!=prm->frameOut.csp)throw std::runtime_error("MCWiener surface format must be preserved at this seam");m_engine.reset(new mcw::Engine(prm->frameIn.width,prm->frameIn.height,ss.first,ss.second,tchar_to_string(prm->mcw.mode),loadModel(prm->mcw),prm->mcw.strength,prm->mcw.texture));}
    catch(const std::exception& e){++m_errors;AddMessage(RGY_LOG_ERROR,_T("MCWiener: %s.\n"),char_to_tstring(e.what()).c_str());return RGY_ERR_INVALID_PARAM;}
    auto sts=AllocFrameBuf(prm->frameOut,2);if(sts!=RGY_ERR_NONE)return sts;for(int p=0;p<RGY_CSP_PLANES[prm->frameOut.csp];++p)prm->frameOut.pitch[p]=m_frameBuf[0]->frame.pitch[p];m_pathThrough=FILTER_PATHTHROUGH_NONE;m_param=param;setFilterInfo(prm->print());return RGY_ERR_NONE;
}
RGY_ERR NVEncFilterMCWiener::run_filter(const RGYFrameInfo* input,RGYFrameInfo** output,int* count,cudaStream_t stream){*count=0;output[0]=nullptr;auto prm=std::dynamic_pointer_cast<NVEncFilterParamMCWiener>(m_param);if(!prm||!m_engine)return RGY_ERR_INVALID_CALL;const bool eos=!input||!input->ptr[0];
    try{if(!eos){if(m_draining){if(m_emitted!=m_received)throw std::runtime_error("new input before MCWiener drain completed");AddMessage(RGY_LOG_DEBUG,_T("MCWiener completed clip fit statistics: %s.\n"),char_to_tstring(m_engine->statistics()).c_str());m_received=m_emitted=0;m_draining=false;m_fp64Logged=false;auto ss=mcw_view::sampling(input->csp);m_engine.reset(new mcw::Engine(input->width,input->height,ss.first,ss.second,tchar_to_string(prm->mcw.mode),loadModel(prm->mcw),prm->mcw.strength,prm->mcw.texture));}if(cmpFrameInfoCspResolution(input,&prm->frameIn)||interlaced(*input))throw std::runtime_error("MCWiener input format changed or interlaced");m_engine->ingest(m_received,view(*input),stream);auto& metadata=m_metadata[m_received%17];metadata=RGYFrameInfo();copyFramePropWithoutRes(&metadata,input);++m_received;}else m_draining=true;
        if(m_emitted>=m_received||(!m_draining&&m_received<=m_emitted+8))return RGY_ERR_NONE;
        auto& dst=m_frameBuf[m_emitted%2]->frame;m_engine->render(m_emitted,m_received,view(dst),stream);if(!m_fp64Logged&&m_engine->fp64ContextCount()){AddMessage(RGY_LOG_WARN,_T("MCWiener: native FP64 definition fit selected outside unchanged FP32 envelope; %s.\n"),char_to_tstring(m_engine->statistics()).c_str());m_fp64Logged=true;}copyFramePropWithoutRes(&dst,&m_metadata[m_emitted%17]);output[0]=&dst;*count=1;++m_emitted;return RGY_ERR_NONE;
    }catch(const std::exception& e){++m_errors;AddMessage(RGY_LOG_ERROR,_T("MCWiener: %s (%s, host_errors=%llu).\n"),char_to_tstring(e.what()).c_str(),char_to_tstring(m_engine->statistics()).c_str(),(unsigned long long)m_errors);close();return RGY_ERR_CUDA;}
}
