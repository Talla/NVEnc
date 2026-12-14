// Typed plane descriptors for the MCWiener filter and the MCWiener measurer, built from one RGYFrameInfo.
// used_by: NVEncFilterMCWiener.cpp, NVEncFilterMCWienerMeasure.cpp
// rules: planes keep the nominal code unit of the surface: 16-bit surfaces (P010, P210, YUV444_16, YV12_16, ...)
// carry nominal-bit codes in the high bits (shift = 16 - bits), 8..14-bit surfaces are low aligned (shift = 0).
#pragma once
#include "rgy_prm.h"
#include "convert_csp.h"
#include <stdexcept>
#include <utility>

namespace mcw_view {

inline std::pair<int, int> sampling(RGY_CSP csp) {
    const auto c = RGY_CSP_CHROMA_FORMAT[csp];
    if (c == RGY_CHROMAFMT_YUV420) return { 2, 2 };
    if (c == RGY_CHROMAFMT_YUV422) return { 2, 1 };
    if (c == RGY_CHROMAFMT_YUV444) return { 1, 1 };
    throw std::runtime_error("MCWiener supports YUV420/422/444 only");
}

inline bool semi_planar(RGY_CSP csp) {
    return csp == RGY_CSP_NV12 || csp == RGY_CSP_P010 || csp == RGY_CSP_NV16 || csp == RGY_CSP_P210;
}

// Nominal bit depth of the codes stored in the surface.
inline int nominal_bits(const RGYFrameInfo& frame) {
    const int cspBits = RGY_CSP_BIT_DEPTH[frame.csp];
    if (cspBits == 16 && frame.bitdepth >= 9 && frame.bitdepth < 16) return frame.bitdepth;
    return cspBits;
}

// FrameViewT: mcw::FrameView or mcw::measure::FrameView (planes with ptr, pitch, width, height, bytes, shift, bits, step).
// bitsOverride > 0 pins the nominal bit depth (the measurer fixes it at init from the filter input description).
template<class FrameViewT>
FrameViewT make_frame_view(const RGYFrameInfo& frame, int bitsOverride = 0) {
    FrameViewT out{};
    const auto ss = sampling(frame.csp);
    const bool sp = semi_planar(frame.csp);
    const int cspBits = RGY_CSP_BIT_DEPTH[frame.csp];
    const int bytes = cspBits > 8 ? 2 : 1;
    const int bits = bitsOverride > 0 ? bitsOverride : nominal_bits(frame);
    const int shift = (bytes == 2 && cspBits == 16) ? (16 - bits) : 0;
    for (int p = 0; p < 3; ++p) {
        auto plane = getPlane(&frame, (RGY_PLANE)p);
        void *ptr = plane.ptr[0];
        size_t pitch = plane.pitch[0];
        if (sp && p) {
            // Interleaved UV: Cb and Cr share the plane, Cr starts one sample later.
            auto uv = getPlane(&frame, RGY_PLANE_U);
            ptr = (void *)((char *)uv.ptr[0] + (p == 2 ? bytes : 0));
            pitch = uv.pitch[0];
        }
        auto& dst = out.plane[p];
        dst.ptr = ptr;
        dst.pitch = pitch;
        dst.width = frame.width / (p ? ss.first : 1);
        dst.height = frame.height / (p ? ss.second : 1);
        dst.bytes = bytes;
        dst.shift = shift;
        dst.bits = bits;
        dst.step = (sp && p) ? 2 : 1;
    }
    return out;
}

} // namespace mcw_view
