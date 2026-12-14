// MCWiener noise-profile loader shared by NVEncFilterMCWiener.cpp and the standalone native test.
// Reads picture_profiles[pp].noise_profiles[iso].extended (NLF, per-level PSD, HF temporal correlation).
// Only the layout written by the native measurer (NVEncFilterMCWienerMeasure / combine=) is accepted.
#pragma once
#include "mcw_native.h"
#include "../../json/json.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mcw {

inline Model load_model(const std::filesystem::path& profile, const std::string& pp, const std::string& iso) {
    std::ifstream f(profile);
    if (!f) throw std::runtime_error("cannot open MCWiener profile");
    nlohmann::json j;
    f >> j;
    const auto& e = j.at("picture_profiles").at(pp).at("noise_profiles").at(iso).at("extended");
    const auto levels = e.at("nlf").at("levels").get<std::vector<double>>();
    if (levels.empty()) throw std::runtime_error("MCWiener NLF levels empty");
    for (size_t i = 0; i < levels.size(); ++i) {
        if (!std::isfinite(levels[i]) || levels[i] < 0 || levels[i] > 1 || (i && levels[i] <= levels[i - 1]))
            throw std::runtime_error("MCWiener NLF levels must be increasing finite 0..1");
    }
    const auto& psds = e.at("psd");
    if (!psds.is_array() || psds.empty()) throw std::runtime_error("MCWiener PSD missing");
    std::vector<std::pair<double, size_t>> psdOrder;
    psdOrder.reserve(psds.size());
    for (size_t k = 0; k < psds.size(); ++k) {
        const double lv = psds.at(k).at("level").get<double>();
        if (!std::isfinite(lv)) throw std::runtime_error("MCWiener invalid PSD level");
        psdOrder.emplace_back(lv, k);
    }
    std::stable_sort(psdOrder.begin(), psdOrder.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    Model model;
    const char* names[] = { "Y", "Cb", "Cr" };
    for (int p = 0; p < 3; ++p) {
        auto& m = model.planes[p];
        const auto& sig = e.at("nlf").at("sigma").at(names[p]);
        if (sig.size() != levels.size()) throw std::runtime_error("MCWiener NLF length mismatch");
        for (size_t k = 0; k < levels.size(); ++k) {
            if (sig[k].is_null()) continue;
            const double v = sig[k].get<double>();
            if (!std::isfinite(v) || v < 0) throw std::runtime_error("MCWiener invalid sigma");
            m.levels.push_back(levels[k]);
            m.sigma.push_back(v / 255.);
        }
        if (m.levels.empty()) throw std::runtime_error("MCWiener plane has no finite measured NLF bins");
        int n = 0;
        for (const auto& ord : psdOrder) {
            const auto& a = psds.at(ord.second).at(names[p]);
            const int sz = (int)a.size();
            if (sz < 2) throw std::runtime_error("MCWiener PSD too small");
            if (n == 0) n = sz;
            else if (sz != n) throw std::runtime_error("MCWiener PSD size mismatch across levels");
            std::vector<double> mat;
            mat.reserve(size_t(n) * n);
            double sum = 0;
            for (const auto& row : a) {
                if ((int)row.size() != n) throw std::runtime_error("MCWiener PSD must be square");
                for (const auto& v : row) {
                    const double x = v.get<double>();
                    if (!std::isfinite(x) || x < 0) throw std::runtime_error("MCWiener invalid PSD energy");
                    mat.push_back(x);
                    sum += x;
                }
            }
            if (sum <= 0) throw std::runtime_error("MCWiener zero PSD energy");
            m.psdLevels.push_back(ord.first);
            m.psdByLevel.push_back(std::move(mat));
        }
        m.psdSize = n;
        const auto& tc = e.at("temporal_corr").at(names[p]);
        if (!tc.contains("HF")) throw std::runtime_error("MCWiener temporal correlation missing");
        const auto& corr = tc.at("HF");
        if (!corr.is_array() || corr.empty()) throw std::runtime_error("MCWiener temporal correlation missing");
        const double x = corr.at(0).get<double>();
        if (!std::isfinite(x) || x < -1 || x > 1) throw std::runtime_error("MCWiener invalid temporal correlation");
        m.rho = std::max(0., std::min(.95, x));
    }
    return model;
}

} // namespace mcw
