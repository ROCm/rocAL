/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// The cross-cutting configuration axes this staged slice grids each op over: RPP backend
// (HOST/HIP) and color (RGB vs grayscale). Modeled after RPP's own
// utilities/test/src/framework/config_param.hpp, trimmed to this slice's scope: fixed dtype
// (U8, matching unit_tests.cpp's default ROCAL_UINT8 output), fixed layout (NHWC throughout --
// see tensor_setup.hpp's note on why), fixed ROI (Full). Widening dtype/layout/ROI axes is
// explicit follow-on work once this pattern is reviewed (see TESTING.md).

#ifndef ROCAL_TEST_CONFIG_PARAM_H
#define ROCAL_TEST_CONFIG_PARAM_H

#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <initializer_list>
#include <ostream>
#include <string>
#include <vector>

namespace rocaltest {

// RGB maps to rocAL's ROCAL_COLOR_RGB24 (3-channel, NHWC) / RPP's NHWC 3-channel descriptor.
// Gray maps to ROCAL_COLOR_U8 (1-channel) -- NHWC and NCHW are the same layout at 1 channel, so
// this axis also stands in for the rgb==0 vs rgb==1 split that gated so much of
// unit_tests.cpp's switch (the invalid-combo guards documented in TESTING.md).
enum class Color { RGB, Gray };

struct Size {
    unsigned n, h, w;
};

// A single point in the test grid.
struct TestConfig {
    RppBackend backend;
    Color color;
    Size size;
};

inline std::string backend_name(RppBackend b) {
    return b == RPP_HIP_BACKEND ? "HIP" : "HOST";
}

inline std::string color_name(Color c) {
    return c == Color::RGB ? "PKD3" : "PLN1";
}

inline std::string size_name(const Size& s) {
    return std::to_string(s.n) + "x" + std::to_string(s.h) + "x" + std::to_string(s.w);
}

// Produces the value-parameter label, e.g. "HOST_U8toU8_PKD3_FullRoi_2x36x48". Layout/dtype/ROI
// tokens are constant across this slice's grid (see the file comment above) but are still
// spelled out so the names are directly comparable to the richer grid Phase 1 will grow into.
inline std::string config_name(const TestConfig& c) {
    return backend_name(c.backend) + "_U8toU8_" + color_name(c.color) + "_FullRoi_" +
           size_name(c.size);
}

inline constexpr Size kDefaultSize{2, 36, 48};

// HIP is only offered when the linked RPP was built with HIP support AND HIP itself was found
// at configure time (see CMakeLists.txt's ROCAL_CPP_TEST_HIP_AVAILABLE).
inline std::vector<RppBackend> available_backends() {
    std::vector<RppBackend> backends{RPP_HOST_BACKEND};
#ifdef ROCAL_CPP_TEST_HIP_AVAILABLE
    backends.push_back(RPP_HIP_BACKEND);
#endif
    return backends;
}

// Cartesian product of the requested colors with every available backend.
inline std::vector<TestConfig> make_configs(const std::vector<Color>& colors,
                                            Size size = kDefaultSize) {
    std::vector<TestConfig> configs;
    for (RppBackend backend : available_backends())
        for (Color color : colors) configs.push_back({backend, color, size});
    return configs;
}

inline std::vector<TestConfig> concat_configs(std::initializer_list<std::vector<TestConfig>> sets) {
    std::vector<TestConfig> configs;
    for (const auto& s : sets) configs.insert(configs.end(), s.begin(), s.end());
    return configs;
}

// GTest name generator: turns each TestConfig into its filterable label.
inline std::string config_param_name(const ::testing::TestParamInfo<TestConfig>& info) {
    return config_name(info.param);
}

// ---- op-specific parameters -------------------------------------------------------------
//
// Scalar op inputs (rotate angle, blend ratio, ...) ride alongside TestConfig via WithParams<P>,
// where P is a small per-op struct defined in that op's test file.
template <typename P>
struct WithParams {
    TestConfig cfg;
    P op;
};

template <typename P>
inline std::vector<WithParams<P>> with_params(const std::vector<TestConfig>& base,
                                              const std::vector<P>& params) {
    std::vector<WithParams<P>> out;
    out.reserve(base.size() * params.size());
    for (const auto& c : base)
        for (const auto& p : params) out.push_back({c, p});
    return out;
}

// GTest name generator for parameterized ops: config label + the op's own suffix, e.g.
// "HOST_U8toU8_PKD3_FullRoi_2x36x48_a45". P must provide std::string name() const.
template <typename P>
inline std::string op_config_name(const ::testing::TestParamInfo<WithParams<P>>& info) {
    const std::string suffix = info.param.op.name();
    return config_name(info.param.cfg) + (suffix.empty() ? "" : "_" + suffix);
}

// Renders a float as a gtest-legal token ([A-Za-z0-9_]): '.' -> 'p', leading '-' -> 'n', trailing
// zeros trimmed. 0.75 -> "0p75", -1.5 -> "n1p5", 50.0 -> "50".
inline std::string num_token(float v) {
    std::string s = std::to_string(v);
    if (s.find('.') != std::string::npos) {
        s.erase(s.find_last_not_of('0') + 1);
        if (!s.empty() && s.back() == '.') s.pop_back();
    }
    for (char& ch : s) {
        if (ch == '.')
            ch = 'p';
        else if (ch == '-')
            ch = 'n';
    }
    return s;
}

// The label is already in the test name, so params print as empty.
inline void PrintTo(const TestConfig&, std::ostream*) {}
template <typename P>
void PrintTo(const WithParams<P>&, std::ostream*) {}

}  // namespace rocaltest

#endif  // ROCAL_TEST_CONFIG_PARAM_H
