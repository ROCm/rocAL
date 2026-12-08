/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Wave 4 (port_remaining_op_switch_cases plan): ports unit_tests.cpp's case 85
// ("Running rocalErase (vector inputs, single fill value)"), with box coordinates rescaled to
// this slice's 48x36 decode size -- legacy's own literal `W-50`/`H-25` formula assumes a much
// larger decode size and produces a degenerate (negative-extent) second box at 48x36, so this
// test uses two deliberately valid, non-overlapping boxes instead, in the same two-boxes/
// single-fill-value *shape* as the legacy case.
//
// anchor/shape convention check (the CropMirrorNormalize lesson, re-applied): despite
// node_erase.cpp's own internal variable-naming comments ("// w", "// h") suggesting `shape` is
// a width/height pair, rocal_api_augmentation.h's doc comment explicitly warns "despite the
// name this is a corner and not a width and height, because the boxes reach the RPP kernel as
// LTRB" -- confirmed correct by reading rppt_erase's own signature (RpptRoiLtrb*
// anchorBoxInfoTensor) and RPP's own test suite (utilities/test/src/tests/image/effects/
// erase_test.cpp), which builds each box as `{lt.x, lt.y, rb.x, rb.y}` i.e. [x1, y1, x2, y2].
// So `anchor`=[x1,y1] and `shape`=[x2,y2] here, NOT [w,h].
//
// colorsTensor/anchorBoxInfoTensor layout confirmed from that same RPP test: box-major,
// channel-minor (`colors[(n*boxesPerImage+k)*channels+c]`), batch-major box-minor
// (`boxes[n*boxesPerImage+k]`) -- matching node_erase.cpp's own `_fill_values_vec`/`_anchor_vec`
// construction exactly, so no rocAL-side marshalling bug here despite the misleading comments.

#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <string>
#include <vector>

#include "framework/compare.hpp"
#include "framework/config_param.hpp"
#include "framework/skip_list.hpp"
#include "framework/tensor_setup.hpp"
#include "framework/tolerance.hpp"

namespace {
using namespace rocaltest;

constexpr unsigned kBoxesPerImage = 2;

struct NoParams {
    std::string name() const { return ""; }
};

using Param = WithParams<NoParams>;
class EraseTest : public SkipListTest<Param> {};

TEST_P(EraseTest, Correctness) {
    const TestConfig cfg = GetParam().cfg;

    const HostTensor decoded = DecodeFixture(cfg);
    const unsigned channels = decoded.c;

    // Two valid, non-overlapping quarter-size boxes within the 48x36 decode frame: box0 in the
    // upper-left region, box1 in the lower-right region (same intent as unit_tests.cpp case 85
    // and RPP's own erase_test.cpp, just sized to fit this slice's smaller fixture).
    const int x1_0 = static_cast<int>(decoded.w) / 8, y1_0 = static_cast<int>(decoded.h) / 8;
    const int x2_0 = x1_0 + static_cast<int>(decoded.w) / 4 - 1;
    const int y2_0 = y1_0 + static_cast<int>(decoded.h) / 4 - 1;
    const int x1_1 = static_cast<int>(decoded.w) * 5 / 8, y1_1 = static_cast<int>(decoded.h) * 5 / 8;
    const int x2_1 = x1_1 + static_cast<int>(decoded.w) / 4 - 1;
    const int y2_1 = y1_1 + static_cast<int>(decoded.h) / 4 - 1;

    const std::vector<float> anchorVec{static_cast<float>(x1_0), static_cast<float>(y1_0),
                                       static_cast<float>(x1_1), static_cast<float>(y1_1)};
    const std::vector<float> shapeVec{static_cast<float>(x2_0), static_cast<float>(y2_0),
                                      static_cast<float>(x2_1), static_cast<float>(y2_1)};
    const std::vector<unsigned> numBoxesVec{kBoxesPerImage};
    // Distinct fill per box, replicated per channel (box0: {200,...}; box1: {30,...}), matching
    // unit_tests.cpp's own rgb-vs-gray sizing (2 boxes * channels values).
    std::vector<float> fillVec;
    if (channels == 3)
        fillVec = {200.0f, 60.0f, 120.0f, 30.0f, 220.0f, 90.0f};
    else
        fillVec = {200.0f, 30.0f};

    const HostTensor actual = RunOp(cfg, [&](RocalContext ctx, RocalTensor input) {
        std::vector<float> anchor = anchorVec;
        std::vector<float> shape = shapeVec;
        std::vector<unsigned> numBoxes = numBoxesVec;
        std::vector<float> fill = fillVec;
        rocalErase(ctx, input, /*is_output=*/true, anchor, shape, numBoxes, fill, ROCAL_NONE,
                  ROCAL_UINT8);
    });

    const unsigned totalBoxes = decoded.n * kBoxesPerImage;
    PinnedArray boxStorage(totalBoxes * sizeof(RpptRoiLtrb));
    auto* boxes = reinterpret_cast<RpptRoiLtrb*>(boxStorage.data());
    PinnedArray colorStorage(static_cast<std::size_t>(totalBoxes) * channels);
    auto* colors = colorStorage.data();
    PinnedArray numBoxesStorage(decoded.n * sizeof(Rpp32u));
    auto* numBoxes = reinterpret_cast<Rpp32u*>(numBoxesStorage.data());
    for (unsigned n = 0; n < decoded.n; ++n) {
        numBoxes[n] = kBoxesPerImage;
        RpptRoiLtrb b0{}, b1{};
        b0.lt.x = x1_0;
        b0.lt.y = y1_0;
        b0.rb.x = x2_0;
        b0.rb.y = y2_0;
        b1.lt.x = x1_1;
        b1.lt.y = y1_1;
        b1.rb.x = x2_1;
        b1.rb.y = y2_1;
        boxes[n * kBoxesPerImage + 0] = b0;
        boxes[n * kBoxesPerImage + 1] = b1;
        for (unsigned k = 0; k < kBoxesPerImage; ++k)
            for (unsigned c = 0; c < channels; ++c)
                colors[(n * kBoxesPerImage + k) * channels + c] =
                    static_cast<std::uint8_t>(fillVec[k * channels + c]);
    }

    const std::vector<std::uint8_t> expected =
        CallRpp(cfg, decoded, decoded.h, decoded.w,
                [&](RppHandle& h, RpptDescPtr srcDesc, RppPtr_t srcPtr, RpptDescPtr dstDesc,
                    RppPtr_t dstPtr, RpptROIPtr roi, RpptRoiType roiType, RppBackend backend) {
                    return rppt_erase(srcPtr, srcDesc, dstPtr, dstDesc, boxes,
                                      static_cast<RppPtr_t>(colors), numBoxes, roi, roiType,
                                      h.handle(), backend);
                });

    EXPECT_TENSOR_NEAR(actual.data.data(), expected.data(), actual.n, actual.h, actual.w,
                       actual.c, kExact);
}

INSTANTIATE_TEST_SUITE_P(Image_Filter, EraseTest,
                         ::testing::ValuesIn(with_params(make_configs({Color::RGB, Color::Gray}),
                                                         std::vector<NoParams>{{}})),
                         op_config_name<NoParams>);

}  // namespace
