/*
Copyright (c) 2019 - 2025 Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

#pragma once
#include <algorithm>
#include <string>
#include "pipeline/exception.h"
#include "pipeline/graph.h"

#include "parameters/parameter_factory.h"
enum class RocalCropType {
    ROCALCROP = 0,
    RANDOMCROP,
};

class CropParam {
    // +-----------------------------------------> X direction
    // |  ___________________________________
    // |  |   p1(x,y)      |                |
    // |  |    +-----------|-----------+    |
    // |  |    |           |           |    |
    // |  -----------------o-----------------
    // |  |    |           |           |    |
    // |  |    +-----------|-----------+    |
    // |  |                |        p2(x,y) |
    // |  +++++++++++++++++++++++++++++++++++
    // |
    // V Y directoin
   public:
    CropParam() = delete;
    virtual ~CropParam() = default;
    CropParam(unsigned int batch_size) : batch_size(batch_size), _random(false), _is_fixed_crop(false) {
        x_drift_factor = default_x_drift_factor();
        y_drift_factor = default_y_drift_factor();
    }
    void set_image_dimensions(Roi2DCords *roi) {
        if (roi == nullptr)
            THROW("Empty ROI ptr passed to be set to parameter_crop")
        in_roi = roi;
    }
    void set_random() { _random = true; }
    // The anchors are fractions of the free space, 0 is the left or top edge and 1 the right or
    // bottom edge. A value outside [0, 1] is rejected, so a caller that still passes a pixel offset
    // fails instead of getting a crop at the wrong place. The tolerance only absorbs float rounding.
    void set_fixed_crop(float anchor_x, float anchor_y) {
        constexpr float tolerance = 1e-6f;
        auto in_range = [](float anchor) { return anchor >= -tolerance && anchor <= 1.0f + tolerance; };  // false for NaN
        if (!in_range(anchor_x) || !in_range(anchor_y))
            THROW("The crop position must be a fraction between 0 and 1, got (" + std::to_string(anchor_x) + ", " + std::to_string(anchor_y) + ")")
        _is_fixed_crop = true;
        _random = false;
        _crop_anchor[0] = std::clamp(anchor_x, 0.0f, 1.0f);
        _crop_anchor[1] = std::clamp(anchor_y, 0.0f, 1.0f);
    }
    void set_x_drift_factor(Parameter<float> *x_drift);
    void set_y_drift_factor(Parameter<float> *y_drift);
    virtual void set_area_factor(Parameter<float>* crop_h_factor) {};  // Used in RocalRandomCropParam
    virtual void set_aspect_ratio(Parameter<float>* crop_w_factor) {}; // Used in RocalRandomCropParam
    const Roi2DCords *in_roi;
    unsigned int x1, y1, x2, y2;
    unsigned int crop_w, crop_h, crop_d;  // Used by CropResize node for setting crop region
    const unsigned int batch_size;
    void set_batch_size(unsigned int batch_size);
    vx_array x1_arr, y1_arr, croph_arr, cropw_arr, x2_arr, y2_arr;
    void array_init();
    void create_array(std::shared_ptr<Graph> graph);
    virtual void update_array(){};
    Parameter<float> *get_x_drift_factor() { return x_drift_factor; }
    Parameter<float> *get_y_drift_factor() { return y_drift_factor; }
    std::vector<uint32_t> get_x1_arr_val() { return x1_arr_val; }
    std::vector<uint32_t> get_y1_arr_val() { return y1_arr_val; }
    std::vector<uint32_t> get_croph_arr_val() { return croph_arr_val; }
    std::vector<uint32_t> get_cropw_arr_val() { return cropw_arr_val; }
    void get_crop_dimensions(std::vector<uint32_t> &crop_w_dim, std::vector<uint32_t> &crop_h_dim);

   protected:
    constexpr static float CROP_X_DRIFT_RANGE[2] = {0.01, 0.99};
    constexpr static float CROP_Y_DRIFT_RANGE[2] = {0.01, 0.99};
    Parameter<float> *x_drift_factor, *y_drift_factor;
    Parameter<float> *default_x_drift_factor();
    Parameter<float> *default_y_drift_factor();
    std::vector<uint32_t> x1_arr_val, y1_arr_val, croph_arr_val, cropw_arr_val, x2_arr_val, y2_arr_val;
    bool _random, _is_fixed_crop;
    float _crop_anchor[2] = {0.5, 0.5};
    virtual void fill_crop_dims(){};
    void update_crop_array();
};