#pragma once
// Shared by the recurrent blocks (ngpt.cpp, recurrent.cpp).

#include <cmath>

#include "ml/module.hpp"
#include "ml/ops.hpp"

namespace ml {

// Initial nu of a decay exp(-c exp(nu)): starts at r_min for the first channel, r_max for the
// last. Linear in nu is log-uniform in timescale.
inline Init decay_init(float r_min, float r_max, float c = 1.0F) {
    const auto nu = [c](float r) {
        return std::log(-std::log(r) / c);
    };
    return Init::linspace(nu(r_min), nu(r_max));
}

struct RecurrentState {
    Tensor initial;  // h_0, read by the recurrence
    Tensor last;     // h_T, written by the recurrence
};

// Without carry every sequence starts from zeros. With carry, `carried` supplies the initial state
// and receives the last one; it starts over at zeros when its shape changes (a new batch size).
inline RecurrentState begin_state(
    Tensor& carried, bool carry, const Shape& shape, Device device, Workspace& ws
) {
    RecurrentState s;
    s.initial = ws.take(shape);
    if (!carry) {
        ops::fill(s.initial, 0.0F);
        s.last = ws.take(shape);
        return s;
    }
    if (!carried.defined() || !(carried.shape() == shape)) {
        carried = Tensor::zeros(shape, DType::F32, device);
    }
    ops::copy(carried, s.initial);
    s.last = carried;
    return s;
}

}  // namespace ml
