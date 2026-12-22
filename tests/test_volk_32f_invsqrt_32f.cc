/* -*- c++ -*- */
/*
 * This file is part of VOLK.
 *
 * SPDX-License-Identifier: LGPL-3.0-or-later
 */

#include "volk_test.h"

#include <gtest/gtest.h>
#include <volk/volk.h>

#include <array>
#include <cmath>
#include <limits>

TEST(VolkInvsqrt, RvvSignedZerosAndSubnormals)
{
    for (const auto& impl :
         get_kernel_implementation_name_list(volk_32f_invsqrt_32f_get_func_desc())) {
        if (impl != "rvv") {
            continue;
        }
        constexpr float infinity = std::numeric_limits<float>::infinity();
        const std::array input{ 0.f,    -0.f, std::numeric_limits<float>::denorm_min(),
                                1e-40f, 4.f,  infinity };
        std::array<float, input.size()> output{};
        volk_32f_invsqrt_32f_manual(
            output.data(), input.data(), input.size(), impl.c_str());
        EXPECT_EQ(output[0], infinity);
        EXPECT_EQ(output[1], -infinity);
        for (size_t i = 2; i < 5; ++i) {
            const float expected = 1.f / std::sqrt(input[i]);
            EXPECT_NEAR(output[i], expected, 2e-6f * expected);
        }
        EXPECT_EQ(output[5], 0.f);
        EXPECT_FALSE(std::signbit(output[5]));
        const std::array normal{ 0.25f, 1.f, 3.f, 4.f, 16.f, 256.f };
        volk_32f_invsqrt_32f_manual(
            output.data(), normal.data(), normal.size(), impl.c_str());
        for (size_t i = 0; i < normal.size(); ++i) {
            const float expected = 1.f / std::sqrt(normal[i]);
            EXPECT_NEAR(output[i], expected, 2e-6f * expected);
        }
        return;
    }
    GTEST_SKIP() << "No RVV implementation";
}
