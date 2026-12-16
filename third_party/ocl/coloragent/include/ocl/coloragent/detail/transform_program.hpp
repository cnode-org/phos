#pragma once

#include "ocl/coloragent/coloragent.hpp"

#include <array>

namespace ocl::coloragent {

std::array<double, 3> executeTransformProgramRgb(
  const TransformProgram& program,
  double red,
  double green,
  double blue
);

std::array<double, 3> executeTransformProgramGray(
  const TransformProgram& program,
  double gray
);

} // namespace ocl::coloragent
