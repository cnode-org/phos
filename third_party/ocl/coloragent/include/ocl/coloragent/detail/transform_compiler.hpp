#pragma once

#include "ocl/coloragent/coloragent.hpp"

#include <array>
#include <memory>
#include <string>

namespace ocl::coloragent::detail {

struct MatrixShaperTransformProgramBuildRequest {
  const ColorTransformPlan* plan = nullptr;
  std::string sourceProfileIdentity;
  bool gray = false;
  ToneCurveInfo grayCurve;
  std::array<ToneCurveInfo, 3> rgbCurves{};
  Matrix3 sourceToPcsD50;
  Matrix3 pcsD50ToDestination;
  std::string grayCurveToken;
  std::array<std::string, 3> rgbCurveTokens{};
};

std::shared_ptr<const TransformProgram> buildMatrixShaperTransformProgram(
  const MatrixShaperTransformProgramBuildRequest& request
);

} // namespace ocl::coloragent::detail
