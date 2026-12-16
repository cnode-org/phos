#pragma once

#include "ocl/coloragent/coloragent.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ocl::coloragent::detail {

struct A2BClut {
  std::uint32_t inputChannels = 3;
  std::uint32_t outputChannels = 3;
  std::vector<std::uint32_t> gridPoints;
  std::vector<double> values;
  TransformProgramInterpolation interpolation = TransformProgramInterpolation::linear;
};

struct MatrixStage {
  Matrix3 matrix;
  std::array<double, 3> offsets{};
};

struct RgbA2B {
  std::string typeSignature;
  std::array<ToneCurveInfo, 3> inputCurves{};
  Matrix3 inputMatrix;
  std::optional<A2BClut> clut;
  std::optional<std::array<ToneCurveInfo, 3>> middleCurves;
  std::optional<MatrixStage> postClutMatrix;
  std::array<ToneCurveInfo, 3> outputCurves{};
};

struct DeviceB2A {
  std::string typeSignature;
  std::array<ToneCurveInfo, 3> inputCurves{};
  Matrix3 inputMatrix;
  std::optional<std::array<ToneCurveInfo, 3>> middleCurves;
  std::optional<A2BClut> clut;
  std::array<ToneCurveInfo, 4> outputCurves{};
};

enum class IccPipelineStageKind {
  curveSet,
  matrix,
  clut
};

enum class IccValueDomain {
  unspecified,
  device,
  pcs
};

struct IccStageEndpoint {
  IccValueDomain domain = IccValueDomain::unspecified;
  std::uint32_t channelCount = 0;
  std::optional<ChannelLayout> channelModel;
};

struct IccPipelineStage {
  IccPipelineStageKind kind = IccPipelineStageKind::curveSet;
  IccStageEndpoint input;
  IccStageEndpoint output;
  std::vector<ToneCurveInfo> curves;
  MatrixStage matrix;
  A2BClut clut;
};

struct IccStagePipeline {
  std::string typeSignature;
  IccStageEndpoint input;
  IccStageEndpoint output;
  std::vector<IccPipelineStage> stages;
};

std::optional<RgbA2B> parseRgbA2B(std::span<const std::uint8_t> bytes);

std::optional<DeviceB2A> parsePcsToCmykB2A(std::span<const std::uint8_t> bytes);

std::optional<IccStagePipeline> parseRgbA2BPipeline(std::span<const std::uint8_t> bytes);

std::optional<IccStagePipeline> parsePcsToCmykB2APipeline(std::span<const std::uint8_t> bytes);

std::array<double, 3> evaluateRgbA2B(
  const RgbA2B& evaluator,
  std::array<double, 3> rgb
);

TransformProgramClut transformProgramClutFromA2B(const A2BClut& clut);

} // namespace ocl::coloragent::detail
