#pragma once

#include "ocl/coloragent/coloragent.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

namespace ocl::coloragent::detail {

inline constexpr std::array<std::int32_t, 3> kD50Xyz = { 0x0000f6d6, 0x00010000, 0x0000d32d };

enum class IccRgbTrcKind {
  unknown,
  linear,
  gamma,
  srgb,
  table,
  parametric
};

struct IccSummary {
  std::string profileClass;
  std::string colorSpace;
  std::string pcs;
  std::string description;
  bool isGray = false;
  bool isRgb = false;
  bool hasSharedRgbTrc = false;
  IccRgbTrcKind sharedRgbTrcKind = IccRgbTrcKind::unknown;
  double sharedRgbGamma = 0.0;
  std::uint16_t sharedRgbParametricFunction = 0;
  std::array<double, 7> sharedRgbParametricParameters{};
  std::uint32_t sharedRgbTableSize = 0;
  bool hasWhitePoint = false;
  std::array<double, 3> whitePointXyzD50{};
  bool hasRgbColorants = false;
  std::array<double, 3> redXyzD50{};
  std::array<double, 3> greenXyzD50{};
  std::array<double, 3> blueXyzD50{};
  bool neutralMapsToWhite = false;
  bool matrixTrcTransformable = false;
};

struct ParsedIcc {
  ParseResult parsed;
  ProfileInspection inspection;
  IccSummary summary;
  std::array<std::int32_t, 3> whitePoint = kD50Xyz;
};

using TagRef = TagRecord;
using TransformMatrix3 = std::array<double, 9>;

struct ToneCurve {
  enum class Kind {
    identity,
    gamma,
    table,
    parametric
  };

  Kind kind = Kind::identity;
  double gamma = 1.0;
  std::uint16_t functionType = 0;
  std::array<double, 7> parameters{};
  std::vector<double> table;

  double evaluate(double raw) const {
    const double value = std::clamp(raw, 0.0, 1.0);
    switch (kind) {
      case Kind::identity:
        return value;
      case Kind::gamma:
        return std::pow(value, gamma);
      case Kind::table:
        if (table.empty()) {
          return value;
        }
        if (table.size() == 1) {
          return table.front();
        }
        {
          const double scaled = value * static_cast<double>(table.size() - 1);
          const auto left = static_cast<std::size_t>(std::floor(scaled));
          const std::size_t right = std::min(left + 1, table.size() - 1);
          const double mix = scaled - static_cast<double>(left);
          return table[left] * (1.0 - mix) + table[right] * mix;
        }
      case Kind::parametric:
        break;
    }

    const double g = parameters[0];
    const double a = parameters[1];
    const double b = parameters[2];
    const double c = parameters[3];
    const double d = parameters[4];
    const double e = parameters[5];
    const double f = parameters[6];
    switch (functionType) {
      case 0:
        return std::pow(value, g);
      case 1:
        return a != 0.0 && value >= (-b / a) ? std::pow(a * value + b, g) : 0.0;
      case 2:
        return a != 0.0 && value >= (-b / a) ? std::pow(a * value + b, g) + c : c;
      case 3:
        return value >= d ? std::pow(a * value + b, g) : c * value;
      case 4:
        return value >= d ? std::pow(a * value + b, g) + e : c * value + f;
      default:
        return value;
    }
  }
};

} // namespace ocl::coloragent::detail
