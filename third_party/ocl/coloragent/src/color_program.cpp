#include "ocl/coloragent/coloragent.hpp"

#include "ocl/digest/digest.hpp"
#include "ocl/resource/resource_frame.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <functional>
#include <iomanip>
#include <limits>
#include <locale>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace ocl::coloragent {
struct RuntimeProgramStorage {
  ColorProgram program;
  std::string semanticIdentity;
  std::string packageIdentity;
};

struct RuntimeExecutableStorage {
  ColorProcessor processor;
  RuntimeDevice device;
  std::string identity;
};

std::string generatedCpuCborIdentity(
  std::string_view prefix,
  const ocl::resource::MessagePackValue& preimage
);
std::string colorAgentCborIdentity(
  std::string_view prefix,
  const ocl::resource::MessagePackValue& preimage
);

namespace {

constexpr std::size_t kCallableFragmentBlockAlignment = alignof(std::uint32_t);
constexpr std::size_t kCallableFragmentMinimumBlockBytes = sizeof(std::uint32_t);

ExecutionResult invalidColorProgram(std::string reason);
ExecutionResult colorProgramResult(ExecutionStatus status, std::string reason);
CallableColorFragmentGenerationResult callableFragmentGenerationResult(
  CallableColorFragmentGenerationStatus status,
  std::string reason
);
CallableColorFragmentGenerationResult callableFragmentGenerationResultFromExecution(
  const ExecutionResult& result,
  CallableColorFragmentGenerationStatus fallback
);
std::string fragmentTargetContractIdentity(const CallableColorFragmentTargetContract& contract);
std::string callableFragmentSymbol(std::string_view identitySeed);
bool callableFragmentOperationSupported(const ColorProgramOperation& operation);
std::string metalCallableFragmentSource(
  const FinalizedColorProgram& physicalProgram,
  std::string_view symbol
);

std::vector<std::uint8_t> bytesOfText(std::string_view text) {
  return std::vector<std::uint8_t>(text.begin(), text.end());
}

double dclamp(double value, double min, double max) {
  return std::clamp(value, min, max);
}

double dsmoothstep(double edge0, double edge1, double value) {
  const double t = dclamp((value - edge0) / (edge1 - edge0), 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}

float fclamp(float value, float min, float max) {
  return std::clamp(value, min, max);
}

float fsmoothstep(float edge0, float edge1, float value) {
  const float t = fclamp((value - edge0) / (edge1 - edge0), 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

bool compareValue(double left, double right, ColorProgramComparisonPredicate predicate) {
  switch(predicate) {
    case ColorProgramComparisonPredicate::greaterEqual: return left >= right;
    case ColorProgramComparisonPredicate::greaterThan: return left > right;
    case ColorProgramComparisonPredicate::lessEqual: return left <= right;
    case ColorProgramComparisonPredicate::lessThan: return left < right;
  }
  return false;
}

std::array<double, 3> stableRankTriplet(std::array<double, 3> value) {
  std::array<std::pair<double, std::uint32_t>, 3> ranked{{
    { value[0], 0 },
    { value[1], 1 },
    { value[2], 2 }
  }};
  std::sort(ranked.begin(), ranked.end(), [](const auto& lhs, const auto& rhs) {
    if(lhs.first != rhs.first) {
      return lhs.first < rhs.first;
    }
    return lhs.second < rhs.second;
  });
  std::array<double, 3> output{};
  for(std::uint32_t rank = 0; rank < ranked.size(); ++rank) {
    output[ranked[rank].second] = static_cast<double>(rank);
  }
  return output;
}

std::array<float, 3> stableRankTripletF32(float r, float g, float b) {
  return {
    static_cast<float>((g < r ? 1 : 0) + (b < r ? 1 : 0)),
    static_cast<float>((r <= g ? 1 : 0) + (b < g ? 1 : 0)),
    static_cast<float>((r <= b ? 1 : 0) + (g <= b ? 1 : 0))
  };
}

std::array<double, 3> multiplyProgramMatrix(const Matrix3& matrix, std::array<double, 3> value) {
  return {
    matrix.values[0] * value[0] + matrix.values[1] * value[1] + matrix.values[2] * value[2],
    matrix.values[3] * value[0] + matrix.values[4] * value[1] + matrix.values[5] * value[2],
    matrix.values[6] * value[0] + matrix.values[7] * value[1] + matrix.values[8] * value[2]
  };
}

Matrix3 multiplyProgramMatrices(const Matrix3& left, const Matrix3& right) {
  Matrix3 output;
  for(std::size_t row = 0; row < 3; ++row) {
    for(std::size_t column = 0; column < 3; ++column) {
      output.values[row * 3 + column] =
        left.values[row * 3 + 0] * right.values[0 * 3 + column] +
        left.values[row * 3 + 1] * right.values[1 * 3 + column] +
        left.values[row * 3 + 2] * right.values[2 * 3 + column];
    }
  }
  return output;
}

std::size_t clut3dIndex(
  const ColorProgramClut3D& clut,
  std::uint32_t red,
  std::uint32_t green,
  std::uint32_t blue
) {
  const std::size_t greenGrid = clut.gridPoints[1];
  const std::size_t blueGrid = clut.gridPoints[2];
  return ((static_cast<std::size_t>(red) * greenGrid + green) * blueGrid + blue) * 3;
}

std::array<double, 3> clut3dValue(
  const ColorProgramClut3D& clut,
  std::span<const float> values,
  std::uint32_t red,
  std::uint32_t green,
  std::uint32_t blue
) {
  const std::size_t index = clut3dIndex(clut, red, green, blue);
  return {
    static_cast<double>(values[index]),
    static_cast<double>(values[index + 1]),
    static_cast<double>(values[index + 2])
  };
}

std::array<double, 3> evaluateLinearClut3d(
  const ColorProgramClut3D& clut,
  std::span<const float> values,
  std::array<double, 3> input
) {
  const std::array<std::uint32_t, 3> maxIndex{
    clut.gridPoints[0] - 1,
    clut.gridPoints[1] - 1,
    clut.gridPoints[2] - 1
  };
  std::array<std::uint32_t, 3> left{};
  std::array<std::uint32_t, 3> right{};
  std::array<double, 3> mix{};
  for(std::size_t axis = 0; axis < 3; ++axis) {
    const double position = dclamp(input[axis], 0.0, 1.0) * static_cast<double>(maxIndex[axis]);
    left[axis] = static_cast<std::uint32_t>(std::floor(position));
    right[axis] = std::min(left[axis] + 1, maxIndex[axis]);
    mix[axis] = position - static_cast<double>(left[axis]);
  }

  std::array<double, 3> output{};
  for(std::uint32_t r = 0; r < 2; ++r) {
    const double rw = r == 0 ? 1.0 - mix[0] : mix[0];
    const std::uint32_t ri = r == 0 ? left[0] : right[0];
    for(std::uint32_t g = 0; g < 2; ++g) {
      const double gw = g == 0 ? 1.0 - mix[1] : mix[1];
      const std::uint32_t gi = g == 0 ? left[1] : right[1];
      for(std::uint32_t b = 0; b < 2; ++b) {
        const double bw = b == 0 ? 1.0 - mix[2] : mix[2];
        const std::uint32_t bi = b == 0 ? left[2] : right[2];
        const std::array<double, 3> sample = clut3dValue(clut, values, ri, gi, bi);
        const double weight = rw * gw * bw;
        output[0] += sample[0] * weight;
        output[1] += sample[1] * weight;
        output[2] += sample[2] * weight;
      }
    }
  }
  return output;
}

void addWeightedClut3dDelta(
  std::array<double, 3>& output,
  const std::array<double, 3>& from,
  const std::array<double, 3>& to,
  double weight
) {
  output[0] += (to[0] - from[0]) * weight;
  output[1] += (to[1] - from[1]) * weight;
  output[2] += (to[2] - from[2]) * weight;
}

std::array<double, 3> evaluateTetrahedralClut3d(
  const ColorProgramClut3D& clut,
  std::span<const float> values,
  std::array<double, 3> input
) {
  const std::array<std::uint32_t, 3> maxIndex{
    clut.gridPoints[0] - 1,
    clut.gridPoints[1] - 1,
    clut.gridPoints[2] - 1
  };
  std::array<std::uint32_t, 3> left{};
  std::array<std::uint32_t, 3> right{};
  std::array<double, 3> mix{};
  for(std::size_t axis = 0; axis < 3; ++axis) {
    const double position = dclamp(input[axis], 0.0, 1.0) * static_cast<double>(maxIndex[axis]);
    left[axis] = static_cast<std::uint32_t>(std::floor(position));
    right[axis] = std::min(left[axis] + 1, maxIndex[axis]);
    mix[axis] = position - static_cast<double>(left[axis]);
  }

  const std::array<double, 3> c000 = clut3dValue(clut, values, left[0], left[1], left[2]);
  const std::array<double, 3> c001 = clut3dValue(clut, values, left[0], left[1], right[2]);
  const std::array<double, 3> c010 = clut3dValue(clut, values, left[0], right[1], left[2]);
  const std::array<double, 3> c011 = clut3dValue(clut, values, left[0], right[1], right[2]);
  const std::array<double, 3> c100 = clut3dValue(clut, values, right[0], left[1], left[2]);
  const std::array<double, 3> c101 = clut3dValue(clut, values, right[0], left[1], right[2]);
  const std::array<double, 3> c110 = clut3dValue(clut, values, right[0], right[1], left[2]);
  const std::array<double, 3> c111 = clut3dValue(clut, values, right[0], right[1], right[2]);
  const double fx = mix[0];
  const double fy = mix[1];
  const double fz = mix[2];
  std::array<double, 3> output = c000;
  if(fx >= fy) {
    if(fy >= fz) {
      addWeightedClut3dDelta(output, c000, c100, fx);
      addWeightedClut3dDelta(output, c100, c110, fy);
      addWeightedClut3dDelta(output, c110, c111, fz);
    } else if(fx >= fz) {
      addWeightedClut3dDelta(output, c000, c100, fx);
      addWeightedClut3dDelta(output, c100, c101, fz);
      addWeightedClut3dDelta(output, c101, c111, fy);
    } else {
      addWeightedClut3dDelta(output, c000, c001, fz);
      addWeightedClut3dDelta(output, c001, c101, fx);
      addWeightedClut3dDelta(output, c101, c111, fy);
    }
  } else if(fx >= fz) {
    addWeightedClut3dDelta(output, c000, c010, fy);
    addWeightedClut3dDelta(output, c010, c110, fx);
    addWeightedClut3dDelta(output, c110, c111, fz);
  } else if(fy >= fz) {
    addWeightedClut3dDelta(output, c000, c010, fy);
    addWeightedClut3dDelta(output, c010, c011, fz);
    addWeightedClut3dDelta(output, c011, c111, fx);
  } else {
    addWeightedClut3dDelta(output, c000, c001, fz);
    addWeightedClut3dDelta(output, c001, c011, fy);
    addWeightedClut3dDelta(output, c011, c111, fx);
  }
  return output;
}

std::array<double, 3> evaluateClut3d(
  const ColorProgramClut3D& clut,
  std::span<const float> values,
  std::array<double, 3> input
) {
  if(clut.interpolation == ColorProgramInterpolation::tetrahedral) {
    return evaluateTetrahedralClut3d(clut, values, input);
  }
  return evaluateLinearClut3d(clut, values, input);
}

bool matrixIsIdentity(const Matrix3& matrix) {
  constexpr std::array<double, 9> identity{
    1.0, 0.0, 0.0,
    0.0, 1.0, 0.0,
    0.0, 0.0, 1.0
  };
  return matrix.values == identity;
}

double evaluateProgramTransferDecode(double value, const ToneCurveInfo& curve) {
  value = std::max(0.0, value);
  switch(curve.kind) {
    case ToneCurveKind::identity:
      return value;
    case ToneCurveKind::gamma:
      return std::pow(value, curve.gamma);
    case ToneCurveKind::table:
      if(curve.table.empty()) {
        return value;
      }
      {
        const double x = dclamp(value, 0.0, 1.0) * static_cast<double>(curve.table.size() - 1);
        const auto lo = static_cast<std::size_t>(std::floor(x));
        const auto hi = std::min(lo + 1, curve.table.size() - 1);
        return curve.table[lo] + (curve.table[hi] - curve.table[lo]) * (x - static_cast<double>(lo));
      }
    case ToneCurveKind::parametric:
      break;
  }
  const double g = curve.parameters[0];
  const double a = curve.parameters[1];
  const double b = curve.parameters[2];
  const double c = curve.parameters[3];
  const double d = curve.parameters[4];
  const double e = curve.parameters[5];
  const double f = curve.parameters[6];
  switch(curve.functionType) {
    case 0: return std::pow(value, g);
    case 1: return a != 0.0 && value >= -b / a ? std::pow(a * value + b, g) : 0.0;
    case 2: return a != 0.0 && value >= -b / a ? std::pow(a * value + b, g) + c : c;
    case 3: return value >= d ? std::pow(a * value + b, g) : c * value;
    case 4: return value >= d ? std::pow(a * value + b, g) + e : c * value + f;
    default: return value;
  }
}

double evaluateProgramTransferEncode(double value, const ToneCurveInfo& curve) {
  value = std::max(0.0, value);
  switch(curve.kind) {
    case ToneCurveKind::identity:
      return value;
    case ToneCurveKind::gamma:
      return std::pow(value, 1.0 / curve.gamma);
    case ToneCurveKind::table:
      if(curve.table.empty()) {
        return value;
      }
      {
        const double target = dclamp(value, 0.0, 1.0);
        for(std::size_t index = 1; index < curve.table.size(); ++index) {
          const double lo = curve.table[index - 1];
          const double hi = curve.table[index];
          if(target <= hi || index == curve.table.size() - 1) {
            const double denom = std::max(hi - lo, 0.000001);
            const double t = dclamp((target - lo) / denom, 0.0, 1.0);
            return (static_cast<double>(index) - 1.0 + t) /
              static_cast<double>(curve.table.size() - 1);
          }
        }
        return 1.0;
      }
    case ToneCurveKind::parametric:
      break;
  }
  const double g = curve.parameters[0];
  const double a = curve.parameters[1];
  const double b = curve.parameters[2];
  const double c = curve.parameters[3];
  const double d = curve.parameters[4];
  const double e = curve.parameters[5];
  const double f = curve.parameters[6];
  switch(curve.functionType) {
    case 0:
      return std::pow(value, 1.0 / g);
    case 1:
      return (std::pow(value, 1.0 / g) - b) / a;
    case 2:
      return (std::pow(std::max(value - c, 0.0), 1.0 / g) - b) / a;
    case 3: {
      const double yd = std::pow(a * d + b, g);
      return value >= yd ? (std::pow(value, 1.0 / g) - b) / a : value / c;
    }
    case 4: {
      const double yd = std::pow(a * d + b, g) + e;
      return value >= yd ? (std::pow(std::max(value - e, 0.0), 1.0 / g) - b) / a :
        (value - f) / c;
    }
    default:
      return value;
  }
}

void appendProgramMatrix(std::ostringstream& out, const Matrix3& matrix) {
  out << "[";
  for(std::size_t index = 0; index < matrix.values.size(); ++index) {
    if(index > 0) {
      out << ",";
    }
    out << matrix.values[index];
  }
  out << "]";
}

void appendProgramCurve(std::ostringstream& out, const ToneCurveInfo& curve) {
  out << "{kind=" << static_cast<std::uint32_t>(curve.kind) << ";gamma=" << curve.gamma <<
    ";function=" << curve.functionType << ";entries=" << curve.tableEntryCount << ";params=";
  for(std::size_t index = 0; index < curve.parameters.size(); ++index) {
    if(index > 0) {
      out << ",";
    }
    out << curve.parameters[index];
  }
  out << ";table=";
  for(std::size_t index = 0; index < curve.table.size(); ++index) {
    if(index > 0) {
      out << ",";
    }
    out << curve.table[index];
  }
  out << "}";
}

bool transferOperationHasTableCurves(const ColorProgramOperation& operation) {
  if(operation.kind != ColorProgramOperationKind::transferEncodeTriplet &&
     operation.kind != ColorProgramOperationKind::transferDecodeTriplet &&
     operation.kind != ColorProgramOperationKind::curveSetTriplet) {
    return false;
  }
  return std::any_of(operation.transferCurves.begin(), operation.transferCurves.end(), [](const ToneCurveInfo& curve) {
    return curve.kind == ToneCurveKind::table && !curve.table.empty();
  });
}

ExecutionResult normalizeTransferTableEntryCounts(ColorProgram& program) {
  for(ColorProgramOperation& operation : program.operations) {
    if(operation.kind != ColorProgramOperationKind::transferEncodeTriplet &&
       operation.kind != ColorProgramOperationKind::transferDecodeTriplet &&
       operation.kind != ColorProgramOperationKind::curveSetTriplet) {
      continue;
    }
    for(ToneCurveInfo& curve : operation.transferCurves) {
      if(curve.kind != ToneCurveKind::table || curve.table.empty()) {
        curve.tableEntryCount = 0;
        continue;
      }
      if(curve.table.size() > std::numeric_limits<std::uint32_t>::max()) {
        return invalidColorProgram("ColorAgent transfer curve table entry count overflows u32");
      }
      curve.tableEntryCount = static_cast<std::uint32_t>(curve.table.size());
    }
  }
  return {};
}

void appendProgramTripletRefs(std::ostringstream& out, const ColorProgramTripletParameterRefs& refs) {
  out << "[";
  for(std::size_t index = 0; index < refs.values.size(); ++index) {
    if(index > 0) {
      out << ",";
    }
    out << refs.values[index].index;
  }
  out << "]";
}

std::uint32_t encodeProgramTripletValueRef(ColorProgramTripletValueRef ref) {
  return (static_cast<std::uint32_t>(ref.location) << 24) | (ref.index & 0x00ffffffu);
}

void appendProgramTripletValueRef(std::ostringstream& out, ColorProgramTripletValueRef ref) {
  out << static_cast<std::uint32_t>(ref.location) << ":" << ref.index;
}

bool colorProgramDomainKnown(ColorProgramDomain domain) {
  switch(domain) {
    case ColorProgramDomain::d50LinearXyz:
    case ColorProgramDomain::rec2020LinearRgb:
    case ColorProgramDomain::resolvedLinearRgb:
    case ColorProgramDomain::resolvedEncodedRgb:
    case ColorProgramDomain::profileNormalizedTriplet:
    case ColorProgramDomain::profilePcsTriplet:
      return true;
  }
  return false;
}

bool colorProgramValueKindKnown(ColorProgramValueKind kind) {
  switch(kind) {
    case ColorProgramValueKind::colorTriplet:
    case ColorProgramValueKind::numericTriplet:
    case ColorProgramValueKind::maskTriplet:
    case ColorProgramValueKind::rankTriplet:
      return true;
  }
  return false;
}

bool colorProgramComparisonPredicateKnown(ColorProgramComparisonPredicate predicate) {
  switch(predicate) {
    case ColorProgramComparisonPredicate::greaterEqual:
    case ColorProgramComparisonPredicate::greaterThan:
    case ColorProgramComparisonPredicate::lessEqual:
    case ColorProgramComparisonPredicate::lessThan:
      return true;
  }
  return false;
}

bool colorProgramOperationKindKnown(ColorProgramOperationKind kind) {
  switch(kind) {
    case ColorProgramOperationKind::matrix3x3:
    case ColorProgramOperationKind::transferEncodeTriplet:
    case ColorProgramOperationKind::transferDecodeTriplet:
    case ColorProgramOperationKind::curveSetTriplet:
    case ColorProgramOperationKind::componentAffineTriplet:
    case ColorProgramOperationKind::componentClampTriplet:
    case ColorProgramOperationKind::componentPowerTriplet:
    case ColorProgramOperationKind::componentMixTriplet:
    case ColorProgramOperationKind::componentSmoothstepTriplet:
    case ColorProgramOperationKind::componentGreaterEqualTriplet:
    case ColorProgramOperationKind::componentSelectTriplet:
    case ColorProgramOperationKind::componentOffsetDivideTriplet:
    case ColorProgramOperationKind::componentAbsTriplet:
    case ColorProgramOperationKind::componentSqrtTriplet:
    case ColorProgramOperationKind::componentExpTriplet:
    case ColorProgramOperationKind::horizontalMinTriplet:
    case ColorProgramOperationKind::horizontalMaxTriplet:
    case ColorProgramOperationKind::vectorLengthTriplet:
    case ColorProgramOperationKind::componentAddTriplet:
    case ColorProgramOperationKind::componentSubtractTriplet:
    case ColorProgramOperationKind::componentMultiplyTriplet:
    case ColorProgramOperationKind::componentDivideTriplet:
    case ColorProgramOperationKind::scalarSplatTriplet:
    case ColorProgramOperationKind::stableRankTriplet:
    case ColorProgramOperationKind::componentSelectValueTriplet:
    case ColorProgramOperationKind::horizontalSumTriplet:
    case ColorProgramOperationKind::componentSwizzleTriplet:
    case ColorProgramOperationKind::componentMultiplyAddTriplet:
    case ColorProgramOperationKind::componentScaleAroundTriplet:
    case ColorProgramOperationKind::componentConstructTriplet:
    case ColorProgramOperationKind::clut3dTriplet:
      return true;
  }
  return false;
}

bool colorProgramTripletLocationKnown(ColorProgramTripletLocation location) {
  switch(location) {
    case ColorProgramTripletLocation::current:
    case ColorProgramTripletLocation::scratch:
      return true;
  }
  return false;
}

bool colorProgramResourceKindKnown(ColorProgramResourceKind kind) {
  switch(kind) {
    case ColorProgramResourceKind::f32Buffer:
      return true;
  }
  return false;
}

bool colorProgramInterpolationKnown(ColorProgramInterpolation interpolation) {
  switch(interpolation) {
    case ColorProgramInterpolation::linear:
    case ColorProgramInterpolation::tetrahedral:
      return true;
  }
  return false;
}

bool toneCurveKindKnown(ToneCurveKind kind) {
  switch(kind) {
    case ToneCurveKind::identity:
    case ToneCurveKind::gamma:
    case ToneCurveKind::parametric:
    case ToneCurveKind::table:
      return true;
  }
  return false;
}

std::string colorProgramIdentityInput(const ColorProgram& program) {
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::setprecision(9);
  out << "coloragent-color-program-semantic@1\n";
  out << "input_domain=" << static_cast<std::uint32_t>(program.inputDomain) << "\n";
  out << "output_domain=" << static_cast<std::uint32_t>(program.outputDomain) << "\n";
  out << "input_value_kind=" << static_cast<std::uint32_t>(program.inputValueKind) << "\n";
  out << "output_value_kind=" << static_cast<std::uint32_t>(program.outputValueKind) << "\n";
  out << "scratch_triplets=" << program.scratchTripletCount << "\n";
  for(std::size_t index = 0; index < program.parameters.size(); ++index) {
    const ColorProgramParameter& parameter = program.parameters[index];
    out << "param" << index << ":binding=" << static_cast<std::uint32_t>(parameter.bindingKind);
    if(parameter.bindingKind == ColorProgramParameterBindingKind::constant) {
      out << ":value=" << std::hexfloat << parameter.defaultValue << std::defaultfloat;
    }
    out << "\n";
  }
  for(std::size_t index = 0; index < program.resources.size(); ++index) {
    const ColorProgramResource& resource = program.resources[index];
    out << "resource" << index << "=" << static_cast<std::uint32_t>(resource.kind) << ":f32=";
    for(float value : resource.f32Values) {
      out << value << ",";
    }
    out << "\n";
  }
  for(std::size_t index = 0; index < program.operations.size(); ++index) {
    const ColorProgramOperation& op = program.operations[index];
    out << "op" << index << "=" << static_cast<std::uint32_t>(op.kind) <<
      ":domains=" << static_cast<std::uint32_t>(op.inputDomain) << ">" <<
      static_cast<std::uint32_t>(op.outputDomain) <<
      ":values=" << static_cast<std::uint32_t>(op.inputValueKind) << ">" <<
      static_cast<std::uint32_t>(op.outputValueKind) << ":source=";
    appendProgramTripletValueRef(out, op.source);
    out << ":destination=";
    appendProgramTripletValueRef(out, op.destination);
    if(transferOperationHasTableCurves(op) && op.resourceIndex < program.resources.size()) {
      out << ":resource=" << op.resourceIndex;
    }
    if(op.kind == ColorProgramOperationKind::clut3dTriplet) {
      out << ":resource=" << op.resourceIndex <<
        ":grid=" << op.clut3d.gridPoints[0] << "," << op.clut3d.gridPoints[1] << "," << op.clut3d.gridPoints[2] <<
        ":interpolation=" << static_cast<std::uint32_t>(op.clut3d.interpolation);
    }
    if(op.kind == ColorProgramOperationKind::matrix3x3) {
      out << ":matrix=";
      appendProgramMatrix(out, op.matrix);
    } else if(op.kind == ColorProgramOperationKind::transferEncodeTriplet ||
              op.kind == ColorProgramOperationKind::transferDecodeTriplet ||
              op.kind == ColorProgramOperationKind::curveSetTriplet) {
      out << ":curves=";
      for(const ToneCurveInfo& curve : op.transferCurves) {
        appendProgramCurve(out, curve);
      }
    } else if(op.kind == ColorProgramOperationKind::componentAffineTriplet ||
              op.kind == ColorProgramOperationKind::componentOffsetDivideTriplet) {
      out << ":scale=";
      appendProgramTripletRefs(out, op.componentAffine.scale);
      out << ":offset=";
      appendProgramTripletRefs(out, op.componentAffine.offset);
    } else if(op.kind == ColorProgramOperationKind::componentClampTriplet) {
      out << ":min=";
      appendProgramTripletRefs(out, op.componentClamp.minimum);
      out << ":max=";
      appendProgramTripletRefs(out, op.componentClamp.maximum);
    } else if(op.kind == ColorProgramOperationKind::componentPowerTriplet) {
      out << ":exponent=";
      appendProgramTripletRefs(out, op.componentPower.exponent);
    } else if(op.kind == ColorProgramOperationKind::componentMixTriplet) {
      out << ":target=";
      appendProgramTripletRefs(out, op.componentMix.target);
      out << ":amount=";
      appendProgramTripletRefs(out, op.componentMix.amount);
    } else if(op.kind == ColorProgramOperationKind::componentSmoothstepTriplet) {
      out << ":edge0=";
      appendProgramTripletRefs(out, op.componentSmoothstep.edge0);
      out << ":edge1=";
      appendProgramTripletRefs(out, op.componentSmoothstep.edge1);
    } else if(op.kind == ColorProgramOperationKind::componentGreaterEqualTriplet) {
      out << ":threshold=";
      appendProgramTripletRefs(out, op.componentGreaterEqual.threshold);
      out << ":predicate=" << static_cast<std::uint32_t>(op.componentGreaterEqual.predicate);
    } else if(op.kind == ColorProgramOperationKind::componentSelectTriplet) {
      out << ":false=";
      appendProgramTripletRefs(out, op.componentSelect.falseValue);
      out << ":true=";
      appendProgramTripletRefs(out, op.componentSelect.trueValue);
    } else if(op.kind == ColorProgramOperationKind::componentAddTriplet ||
              op.kind == ColorProgramOperationKind::componentSubtractTriplet ||
              op.kind == ColorProgramOperationKind::componentMultiplyTriplet ||
              op.kind == ColorProgramOperationKind::componentDivideTriplet) {
      out << ":right_kind=" << static_cast<std::uint32_t>(op.componentBinary.rightValueKind) <<
        ":right=";
      appendProgramTripletValueRef(out, op.componentBinary.right);
    } else if(op.kind == ColorProgramOperationKind::componentMultiplyAddTriplet) {
      out << ":right_kind=" << static_cast<std::uint32_t>(op.componentMultiplyAdd.rightValueKind) <<
        ":right=";
      appendProgramTripletValueRef(out, op.componentMultiplyAdd.right);
      out << ":addend_kind=" << static_cast<std::uint32_t>(op.componentMultiplyAdd.addendValueKind) <<
        ":addend=";
      appendProgramTripletValueRef(out, op.componentMultiplyAdd.addend);
    } else if(op.kind == ColorProgramOperationKind::componentScaleAroundTriplet) {
      out << ":center_kind=" << static_cast<std::uint32_t>(op.componentScaleAround.centerValueKind) <<
        ":center=";
      appendProgramTripletValueRef(out, op.componentScaleAround.center);
      out << ":factor_kind=" << static_cast<std::uint32_t>(op.componentScaleAround.factorValueKind) <<
        ":factor=";
      appendProgramTripletValueRef(out, op.componentScaleAround.factor);
    } else if(op.kind == ColorProgramOperationKind::componentConstructTriplet) {
      out << ":second_kind=" << static_cast<std::uint32_t>(op.componentConstruct.secondValueKind) <<
        ":second=";
      appendProgramTripletValueRef(out, op.componentConstruct.second);
      out << ":third_kind=" << static_cast<std::uint32_t>(op.componentConstruct.thirdValueKind) <<
        ":third=";
      appendProgramTripletValueRef(out, op.componentConstruct.third);
    } else if(op.kind == ColorProgramOperationKind::scalarSplatTriplet) {
      out << ":scalar=" << op.scalarParameter.index;
    } else if(op.kind == ColorProgramOperationKind::componentSelectValueTriplet) {
      out << ":false_value=";
      appendProgramTripletValueRef(out, op.componentSelectValue.falseValue);
      out << ":true_value=";
      appendProgramTripletValueRef(out, op.componentSelectValue.trueValue);
    } else if(op.kind == ColorProgramOperationKind::componentSwizzleTriplet) {
      out << ":components=[" << op.componentSwizzle.components[0] << "," <<
        op.componentSwizzle.components[1] << "," << op.componentSwizzle.components[2] << "]";
    }
    out << "\n";
  }
  return out.str();
}

bool parameterRefValid(const ColorProgram& program, ColorProgramParameterRef ref) {
  return ref.index < program.parameters.size();
}

bool colorProgramParameterBindingKindKnown(ColorProgramParameterBindingKind kind) {
  switch(kind) {
    case ColorProgramParameterBindingKind::runtime:
    case ColorProgramParameterBindingKind::context:
    case ColorProgramParameterBindingKind::constant:
      return true;
  }
  return false;
}

bool tripletParameterRefsValid(const ColorProgram& program, const ColorProgramTripletParameterRefs& refs) {
  return std::all_of(refs.values.begin(), refs.values.end(), [&](ColorProgramParameterRef ref) {
    return parameterRefValid(program, ref);
  });
}

bool tripletValueRefValid(const ColorProgram& program, ColorProgramTripletValueRef ref) {
  if(!colorProgramTripletLocationKnown(ref.location)) {
    return false;
  }
  switch(ref.location) {
    case ColorProgramTripletLocation::current:
      return ref.index == 0;
    case ColorProgramTripletLocation::scratch:
      return ref.index < program.scratchTripletCount;
  }
  return false;
}

bool operationIsCurrentToCurrent(const ColorProgramOperation& operation) {
  return operation.source.location == ColorProgramTripletLocation::current &&
    operation.source.index == 0 &&
    operation.destination.location == ColorProgramTripletLocation::current &&
    operation.destination.index == 0;
}

std::optional<std::size_t> clut3dElementCount(const ColorProgramClut3D& clut) {
  if(clut.gridPoints[0] < 2 || clut.gridPoints[1] < 2 || clut.gridPoints[2] < 2) {
    return std::nullopt;
  }
  std::size_t count = 3;
  for(std::uint32_t grid : clut.gridPoints) {
    if(count > std::numeric_limits<std::size_t>::max() / grid) {
      return std::nullopt;
    }
    count *= grid;
  }
  return count;
}

bool valueDescriptorMatches(
  ColorProgramValueDescriptor descriptor,
  ColorProgramValueKind kind,
  ColorProgramDomain domain
) {
  if(descriptor.kind != kind) {
    return false;
  }
  return kind != ColorProgramValueKind::colorTriplet || descriptor.domain == domain;
}

bool tripletValueRefAvailable(
  const std::vector<std::optional<ColorProgramValueDescriptor>>& scratchDescriptors,
  ColorProgramTripletValueRef ref,
  ColorProgramValueKind kind,
  ColorProgramDomain domain,
  ColorProgramValueDescriptor current
) {
  switch(ref.location) {
    case ColorProgramTripletLocation::current:
      return valueDescriptorMatches(current, kind, domain);
    case ColorProgramTripletLocation::scratch: {
      const auto scratchDescriptor = scratchDescriptors[ref.index];
      return scratchDescriptor.has_value() &&
        valueDescriptorMatches(*scratchDescriptor, kind, domain);
    }
  }
  return false;
}

ExecutionResult invalidColorProgram(std::string reason) {
  return colorProgramResult(ExecutionStatus::invalidPolicy, std::move(reason));
}

ExecutionResult colorProgramResult(ExecutionStatus status, std::string reason) {
  ExecutionResult result;
  result.status = status;
  result.reason = std::move(reason);
  return result;
}

CallableColorFragmentGenerationResult callableFragmentGenerationResult(
  CallableColorFragmentGenerationStatus status,
  std::string reason
) {
  CallableColorFragmentGenerationResult result;
  result.status = status;
  result.reason = std::move(reason);
  return result;
}

CallableColorFragmentGenerationResult callableFragmentGenerationResultFromExecution(
  const ExecutionResult& result,
  CallableColorFragmentGenerationStatus fallback
) {
  if(result.ok()) {
    return {};
  }
  CallableColorFragmentGenerationResult output;
  output.report = result.report;
  output.reason = result.reason;
  switch(result.status) {
    case ExecutionStatus::ok:
      output.status = CallableColorFragmentGenerationStatus::ok;
      break;
    case ExecutionStatus::unsupported:
      output.status = fallback;
      break;
    case ExecutionStatus::invalidPolicy:
    case ExecutionStatus::invalidBuffer:
    case ExecutionStatus::invalidProgram:
      output.status = CallableColorFragmentGenerationStatus::invalidProgram;
      break;
    case ExecutionStatus::unavailable:
    case ExecutionStatus::unsupportedTarget:
      output.status = CallableColorFragmentGenerationStatus::unsupportedTarget;
      break;
    case ExecutionStatus::unsupportedTransformTopology:
      output.status = CallableColorFragmentGenerationStatus::unsupportedTransformTopology;
      break;
    case ExecutionStatus::sourceGenerationFailure:
      output.status = CallableColorFragmentGenerationStatus::sourceGenerationFailure;
      break;
    case ExecutionStatus::compilationFailure:
      output.status = CallableColorFragmentGenerationStatus::compilationFailure;
      break;
  }
  return output;
}

std::size_t colorProgramSampleBytes(SampleStorage storage) {
  switch(storage) {
    case SampleStorage::f32:
      return sizeof(float);
    case SampleStorage::f64:
      return sizeof(double);
    case SampleStorage::u8:
    case SampleStorage::u16le:
      return 0;
  }
  return 0;
}

std::uint32_t viewWidth(const BufferView& view) {
  return view.width == 0 ? view.format.width : view.width;
}

std::uint32_t viewHeight(const BufferView& view) {
  return view.height == 0 ? view.format.height : view.height;
}

std::size_t effectivePixelStride(const BufferView& view) {
  if(view.pixelStride != 0) {
    return view.pixelStride;
  }
  return colorProgramSampleBytes(view.format.sampleStorage) * 3;
}

std::size_t effectiveRowStride(const BufferView& view) {
  if(view.rowStride != 0) {
    return view.rowStride;
  }
  return effectivePixelStride(view) * viewWidth(view);
}

bool colorProgramD50BufferViewValid(const BufferView& view, bool writable) {
  if(view.data == nullptr) {
    return false;
  }
  if(view.format.channelLayout != ChannelLayout::rgb || view.format.planar) {
    return false;
  }
  if(view.format.sampleStorage != SampleStorage::f32 &&
     view.format.sampleStorage != SampleStorage::f64) {
    return false;
  }
  if(view.format.sampleStorage == SampleStorage::f32 && view.format.bitDepth != 32) {
    return false;
  }
  if(view.format.sampleStorage == SampleStorage::f64 && view.format.bitDepth != 64) {
    return false;
  }
  const std::uint32_t width = viewWidth(view);
  const std::uint32_t height = viewHeight(view);
  if(width == 0 || height == 0) {
    return false;
  }
  const std::size_t sampleBytes = colorProgramSampleBytes(view.format.sampleStorage);
  const std::size_t pixelStride = effectivePixelStride(view);
  const std::size_t rowStride = effectiveRowStride(view);
  if(sampleBytes == 0 || pixelStride < sampleBytes * 3 || rowStride < pixelStride * width) {
    return false;
  }
  const std::size_t minimumBytes = rowStride * (height - 1) + pixelStride * (width - 1) +
    sampleBytes * 3;
  if(view.byteLength != 0 && minimumBytes > view.byteLength) {
    return false;
  }
  return writable || view.resourceKind == BufferResourceKind::cpuPointer;
}

double readD50Sample(const std::byte* data, SampleStorage storage) {
  if(storage == SampleStorage::f32) {
    float value = 0.0f;
    std::memcpy(&value, data, sizeof(value));
    return static_cast<double>(value);
  }
  double value = 0.0;
  std::memcpy(&value, data, sizeof(value));
  return value;
}

void writeD50Sample(std::byte* data, SampleStorage storage, double value) {
  if(storage == SampleStorage::f32) {
    const float narrowed = static_cast<float>(value);
    std::memcpy(data, &narrowed, sizeof(narrowed));
    return;
  }
  std::memcpy(data, &value, sizeof(value));
}

std::array<double, 3> readD50Pixel(const BufferView& view, std::uint32_t x, std::uint32_t y) {
  const auto* base = static_cast<const std::byte*>(view.data) +
    static_cast<std::size_t>(y) * effectiveRowStride(view) +
    static_cast<std::size_t>(x) * effectivePixelStride(view);
  const std::size_t sampleBytes = colorProgramSampleBytes(view.format.sampleStorage);
  return {
    readD50Sample(base, view.format.sampleStorage),
    readD50Sample(base + sampleBytes, view.format.sampleStorage),
    readD50Sample(base + sampleBytes * 2, view.format.sampleStorage)
  };
}

void writeD50Pixel(
  BufferView& view,
  std::uint32_t x,
  std::uint32_t y,
  std::array<double, 3> value
) {
  auto* base = static_cast<std::byte*>(view.data) +
    static_cast<std::size_t>(y) * effectiveRowStride(view) +
    static_cast<std::size_t>(x) * effectivePixelStride(view);
  const std::size_t sampleBytes = colorProgramSampleBytes(view.format.sampleStorage);
  writeD50Sample(base, view.format.sampleStorage, value[0]);
  writeD50Sample(base + sampleBytes, view.format.sampleStorage, value[1]);
  writeD50Sample(base + sampleBytes * 2, view.format.sampleStorage, value[2]);
}

bool tileRangeValid(
  std::uint32_t x,
  std::uint32_t y,
  std::uint32_t width,
  std::uint32_t height,
  std::uint32_t viewWidth,
  std::uint32_t viewHeight
) {
  if(width == 0 || height == 0 || x > viewWidth || y > viewHeight) {
    return false;
  }
  return width <= viewWidth - x && height <= viewHeight - y;
}

} // namespace

std::size_t operationConstantByteLength(const ColorProgramOperation& operation);
std::size_t operationConstantsByteLength(const ColorProgram& program);
ExecutionResult finalizedPhysicalProgramForProcessor(
  const ColorProcessor& processor,
  FinalizedColorProgram& output
);

ExecutionResult validateColorProgramInternal(
  const ColorProgram& program,
  std::vector<std::optional<ColorProgramValueDescriptor>>* scratchTripletDescriptors
) {
  if(program.operations.empty()) {
    return invalidColorProgram("ColorAgent ColorProgram must contain at least one operation");
  }
  if(!colorProgramDomainKnown(program.inputDomain) ||
     !colorProgramDomainKnown(program.outputDomain)) {
    return invalidColorProgram("ColorAgent ColorProgram domain is unknown");
  }
  if(!colorProgramValueKindKnown(program.inputValueKind) ||
     !colorProgramValueKindKnown(program.outputValueKind)) {
    return invalidColorProgram("ColorAgent ColorProgram value kind is unknown");
  }
  if(program.inputValueKind != ColorProgramValueKind::colorTriplet ||
     program.outputValueKind != ColorProgramValueKind::colorTriplet) {
    return invalidColorProgram("ColorAgent ColorProgram public input and output must be color triplets");
  }
  ColorProgramValueDescriptor current{ program.inputValueKind, program.inputDomain };
  for(const ColorProgramParameter& parameter : program.parameters) {
    if(!colorProgramParameterBindingKindKnown(parameter.bindingKind)) {
      return invalidColorProgram("ColorAgent ColorProgram parameter binding kind is unknown");
    }
    if(!std::isfinite(parameter.defaultValue)) {
      return invalidColorProgram("ColorAgent ColorProgram parameter default must be finite");
    }
  }
  for(const ColorProgramResource& resource : program.resources) {
    if(!colorProgramResourceKindKnown(resource.kind)) {
      return invalidColorProgram("ColorAgent ColorProgram resource kind is unknown");
    }
    for(float value : resource.f32Values) {
      if(!std::isfinite(value)) {
        return invalidColorProgram("ColorAgent ColorProgram f32 resource sample must be finite");
      }
    }
  }
  std::vector<std::optional<ColorProgramValueDescriptor>> scratchDescriptors(program.scratchTripletCount);
  for(const ColorProgramOperation& operation : program.operations) {
    if(!colorProgramOperationKindKnown(operation.kind)) {
      return invalidColorProgram("ColorAgent ColorProgram operation kind is unknown");
    }
    if(!colorProgramDomainKnown(operation.inputDomain) ||
       !colorProgramDomainKnown(operation.outputDomain)) {
      return invalidColorProgram("ColorAgent ColorProgram operation domain is unknown");
    }
    if(!colorProgramValueKindKnown(operation.inputValueKind) ||
       !colorProgramValueKindKnown(operation.outputValueKind)) {
      return invalidColorProgram("ColorAgent ColorProgram operation value kind is unknown");
    }
    if(!tripletValueRefValid(program, operation.source) ||
       !tripletValueRefValid(program, operation.destination)) {
      return invalidColorProgram("ColorAgent ColorProgram operation triplet reference is invalid");
    }
    if(!tripletValueRefAvailable(
      scratchDescriptors,
      operation.source,
      operation.inputValueKind,
      operation.inputDomain,
      current
    )) {
      return invalidColorProgram("ColorAgent ColorProgram operation source value is unavailable or has the wrong type");
    }
    if((operation.kind == ColorProgramOperationKind::matrix3x3 ||
        operation.kind == ColorProgramOperationKind::transferEncodeTriplet ||
        operation.kind == ColorProgramOperationKind::transferDecodeTriplet ||
        operation.kind == ColorProgramOperationKind::curveSetTriplet ||
        operation.kind == ColorProgramOperationKind::clut3dTriplet) &&
       (operation.inputValueKind != ColorProgramValueKind::colorTriplet ||
        operation.outputValueKind != ColorProgramValueKind::colorTriplet)) {
      return invalidColorProgram("ColorAgent color-domain operation requires color triplet values");
    }
    if(operation.kind == ColorProgramOperationKind::clut3dTriplet) {
      if(operation.resourceIndex >= program.resources.size()) {
        return invalidColorProgram("ColorAgent 3D CLUT operation resource index is invalid");
      }
      const ColorProgramResource& resource = program.resources[operation.resourceIndex];
      if(resource.kind != ColorProgramResourceKind::f32Buffer) {
        return invalidColorProgram("ColorAgent 3D CLUT operation requires an f32 buffer resource");
      }
      const std::optional<std::size_t> expectedElements = clut3dElementCount(operation.clut3d);
      if(!expectedElements) {
        return invalidColorProgram("ColorAgent 3D CLUT grid must contain at least two points per axis without overflowing");
      }
      if(resource.f32Values.size() != *expectedElements) {
        return invalidColorProgram("ColorAgent 3D CLUT resource length does not match its grid");
      }
      if(!colorProgramInterpolationKnown(operation.clut3d.interpolation)) {
        return invalidColorProgram("ColorAgent 3D CLUT interpolation is unknown");
      }
    }
    if(operation.kind == ColorProgramOperationKind::transferEncodeTriplet ||
       operation.kind == ColorProgramOperationKind::transferDecodeTriplet ||
       operation.kind == ColorProgramOperationKind::curveSetTriplet) {
      for(const ToneCurveInfo& curve : operation.transferCurves) {
        if(!toneCurveKindKnown(curve.kind)) {
          return invalidColorProgram("ColorAgent transfer curve kind is unknown");
        }
        if(!std::isfinite(curve.gamma)) {
          return invalidColorProgram("ColorAgent transfer curve gamma must be finite");
        }
        for(double parameter : curve.parameters) {
          if(!std::isfinite(parameter)) {
            return invalidColorProgram("ColorAgent transfer curve parameter must be finite");
          }
        }
        for(double sample : curve.table) {
          if(!std::isfinite(sample)) {
            return invalidColorProgram("ColorAgent transfer curve table sample must be finite");
          }
        }
      }
    }
    if(operation.kind == ColorProgramOperationKind::componentGreaterEqualTriplet &&
       operation.outputValueKind != ColorProgramValueKind::maskTriplet) {
      return invalidColorProgram("ColorAgent compare triplet must output a mask triplet");
    }
    if(operation.kind == ColorProgramOperationKind::stableRankTriplet &&
       operation.outputValueKind != ColorProgramValueKind::rankTriplet) {
      return invalidColorProgram("ColorAgent stable rank triplet must output a rank triplet");
    }
    if((operation.kind == ColorProgramOperationKind::horizontalMinTriplet ||
        operation.kind == ColorProgramOperationKind::horizontalMaxTriplet ||
        operation.kind == ColorProgramOperationKind::horizontalSumTriplet ||
        operation.kind == ColorProgramOperationKind::vectorLengthTriplet ||
        operation.kind == ColorProgramOperationKind::scalarSplatTriplet) &&
       operation.outputValueKind != ColorProgramValueKind::numericTriplet) {
      return invalidColorProgram("ColorAgent horizontal/scalar numeric primitive must output a numeric triplet");
    }
    if(operation.kind == ColorProgramOperationKind::componentAffineTriplet ||
       operation.kind == ColorProgramOperationKind::componentOffsetDivideTriplet) {
      if(!tripletParameterRefsValid(program, operation.componentAffine.scale) ||
          !tripletParameterRefsValid(program, operation.componentAffine.offset)) {
        return invalidColorProgram("ColorAgent affine triplet parameter reference is invalid");
      }
    }
    if(operation.kind == ColorProgramOperationKind::componentClampTriplet) {
      if(!tripletParameterRefsValid(program, operation.componentClamp.minimum) ||
          !tripletParameterRefsValid(program, operation.componentClamp.maximum)) {
        return invalidColorProgram("ColorAgent clamp triplet parameter reference is invalid");
      }
    }
    if(operation.kind == ColorProgramOperationKind::componentPowerTriplet) {
      if(!tripletParameterRefsValid(program, operation.componentPower.exponent)) {
        return invalidColorProgram("ColorAgent power triplet parameter reference is invalid");
      }
    }
    if(operation.kind == ColorProgramOperationKind::componentMixTriplet) {
      if(!tripletParameterRefsValid(program, operation.componentMix.target) ||
          !tripletParameterRefsValid(program, operation.componentMix.amount)) {
        return invalidColorProgram("ColorAgent mix triplet parameter reference is invalid");
      }
    }
    if(operation.kind == ColorProgramOperationKind::componentSmoothstepTriplet) {
      if(!tripletParameterRefsValid(program, operation.componentSmoothstep.edge0) ||
          !tripletParameterRefsValid(program, operation.componentSmoothstep.edge1)) {
        return invalidColorProgram("ColorAgent smoothstep triplet parameter reference is invalid");
      }
    }
    if(operation.kind == ColorProgramOperationKind::componentGreaterEqualTriplet) {
      if(!tripletParameterRefsValid(program, operation.componentGreaterEqual.threshold)) {
        return invalidColorProgram("ColorAgent compare triplet parameter reference is invalid");
      }
      if(!colorProgramComparisonPredicateKnown(operation.componentGreaterEqual.predicate)) {
        return invalidColorProgram("ColorAgent compare triplet predicate is unknown");
      }
    }
    if(operation.kind == ColorProgramOperationKind::componentSelectTriplet) {
      if(!tripletParameterRefsValid(program, operation.componentSelect.falseValue) ||
          !tripletParameterRefsValid(program, operation.componentSelect.trueValue)) {
        return invalidColorProgram("ColorAgent select triplet parameter reference is invalid");
      }
    }
    if(operation.kind == ColorProgramOperationKind::componentAddTriplet ||
       operation.kind == ColorProgramOperationKind::componentSubtractTriplet ||
       operation.kind == ColorProgramOperationKind::componentMultiplyTriplet ||
       operation.kind == ColorProgramOperationKind::componentDivideTriplet) {
      if(!colorProgramValueKindKnown(operation.componentBinary.rightValueKind)) {
        return invalidColorProgram("ColorAgent binary triplet right value kind is unknown");
      }
      if(!tripletValueRefValid(program, operation.componentBinary.right)) {
        return invalidColorProgram("ColorAgent binary triplet right reference is invalid");
      }
      if(!tripletValueRefAvailable(
        scratchDescriptors,
        operation.componentBinary.right,
        operation.componentBinary.rightValueKind,
        operation.inputDomain,
        current
      )) {
        return invalidColorProgram("ColorAgent binary triplet reads an unavailable right operand");
      }
    }
    if(operation.kind == ColorProgramOperationKind::componentMultiplyAddTriplet) {
      if(!colorProgramValueKindKnown(operation.componentMultiplyAdd.rightValueKind) ||
         !colorProgramValueKindKnown(operation.componentMultiplyAdd.addendValueKind)) {
        return invalidColorProgram("ColorAgent multiply-add triplet operand value kind is unknown");
      }
      if(!tripletValueRefValid(program, operation.componentMultiplyAdd.right) ||
         !tripletValueRefValid(program, operation.componentMultiplyAdd.addend)) {
        return invalidColorProgram("ColorAgent multiply-add triplet reference is invalid");
      }
      if(!tripletValueRefAvailable(
          scratchDescriptors,
          operation.componentMultiplyAdd.right,
          operation.componentMultiplyAdd.rightValueKind,
          operation.inputDomain,
          current
        ) ||
         !tripletValueRefAvailable(
          scratchDescriptors,
          operation.componentMultiplyAdd.addend,
          operation.componentMultiplyAdd.addendValueKind,
          operation.inputDomain,
          current
        )) {
        return invalidColorProgram("ColorAgent multiply-add triplet reads an unavailable operand");
      }
    }
    if(operation.kind == ColorProgramOperationKind::componentScaleAroundTriplet) {
      if(!colorProgramValueKindKnown(operation.componentScaleAround.centerValueKind) ||
         !colorProgramValueKindKnown(operation.componentScaleAround.factorValueKind)) {
        return invalidColorProgram("ColorAgent scale-around triplet operand value kind is unknown");
      }
      if(!tripletValueRefValid(program, operation.componentScaleAround.center) ||
         !tripletValueRefValid(program, operation.componentScaleAround.factor)) {
        return invalidColorProgram("ColorAgent scale-around triplet reference is invalid");
      }
      if(!tripletValueRefAvailable(
          scratchDescriptors,
          operation.componentScaleAround.center,
          operation.componentScaleAround.centerValueKind,
          operation.inputDomain,
          current
        ) ||
         !tripletValueRefAvailable(
          scratchDescriptors,
          operation.componentScaleAround.factor,
          operation.componentScaleAround.factorValueKind,
          operation.inputDomain,
          current
        )) {
        return invalidColorProgram("ColorAgent scale-around triplet reads an unavailable operand");
      }
    }
    if(operation.kind == ColorProgramOperationKind::componentConstructTriplet) {
      if(!colorProgramValueKindKnown(operation.componentConstruct.secondValueKind) ||
         !colorProgramValueKindKnown(operation.componentConstruct.thirdValueKind)) {
        return invalidColorProgram("ColorAgent construct triplet operand value kind is unknown");
      }
      if(!tripletValueRefValid(program, operation.componentConstruct.second) ||
         !tripletValueRefValid(program, operation.componentConstruct.third)) {
        return invalidColorProgram("ColorAgent construct triplet reference is invalid");
      }
      if(!tripletValueRefAvailable(
          scratchDescriptors,
          operation.componentConstruct.second,
          operation.componentConstruct.secondValueKind,
          operation.inputDomain,
          current
        ) ||
         !tripletValueRefAvailable(
          scratchDescriptors,
          operation.componentConstruct.third,
          operation.componentConstruct.thirdValueKind,
          operation.inputDomain,
          current
        )) {
        return invalidColorProgram("ColorAgent construct triplet reads an unavailable operand");
      }
    }
    if(operation.kind == ColorProgramOperationKind::scalarSplatTriplet) {
      if(!parameterRefValid(program, operation.scalarParameter)) {
        return invalidColorProgram("ColorAgent scalar splat parameter reference is invalid");
      }
    }
    if(operation.kind == ColorProgramOperationKind::componentSelectValueTriplet) {
      if(operation.inputValueKind != ColorProgramValueKind::maskTriplet) {
        return invalidColorProgram("ColorAgent value-select triplet source must be a mask triplet");
      }
      if(!tripletValueRefValid(program, operation.componentSelectValue.falseValue) ||
         !tripletValueRefValid(program, operation.componentSelectValue.trueValue)) {
        return invalidColorProgram("ColorAgent value-select triplet branch reference is invalid");
      }
      if(!tripletValueRefAvailable(
          scratchDescriptors,
          operation.componentSelectValue.falseValue,
          operation.outputValueKind,
          operation.outputDomain,
          current
        ) ||
         !tripletValueRefAvailable(
          scratchDescriptors,
          operation.componentSelectValue.trueValue,
          operation.outputValueKind,
          operation.outputDomain,
          current
        )) {
        return invalidColorProgram("ColorAgent value-select triplet reads an unavailable branch operand");
      }
    }
    if(operation.kind == ColorProgramOperationKind::componentSwizzleTriplet) {
      if(operation.componentSwizzle.components[0] > 2 ||
         operation.componentSwizzle.components[1] > 2 ||
         operation.componentSwizzle.components[2] > 2) {
        return invalidColorProgram("ColorAgent swizzle triplet component index is invalid");
      }
    }
    if(operation.destination.location == ColorProgramTripletLocation::current) {
      current = { operation.outputValueKind, operation.outputDomain };
    } else {
      scratchDescriptors[operation.destination.index] = {
        operation.outputValueKind,
        operation.outputDomain
      };
    }
  }
  if(!valueDescriptorMatches(current, program.outputValueKind, program.outputDomain)) {
    return invalidColorProgram("ColorAgent ColorProgram output domain does not match operation chain");
  }
  if(scratchTripletDescriptors != nullptr) {
    *scratchTripletDescriptors = std::move(scratchDescriptors);
  }
  if(!program.identity.empty()) {
    const std::string input = colorProgramIdentityInput(program);
    const std::string actual = digest::blake3PrefixedBase58b12("clp", bytesOfText(input));
    if(actual != program.identity) {
      return invalidColorProgram("ColorAgent ColorProgram identity does not match program payload");
    }
  }
  return {};
}

ExecutionResult validateColorProgram(const ColorProgram& program) {
  return validateColorProgramInternal(program, nullptr);
}

ExecutionResult finalizeColorProgram(ColorProgram& program) {
  FinalizedColorProgram finalized;
  const ExecutionResult finalization =
    finalizeColorProgram(static_cast<const ColorProgram&>(program), finalized);
  if(!finalization.ok()) {
    return finalization;
  }
  program = finalized.program;
  return {};
}

ExecutionResult finalizeColorProgram(
  const ColorProgram& program,
  FinalizedColorProgram& output
) {
  ColorProgram finalizedProgram = program;
  const ExecutionResult tableCountStatus = normalizeTransferTableEntryCounts(finalizedProgram);
  if(!tableCountStatus.ok()) {
    output = {};
    return tableCountStatus;
  }
  finalizedProgram.identityInput = colorProgramIdentityInput(finalizedProgram);
  finalizedProgram.identity =
    digest::blake3PrefixedBase58b12("clp", bytesOfText(finalizedProgram.identityInput));
  std::vector<std::optional<ColorProgramValueDescriptor>> scratchTripletDescriptors;
  const ExecutionResult validation =
    validateColorProgramInternal(finalizedProgram, &scratchTripletDescriptors);
  if(!validation.ok()) {
    output = {};
    return validation;
  }

  output = {};
  output.program = std::move(finalizedProgram);
  output.identity = output.program.identity;
  output.identityInput = output.program.identityInput;
  output.scratchTripletDescriptors = std::move(scratchTripletDescriptors);
  output.operationConstantByteOffsets.reserve(output.program.operations.size());
  std::size_t operationOffset = 0;
  for(const ColorProgramOperation& operation : output.program.operations) {
    output.operationConstantByteOffsets.push_back(operationOffset);
    operationOffset += operationConstantByteLength(operation);
  }
  output.operationConstantsByteLength = operationOffset;
  output.parameterBufferByteLength = output.program.parameters.size() * sizeof(float);
  output.parameterBufferPhysicalByteLength =
    std::max(output.parameterBufferByteLength, sizeof(float));
  return {};
}

ColorProgramInfo colorProgramInfo(const ColorProgram& program) {
  return {
    program.identity,
    program.label,
    program.inputDomain,
    program.outputDomain,
    program.inputValueKind,
    program.outputValueKind,
    program.operations.size(),
    program.parameters.size(),
    program.resources.size()
  };
}

std::optional<ColorProgramOperationInfo> colorProgramOperationInfo(
  const ColorProgram& program,
  std::size_t index
) {
  if(index >= program.operations.size()) {
    return std::nullopt;
  }
  const ColorProgramOperation& operation = program.operations[index];
  return ColorProgramOperationInfo{
    operation.kind,
    operation.label,
    operation.inputDomain,
    operation.outputDomain,
    operation.inputValueKind,
    operation.outputValueKind
  };
}

std::optional<ColorProgramParameterInfo> colorProgramParameterInfo(
  const ColorProgram& program,
  std::size_t index
) {
  if(index >= program.parameters.size()) {
    return std::nullopt;
  }
  return ColorProgramParameterInfo{
    program.parameters[index].name,
    program.parameters[index].defaultValue,
    program.parameters[index].bindingKind
  };
}

ParameterBlock defaultParameterBlock(const ColorProgram& program) {
  ParameterBlock block;
  block.values.reserve(program.parameters.size());
  for(const ColorProgramParameter& parameter : program.parameters) {
    block.values.push_back(parameter.defaultValue);
  }
  return block;
}

ExecutionResult validateParameterSnapshot(
  const FinalizedColorProgram& program,
  const ParameterSnapshot& snapshot
) {
  if(snapshot.values.size() != program.program.parameters.size()) {
    return invalidColorProgram("ColorAgent ParameterSnapshot does not match ColorProgram parameter layout");
  }
  for(double value : snapshot.values) {
    if(!std::isfinite(value)) {
      return invalidColorProgram("ColorAgent ParameterSnapshot contains a non-finite parameter");
    }
  }
  return {};
}

ExecutionResult validateFinalizedColorProgramEnvelope(const FinalizedColorProgram& program) {
  if(program.identity.empty() || program.identityInput.empty() || program.program.identity.empty()) {
    return invalidColorProgram("ColorAgent FinalizedColorProgram is empty");
  }
  if(program.identity != program.program.identity ||
     program.identityInput != program.program.identityInput) {
    return invalidColorProgram("ColorAgent FinalizedColorProgram identity envelope is inconsistent");
  }
  if(program.scratchTripletDescriptors.size() != program.program.scratchTripletCount) {
    return invalidColorProgram("ColorAgent FinalizedColorProgram scratch layout is inconsistent");
  }
  if(program.operationConstantByteOffsets.size() != program.program.operations.size()) {
    return invalidColorProgram("ColorAgent FinalizedColorProgram operation layout is inconsistent");
  }
  std::size_t operationOffset = 0;
  for(std::size_t index = 0; index < program.program.operations.size(); ++index) {
    if(program.operationConstantByteOffsets[index] != operationOffset) {
      return invalidColorProgram("ColorAgent FinalizedColorProgram operation offset is inconsistent");
    }
    operationOffset += operationConstantByteLength(program.program.operations[index]);
  }
  if(operationOffset != program.operationConstantsByteLength) {
    return invalidColorProgram("ColorAgent FinalizedColorProgram operation byte length is inconsistent");
  }
  if(program.parameterBufferByteLength != program.program.parameters.size() * sizeof(float) ||
     program.parameterBufferPhysicalByteLength != std::max(program.parameterBufferByteLength, sizeof(float))) {
    return invalidColorProgram("ColorAgent FinalizedColorProgram parameter layout is inconsistent");
  }
  return {};
}

ExecutionResult setParameterValue(
  ParameterBlock& block,
  const ColorProgram& program,
  std::uint32_t parameterIndex,
  double value
) {
  if(parameterIndex >= program.parameters.size() || parameterIndex >= block.values.size()) {
    return invalidColorProgram("ColorAgent ColorProgram parameter index is out of range");
  }
  if(!std::isfinite(value)) {
    return invalidColorProgram("ColorAgent ColorProgram parameter value must be finite");
  }
  block.values[parameterIndex] = value;
  return {};
}

ParameterSnapshot captureParameterSnapshot(
  const ColorProgram& program,
  const ParameterBlock& block
) {
  ParameterSnapshot snapshot;
  snapshot.values = block.values;
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::setprecision(17);
  out << "coloragent-parameter-snapshot@0\n";
  out << "program=" << program.identity << "\n";
  for(std::size_t index = 0; index < snapshot.values.size(); ++index) {
    out << "param" << index << "=" << snapshot.values[index] << "\n";
  }
  const std::string input = out.str();
  snapshot.identity = digest::blake3PrefixedBase58b12("cps", bytesOfText(input));
  return snapshot;
}

double snapshotParameter(const ParameterSnapshot& snapshot, ColorProgramParameterRef ref) {
  return ref.index < snapshot.values.size() ? snapshot.values[ref.index] : 0.0;
}

std::array<double, 3> snapshotTriplet(
  const ParameterSnapshot& snapshot,
  const ColorProgramTripletParameterRefs& refs
) {
  return {
    snapshotParameter(snapshot, refs.values[0]),
    snapshotParameter(snapshot, refs.values[1]),
    snapshotParameter(snapshot, refs.values[2])
  };
}

std::array<double, 3> readProgramTriplet(
  const std::array<double, 3>& current,
  std::span<const std::array<double, 3>> scratch,
  ColorProgramTripletValueRef ref
) {
  switch(ref.location) {
    case ColorProgramTripletLocation::current:
      return current;
    case ColorProgramTripletLocation::scratch:
      return scratch[ref.index];
  }
  return current;
}

void writeProgramTriplet(
  std::array<double, 3>& current,
  std::span<std::array<double, 3>> scratch,
  ColorProgramTripletValueRef ref,
  std::array<double, 3> value
) {
  switch(ref.location) {
    case ColorProgramTripletLocation::current:
      current = value;
      return;
    case ColorProgramTripletLocation::scratch:
      scratch[ref.index] = value;
      return;
  }
}

ColorProgramExecutionResult executeColorProgramD50LinearXyzCore(
  const ColorProgram& program,
  const ParameterSnapshot& snapshot,
  D50LinearXyz input,
  std::span<std::array<double, 3>> scratch,
  bool validateProgramAndSnapshot
) {
  if(validateProgramAndSnapshot) {
    const ExecutionResult validation = validateColorProgram(program);
    if(!validation.ok()) {
      return { validation.status, {}, validation.reason };
    }
    if(snapshot.values.size() != program.parameters.size()) {
      return { ExecutionStatus::invalidPolicy, {}, "ColorAgent ParameterSnapshot does not match ColorProgram parameter layout" };
    }
    for(double value : snapshot.values) {
      if(!std::isfinite(value)) {
        return { ExecutionStatus::invalidPolicy, {}, "ColorAgent ParameterSnapshot contains a non-finite parameter" };
      }
    }
  }
  if(!std::isfinite(input.x) || !std::isfinite(input.y) || !std::isfinite(input.z)) {
    return { ExecutionStatus::invalidBuffer, {}, "ColorAgent ColorProgram input sample must be finite" };
  }

  std::array<double, 3> current{ input.x, input.y, input.z };
  for(const ColorProgramOperation& operation : program.operations) {
    std::array<double, 3> value = readProgramTriplet(current, scratch, operation.source);
    switch(operation.kind) {
      case ColorProgramOperationKind::matrix3x3:
        value = multiplyProgramMatrix(operation.matrix, value);
        break;
      case ColorProgramOperationKind::transferEncodeTriplet:
        value = {
          evaluateProgramTransferEncode(value[0], operation.transferCurves[0]),
          evaluateProgramTransferEncode(value[1], operation.transferCurves[1]),
          evaluateProgramTransferEncode(value[2], operation.transferCurves[2])
        };
        break;
      case ColorProgramOperationKind::transferDecodeTriplet:
      case ColorProgramOperationKind::curveSetTriplet:
        value = {
          evaluateProgramTransferDecode(value[0], operation.transferCurves[0]),
          evaluateProgramTransferDecode(value[1], operation.transferCurves[1]),
          evaluateProgramTransferDecode(value[2], operation.transferCurves[2])
        };
        break;
      case ColorProgramOperationKind::clut3dTriplet:
        if(operation.resourceIndex >= program.resources.size()) {
          return { ExecutionStatus::invalidPolicy, {}, "ColorAgent 3D CLUT operation resource index is invalid" };
        }
        value = evaluateClut3d(
          operation.clut3d,
          program.resources[operation.resourceIndex].f32Values,
          value
        );
        break;
      case ColorProgramOperationKind::componentAffineTriplet: {
        const std::array<double, 3> scale = snapshotTriplet(snapshot, operation.componentAffine.scale);
        const std::array<double, 3> offset = snapshotTriplet(snapshot, operation.componentAffine.offset);
        value = {
          value[0] * scale[0] + offset[0],
          value[1] * scale[1] + offset[1],
          value[2] * scale[2] + offset[2]
        };
        break;
      }
      case ColorProgramOperationKind::componentOffsetDivideTriplet: {
        const std::array<double, 3> divisor = snapshotTriplet(snapshot, operation.componentAffine.scale);
        const std::array<double, 3> offset = snapshotTriplet(snapshot, operation.componentAffine.offset);
        if(divisor[0] == 0.0 || divisor[1] == 0.0 || divisor[2] == 0.0) {
          return { ExecutionStatus::invalidPolicy, {}, "ColorAgent offset/divide triplet divisor must be non-zero" };
        }
        value = {
          (value[0] + offset[0]) / divisor[0],
          (value[1] + offset[1]) / divisor[1],
          (value[2] + offset[2]) / divisor[2]
        };
        break;
      }
      case ColorProgramOperationKind::componentClampTriplet: {
        const std::array<double, 3> minimum = snapshotTriplet(snapshot, operation.componentClamp.minimum);
        const std::array<double, 3> maximum = snapshotTriplet(snapshot, operation.componentClamp.maximum);
        if(minimum[0] > maximum[0] || minimum[1] > maximum[1] || minimum[2] > maximum[2]) {
          return { ExecutionStatus::invalidPolicy, {}, "ColorAgent clamp triplet minimum exceeds maximum" };
        }
        value = {
          dclamp(value[0], minimum[0], maximum[0]),
          dclamp(value[1], minimum[1], maximum[1]),
          dclamp(value[2], minimum[2], maximum[2])
        };
        break;
      }
      case ColorProgramOperationKind::componentPowerTriplet: {
        const std::array<double, 3> exponent = snapshotTriplet(snapshot, operation.componentPower.exponent);
        if(value[0] < 0.0 || value[1] < 0.0 || value[2] < 0.0) {
          return { ExecutionStatus::invalidBuffer, {}, "ColorAgent power triplet input must be non-negative" };
        }
        value = {
          std::pow(value[0], exponent[0]),
          std::pow(value[1], exponent[1]),
          std::pow(value[2], exponent[2])
        };
        break;
      }
      case ColorProgramOperationKind::componentMixTriplet: {
        const std::array<double, 3> target = snapshotTriplet(snapshot, operation.componentMix.target);
        const std::array<double, 3> amount = snapshotTriplet(snapshot, operation.componentMix.amount);
        value = {
          value[0] * (1.0 - amount[0]) + target[0] * amount[0],
          value[1] * (1.0 - amount[1]) + target[1] * amount[1],
          value[2] * (1.0 - amount[2]) + target[2] * amount[2]
        };
        break;
      }
      case ColorProgramOperationKind::componentSmoothstepTriplet: {
        const std::array<double, 3> edge0 = snapshotTriplet(snapshot, operation.componentSmoothstep.edge0);
        const std::array<double, 3> edge1 = snapshotTriplet(snapshot, operation.componentSmoothstep.edge1);
        if(edge0[0] >= edge1[0] || edge0[1] >= edge1[1] || edge0[2] >= edge1[2]) {
          return { ExecutionStatus::invalidPolicy, {}, "ColorAgent smoothstep triplet edge0 must be less than edge1" };
        }
        value = {
          dsmoothstep(edge0[0], edge1[0], value[0]),
          dsmoothstep(edge0[1], edge1[1], value[1]),
          dsmoothstep(edge0[2], edge1[2], value[2])
        };
        break;
      }
      case ColorProgramOperationKind::componentGreaterEqualTriplet: {
        const std::array<double, 3> threshold = snapshotTriplet(snapshot, operation.componentGreaterEqual.threshold);
        value = {
          compareValue(value[0], threshold[0], operation.componentGreaterEqual.predicate) ? 1.0 : 0.0,
          compareValue(value[1], threshold[1], operation.componentGreaterEqual.predicate) ? 1.0 : 0.0,
          compareValue(value[2], threshold[2], operation.componentGreaterEqual.predicate) ? 1.0 : 0.0
        };
        break;
      }
      case ColorProgramOperationKind::componentSelectTriplet: {
        const std::array<double, 3> falseValue = snapshotTriplet(snapshot, operation.componentSelect.falseValue);
        const std::array<double, 3> trueValue = snapshotTriplet(snapshot, operation.componentSelect.trueValue);
        value = {
          value[0] >= 0.5 ? trueValue[0] : falseValue[0],
          value[1] >= 0.5 ? trueValue[1] : falseValue[1],
          value[2] >= 0.5 ? trueValue[2] : falseValue[2]
        };
        break;
      }
      case ColorProgramOperationKind::componentAddTriplet: {
        const std::array<double, 3> right =
          readProgramTriplet(current, scratch, operation.componentBinary.right);
        value = {
          value[0] + right[0],
          value[1] + right[1],
          value[2] + right[2]
        };
        break;
      }
      case ColorProgramOperationKind::componentSubtractTriplet: {
        const std::array<double, 3> right =
          readProgramTriplet(current, scratch, operation.componentBinary.right);
        value = {
          value[0] - right[0],
          value[1] - right[1],
          value[2] - right[2]
        };
        break;
      }
      case ColorProgramOperationKind::componentMultiplyTriplet: {
        const std::array<double, 3> right =
          readProgramTriplet(current, scratch, operation.componentBinary.right);
        value = {
          value[0] * right[0],
          value[1] * right[1],
          value[2] * right[2]
        };
        break;
      }
      case ColorProgramOperationKind::componentDivideTriplet: {
        const std::array<double, 3> right =
          readProgramTriplet(current, scratch, operation.componentBinary.right);
        if(right[0] == 0.0 || right[1] == 0.0 || right[2] == 0.0) {
          return { ExecutionStatus::invalidPolicy, {}, "ColorAgent divide triplet right operand must be non-zero" };
        }
        value = {
          value[0] / right[0],
          value[1] / right[1],
          value[2] / right[2]
        };
        break;
      }
      case ColorProgramOperationKind::componentMultiplyAddTriplet: {
        const std::array<double, 3> right =
          readProgramTriplet(current, scratch, operation.componentMultiplyAdd.right);
        const std::array<double, 3> addend =
          readProgramTriplet(current, scratch, operation.componentMultiplyAdd.addend);
        value = {
          value[0] * right[0] + addend[0],
          value[1] * right[1] + addend[1],
          value[2] * right[2] + addend[2]
        };
        break;
      }
      case ColorProgramOperationKind::componentScaleAroundTriplet: {
        const std::array<double, 3> center =
          readProgramTriplet(current, scratch, operation.componentScaleAround.center);
        const std::array<double, 3> factor =
          readProgramTriplet(current, scratch, operation.componentScaleAround.factor);
        value = {
          center[0] + (value[0] - center[0]) * factor[0],
          center[1] + (value[1] - center[1]) * factor[1],
          center[2] + (value[2] - center[2]) * factor[2]
        };
        break;
      }
      case ColorProgramOperationKind::componentConstructTriplet: {
        const std::array<double, 3> second =
          readProgramTriplet(current, scratch, operation.componentConstruct.second);
        const std::array<double, 3> third =
          readProgramTriplet(current, scratch, operation.componentConstruct.third);
        value = { value[0], second[0], third[0] };
        break;
      }
      case ColorProgramOperationKind::scalarSplatTriplet: {
        const double scalar = snapshotParameter(snapshot, operation.scalarParameter);
        value = { scalar, scalar, scalar };
        break;
      }
      case ColorProgramOperationKind::componentSelectValueTriplet: {
        const std::array<double, 3> falseValue =
          readProgramTriplet(current, scratch, operation.componentSelectValue.falseValue);
        const std::array<double, 3> trueValue =
          readProgramTriplet(current, scratch, operation.componentSelectValue.trueValue);
        value = {
          value[0] >= 0.5 ? trueValue[0] : falseValue[0],
          value[1] >= 0.5 ? trueValue[1] : falseValue[1],
          value[2] >= 0.5 ? trueValue[2] : falseValue[2]
        };
        break;
      }
      case ColorProgramOperationKind::componentAbsTriplet:
        value = { std::abs(value[0]), std::abs(value[1]), std::abs(value[2]) };
        break;
      case ColorProgramOperationKind::componentSqrtTriplet:
        if(value[0] < 0.0 || value[1] < 0.0 || value[2] < 0.0) {
          return { ExecutionStatus::invalidBuffer, {}, "ColorAgent sqrt triplet input must be non-negative" };
        }
        value = { std::sqrt(value[0]), std::sqrt(value[1]), std::sqrt(value[2]) };
        break;
      case ColorProgramOperationKind::componentExpTriplet:
        value = { std::exp(value[0]), std::exp(value[1]), std::exp(value[2]) };
        break;
      case ColorProgramOperationKind::horizontalMinTriplet: {
        const double minimum = std::min({ value[0], value[1], value[2] });
        value = { minimum, minimum, minimum };
        break;
      }
      case ColorProgramOperationKind::horizontalMaxTriplet: {
        const double maximum = std::max({ value[0], value[1], value[2] });
        value = { maximum, maximum, maximum };
        break;
      }
      case ColorProgramOperationKind::horizontalSumTriplet: {
        const double sum = value[0] + value[1] + value[2];
        value = { sum, sum, sum };
        break;
      }
      case ColorProgramOperationKind::vectorLengthTriplet: {
        const double length = std::sqrt(
          value[0] * value[0] +
          value[1] * value[1] +
          value[2] * value[2]
        );
        value = { length, length, length };
        break;
      }
      case ColorProgramOperationKind::stableRankTriplet:
        value = stableRankTriplet(value);
        break;
      case ColorProgramOperationKind::componentSwizzleTriplet:
        value = {
          value[operation.componentSwizzle.components[0]],
          value[operation.componentSwizzle.components[1]],
          value[operation.componentSwizzle.components[2]]
        };
        break;
      default:
        return { ExecutionStatus::invalidPolicy, {}, "ColorAgent ColorProgram operation kind is unknown" };
    }
    if(!std::isfinite(value[0]) || !std::isfinite(value[1]) || !std::isfinite(value[2])) {
      return { ExecutionStatus::invalidBuffer, {}, "ColorAgent ColorProgram operation produced a non-finite sample" };
    }
    writeProgramTriplet(current, scratch, operation.destination, value);
  }
  return {
    ExecutionStatus::ok,
    {
      current[0],
      current[1],
      current[2]
    },
    {}
  };
}

struct ResolvedColorProgramOperation {
  ColorProgramOperation operation;
  const std::vector<float>* resourceF32 = nullptr;
  std::array<double, 3> first{};
  std::array<double, 3> second{};
  double scalar = 0.0;
  std::array<float, 3> firstF32{};
  std::array<float, 3> secondF32{};
  std::array<float, 9> matrixF32{};
  float scalarF32 = 0.0f;
};

struct ConstantTripletF32 {
  bool known = false;
  std::array<float, 3> value{};
};

struct ResolvedColorProgramOperationPlan {
  std::vector<ColorProgramTripletValueRef> dependencies;
  ConstantTripletF32 outputConstant;
};

void appendDependency(
  std::vector<ColorProgramTripletValueRef>& dependencies,
  ColorProgramTripletValueRef ref
) {
  dependencies.push_back(ref);
}

void appendSelectedDependency(
  std::vector<ColorProgramTripletValueRef>& dependencies,
  ColorProgramTripletValueRef ref,
  bool& currentAdded,
  std::vector<bool>& scratchAdded
) {
  if(ref.location == ColorProgramTripletLocation::current) {
    if(!currentAdded) {
      dependencies.push_back(ref);
      currentAdded = true;
    }
    return;
  }
  if(ref.index < scratchAdded.size() && !scratchAdded[ref.index]) {
    dependencies.push_back(ref);
    scratchAdded[ref.index] = true;
  }
}

ConstantTripletF32 readConstantTripletF32(
  ColorProgramTripletValueRef ref,
  const ConstantTripletF32& current,
  std::span<const ConstantTripletF32> scratch
) {
  if(ref.location == ColorProgramTripletLocation::current) {
    return current;
  }
  if(ref.index >= scratch.size()) {
    return {};
  }
  return scratch[ref.index];
}

void writeConstantTripletF32(
  ColorProgramTripletValueRef ref,
  ConstantTripletF32 value,
  ConstantTripletF32& current,
  std::span<ConstantTripletF32> scratch
) {
  if(ref.location == ColorProgramTripletLocation::current) {
    current = value;
    return;
  }
  if(ref.index < scratch.size()) {
    scratch[ref.index] = value;
  }
}

bool compareValueF32(float left, float right, ColorProgramComparisonPredicate predicate) {
  switch(predicate) {
    case ColorProgramComparisonPredicate::greaterEqual: return left >= right;
    case ColorProgramComparisonPredicate::greaterThan: return left > right;
    case ColorProgramComparisonPredicate::lessEqual: return left <= right;
    case ColorProgramComparisonPredicate::lessThan: return left < right;
  }
  return false;
}

ConstantTripletF32 evaluateConstantTripletF32(
  const ResolvedColorProgramOperation& resolved,
  const ConstantTripletF32& source,
  const ConstantTripletF32& right = {},
  const ConstantTripletF32& extra = {}
) {
  const ColorProgramOperation& operation = resolved.operation;
  ConstantTripletF32 output;
  if(operation.kind == ColorProgramOperationKind::scalarSplatTriplet) {
    output.known = true;
    output.value = { resolved.scalarF32, resolved.scalarF32, resolved.scalarF32 };
    return output;
  }
  if(!source.known) {
    return output;
  }
  const auto& value = source.value;
  output.known = true;
  switch(operation.kind) {
    case ColorProgramOperationKind::matrix3x3:
      output.value = {
        resolved.matrixF32[0] * value[0] + resolved.matrixF32[1] * value[1] + resolved.matrixF32[2] * value[2],
        resolved.matrixF32[3] * value[0] + resolved.matrixF32[4] * value[1] + resolved.matrixF32[5] * value[2],
        resolved.matrixF32[6] * value[0] + resolved.matrixF32[7] * value[1] + resolved.matrixF32[8] * value[2]
      };
      break;
    case ColorProgramOperationKind::componentAffineTriplet:
      output.value = {
        value[0] * resolved.firstF32[0] + resolved.secondF32[0],
        value[1] * resolved.firstF32[1] + resolved.secondF32[1],
        value[2] * resolved.firstF32[2] + resolved.secondF32[2]
      };
      break;
    case ColorProgramOperationKind::componentOffsetDivideTriplet:
      output.value = {
        (value[0] + resolved.secondF32[0]) / resolved.firstF32[0],
        (value[1] + resolved.secondF32[1]) / resolved.firstF32[1],
        (value[2] + resolved.secondF32[2]) / resolved.firstF32[2]
      };
      break;
    case ColorProgramOperationKind::componentClampTriplet:
      output.value = {
        fclamp(value[0], resolved.firstF32[0], resolved.secondF32[0]),
        fclamp(value[1], resolved.firstF32[1], resolved.secondF32[1]),
        fclamp(value[2], resolved.firstF32[2], resolved.secondF32[2])
      };
      break;
    case ColorProgramOperationKind::componentPowerTriplet:
      if(value[0] < 0.0f || value[1] < 0.0f || value[2] < 0.0f) return {};
      output.value = {
        std::pow(value[0], resolved.firstF32[0]),
        std::pow(value[1], resolved.firstF32[1]),
        std::pow(value[2], resolved.firstF32[2])
      };
      break;
    case ColorProgramOperationKind::componentMixTriplet:
      output.value = {
        value[0] * (1.0f - resolved.secondF32[0]) + resolved.firstF32[0] * resolved.secondF32[0],
        value[1] * (1.0f - resolved.secondF32[1]) + resolved.firstF32[1] * resolved.secondF32[1],
        value[2] * (1.0f - resolved.secondF32[2]) + resolved.firstF32[2] * resolved.secondF32[2]
      };
      break;
    case ColorProgramOperationKind::componentSmoothstepTriplet:
      output.value = {
        fsmoothstep(resolved.firstF32[0], resolved.secondF32[0], value[0]),
        fsmoothstep(resolved.firstF32[1], resolved.secondF32[1], value[1]),
        fsmoothstep(resolved.firstF32[2], resolved.secondF32[2], value[2])
      };
      break;
    case ColorProgramOperationKind::componentGreaterEqualTriplet:
      output.value = {
        compareValueF32(value[0], resolved.firstF32[0], operation.componentGreaterEqual.predicate) ? 1.0f : 0.0f,
        compareValueF32(value[1], resolved.firstF32[1], operation.componentGreaterEqual.predicate) ? 1.0f : 0.0f,
        compareValueF32(value[2], resolved.firstF32[2], operation.componentGreaterEqual.predicate) ? 1.0f : 0.0f
      };
      break;
    case ColorProgramOperationKind::componentSelectTriplet:
      output.value = {
        value[0] >= 0.5f ? resolved.secondF32[0] : resolved.firstF32[0],
        value[1] >= 0.5f ? resolved.secondF32[1] : resolved.firstF32[1],
        value[2] >= 0.5f ? resolved.secondF32[2] : resolved.firstF32[2]
      };
      break;
    case ColorProgramOperationKind::componentAddTriplet:
    case ColorProgramOperationKind::componentSubtractTriplet:
    case ColorProgramOperationKind::componentMultiplyTriplet:
    case ColorProgramOperationKind::componentDivideTriplet:
      if(!right.known) return {};
      if(operation.kind == ColorProgramOperationKind::componentAddTriplet) {
        output.value = { value[0] + right.value[0], value[1] + right.value[1], value[2] + right.value[2] };
      } else if(operation.kind == ColorProgramOperationKind::componentSubtractTriplet) {
        output.value = { value[0] - right.value[0], value[1] - right.value[1], value[2] - right.value[2] };
      } else if(operation.kind == ColorProgramOperationKind::componentMultiplyTriplet) {
        output.value = { value[0] * right.value[0], value[1] * right.value[1], value[2] * right.value[2] };
      } else {
        if(right.value[0] == 0.0f || right.value[1] == 0.0f || right.value[2] == 0.0f) return {};
        output.value = { value[0] / right.value[0], value[1] / right.value[1], value[2] / right.value[2] };
      }
      break;
    case ColorProgramOperationKind::componentMultiplyAddTriplet:
      if(!right.known || !extra.known) return {};
      output.value = {
        value[0] * right.value[0] + extra.value[0],
        value[1] * right.value[1] + extra.value[1],
        value[2] * right.value[2] + extra.value[2]
      };
      break;
    case ColorProgramOperationKind::componentConstructTriplet:
      if(!right.known || !extra.known) return {};
      output.value = { value[0], right.value[0], extra.value[0] };
      break;
    case ColorProgramOperationKind::componentSelectValueTriplet:
      if(!right.known || !extra.known) return {};
      output.value = {
        value[0] >= 0.5f ? extra.value[0] : right.value[0],
        value[1] >= 0.5f ? extra.value[1] : right.value[1],
        value[2] >= 0.5f ? extra.value[2] : right.value[2]
      };
      break;
    case ColorProgramOperationKind::componentAbsTriplet:
      output.value = { std::abs(value[0]), std::abs(value[1]), std::abs(value[2]) };
      break;
    case ColorProgramOperationKind::componentSqrtTriplet:
      if(value[0] < 0.0f || value[1] < 0.0f || value[2] < 0.0f) return {};
      output.value = { std::sqrt(value[0]), std::sqrt(value[1]), std::sqrt(value[2]) };
      break;
    case ColorProgramOperationKind::horizontalMinTriplet: {
      const float v = std::min(std::min(value[0], value[1]), value[2]);
      output.value = { v, v, v };
      break;
    }
    case ColorProgramOperationKind::horizontalMaxTriplet: {
      const float v = std::max(std::max(value[0], value[1]), value[2]);
      output.value = { v, v, v };
      break;
    }
    case ColorProgramOperationKind::horizontalSumTriplet: {
      const float v = value[0] + value[1] + value[2];
      output.value = { v, v, v };
      break;
    }
    case ColorProgramOperationKind::vectorLengthTriplet: {
      const float v = std::sqrt(value[0] * value[0] + value[1] * value[1] + value[2] * value[2]);
      output.value = { v, v, v };
      break;
    }
    case ColorProgramOperationKind::stableRankTriplet:
      output.value = stableRankTripletF32(value[0], value[1], value[2]);
      break;
    case ColorProgramOperationKind::componentSwizzleTriplet:
      output.value = {
        value[operation.componentSwizzle.components[0]],
        value[operation.componentSwizzle.components[1]],
        value[operation.componentSwizzle.components[2]]
      };
      break;
    default:
      output.known = false;
      break;
  }
  return output;
}

void computeResolvedColorProgramOperationPlans(
  const ColorProgram& program,
  std::span<const ResolvedColorProgramOperation> operations,
  std::vector<ResolvedColorProgramOperationPlan>& plans
) {
  plans.clear();
  plans.reserve(operations.size());
  ConstantTripletF32 current;
  std::vector<ConstantTripletF32> scratch(program.scratchTripletCount);
  for(const ResolvedColorProgramOperation& resolved : operations) {
    const ColorProgramOperation& operation = resolved.operation;
    ResolvedColorProgramOperationPlan plan;
    if(operation.kind != ColorProgramOperationKind::scalarSplatTriplet) {
      appendDependency(plan.dependencies, operation.source);
    }
    const ConstantTripletF32 source = readConstantTripletF32(operation.source, current, scratch);
    ConstantTripletF32 right;
    ConstantTripletF32 extra;
    switch(operation.kind) {
      case ColorProgramOperationKind::componentAddTriplet:
      case ColorProgramOperationKind::componentSubtractTriplet:
      case ColorProgramOperationKind::componentMultiplyTriplet:
      case ColorProgramOperationKind::componentDivideTriplet:
        appendDependency(plan.dependencies, operation.componentBinary.right);
        right = readConstantTripletF32(operation.componentBinary.right, current, scratch);
        break;
      case ColorProgramOperationKind::componentMultiplyAddTriplet:
        appendDependency(plan.dependencies, operation.componentMultiplyAdd.right);
        appendDependency(plan.dependencies, operation.componentMultiplyAdd.addend);
        right = readConstantTripletF32(operation.componentMultiplyAdd.right, current, scratch);
        extra = readConstantTripletF32(operation.componentMultiplyAdd.addend, current, scratch);
        break;
      case ColorProgramOperationKind::componentScaleAroundTriplet:
        appendDependency(plan.dependencies, operation.componentScaleAround.center);
        appendDependency(plan.dependencies, operation.componentScaleAround.factor);
        break;
      case ColorProgramOperationKind::componentConstructTriplet:
        appendDependency(plan.dependencies, operation.componentConstruct.second);
        appendDependency(plan.dependencies, operation.componentConstruct.third);
        right = readConstantTripletF32(operation.componentConstruct.second, current, scratch);
        extra = readConstantTripletF32(operation.componentConstruct.third, current, scratch);
        break;
      case ColorProgramOperationKind::componentSelectValueTriplet:
        right = readConstantTripletF32(operation.componentSelectValue.falseValue, current, scratch);
        extra = readConstantTripletF32(operation.componentSelectValue.trueValue, current, scratch);
        if(source.known) {
          bool currentAdded = false;
          std::vector<bool> scratchAdded(program.scratchTripletCount);
          for(float mask : source.value) {
            appendSelectedDependency(
              plan.dependencies,
              mask >= 0.5f
                ? operation.componentSelectValue.trueValue
                : operation.componentSelectValue.falseValue,
              currentAdded,
              scratchAdded
            );
          }
        } else {
          appendDependency(plan.dependencies, operation.componentSelectValue.falseValue);
          appendDependency(plan.dependencies, operation.componentSelectValue.trueValue);
        }
        break;
      default:
        break;
    }
    plan.outputConstant = evaluateConstantTripletF32(resolved, source, right, extra);
    writeConstantTripletF32(operation.destination, plan.outputConstant, current, scratch);
    plans.push_back(std::move(plan));
  }
}

void pruneResolvedColorProgramOperations(
  const ColorProgram& program,
  std::span<const ResolvedColorProgramOperation> operations,
  std::span<const ResolvedColorProgramOperationPlan> plans,
  std::vector<ResolvedColorProgramOperation>& output,
  std::vector<ConstantTripletF32>& constantScratchOutput
) {
  std::vector<bool> keep(operations.size(), false);
  std::vector<bool> liveScratch(program.scratchTripletCount, false);
  constantScratchOutput.assign(program.scratchTripletCount, {});
  bool liveCurrent = true;

  for(std::size_t reverseIndex = operations.size(); reverseIndex > 0; --reverseIndex) {
    const std::size_t index = reverseIndex - 1;
    const ColorProgramOperation& operation = operations[index].operation;
    const ColorProgramTripletValueRef destination = operation.destination;
    const bool liveDestination = destination.location == ColorProgramTripletLocation::current
      ? liveCurrent
      : (destination.index < liveScratch.size() && liveScratch[destination.index]);
    if(!liveDestination) {
      continue;
    }
    if(destination.location == ColorProgramTripletLocation::current) {
      keep[index] = true;
      liveCurrent = false;
    } else if(destination.index < liveScratch.size()) {
      if(plans[index].outputConstant.known) {
        constantScratchOutput[destination.index] = plans[index].outputConstant;
        liveScratch[destination.index] = false;
        continue;
      }
      keep[index] = true;
      liveScratch[destination.index] = false;
    }
    if(!plans[index].outputConstant.known) {
      for(ColorProgramTripletValueRef dependency : plans[index].dependencies) {
        if(dependency.location == ColorProgramTripletLocation::current) {
          liveCurrent = true;
        } else if(dependency.index < liveScratch.size()) {
          liveScratch[dependency.index] = true;
        }
      }
    }
  }

  output.clear();
  output.reserve(operations.size());
  for(std::size_t index = 0; index < operations.size(); ++index) {
    if(keep[index]) {
      output.push_back(operations[index]);
    }
  }
}

ExecutionResult resolveColorProgramOperationParameters(
  const ColorProgram& program,
  const ParameterSnapshot& snapshot,
  std::vector<ResolvedColorProgramOperation>& output
) {
  output.clear();
  output.reserve(program.operations.size());
  for(const ColorProgramOperation& operation : program.operations) {
    ResolvedColorProgramOperation resolved;
    resolved.operation = operation;
    if(operation.resourceIndex < program.resources.size()) {
      resolved.resourceF32 = &program.resources[operation.resourceIndex].f32Values;
    }
    switch(operation.kind) {
      case ColorProgramOperationKind::componentAffineTriplet:
        resolved.first = snapshotTriplet(snapshot, operation.componentAffine.scale);
        resolved.second = snapshotTriplet(snapshot, operation.componentAffine.offset);
        break;
      case ColorProgramOperationKind::componentOffsetDivideTriplet:
        resolved.first = snapshotTriplet(snapshot, operation.componentAffine.scale);
        resolved.second = snapshotTriplet(snapshot, operation.componentAffine.offset);
        if(resolved.first[0] == 0.0 || resolved.first[1] == 0.0 || resolved.first[2] == 0.0) {
          return invalidColorProgram("ColorAgent offset/divide triplet divisor must be non-zero");
        }
        break;
      case ColorProgramOperationKind::componentClampTriplet:
        resolved.first = snapshotTriplet(snapshot, operation.componentClamp.minimum);
        resolved.second = snapshotTriplet(snapshot, operation.componentClamp.maximum);
        if(resolved.first[0] > resolved.second[0] ||
           resolved.first[1] > resolved.second[1] ||
           resolved.first[2] > resolved.second[2]) {
          return invalidColorProgram("ColorAgent clamp triplet minimum exceeds maximum");
        }
        break;
      case ColorProgramOperationKind::componentPowerTriplet:
        resolved.first = snapshotTriplet(snapshot, operation.componentPower.exponent);
        break;
      case ColorProgramOperationKind::componentMixTriplet:
        resolved.first = snapshotTriplet(snapshot, operation.componentMix.target);
        resolved.second = snapshotTriplet(snapshot, operation.componentMix.amount);
        break;
      case ColorProgramOperationKind::componentSmoothstepTriplet:
        resolved.first = snapshotTriplet(snapshot, operation.componentSmoothstep.edge0);
        resolved.second = snapshotTriplet(snapshot, operation.componentSmoothstep.edge1);
        if(resolved.first[0] >= resolved.second[0] ||
           resolved.first[1] >= resolved.second[1] ||
           resolved.first[2] >= resolved.second[2]) {
          return invalidColorProgram("ColorAgent smoothstep triplet edge0 must be less than edge1");
        }
        break;
      case ColorProgramOperationKind::componentGreaterEqualTriplet:
        resolved.first = snapshotTriplet(snapshot, operation.componentGreaterEqual.threshold);
        break;
      case ColorProgramOperationKind::componentSelectTriplet:
        resolved.first = snapshotTriplet(snapshot, operation.componentSelect.falseValue);
        resolved.second = snapshotTriplet(snapshot, operation.componentSelect.trueValue);
        break;
      case ColorProgramOperationKind::scalarSplatTriplet:
        resolved.scalar = snapshotParameter(snapshot, operation.scalarParameter);
        break;
      default:
        break;
    }
    for(std::size_t index = 0; index < resolved.first.size(); ++index) {
      resolved.firstF32[index] = static_cast<float>(resolved.first[index]);
      resolved.secondF32[index] = static_cast<float>(resolved.second[index]);
    }
    for(std::size_t index = 0; index < resolved.matrixF32.size(); ++index) {
      resolved.matrixF32[index] = static_cast<float>(operation.matrix.values[index]);
    }
    resolved.scalarF32 = static_cast<float>(resolved.scalar);
    output.push_back(std::move(resolved));
  }
  return {};
}

ColorProgramExecutionResult executeResolvedColorProgramD50LinearXyzCore(
  std::span<const ResolvedColorProgramOperation> operations,
  D50LinearXyz input,
  std::span<std::array<double, 3>> scratch
) {
  if(!std::isfinite(input.x) || !std::isfinite(input.y) || !std::isfinite(input.z)) {
    return { ExecutionStatus::invalidBuffer, {}, "ColorAgent ColorProgram input sample must be finite" };
  }

  std::array<double, 3> current{ input.x, input.y, input.z };
  for(const ResolvedColorProgramOperation& resolved : operations) {
    const ColorProgramOperation& operation = resolved.operation;
    std::array<double, 3> value = readProgramTriplet(current, scratch, operation.source);
    switch(operation.kind) {
      case ColorProgramOperationKind::matrix3x3:
        value = multiplyProgramMatrix(operation.matrix, value);
        break;
      case ColorProgramOperationKind::transferEncodeTriplet:
        value = {
          evaluateProgramTransferEncode(value[0], operation.transferCurves[0]),
          evaluateProgramTransferEncode(value[1], operation.transferCurves[1]),
          evaluateProgramTransferEncode(value[2], operation.transferCurves[2])
        };
        break;
      case ColorProgramOperationKind::transferDecodeTriplet:
      case ColorProgramOperationKind::curveSetTriplet:
        value = {
          evaluateProgramTransferDecode(value[0], operation.transferCurves[0]),
          evaluateProgramTransferDecode(value[1], operation.transferCurves[1]),
          evaluateProgramTransferDecode(value[2], operation.transferCurves[2])
        };
        break;
      case ColorProgramOperationKind::clut3dTriplet:
        if(resolved.resourceF32 == nullptr) {
          return { ExecutionStatus::invalidPolicy, {}, "ColorAgent 3D CLUT operation resource is unavailable" };
        }
        value = evaluateClut3d(operation.clut3d, *resolved.resourceF32, value);
        break;
      case ColorProgramOperationKind::componentAffineTriplet:
        value = {
          value[0] * resolved.first[0] + resolved.second[0],
          value[1] * resolved.first[1] + resolved.second[1],
          value[2] * resolved.first[2] + resolved.second[2]
        };
        break;
      case ColorProgramOperationKind::componentOffsetDivideTriplet:
        value = {
          (value[0] + resolved.second[0]) / resolved.first[0],
          (value[1] + resolved.second[1]) / resolved.first[1],
          (value[2] + resolved.second[2]) / resolved.first[2]
        };
        break;
      case ColorProgramOperationKind::componentClampTriplet:
        value = {
          dclamp(value[0], resolved.first[0], resolved.second[0]),
          dclamp(value[1], resolved.first[1], resolved.second[1]),
          dclamp(value[2], resolved.first[2], resolved.second[2])
        };
        break;
      case ColorProgramOperationKind::componentPowerTriplet:
        if(value[0] < 0.0 || value[1] < 0.0 || value[2] < 0.0) {
          return { ExecutionStatus::invalidBuffer, {}, "ColorAgent power triplet input must be non-negative" };
        }
        value = {
          std::pow(value[0], resolved.first[0]),
          std::pow(value[1], resolved.first[1]),
          std::pow(value[2], resolved.first[2])
        };
        break;
      case ColorProgramOperationKind::componentMixTriplet:
        value = {
          value[0] * (1.0 - resolved.second[0]) + resolved.first[0] * resolved.second[0],
          value[1] * (1.0 - resolved.second[1]) + resolved.first[1] * resolved.second[1],
          value[2] * (1.0 - resolved.second[2]) + resolved.first[2] * resolved.second[2]
        };
        break;
      case ColorProgramOperationKind::componentSmoothstepTriplet:
        value = {
          dsmoothstep(resolved.first[0], resolved.second[0], value[0]),
          dsmoothstep(resolved.first[1], resolved.second[1], value[1]),
          dsmoothstep(resolved.first[2], resolved.second[2], value[2])
        };
        break;
      case ColorProgramOperationKind::componentGreaterEqualTriplet:
        value = {
          compareValue(value[0], resolved.first[0], operation.componentGreaterEqual.predicate) ? 1.0 : 0.0,
          compareValue(value[1], resolved.first[1], operation.componentGreaterEqual.predicate) ? 1.0 : 0.0,
          compareValue(value[2], resolved.first[2], operation.componentGreaterEqual.predicate) ? 1.0 : 0.0
        };
        break;
      case ColorProgramOperationKind::componentSelectTriplet:
        value = {
          value[0] >= 0.5 ? resolved.second[0] : resolved.first[0],
          value[1] >= 0.5 ? resolved.second[1] : resolved.first[1],
          value[2] >= 0.5 ? resolved.second[2] : resolved.first[2]
        };
        break;
      case ColorProgramOperationKind::componentAddTriplet: {
        const std::array<double, 3> right =
          readProgramTriplet(current, scratch, operation.componentBinary.right);
        value = { value[0] + right[0], value[1] + right[1], value[2] + right[2] };
        break;
      }
      case ColorProgramOperationKind::componentSubtractTriplet: {
        const std::array<double, 3> right =
          readProgramTriplet(current, scratch, operation.componentBinary.right);
        value = { value[0] - right[0], value[1] - right[1], value[2] - right[2] };
        break;
      }
      case ColorProgramOperationKind::componentMultiplyTriplet: {
        const std::array<double, 3> right =
          readProgramTriplet(current, scratch, operation.componentBinary.right);
        value = { value[0] * right[0], value[1] * right[1], value[2] * right[2] };
        break;
      }
      case ColorProgramOperationKind::componentDivideTriplet: {
        const std::array<double, 3> right =
          readProgramTriplet(current, scratch, operation.componentBinary.right);
        if(right[0] == 0.0 || right[1] == 0.0 || right[2] == 0.0) {
          return { ExecutionStatus::invalidPolicy, {}, "ColorAgent divide triplet right operand must be non-zero" };
        }
        value = { value[0] / right[0], value[1] / right[1], value[2] / right[2] };
        break;
      }
      case ColorProgramOperationKind::componentMultiplyAddTriplet: {
        const std::array<double, 3> right =
          readProgramTriplet(current, scratch, operation.componentMultiplyAdd.right);
        const std::array<double, 3> addend =
          readProgramTriplet(current, scratch, operation.componentMultiplyAdd.addend);
        value = {
          value[0] * right[0] + addend[0],
          value[1] * right[1] + addend[1],
          value[2] * right[2] + addend[2]
        };
        break;
      }
      case ColorProgramOperationKind::componentScaleAroundTriplet: {
        const std::array<double, 3> center =
          readProgramTriplet(current, scratch, operation.componentScaleAround.center);
        const std::array<double, 3> factor =
          readProgramTriplet(current, scratch, operation.componentScaleAround.factor);
        value = {
          center[0] + (value[0] - center[0]) * factor[0],
          center[1] + (value[1] - center[1]) * factor[1],
          center[2] + (value[2] - center[2]) * factor[2]
        };
        break;
      }
      case ColorProgramOperationKind::componentConstructTriplet: {
        const std::array<double, 3> second =
          readProgramTriplet(current, scratch, operation.componentConstruct.second);
        const std::array<double, 3> third =
          readProgramTriplet(current, scratch, operation.componentConstruct.third);
        value = { value[0], second[0], third[0] };
        break;
      }
      case ColorProgramOperationKind::scalarSplatTriplet:
        value = { resolved.scalar, resolved.scalar, resolved.scalar };
        break;
      case ColorProgramOperationKind::componentSelectValueTriplet: {
        const std::array<double, 3> falseValue =
          readProgramTriplet(current, scratch, operation.componentSelectValue.falseValue);
        const std::array<double, 3> trueValue =
          readProgramTriplet(current, scratch, operation.componentSelectValue.trueValue);
        value = {
          value[0] >= 0.5 ? trueValue[0] : falseValue[0],
          value[1] >= 0.5 ? trueValue[1] : falseValue[1],
          value[2] >= 0.5 ? trueValue[2] : falseValue[2]
        };
        break;
      }
      case ColorProgramOperationKind::componentAbsTriplet:
        value = { std::abs(value[0]), std::abs(value[1]), std::abs(value[2]) };
        break;
      case ColorProgramOperationKind::componentSqrtTriplet:
        if(value[0] < 0.0 || value[1] < 0.0 || value[2] < 0.0) {
          return { ExecutionStatus::invalidBuffer, {}, "ColorAgent sqrt triplet input must be non-negative" };
        }
        value = { std::sqrt(value[0]), std::sqrt(value[1]), std::sqrt(value[2]) };
        break;
      case ColorProgramOperationKind::componentExpTriplet:
        value = { std::exp(value[0]), std::exp(value[1]), std::exp(value[2]) };
        break;
      case ColorProgramOperationKind::horizontalMinTriplet: {
        const double minimum = std::min({ value[0], value[1], value[2] });
        value = { minimum, minimum, minimum };
        break;
      }
      case ColorProgramOperationKind::horizontalMaxTriplet: {
        const double maximum = std::max({ value[0], value[1], value[2] });
        value = { maximum, maximum, maximum };
        break;
      }
      case ColorProgramOperationKind::horizontalSumTriplet: {
        const double sum = value[0] + value[1] + value[2];
        value = { sum, sum, sum };
        break;
      }
      case ColorProgramOperationKind::vectorLengthTriplet: {
        const double length = std::sqrt(
          value[0] * value[0] +
          value[1] * value[1] +
          value[2] * value[2]
        );
        value = { length, length, length };
        break;
      }
      case ColorProgramOperationKind::stableRankTriplet:
        value = stableRankTriplet(value);
        break;
      case ColorProgramOperationKind::componentSwizzleTriplet:
        value = {
          value[operation.componentSwizzle.components[0]],
          value[operation.componentSwizzle.components[1]],
          value[operation.componentSwizzle.components[2]]
        };
        break;
      default:
        return { ExecutionStatus::invalidPolicy, {}, "ColorAgent ColorProgram operation kind is unknown" };
    }
    if(!std::isfinite(value[0]) || !std::isfinite(value[1]) || !std::isfinite(value[2])) {
      return { ExecutionStatus::invalidBuffer, {}, "ColorAgent ColorProgram operation produced a non-finite sample" };
    }
    writeProgramTriplet(current, scratch, operation.destination, value);
  }
  return { ExecutionStatus::ok, { current[0], current[1], current[2] }, {} };
}

float* f32TripletPointer(
  float* current,
  float* scratch,
  std::size_t chunkCapacity,
  ColorProgramTripletValueRef ref,
  std::size_t pixel
) {
  if(ref.location == ColorProgramTripletLocation::current) {
    return current + pixel * 3;
  }
  return scratch + (static_cast<std::size_t>(ref.index) * chunkCapacity + pixel) * 3;
}

const float* f32TripletPointer(
  const float* current,
  const float* scratch,
  std::size_t chunkCapacity,
  ColorProgramTripletValueRef ref,
  std::size_t pixel
) {
  if(ref.location == ColorProgramTripletLocation::current) {
    return current + pixel * 3;
  }
  return scratch + (static_cast<std::size_t>(ref.index) * chunkCapacity + pixel) * 3;
}

float* f32TripletBase(
  float* current,
  float* scratch,
  std::size_t chunkCapacity,
  ColorProgramTripletValueRef ref
) {
  if(ref.location == ColorProgramTripletLocation::current) {
    return current;
  }
  return scratch + static_cast<std::size_t>(ref.index) * chunkCapacity * 3;
}

const float* f32TripletBase(
  const float* current,
  const float* scratch,
  std::size_t chunkCapacity,
  ColorProgramTripletValueRef ref
) {
  if(ref.location == ColorProgramTripletLocation::current) {
    return current;
  }
  return scratch + static_cast<std::size_t>(ref.index) * chunkCapacity * 3;
}

bool f32PackedColorProgramView(const BufferView& view) {
  return view.format.sampleStorage == SampleStorage::f32 &&
    view.format.bitDepth == 32 &&
    effectivePixelStride(view) == sizeof(float) * 3;
}

ExecutionResult executeResolvedColorProgramF32Tile(
  const FinalizedColorProgram& program,
  std::span<const ResolvedColorProgramOperation> operations,
  std::span<const ConstantTripletF32> constantScratch,
  const BufferView& source,
  BufferView& destination,
  ColorProgramTile tile,
  const ExecutionPolicy& policy
) {
  constexpr std::size_t chunkCapacity = 8192;
  std::vector<float> current(chunkCapacity * 3);
  std::vector<float> scratch(
    std::max<std::size_t>(program.program.scratchTripletCount, 1) * chunkCapacity * 3
  );
  std::vector<std::pair<std::size_t, std::array<float, 3>>> constantScratchValues;
  constantScratchValues.reserve(constantScratch.size());
  for(std::size_t index = 0; index < constantScratch.size(); ++index) {
    if(constantScratch[index].known) {
      constantScratchValues.push_back({ index, constantScratch[index].value });
    }
  }
  const std::size_t sourceRowStride = effectiveRowStride(source);
  const std::size_t destinationRowStride = effectiveRowStride(destination);
  const auto* sourceBase = static_cast<const std::byte*>(source.data);
  auto* destinationBase = static_cast<std::byte*>(destination.data);
  const std::size_t packedRowStride = static_cast<std::size_t>(tile.width) * sizeof(float) * 3;
  const bool sourceContiguous =
    tile.sourceX == 0 &&
    tile.width == viewWidth(source) &&
    sourceRowStride == packedRowStride;
  const bool destinationContiguous =
    tile.destinationX == 0 &&
    tile.width == viewWidth(destination) &&
    destinationRowStride == packedRowStride;
  const auto* sourceContiguousBase = reinterpret_cast<const float*>(
    sourceBase + static_cast<std::size_t>(tile.sourceY) * sourceRowStride
  );
  auto* destinationContiguousBase = reinterpret_cast<float*>(
    destinationBase + static_cast<std::size_t>(tile.destinationY) * destinationRowStride
  );
  const std::uint64_t totalPixels =
    static_cast<std::uint64_t>(tile.width) * static_cast<std::uint64_t>(tile.height);
  std::uint64_t processed = 0;

  while(processed < totalPixels) {
    const std::size_t chunkPixels = static_cast<std::size_t>(
      std::min<std::uint64_t>(chunkCapacity, totalPixels - processed)
    );
    if(sourceContiguous) {
      std::memcpy(
        current.data(),
        sourceContiguousBase + static_cast<std::size_t>(processed) * 3,
        chunkPixels * 3 * sizeof(float)
      );
    } else {
      for(std::size_t index = 0; index < chunkPixels; ++index) {
        const std::uint64_t linear = processed + index;
        const std::uint32_t x = tile.sourceX + static_cast<std::uint32_t>(linear % tile.width);
        const std::uint32_t y = tile.sourceY + static_cast<std::uint32_t>(linear / tile.width);
        const auto* pixel = reinterpret_cast<const float*>(
          sourceBase + static_cast<std::size_t>(y) * sourceRowStride +
          static_cast<std::size_t>(x) * sizeof(float) * 3
        );
        current[index * 3] = pixel[0];
        current[index * 3 + 1] = pixel[1];
        current[index * 3 + 2] = pixel[2];
      }
    }
    for(const auto& [scratchIndex, value] : constantScratchValues) {
      float* base = scratch.data() + scratchIndex * chunkCapacity * 3;
      for(std::size_t index = 0; index < chunkPixels; ++index) {
        float* dst = base + index * 3;
        dst[0] = value[0];
        dst[1] = value[1];
        dst[2] = value[2];
      }
    }

    for(const ResolvedColorProgramOperation& resolved : operations) {
      const ColorProgramOperation& operation = resolved.operation;
      switch(operation.kind) {
        case ColorProgramOperationKind::matrix3x3: {
          const float* srcBase = f32TripletBase(current.data(), scratch.data(), chunkCapacity, operation.source);
          float* dstBase = f32TripletBase(current.data(), scratch.data(), chunkCapacity, operation.destination);
          for(std::size_t index = 0; index < chunkPixels; ++index) {
            const float* src = srcBase + index * 3;
            float* dst = dstBase + index * 3;
            const float x = src[0];
            const float y = src[1];
            const float z = src[2];
            dst[0] = resolved.matrixF32[0] * x + resolved.matrixF32[1] * y + resolved.matrixF32[2] * z;
            dst[1] = resolved.matrixF32[3] * x + resolved.matrixF32[4] * y + resolved.matrixF32[5] * z;
            dst[2] = resolved.matrixF32[6] * x + resolved.matrixF32[7] * y + resolved.matrixF32[8] * z;
          }
          break;
        }
        case ColorProgramOperationKind::clut3dTriplet: {
          if(resolved.resourceF32 == nullptr) {
            return invalidColorProgram("ColorAgent 3D CLUT operation resource is unavailable");
          }
          const float* srcBase = f32TripletBase(current.data(), scratch.data(), chunkCapacity, operation.source);
          float* dstBase = f32TripletBase(current.data(), scratch.data(), chunkCapacity, operation.destination);
          for(std::size_t index = 0; index < chunkPixels; ++index) {
            const float* src = srcBase + index * 3;
            float* dst = dstBase + index * 3;
            const std::array<double, 3> value = evaluateClut3d(
              operation.clut3d,
              *resolved.resourceF32,
              { src[0], src[1], src[2] }
            );
            dst[0] = static_cast<float>(value[0]);
            dst[1] = static_cast<float>(value[1]);
            dst[2] = static_cast<float>(value[2]);
          }
          break;
        }
        case ColorProgramOperationKind::componentAffineTriplet: {
          const float* srcBase = f32TripletBase(current.data(), scratch.data(), chunkCapacity, operation.source);
          float* dstBase = f32TripletBase(current.data(), scratch.data(), chunkCapacity, operation.destination);
          for(std::size_t index = 0; index < chunkPixels; ++index) {
            const float* src = srcBase + index * 3;
            float* dst = dstBase + index * 3;
            dst[0] = src[0] * resolved.firstF32[0] + resolved.secondF32[0];
            dst[1] = src[1] * resolved.firstF32[1] + resolved.secondF32[1];
            dst[2] = src[2] * resolved.firstF32[2] + resolved.secondF32[2];
          }
          break;
        }
        case ColorProgramOperationKind::componentOffsetDivideTriplet: {
          const float* srcBase = f32TripletBase(current.data(), scratch.data(), chunkCapacity, operation.source);
          float* dstBase = f32TripletBase(current.data(), scratch.data(), chunkCapacity, operation.destination);
          for(std::size_t index = 0; index < chunkPixels; ++index) {
            const float* src = srcBase + index * 3;
            float* dst = dstBase + index * 3;
            dst[0] = (src[0] + resolved.secondF32[0]) / resolved.firstF32[0];
            dst[1] = (src[1] + resolved.secondF32[1]) / resolved.firstF32[1];
            dst[2] = (src[2] + resolved.secondF32[2]) / resolved.firstF32[2];
          }
          break;
        }
        case ColorProgramOperationKind::componentClampTriplet: {
          const float* srcBase = f32TripletBase(current.data(), scratch.data(), chunkCapacity, operation.source);
          float* dstBase = f32TripletBase(current.data(), scratch.data(), chunkCapacity, operation.destination);
          for(std::size_t index = 0; index < chunkPixels; ++index) {
            const float* src = srcBase + index * 3;
            float* dst = dstBase + index * 3;
            dst[0] = fclamp(src[0], resolved.firstF32[0], resolved.secondF32[0]);
            dst[1] = fclamp(src[1], resolved.firstF32[1], resolved.secondF32[1]);
            dst[2] = fclamp(src[2], resolved.firstF32[2], resolved.secondF32[2]);
          }
          break;
        }
        case ColorProgramOperationKind::componentPowerTriplet: {
          const float* srcBase = f32TripletBase(current.data(), scratch.data(), chunkCapacity, operation.source);
          float* dstBase = f32TripletBase(current.data(), scratch.data(), chunkCapacity, operation.destination);
          for(std::size_t index = 0; index < chunkPixels; ++index) {
            const float* src = srcBase + index * 3;
            if(src[0] < 0.0f || src[1] < 0.0f || src[2] < 0.0f) {
              return invalidColorProgram("ColorAgent power triplet input must be non-negative");
            }
            float* dst = dstBase + index * 3;
            dst[0] = std::pow(src[0], resolved.firstF32[0]);
            dst[1] = std::pow(src[1], resolved.firstF32[1]);
            dst[2] = std::pow(src[2], resolved.firstF32[2]);
          }
          break;
        }
        case ColorProgramOperationKind::componentMixTriplet: {
          const float* srcBase = f32TripletBase(current.data(), scratch.data(), chunkCapacity, operation.source);
          float* dstBase = f32TripletBase(current.data(), scratch.data(), chunkCapacity, operation.destination);
          for(std::size_t index = 0; index < chunkPixels; ++index) {
            const float* src = srcBase + index * 3;
            float* dst = dstBase + index * 3;
            dst[0] = src[0] * (1.0f - resolved.secondF32[0]) + resolved.firstF32[0] * resolved.secondF32[0];
            dst[1] = src[1] * (1.0f - resolved.secondF32[1]) + resolved.firstF32[1] * resolved.secondF32[1];
            dst[2] = src[2] * (1.0f - resolved.secondF32[2]) + resolved.firstF32[2] * resolved.secondF32[2];
          }
          break;
        }
        case ColorProgramOperationKind::componentSmoothstepTriplet: {
          const float* srcBase = f32TripletBase(current.data(), scratch.data(), chunkCapacity, operation.source);
          float* dstBase = f32TripletBase(current.data(), scratch.data(), chunkCapacity, operation.destination);
          for(std::size_t index = 0; index < chunkPixels; ++index) {
            const float* src = srcBase + index * 3;
            float* dst = dstBase + index * 3;
            dst[0] = fsmoothstep(resolved.firstF32[0], resolved.secondF32[0], src[0]);
            dst[1] = fsmoothstep(resolved.firstF32[1], resolved.secondF32[1], src[1]);
            dst[2] = fsmoothstep(resolved.firstF32[2], resolved.secondF32[2], src[2]);
          }
          break;
        }
        case ColorProgramOperationKind::componentGreaterEqualTriplet: {
          const float* srcBase = f32TripletBase(current.data(), scratch.data(), chunkCapacity, operation.source);
          float* dstBase = f32TripletBase(current.data(), scratch.data(), chunkCapacity, operation.destination);
          for(std::size_t index = 0; index < chunkPixels; ++index) {
            const float* src = srcBase + index * 3;
            float* dst = dstBase + index * 3;
            dst[0] = compareValue(src[0], resolved.firstF32[0], operation.componentGreaterEqual.predicate) ? 1.0f : 0.0f;
            dst[1] = compareValue(src[1], resolved.firstF32[1], operation.componentGreaterEqual.predicate) ? 1.0f : 0.0f;
            dst[2] = compareValue(src[2], resolved.firstF32[2], operation.componentGreaterEqual.predicate) ? 1.0f : 0.0f;
          }
          break;
        }
        case ColorProgramOperationKind::componentSelectTriplet: {
          const float* srcBase = f32TripletBase(current.data(), scratch.data(), chunkCapacity, operation.source);
          float* dstBase = f32TripletBase(current.data(), scratch.data(), chunkCapacity, operation.destination);
          for(std::size_t index = 0; index < chunkPixels; ++index) {
            const float* src = srcBase + index * 3;
            float* dst = dstBase + index * 3;
            dst[0] = src[0] >= 0.5f ? resolved.secondF32[0] : resolved.firstF32[0];
            dst[1] = src[1] >= 0.5f ? resolved.secondF32[1] : resolved.firstF32[1];
            dst[2] = src[2] >= 0.5f ? resolved.secondF32[2] : resolved.firstF32[2];
          }
          break;
        }
        case ColorProgramOperationKind::componentAddTriplet:
        case ColorProgramOperationKind::componentSubtractTriplet:
        case ColorProgramOperationKind::componentMultiplyTriplet:
        case ColorProgramOperationKind::componentDivideTriplet:
        {
          const float* lhsBase = f32TripletBase(current.data(), scratch.data(), chunkCapacity, operation.source);
          const float* rhsBase = f32TripletBase(
            current.data(),
            scratch.data(),
            chunkCapacity,
            operation.componentBinary.right
          );
          float* dstBase = f32TripletBase(current.data(), scratch.data(), chunkCapacity, operation.destination);
          for(std::size_t index = 0; index < chunkPixels; ++index) {
            const float* lhs = lhsBase + index * 3;
            const float* rhs = rhsBase + index * 3;
            float* dst = dstBase + index * 3;
            if(operation.kind == ColorProgramOperationKind::componentAddTriplet) {
              dst[0] = lhs[0] + rhs[0]; dst[1] = lhs[1] + rhs[1]; dst[2] = lhs[2] + rhs[2];
            } else if(operation.kind == ColorProgramOperationKind::componentSubtractTriplet) {
              dst[0] = lhs[0] - rhs[0]; dst[1] = lhs[1] - rhs[1]; dst[2] = lhs[2] - rhs[2];
            } else if(operation.kind == ColorProgramOperationKind::componentMultiplyTriplet) {
              dst[0] = lhs[0] * rhs[0]; dst[1] = lhs[1] * rhs[1]; dst[2] = lhs[2] * rhs[2];
            } else {
              if(rhs[0] == 0.0f || rhs[1] == 0.0f || rhs[2] == 0.0f) {
                return invalidColorProgram("ColorAgent divide triplet right operand must be non-zero");
              }
              dst[0] = lhs[0] / rhs[0]; dst[1] = lhs[1] / rhs[1]; dst[2] = lhs[2] / rhs[2];
            }
          }
          break;
        }
        case ColorProgramOperationKind::componentMultiplyAddTriplet: {
          const float* lhsBase = f32TripletBase(current.data(), scratch.data(), chunkCapacity, operation.source);
          const float* rhsBase = f32TripletBase(
            current.data(),
            scratch.data(),
            chunkCapacity,
            operation.componentMultiplyAdd.right
          );
          const float* addendBase = f32TripletBase(
            current.data(),
            scratch.data(),
            chunkCapacity,
            operation.componentMultiplyAdd.addend
          );
          float* dstBase = f32TripletBase(current.data(), scratch.data(), chunkCapacity, operation.destination);
          for(std::size_t index = 0; index < chunkPixels; ++index) {
            const float* lhs = lhsBase + index * 3;
            const float* rhs = rhsBase + index * 3;
            const float* addend = addendBase + index * 3;
            float* dst = dstBase + index * 3;
            dst[0] = lhs[0] * rhs[0] + addend[0];
            dst[1] = lhs[1] * rhs[1] + addend[1];
            dst[2] = lhs[2] * rhs[2] + addend[2];
          }
          break;
        }
        case ColorProgramOperationKind::componentScaleAroundTriplet: {
          const float* srcBase = f32TripletBase(current.data(), scratch.data(), chunkCapacity, operation.source);
          const float* centerBase = f32TripletBase(
            current.data(),
            scratch.data(),
            chunkCapacity,
            operation.componentScaleAround.center
          );
          const float* factorBase = f32TripletBase(
            current.data(),
            scratch.data(),
            chunkCapacity,
            operation.componentScaleAround.factor
          );
          float* dstBase = f32TripletBase(current.data(), scratch.data(), chunkCapacity, operation.destination);
          for(std::size_t index = 0; index < chunkPixels; ++index) {
            const float* src = srcBase + index * 3;
            const float* center = centerBase + index * 3;
            const float* factor = factorBase + index * 3;
            float* dst = dstBase + index * 3;
            dst[0] = center[0] + (src[0] - center[0]) * factor[0];
            dst[1] = center[1] + (src[1] - center[1]) * factor[1];
            dst[2] = center[2] + (src[2] - center[2]) * factor[2];
          }
          break;
        }
        case ColorProgramOperationKind::componentConstructTriplet: {
          const float* firstBase = f32TripletBase(current.data(), scratch.data(), chunkCapacity, operation.source);
          const float* secondBase = f32TripletBase(
            current.data(),
            scratch.data(),
            chunkCapacity,
            operation.componentConstruct.second
          );
          const float* thirdBase = f32TripletBase(
            current.data(),
            scratch.data(),
            chunkCapacity,
            operation.componentConstruct.third
          );
          float* dstBase = f32TripletBase(current.data(), scratch.data(), chunkCapacity, operation.destination);
          for(std::size_t index = 0; index < chunkPixels; ++index) {
            const float* first = firstBase + index * 3;
            const float* second = secondBase + index * 3;
            const float* third = thirdBase + index * 3;
            float* dst = dstBase + index * 3;
            dst[0] = first[0]; dst[1] = second[0]; dst[2] = third[0];
          }
          break;
        }
        case ColorProgramOperationKind::scalarSplatTriplet: {
          float* dstBase = f32TripletBase(current.data(), scratch.data(), chunkCapacity, operation.destination);
          for(std::size_t index = 0; index < chunkPixels; ++index) {
            float* dst = dstBase + index * 3;
            dst[0] = resolved.scalarF32;
            dst[1] = resolved.scalarF32;
            dst[2] = resolved.scalarF32;
          }
          break;
        }
        case ColorProgramOperationKind::componentSelectValueTriplet: {
          const float* maskBase = f32TripletBase(current.data(), scratch.data(), chunkCapacity, operation.source);
          const float* falseBase = f32TripletBase(
            current.data(),
            scratch.data(),
            chunkCapacity,
            operation.componentSelectValue.falseValue
          );
          const float* trueBase = f32TripletBase(
            current.data(),
            scratch.data(),
            chunkCapacity,
            operation.componentSelectValue.trueValue
          );
          float* dstBase = f32TripletBase(current.data(), scratch.data(), chunkCapacity, operation.destination);
          for(std::size_t index = 0; index < chunkPixels; ++index) {
            const float* mask = maskBase + index * 3;
            const float* falseValue = falseBase + index * 3;
            const float* trueValue = trueBase + index * 3;
            float* dst = dstBase + index * 3;
            dst[0] = mask[0] >= 0.5f ? trueValue[0] : falseValue[0];
            dst[1] = mask[1] >= 0.5f ? trueValue[1] : falseValue[1];
            dst[2] = mask[2] >= 0.5f ? trueValue[2] : falseValue[2];
          }
          break;
        }
        case ColorProgramOperationKind::componentAbsTriplet:
        case ColorProgramOperationKind::componentSqrtTriplet:
        case ColorProgramOperationKind::componentExpTriplet:
        case ColorProgramOperationKind::horizontalMinTriplet:
        case ColorProgramOperationKind::horizontalMaxTriplet:
        case ColorProgramOperationKind::horizontalSumTriplet:
        case ColorProgramOperationKind::vectorLengthTriplet:
        case ColorProgramOperationKind::stableRankTriplet:
        case ColorProgramOperationKind::componentSwizzleTriplet:
        {
          const float* srcBase = f32TripletBase(current.data(), scratch.data(), chunkCapacity, operation.source);
          float* dstBase = f32TripletBase(current.data(), scratch.data(), chunkCapacity, operation.destination);
          for(std::size_t index = 0; index < chunkPixels; ++index) {
            const float* src = srcBase + index * 3;
            float* dst = dstBase + index * 3;
            if(operation.kind == ColorProgramOperationKind::componentAbsTriplet) {
              dst[0] = std::abs(src[0]); dst[1] = std::abs(src[1]); dst[2] = std::abs(src[2]);
            } else if(operation.kind == ColorProgramOperationKind::componentSqrtTriplet) {
              if(src[0] < 0.0f || src[1] < 0.0f || src[2] < 0.0f) {
                return invalidColorProgram("ColorAgent sqrt triplet input must be non-negative");
              }
              dst[0] = std::sqrt(src[0]); dst[1] = std::sqrt(src[1]); dst[2] = std::sqrt(src[2]);
            } else if(operation.kind == ColorProgramOperationKind::componentExpTriplet) {
              dst[0] = std::exp(src[0]); dst[1] = std::exp(src[1]); dst[2] = std::exp(src[2]);
            } else if(operation.kind == ColorProgramOperationKind::horizontalMinTriplet) {
              const float v = std::min(std::min(src[0], src[1]), src[2]);
              dst[0] = v; dst[1] = v; dst[2] = v;
            } else if(operation.kind == ColorProgramOperationKind::horizontalMaxTriplet) {
              const float v = std::max(std::max(src[0], src[1]), src[2]);
              dst[0] = v; dst[1] = v; dst[2] = v;
            } else if(operation.kind == ColorProgramOperationKind::horizontalSumTriplet) {
              const float v = src[0] + src[1] + src[2];
              dst[0] = v; dst[1] = v; dst[2] = v;
            } else if(operation.kind == ColorProgramOperationKind::vectorLengthTriplet) {
              const float v = std::sqrt(src[0] * src[0] + src[1] * src[1] + src[2] * src[2]);
              dst[0] = v; dst[1] = v; dst[2] = v;
            } else if(operation.kind == ColorProgramOperationKind::stableRankTriplet) {
              const auto rank = stableRankTripletF32(src[0], src[1], src[2]);
              dst[0] = rank[0];
              dst[1] = rank[1];
              dst[2] = rank[2];
            } else {
              dst[0] = src[operation.componentSwizzle.components[0]];
              dst[1] = src[operation.componentSwizzle.components[1]];
              dst[2] = src[operation.componentSwizzle.components[2]];
            }
          }
          break;
        }
        case ColorProgramOperationKind::transferEncodeTriplet:
        case ColorProgramOperationKind::transferDecodeTriplet:
        case ColorProgramOperationKind::curveSetTriplet:
        {
          const float* srcBase = f32TripletBase(current.data(), scratch.data(), chunkCapacity, operation.source);
          float* dstBase = f32TripletBase(current.data(), scratch.data(), chunkCapacity, operation.destination);
          for(std::size_t index = 0; index < chunkPixels; ++index) {
            const float* src = srcBase + index * 3;
            float* dst = dstBase + index * 3;
            if(operation.kind == ColorProgramOperationKind::transferEncodeTriplet) {
              dst[0] = static_cast<float>(evaluateProgramTransferEncode(src[0], operation.transferCurves[0]));
              dst[1] = static_cast<float>(evaluateProgramTransferEncode(src[1], operation.transferCurves[1]));
              dst[2] = static_cast<float>(evaluateProgramTransferEncode(src[2], operation.transferCurves[2]));
            } else {
              dst[0] = static_cast<float>(evaluateProgramTransferDecode(src[0], operation.transferCurves[0]));
              dst[1] = static_cast<float>(evaluateProgramTransferDecode(src[1], operation.transferCurves[1]));
              dst[2] = static_cast<float>(evaluateProgramTransferDecode(src[2], operation.transferCurves[2]));
            }
          }
          break;
        }
        default:
          return invalidColorProgram("ColorAgent ColorProgram operation kind is unknown");
      }
    }

    bool finite = true;
    for(std::size_t index = 0; index < chunkPixels; ++index) {
      if(!std::isfinite(current[index * 3]) ||
         !std::isfinite(current[index * 3 + 1]) ||
         !std::isfinite(current[index * 3 + 2])) {
        finite = false;
        break;
      }
    }
    if(!finite) {
      return invalidColorProgram("ColorAgent ColorProgram operation produced a non-finite sample");
    }
    if(destinationContiguous) {
      std::memcpy(
        destinationContiguousBase + static_cast<std::size_t>(processed) * 3,
        current.data(),
        chunkPixels * 3 * sizeof(float)
      );
    } else {
      for(std::size_t index = 0; index < chunkPixels; ++index) {
      const std::uint64_t linear = processed + index;
      const std::uint32_t x = tile.destinationX + static_cast<std::uint32_t>(linear % tile.width);
      const std::uint32_t y = tile.destinationY + static_cast<std::uint32_t>(linear / tile.width);
      auto* pixel = reinterpret_cast<float*>(
        destinationBase + static_cast<std::size_t>(y) * destinationRowStride +
        static_cast<std::size_t>(x) * sizeof(float) * 3
      );
      pixel[0] = current[index * 3];
      pixel[1] = current[index * 3 + 1];
      pixel[2] = current[index * 3 + 2];
      }
    }
    processed += chunkPixels;
  }

  ExecutionResult execution;
  execution.report.executor = "scalar-cpu";
  execution.report.conformance =
    policy.conformance == ExecutionConformance::bounded ? "bounded" : "reference";
  execution.report.numericPolicy = "scalar-f32-bounded-physical";
  execution.report.transformProgramIdentity = program.identity;
  execution.report.executedOperationCount = operations.size();
  return execution;
}

ColorProgramExecutionResult executeColorProgramD50LinearXyz(
  const ColorProgram& program,
  const ParameterSnapshot& snapshot,
  D50LinearXyz input
) {
  FinalizedColorProgram finalized;
  const ExecutionResult finalization = finalizeColorProgram(program, finalized);
  if(!finalization.ok()) {
    return { finalization.status, {}, finalization.reason };
  }
  return executeColorProgramD50LinearXyz(finalized, snapshot, input);
}

ColorProgramExecutionResult executeColorProgramD50LinearXyz(
  const FinalizedColorProgram& program,
  const ParameterSnapshot& snapshot,
  D50LinearXyz input
) {
  const ExecutionResult envelopeValidation = validateFinalizedColorProgramEnvelope(program);
  if(!envelopeValidation.ok()) {
    return { envelopeValidation.status, {}, envelopeValidation.reason };
  }
  const ExecutionResult snapshotValidation = validateParameterSnapshot(program, snapshot);
  if(!snapshotValidation.ok()) {
    return { snapshotValidation.status, {}, snapshotValidation.reason };
  }
  std::vector<std::array<double, 3>> scratch(program.program.scratchTripletCount);
  return executeColorProgramD50LinearXyzCore(program.program, snapshot, input, scratch, false);
}

ExecutionResult executeColorProgramD50LinearXyzBuffer(
  const ColorProgram& program,
  const ParameterSnapshot& snapshot,
  const BufferView& source,
  BufferView& destination,
  const ExecutionPolicy& policy
) {
  const std::uint32_t width = viewWidth(source);
  const std::uint32_t height = viewHeight(source);
  return executeColorProgramD50LinearXyzTile(
    program,
    snapshot,
    source,
    destination,
    {
      0,
      0,
      0,
      0,
      width,
      height
    },
    policy
  );
}

ExecutionResult executeColorProgramD50LinearXyzBuffer(
  const FinalizedColorProgram& program,
  const ParameterSnapshot& snapshot,
  const BufferView& source,
  BufferView& destination,
  const ExecutionPolicy& policy
) {
  const std::uint32_t width = viewWidth(source);
  const std::uint32_t height = viewHeight(source);
  return executeColorProgramD50LinearXyzTile(
    program,
    snapshot,
    source,
    destination,
    {
      0,
      0,
      0,
      0,
      width,
      height
    },
    policy
  );
}

ExecutionResult executeColorProgramD50LinearXyzTile(
  const ColorProgram& program,
  const ParameterSnapshot& snapshot,
  const BufferView& source,
  BufferView& destination,
  ColorProgramTile tile,
  const ExecutionPolicy& policy
) {
  FinalizedColorProgram finalized;
  const ExecutionResult finalization = finalizeColorProgram(program, finalized);
  if(!finalization.ok()) {
    return finalization;
  }
  return executeColorProgramD50LinearXyzTile(
    finalized,
    snapshot,
    source,
    destination,
    tile,
    policy
  );
}

ExecutionResult executeColorProgramD50LinearXyzTile(
  const FinalizedColorProgram& program,
  const ParameterSnapshot& snapshot,
  const BufferView& source,
  BufferView& destination,
  ColorProgramTile tile,
  const ExecutionPolicy& policy
) {
  const ExecutionResult envelopeValidation = validateFinalizedColorProgramEnvelope(program);
  if(!envelopeValidation.ok()) {
    return envelopeValidation;
  }
  if(policy.executor != ExecutionExecutor::scalarCpu && policy.executor != ExecutionExecutor::automatic) {
    ExecutionResult result;
    result.status = ExecutionStatus::unsupported;
    result.reason = "ColorAgent ColorProgram tile execution currently supports scalar CPU only";
    return result;
  }
  if(!colorProgramD50BufferViewValid(source, false) ||
     !colorProgramD50BufferViewValid(destination, true)) {
    ExecutionResult result;
    result.status = ExecutionStatus::invalidBuffer;
    result.reason = "ColorAgent ColorProgram BufferView must be packed/strided RGB f32 or f64 D50 samples";
    return result;
  }
  const ExecutionResult snapshotValidation = validateParameterSnapshot(program, snapshot);
  if(!snapshotValidation.ok()) {
    return snapshotValidation;
  }
  std::vector<ResolvedColorProgramOperation> resolvedOperations;
  const ExecutionResult operationResolution =
    resolveColorProgramOperationParameters(program.program, snapshot, resolvedOperations);
  if(!operationResolution.ok()) {
    return operationResolution;
  }
  const std::uint32_t width = viewWidth(source);
  const std::uint32_t height = viewHeight(source);
  const std::uint32_t destinationWidth = viewWidth(destination);
  const std::uint32_t destinationHeight = viewHeight(destination);
  if(!tileRangeValid(tile.sourceX, tile.sourceY, tile.width, tile.height, width, height) ||
     !tileRangeValid(
       tile.destinationX,
       tile.destinationY,
       tile.width,
       tile.height,
       destinationWidth,
       destinationHeight
     )) {
    ExecutionResult result;
    result.status = ExecutionStatus::invalidBuffer;
    result.reason = "ColorAgent ColorProgram tile bounds must fit source and destination BufferViews";
    return result;
  }
  const bool fastF32Tile =
    policy.precision == ExecutionPrecision::fast &&
    policy.conformance == ExecutionConformance::bounded &&
    f32PackedColorProgramView(source) &&
    f32PackedColorProgramView(destination);
  if(fastF32Tile) {
    std::vector<ResolvedColorProgramOperationPlan> operationPlans;
    std::vector<ResolvedColorProgramOperation> liveOperations;
    std::vector<ConstantTripletF32> constantScratch;
    computeResolvedColorProgramOperationPlans(program.program, resolvedOperations, operationPlans);
    pruneResolvedColorProgramOperations(
      program.program,
      resolvedOperations,
      operationPlans,
      liveOperations,
      constantScratch
    );
    ExecutionResult execution = executeResolvedColorProgramF32Tile(
      program,
      liveOperations,
      constantScratch,
      source,
      destination,
      tile,
      policy
    );
    execution.report.parameterSnapshotIdentity = snapshot.identity;
    return execution;
  }

  std::vector<std::array<double, 3>> scratch(program.program.scratchTripletCount);
  for(std::uint32_t y = 0; y < tile.height; ++y) {
    for(std::uint32_t x = 0; x < tile.width; ++x) {
      const std::array<double, 3> sample = readD50Pixel(
        source,
        tile.sourceX + x,
        tile.sourceY + y
      );
      const auto result = executeResolvedColorProgramD50LinearXyzCore(
        resolvedOperations,
        { sample[0], sample[1], sample[2] },
        scratch
      );
      if(!result.ok()) {
        ExecutionResult execution;
        execution.status = result.status;
        execution.reason = result.reason;
        return execution;
      }
      writeD50Pixel(
        destination,
        tile.destinationX + x,
        tile.destinationY + y,
        {
          result.value.x,
          result.value.y,
          result.value.z
        }
      );
    }
  }
  ExecutionResult execution;
  execution.report.executor = "scalar-cpu";
  execution.report.conformance = "reference";
  execution.report.transformProgramIdentity = program.identity;
  execution.report.parameterSnapshotIdentity = snapshot.identity;
  return execution;
}

bool policyRequestsReferenceScalar(const ExecutionPolicy& policy) {
  return policy.precision == ExecutionPrecision::strict &&
    policy.conformance == ExecutionConformance::reference;
}

bool policyRequestsBoundedScalarPhysicalProgram(const ExecutionPolicy& policy) {
  return policy.precision == ExecutionPrecision::fast &&
    policy.conformance == ExecutionConformance::bounded;
}

const char* conformanceLabel(const ExecutionPolicy& policy) {
  return policy.conformance == ExecutionConformance::bounded ? "bounded" : "reference";
}

const char* numericPolicyLabel(const ExecutionPolicy& policy) {
  return policyRequestsBoundedScalarPhysicalProgram(policy)
    ? "scalar-f64-bounded-physical"
    : "scalar-f64-reference";
}

bool matrixOperationCanFuse(
  const ColorProgramOperation& lhs,
  const ColorProgramOperation& rhs
) {
  return lhs.kind == ColorProgramOperationKind::matrix3x3 &&
    rhs.kind == ColorProgramOperationKind::matrix3x3 &&
    operationIsCurrentToCurrent(lhs) &&
    operationIsCurrentToCurrent(rhs) &&
    lhs.outputDomain == rhs.inputDomain &&
    lhs.outputValueKind == rhs.inputValueKind &&
    lhs.inputValueKind == ColorProgramValueKind::colorTriplet &&
    rhs.outputValueKind == ColorProgramValueKind::colorTriplet;
}

bool identityMatrixOperationCanRemove(const ColorProgramOperation& operation) {
  return operation.kind == ColorProgramOperationKind::matrix3x3 &&
    operationIsCurrentToCurrent(operation) &&
    operation.inputDomain == operation.outputDomain &&
    operation.inputValueKind == operation.outputValueKind &&
    operation.inputValueKind == ColorProgramValueKind::colorTriplet &&
    matrixIsIdentity(operation.matrix);
}

ExecutionResult materializeTransferTableResource(
  ColorProgram& physicalProgram,
  ColorProgramOperation& operation
) {
  if(!transferOperationHasTableCurves(operation)) {
    return {};
  }
  if(physicalProgram.resources.size() > std::numeric_limits<std::uint32_t>::max()) {
    return invalidColorProgram("ColorAgent transfer table resource index overflows u32");
  }
  ColorProgramResource resource;
  resource.kind = ColorProgramResourceKind::f32Buffer;
  resource.label = operation.label.empty()
    ? "coloragent.transfer-table." + std::to_string(physicalProgram.resources.size())
    : operation.label + ".transfer-table";
  for(ToneCurveInfo& curve : operation.transferCurves) {
    if(curve.kind != ToneCurveKind::table || curve.table.empty()) {
      curve.tableEntryCount = 0;
      continue;
    }
    curve.tableEntryCount = static_cast<std::uint32_t>(curve.table.size());
    resource.f32Values.reserve(resource.f32Values.size() + curve.table.size());
    for(double sample : curve.table) {
      resource.f32Values.push_back(static_cast<float>(sample));
    }
  }
  operation.resourceIndex = static_cast<std::uint32_t>(physicalProgram.resources.size());
  physicalProgram.resources.push_back(std::move(resource));
  return {};
}

ExecutionResult specializeScalarPhysicalProgram(
  const FinalizedColorProgram& authoredProgram,
  const ExecutionPolicy& policy,
  FinalizedColorProgram& output,
  bool& optimized
) {
  optimized = false;
  if(policyRequestsReferenceScalar(policy)) {
    output = authoredProgram;
    return {};
  }
  if(!policyRequestsBoundedScalarPhysicalProgram(policy)) {
    return invalidColorProgram("ColorAgent scalar ColorProcessor policy is not supported");
  }

  ColorProgram physicalProgram = authoredProgram.program;
  physicalProgram.identity.clear();
  physicalProgram.identityInput.clear();
  physicalProgram.label = authoredProgram.program.label.empty()
    ? "physical-color-program"
    : authoredProgram.program.label + " physical";
  physicalProgram.operations.clear();
  physicalProgram.operations.reserve(authoredProgram.program.operations.size());

  for(std::size_t index = 0; index < authoredProgram.program.operations.size(); ++index) {
    const ColorProgramOperation& operation = authoredProgram.program.operations[index];
    if(identityMatrixOperationCanRemove(operation) &&
       (!physicalProgram.operations.empty() || index + 1 < authoredProgram.program.operations.size())) {
      optimized = true;
      continue;
    }
    if(!physicalProgram.operations.empty()) {
      ColorProgramOperation& previous = physicalProgram.operations.back();
      if(matrixOperationCanFuse(previous, operation)) {
        previous.label.clear();
        previous.outputDomain = operation.outputDomain;
        previous.outputValueKind = operation.outputValueKind;
        previous.destination = operation.destination;
        previous.matrix = multiplyProgramMatrices(operation.matrix, previous.matrix);
        optimized = true;
        continue;
      }
    }
    ColorProgramOperation physicalOperation = operation;
    const std::size_t resourceCountBefore = physicalProgram.resources.size();
    const ExecutionResult resourceMaterialization =
      materializeTransferTableResource(physicalProgram, physicalOperation);
    if(!resourceMaterialization.ok()) {
      return resourceMaterialization;
    }
    if(physicalProgram.resources.size() != resourceCountBefore) {
      optimized = true;
    }
    physicalProgram.operations.push_back(std::move(physicalOperation));
  }
  return finalizeColorProgram(physicalProgram, output);
}

ExecutionResult compileScalarColorProcessor(
  const ColorProgram& program,
  ColorProcessor& output,
  const ExecutionPolicy& policy
) {
  if(policy.executor != ExecutionExecutor::scalarCpu && policy.executor != ExecutionExecutor::automatic) {
    ExecutionResult result;
    result.status = ExecutionStatus::unsupported;
    result.reason = "ColorAgent ColorProcessor proof currently supports scalar CPU only";
    return result;
  }
  if(policy.parallelism != ExecutionParallelism::callerOwned) {
    ExecutionResult result;
    result.status = ExecutionStatus::invalidPolicy;
    result.reason = "ColorAgent scalar ColorProcessor requires caller-owned execution";
    return result;
  }
  FinalizedColorProgram finalizedProgram;
  const ExecutionResult finalization = finalizeColorProgram(program, finalizedProgram);
  if(!finalization.ok()) {
    return finalization;
  }
  FinalizedColorProgram finalizedPhysicalProgram;
  bool optimized = false;
  const ExecutionResult physicalSpecialization = specializeScalarPhysicalProgram(
    finalizedProgram,
    policy,
    finalizedPhysicalProgram,
    optimized
  );
  if(!physicalSpecialization.ok()) {
    return physicalSpecialization;
  }
  output.program = finalizedProgram.program;
  output.physicalProgram = finalizedPhysicalProgram.program;
  output.finalizedProgram = finalizedProgram;
  output.finalizedPhysicalProgram = finalizedPhysicalProgram;
  output.policy = policy;
  output.optimized = optimized;
  std::ostringstream out;
  out << "coloragent-color-processor@0\nauthored-program=" << finalizedProgram.identity <<
    "\nphysical-program=" << finalizedPhysicalProgram.identity <<
    "\nexecutor=scalar-cpu\nprecision=" << static_cast<std::uint32_t>(policy.precision) <<
    "\nconformance=" << static_cast<std::uint32_t>(policy.conformance) <<
    "\noptimized=" << (optimized ? "true" : "false") << "\n";
  output.identity = digest::blake3PrefixedBase58b12("cpr", bytesOfText(out.str()));
  return {};
}

ColorProgramExecutionResult executeColorProcessorD50LinearXyz(
  const ColorProcessor& processor,
  const ParameterSnapshot& snapshot,
  D50LinearXyz input
) {
  FinalizedColorProgram physicalProgram;
  const ExecutionResult finalization =
    finalizedPhysicalProgramForProcessor(processor, physicalProgram);
  if(!finalization.ok()) {
    return { finalization.status, {}, finalization.reason };
  }
  ColorProgramExecutionResult result =
    executeColorProgramD50LinearXyz(physicalProgram, snapshot, input);
  return result;
}

ColorProgramInvalidation classifyColorProgramParameterChange(
  const ColorProgram& program,
  std::uint32_t parameterIndex
) {
  if(parameterIndex >= program.parameters.size()) {
    return {
      ColorProgramInvalidationKind::topologyRecompile,
      "parameter does not exist in this ColorProgram topology"
    };
  }
  return {
    ColorProgramInvalidationKind::parameterUpdate,
    "parameter value update only"
  };
}

ColorProgramInvalidation classifyColorProgramResourceChange(
  const ColorProgram& program,
  std::uint32_t resourceIndex
) {
  if(resourceIndex >= program.resources.size()) {
    return {
      ColorProgramInvalidationKind::topologyRecompile,
      "resource does not exist in this ColorProgram topology"
    };
  }
  return {
    ColorProgramInvalidationKind::resourceUpdate,
    "resource payload update without operation topology change"
  };
}

ColorProgramInvalidation classifyColorProgramTopologyChange(const ColorProgram&) {
  return {
    ColorProgramInvalidationKind::topologyRecompile,
    "operation topology changed"
  };
}

std::size_t alignResourceBytes(std::size_t value, std::size_t alignment) {
  const std::size_t remainder = value % alignment;
  return remainder == 0 ? value : value + alignment - remainder;
}

std::size_t operationConstantByteLength(const ColorProgramOperation& operation) {
  constexpr std::size_t headerBytes = sizeof(std::uint32_t) * 10;
  switch(operation.kind) {
    case ColorProgramOperationKind::matrix3x3:
      return alignResourceBytes(headerBytes + 9 * sizeof(float), 64);
    case ColorProgramOperationKind::transferEncodeTriplet:
    case ColorProgramOperationKind::transferDecodeTriplet:
    case ColorProgramOperationKind::curveSetTriplet:
      return alignResourceBytes(headerBytes + 3 * (sizeof(std::uint32_t) * 4 + 8 * sizeof(float)), 128);
    case ColorProgramOperationKind::clut3dTriplet:
      return alignResourceBytes(headerBytes + 4 * sizeof(std::uint32_t), 64);
    case ColorProgramOperationKind::componentAffineTriplet:
    case ColorProgramOperationKind::componentOffsetDivideTriplet:
    case ColorProgramOperationKind::componentClampTriplet:
    case ColorProgramOperationKind::componentMixTriplet:
    case ColorProgramOperationKind::componentSmoothstepTriplet:
    case ColorProgramOperationKind::componentSelectTriplet:
      return alignResourceBytes(headerBytes + 6 * sizeof(std::uint32_t), 64);
    case ColorProgramOperationKind::componentPowerTriplet:
      return alignResourceBytes(headerBytes + 3 * sizeof(std::uint32_t), 64);
    case ColorProgramOperationKind::componentGreaterEqualTriplet:
      return alignResourceBytes(headerBytes + 4 * sizeof(std::uint32_t), 64);
    case ColorProgramOperationKind::componentAbsTriplet:
    case ColorProgramOperationKind::componentSqrtTriplet:
    case ColorProgramOperationKind::componentExpTriplet:
    case ColorProgramOperationKind::horizontalMinTriplet:
    case ColorProgramOperationKind::horizontalMaxTriplet:
    case ColorProgramOperationKind::horizontalSumTriplet:
    case ColorProgramOperationKind::vectorLengthTriplet:
    case ColorProgramOperationKind::componentAddTriplet:
    case ColorProgramOperationKind::componentSubtractTriplet:
    case ColorProgramOperationKind::componentMultiplyTriplet:
    case ColorProgramOperationKind::componentDivideTriplet:
    case ColorProgramOperationKind::componentMultiplyAddTriplet:
    case ColorProgramOperationKind::componentScaleAroundTriplet:
    case ColorProgramOperationKind::componentConstructTriplet:
    case ColorProgramOperationKind::scalarSplatTriplet:
    case ColorProgramOperationKind::stableRankTriplet:
    case ColorProgramOperationKind::componentSelectValueTriplet:
    case ColorProgramOperationKind::componentSwizzleTriplet:
      return alignResourceBytes(headerBytes, 64);
  }
  return alignResourceBytes(headerBytes, 64);
}

std::size_t operationConstantsByteLength(const ColorProgram& program) {
  std::size_t total = 0;
  for(const ColorProgramOperation& operation : program.operations) {
    total += operationConstantByteLength(operation);
  }
  return total;
}

void appendU32(std::vector<std::uint8_t>& output, std::uint32_t value) {
  const std::uint8_t bytes[4]{
    static_cast<std::uint8_t>(value & 0xff),
    static_cast<std::uint8_t>((value >> 8) & 0xff),
    static_cast<std::uint8_t>((value >> 16) & 0xff),
    static_cast<std::uint8_t>((value >> 24) & 0xff)
  };
  output.insert(output.end(), std::begin(bytes), std::end(bytes));
}

void appendF32(std::vector<std::uint8_t>& output, float value) {
  static_assert(sizeof(float) == 4);
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(float));
  appendU32(output, bits);
}

void padResourcePayload(std::vector<std::uint8_t>& output, std::size_t targetSize) {
  if(output.size() < targetSize) {
    output.resize(targetSize, 0);
  }
}

void appendToneCurve(std::vector<std::uint8_t>& output, const ToneCurveInfo& curve) {
  appendU32(output, static_cast<std::uint32_t>(curve.kind));
  appendU32(output, curve.functionType);
  appendU32(output, curve.tableEntryCount);
  appendU32(output, 0);
  appendF32(output, static_cast<float>(curve.gamma));
  for(double value : curve.parameters) {
    appendF32(output, static_cast<float>(value));
  }
}

void appendTripletRefs(std::vector<std::uint8_t>& output, const ColorProgramTripletParameterRefs& refs) {
  for(ColorProgramParameterRef ref : refs.values) {
    appendU32(output, ref.index);
  }
}

std::vector<std::uint8_t> materializeOperationConstants(const ColorProgram& program) {
  std::vector<std::uint8_t> bytes;
  bytes.reserve(operationConstantsByteLength(program));
  for(const ColorProgramOperation& operation : program.operations) {
    const std::size_t operationStart = bytes.size();
    const std::size_t operationBytes = operationConstantByteLength(operation);
    appendU32(bytes, static_cast<std::uint32_t>(operation.kind));
    appendU32(bytes, static_cast<std::uint32_t>(operation.inputDomain));
    appendU32(bytes, static_cast<std::uint32_t>(operation.outputDomain));
    appendU32(bytes, static_cast<std::uint32_t>(operation.inputValueKind));
    appendU32(bytes, static_cast<std::uint32_t>(operation.outputValueKind));
    appendU32(bytes, operation.resourceIndex);
    appendU32(bytes, operation.scalarParameter.index);
    appendU32(bytes, encodeProgramTripletValueRef(operation.source));
    appendU32(bytes, encodeProgramTripletValueRef(operation.destination));
    appendU32(bytes, 0);
    switch(operation.kind) {
      case ColorProgramOperationKind::matrix3x3:
        for(float value : operation.matrix.values) {
          appendF32(bytes, value);
        }
        break;
      case ColorProgramOperationKind::transferEncodeTriplet:
      case ColorProgramOperationKind::transferDecodeTriplet:
      case ColorProgramOperationKind::curveSetTriplet:
        for(const ToneCurveInfo& curve : operation.transferCurves) {
          appendToneCurve(bytes, curve);
        }
        break;
      case ColorProgramOperationKind::clut3dTriplet:
        appendU32(bytes, operation.clut3d.gridPoints[0]);
        appendU32(bytes, operation.clut3d.gridPoints[1]);
        appendU32(bytes, operation.clut3d.gridPoints[2]);
        appendU32(bytes, static_cast<std::uint32_t>(operation.clut3d.interpolation));
        break;
      case ColorProgramOperationKind::componentAffineTriplet:
      case ColorProgramOperationKind::componentOffsetDivideTriplet:
        appendTripletRefs(bytes, operation.componentAffine.scale);
        appendTripletRefs(bytes, operation.componentAffine.offset);
        break;
      case ColorProgramOperationKind::componentClampTriplet:
        appendTripletRefs(bytes, operation.componentClamp.minimum);
        appendTripletRefs(bytes, operation.componentClamp.maximum);
        break;
      case ColorProgramOperationKind::componentPowerTriplet:
        appendTripletRefs(bytes, operation.componentPower.exponent);
        break;
      case ColorProgramOperationKind::componentMixTriplet:
        appendTripletRefs(bytes, operation.componentMix.target);
        appendTripletRefs(bytes, operation.componentMix.amount);
        break;
      case ColorProgramOperationKind::componentSmoothstepTriplet:
        appendTripletRefs(bytes, operation.componentSmoothstep.edge0);
        appendTripletRefs(bytes, operation.componentSmoothstep.edge1);
        break;
      case ColorProgramOperationKind::componentGreaterEqualTriplet:
        appendTripletRefs(bytes, operation.componentGreaterEqual.threshold);
        appendU32(bytes, static_cast<std::uint32_t>(operation.componentGreaterEqual.predicate));
        break;
      case ColorProgramOperationKind::componentSelectTriplet:
        appendTripletRefs(bytes, operation.componentSelect.falseValue);
        appendTripletRefs(bytes, operation.componentSelect.trueValue);
        break;
      case ColorProgramOperationKind::componentAbsTriplet:
      case ColorProgramOperationKind::componentSqrtTriplet:
      case ColorProgramOperationKind::componentExpTriplet:
      case ColorProgramOperationKind::horizontalMinTriplet:
      case ColorProgramOperationKind::horizontalMaxTriplet:
      case ColorProgramOperationKind::horizontalSumTriplet:
      case ColorProgramOperationKind::vectorLengthTriplet:
      case ColorProgramOperationKind::componentAddTriplet:
      case ColorProgramOperationKind::componentSubtractTriplet:
      case ColorProgramOperationKind::componentMultiplyTriplet:
      case ColorProgramOperationKind::componentDivideTriplet:
      case ColorProgramOperationKind::componentMultiplyAddTriplet:
      case ColorProgramOperationKind::componentScaleAroundTriplet:
      case ColorProgramOperationKind::componentConstructTriplet:
        if(operation.kind == ColorProgramOperationKind::componentAddTriplet ||
           operation.kind == ColorProgramOperationKind::componentSubtractTriplet ||
           operation.kind == ColorProgramOperationKind::componentMultiplyTriplet ||
           operation.kind == ColorProgramOperationKind::componentDivideTriplet) {
          appendU32(bytes, static_cast<std::uint32_t>(operation.componentBinary.rightValueKind));
          appendU32(bytes, encodeProgramTripletValueRef(operation.componentBinary.right));
        } else if(operation.kind == ColorProgramOperationKind::componentMultiplyAddTriplet) {
          appendU32(bytes, static_cast<std::uint32_t>(operation.componentMultiplyAdd.rightValueKind));
          appendU32(bytes, encodeProgramTripletValueRef(operation.componentMultiplyAdd.right));
          appendU32(bytes, static_cast<std::uint32_t>(operation.componentMultiplyAdd.addendValueKind));
          appendU32(bytes, encodeProgramTripletValueRef(operation.componentMultiplyAdd.addend));
        } else if(operation.kind == ColorProgramOperationKind::componentScaleAroundTriplet) {
          appendU32(bytes, static_cast<std::uint32_t>(operation.componentScaleAround.centerValueKind));
          appendU32(bytes, encodeProgramTripletValueRef(operation.componentScaleAround.center));
          appendU32(bytes, static_cast<std::uint32_t>(operation.componentScaleAround.factorValueKind));
          appendU32(bytes, encodeProgramTripletValueRef(operation.componentScaleAround.factor));
        } else if(operation.kind == ColorProgramOperationKind::componentConstructTriplet) {
          appendU32(bytes, static_cast<std::uint32_t>(operation.componentConstruct.secondValueKind));
          appendU32(bytes, encodeProgramTripletValueRef(operation.componentConstruct.second));
          appendU32(bytes, static_cast<std::uint32_t>(operation.componentConstruct.thirdValueKind));
          appendU32(bytes, encodeProgramTripletValueRef(operation.componentConstruct.third));
        }
        break;
      case ColorProgramOperationKind::scalarSplatTriplet:
      case ColorProgramOperationKind::stableRankTriplet:
        break;
      case ColorProgramOperationKind::componentSelectValueTriplet:
        appendU32(bytes, encodeProgramTripletValueRef(operation.componentSelectValue.falseValue));
        appendU32(bytes, encodeProgramTripletValueRef(operation.componentSelectValue.trueValue));
        break;
      case ColorProgramOperationKind::componentSwizzleTriplet:
        appendU32(bytes, operation.componentSwizzle.components[0]);
        appendU32(bytes, operation.componentSwizzle.components[1]);
        appendU32(bytes, operation.componentSwizzle.components[2]);
        break;
    }
    padResourcePayload(bytes, operationStart + operationBytes);
  }
  return bytes;
}

std::vector<std::uint8_t> materializeParameterBuffer(const ParameterSnapshot& snapshot) {
  std::vector<std::uint8_t> bytes;
  bytes.reserve(std::max(snapshot.values.size(), std::size_t{ 1 }) * sizeof(float));
  for(double value : snapshot.values) {
    appendF32(bytes, static_cast<float>(value));
  }
  padResourcePayload(bytes, std::max(bytes.size(), sizeof(float)));
  return bytes;
}

std::vector<std::uint8_t> materializeDataBuffer(const ColorProgramResource& resource) {
  std::vector<std::uint8_t> bytes;
  bytes.reserve(std::max(resource.f32Values.size(), std::size_t{ 1 }) * sizeof(float));
  for(float value : resource.f32Values) {
    appendF32(bytes, value);
  }
  padResourcePayload(bytes, std::max(bytes.size(), sizeof(float)));
  return bytes;
}

ExecutionResult finalizedPhysicalProgramForProcessor(
  const ColorProcessor& processor,
  FinalizedColorProgram& output
) {
  if(!processor.finalizedPhysicalProgram.identity.empty()) {
    output = processor.finalizedPhysicalProgram;
    return validateFinalizedColorProgramEnvelope(output);
  }
  const ColorProgram& physicalProgram = processor.physicalProgram.identity.empty()
    ? processor.program
    : processor.physicalProgram;
  return finalizeColorProgram(physicalProgram, output);
}

ExecutionResult describeColorProcessorResources(
  const ColorProcessor& processor,
  ColorProcessorResourcePlan& output
) {
  FinalizedColorProgram physicalProgram;
  const ExecutionResult finalization =
    finalizedPhysicalProgramForProcessor(processor, physicalProgram);
  if(!finalization.ok()) {
    return finalization;
  }
  output = {};
  output.authoredProgramIdentity = processor.finalizedProgram.identity.empty()
    ? processor.program.identity
    : processor.finalizedProgram.identity;
  output.physicalProgramIdentity = physicalProgram.identity;
  output.scratchTripletCount = physicalProgram.program.scratchTripletCount;
  output.scratchTripletByteLength =
    physicalProgram.program.scratchTripletCount * 3 * sizeof(float);
  output.scratchTripletDescriptors = physicalProgram.scratchTripletDescriptors;
  output.operationLayouts.reserve(physicalProgram.program.operations.size());
  std::string operationPhase = "program";
  for(std::size_t index = 0; index < physicalProgram.program.operations.size(); ++index) {
    const ColorProgramOperation& operation = physicalProgram.program.operations[index];
    if(!operation.semanticPhase.empty()) {
      operationPhase = operation.semanticPhase;
    }
    output.operationLayouts.push_back({
      static_cast<std::uint32_t>(index),
      operation.kind,
      operation.label,
      operationPhase,
      physicalProgram.operationConstantByteOffsets[index],
      operationConstantByteLength(operation)
    });
  }
  std::ostringstream identityInput;
  identityInput << "coloragent-resource-plan@0\nprocessor=" << processor.identity <<
    "\nauthored-program=" << output.authoredProgramIdentity <<
    "\nphysical-program=" << output.physicalProgramIdentity <<
    "\nscratch-triplets=" << output.scratchTripletCount <<
    "\nscratch-bytes=" << output.scratchTripletByteLength << "\n";
  for(const ColorProcessorOperationResourceLayout& layout : output.operationLayouts) {
    identityInput << "operation-layout=" << layout.operationIndex << ":" <<
      static_cast<std::uint32_t>(layout.operationKind) << ":" <<
      layout.byteOffset << ":" << layout.byteLength << "\n";
  }

  const std::size_t operationBytes = physicalProgram.operationConstantsByteLength;
  ColorProcessorResourceDescriptor operationConstants;
  operationConstants.kind = ColorProcessorResourceKind::operationConstantsBuffer;
  operationConstants.valueType = ColorProcessorResourceValueType::rawBytes;
  operationConstants.updateKind = ColorProcessorResourceUpdateKind::topologyStatic;
  operationConstants.name = "coloragent.operation-constants";
  operationConstants.bindingIndex = 0;
  operationConstants.byteLength = operationBytes;
  operationConstants.elementCount = physicalProgram.program.operations.size();
  {
    std::ostringstream out;
    out << "coloragent-operation-constants-buffer@0\nprogram=" << physicalProgram.identity <<
      "\noperations=" << physicalProgram.program.operations.size() <<
      "\nbytes=" << operationBytes << "\n";
    for(std::size_t index = 0; index < physicalProgram.program.operations.size(); ++index) {
      const ColorProgramOperation& operation = physicalProgram.program.operations[index];
      out << "op=" << static_cast<std::uint32_t>(operation.kind) <<
        ":" << physicalProgram.operationConstantByteOffsets[index] <<
        ":" << operationConstantByteLength(operation) << "\n";
    }
    operationConstants.identity = digest::blake3PrefixedBase58b12("crs", bytesOfText(out.str()));
  }
  output.descriptors.push_back(operationConstants);
  identityInput << operationConstants.bindingIndex << ":" <<
    static_cast<std::uint32_t>(operationConstants.kind) << ":" <<
    operationConstants.identity << ":" <<
    static_cast<std::uint32_t>(operationConstants.updateKind) << "\n";

  const std::size_t parameterBytes = physicalProgram.parameterBufferByteLength;
  const std::size_t parameterPhysicalBytes = physicalProgram.parameterBufferPhysicalByteLength;
  ColorProcessorResourceDescriptor parameterBuffer;
  parameterBuffer.kind = ColorProcessorResourceKind::parameterBuffer;
  parameterBuffer.valueType = ColorProcessorResourceValueType::f32;
  parameterBuffer.updateKind = ColorProcessorResourceUpdateKind::parameterUpdate;
  parameterBuffer.name = "coloragent.parameters";
  parameterBuffer.bindingIndex = 1;
  parameterBuffer.byteLength = parameterPhysicalBytes;
  parameterBuffer.elementCount = physicalProgram.program.parameters.size();
  parameterBuffer.elementByteStride = sizeof(float);
  {
    std::ostringstream out;
    out << "coloragent-parameter-buffer@0\nprogram=" << physicalProgram.identity <<
      "\nlogical-bytes=" << parameterBytes <<
      "\nphysical-bytes=" << parameterPhysicalBytes << "\n";
    parameterBuffer.identity = digest::blake3PrefixedBase58b12("crs", bytesOfText(out.str()));
  }
  output.descriptors.push_back(parameterBuffer);
  identityInput << parameterBuffer.bindingIndex << ":" <<
    static_cast<std::uint32_t>(parameterBuffer.kind) << ":" <<
    parameterBuffer.identity << ":" <<
    static_cast<std::uint32_t>(parameterBuffer.updateKind) << "\n";

  for(std::size_t index = 0; index < physicalProgram.program.resources.size(); ++index) {
    const ColorProgramResource& resource = physicalProgram.program.resources[index];
    ColorProcessorResourceDescriptor descriptor;
    descriptor.kind = ColorProcessorResourceKind::dataBuffer;
    descriptor.valueType = ColorProcessorResourceValueType::f32;
    descriptor.updateKind = ColorProcessorResourceUpdateKind::resourceUpdate;
    descriptor.name = resource.label.empty()
      ? "coloragent.data." + std::to_string(index)
      : resource.label;
    descriptor.logicalIndex = static_cast<std::uint32_t>(index);
    descriptor.bindingIndex = static_cast<std::uint32_t>(index + 2);
    descriptor.byteLength = std::max(resource.f32Values.size(), std::size_t{ 1 }) * sizeof(float);
    descriptor.elementCount = resource.f32Values.size();
    descriptor.elementByteStride = sizeof(float);
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << "coloragent-data-resource-layout@0\n";
    out << "program=" << physicalProgram.identity << "\n";
    out << "index=" << index << "\n";
    out << "name=" << descriptor.name << "\n";
    out << "binding=" << descriptor.bindingIndex << "\n";
    out << "byte-length=" << descriptor.byteLength << "\n";
    out << "element-count=" << descriptor.elementCount << "\n";
    out << "element-stride=" << descriptor.elementByteStride << "\n";
    descriptor.identity = digest::blake3PrefixedBase58b12("crs", bytesOfText(out.str()));
    output.descriptors.push_back(descriptor);
    identityInput << descriptor.bindingIndex << ":" <<
      static_cast<std::uint32_t>(descriptor.kind) << ":" <<
      descriptor.identity << ":" <<
      static_cast<std::uint32_t>(descriptor.updateKind) << "\n";
  }
  output.identity = digest::blake3PrefixedBase58b12("crp", bytesOfText(identityInput.str()));
  return {};
}

ExecutionResult describeColorProcessorConformance(
  const ColorProcessor& processor,
  const ParameterSnapshot& snapshot,
  ExecutionReport& output
) {
  FinalizedColorProgram physicalProgram;
  const ExecutionResult finalization =
    finalizedPhysicalProgramForProcessor(processor, physicalProgram);
  if(!finalization.ok()) {
    return finalization;
  }
  const ExecutionResult snapshotValidation = validateParameterSnapshot(physicalProgram, snapshot);
  if(!snapshotValidation.ok()) {
    return snapshotValidation;
  }
  ColorProcessorResourcePlan plan;
  const ExecutionResult resourceStatus = describeColorProcessorResources(processor, plan);
  if(!resourceStatus.ok()) {
    return resourceStatus;
  }
  output = {};
  output.executor = "scalar-cpu";
  output.conformance = conformanceLabel(processor.policy);
  output.transformProgramIdentity = processor.finalizedProgram.identity.empty()
    ? processor.program.identity
    : processor.finalizedProgram.identity;
  output.physicalProgramIdentity = physicalProgram.identity;
  output.colorProcessorIdentity = processor.identity;
  output.parameterSnapshotIdentity = snapshot.identity;
  output.resourcePlanIdentity = plan.identity;
  output.numericPolicy = numericPolicyLabel(processor.policy);
  output.resourceDescriptorIdentities.reserve(plan.descriptors.size());
  for(const ColorProcessorResourceDescriptor& descriptor : plan.descriptors) {
    output.resourceDescriptorIdentities.push_back(descriptor.identity);
  }
  return {};
}

ExecutionResult materializeColorProcessorResources(
  const ColorProcessor& processor,
  const ParameterSnapshot& snapshot,
  ColorProcessorResourcePayloadSet& output
) {
  FinalizedColorProgram physicalProgram;
  const ExecutionResult finalization =
    finalizedPhysicalProgramForProcessor(processor, physicalProgram);
  if(!finalization.ok()) {
    return finalization;
  }
  const ExecutionResult snapshotValidation = validateParameterSnapshot(physicalProgram, snapshot);
  if(!snapshotValidation.ok()) {
    return snapshotValidation;
  }
  ColorProcessorResourcePlan plan;
  const ExecutionResult planStatus = describeColorProcessorResources(processor, plan);
  if(!planStatus.ok()) {
    return planStatus;
  }
  output = {};
  output.planIdentity = plan.identity;
  output.payloads.reserve(plan.descriptors.size());
  for(const ColorProcessorResourceDescriptor& descriptor : plan.descriptors) {
    ColorProcessorResourcePayload payload;
    payload.descriptorIdentity = descriptor.identity;
    switch(descriptor.kind) {
      case ColorProcessorResourceKind::operationConstantsBuffer:
        payload.bytes = materializeOperationConstants(physicalProgram.program);
        break;
      case ColorProcessorResourceKind::parameterBuffer:
        payload.bytes = materializeParameterBuffer(snapshot);
        break;
      case ColorProcessorResourceKind::dataBuffer:
        if(descriptor.logicalIndex >= physicalProgram.program.resources.size()) {
          return invalidColorProgram("ColorAgent resource descriptor logical index is out of range");
        }
        payload.bytes =
          materializeDataBuffer(physicalProgram.program.resources[descriptor.logicalIndex]);
        break;
      case ColorProcessorResourceKind::curveTableBuffer:
      case ColorProcessorResourceKind::texture3d:
        return invalidColorProgram("ColorAgent resource materialization does not support this resource kind yet");
    }
    if(payload.bytes.size() != descriptor.byteLength) {
      return invalidColorProgram("ColorAgent materialized resource byte length does not match descriptor");
    }
    output.payloads.push_back(std::move(payload));
  }
  return {};
}

ocl::resource::MessagePackValue unsignedValue(std::size_t value) {
  return ocl::resource::MessagePackValue::makeUnsigned(static_cast<std::uint64_t>(value));
}

ocl::resource::MessagePackValue unsignedValue(std::uint32_t value) {
  return ocl::resource::MessagePackValue::makeUnsigned(static_cast<std::uint64_t>(value));
}

ocl::resource::MessagePackValue resourceDescriptorValue(
  const ColorProcessorResourceDescriptor& descriptor,
  std::size_t payloadOffset,
  std::size_t payloadLength
) {
  using ocl::resource::MessagePackValue;
  return MessagePackValue::makeMap({
    { "kind", unsignedValue(static_cast<std::uint32_t>(descriptor.kind)) },
    { "value_type", unsignedValue(static_cast<std::uint32_t>(descriptor.valueType)) },
    { "update_kind", unsignedValue(static_cast<std::uint32_t>(descriptor.updateKind)) },
    { "logical_index", unsignedValue(descriptor.logicalIndex) },
    { "binding_index", unsignedValue(descriptor.bindingIndex) },
    { "byte_offset", unsignedValue(payloadOffset) },
    { "byte_length", unsignedValue(payloadLength) },
    { "element_count", unsignedValue(descriptor.elementCount) },
    { "element_byte_stride", unsignedValue(descriptor.elementByteStride) },
    { "identity", MessagePackValue::makeString(descriptor.identity) },
    { "name", MessagePackValue::makeString(descriptor.name) }
  });
}

ocl::resource::MessagePackValue operationLayoutValue(
  const ColorProcessorOperationResourceLayout& layout
) {
  using ocl::resource::MessagePackValue;
  return MessagePackValue::makeMap({
    { "operation_index", unsignedValue(layout.operationIndex) },
    { "operation_kind", unsignedValue(static_cast<std::uint32_t>(layout.operationKind)) },
    { "operation_label", MessagePackValue::makeString(layout.operationLabel) },
    { "operation_phase", MessagePackValue::makeString(layout.operationPhase) },
    { "byte_offset", unsignedValue(layout.byteOffset) },
    { "byte_length", unsignedValue(layout.byteLength) }
  });
}

ocl::resource::MessagePackValue stringArrayValue(const std::vector<std::string>& values) {
  std::vector<ocl::resource::MessagePackValue> encoded;
  encoded.reserve(values.size());
  for(const std::string& value : values) {
    encoded.push_back(ocl::resource::MessagePackValue::makeString(value));
  }
  return ocl::resource::MessagePackValue::makeArray(std::move(encoded));
}

struct ExportValueRef {
  std::size_t id = 0;
  ColorProgramValueKind kind = ColorProgramValueKind::colorTriplet;
};

std::string canonicalValueRef(ExportValueRef value) {
  return std::to_string(value.id) + ":" +
    std::to_string(static_cast<std::uint32_t>(value.kind));
}

std::string canonicalParameterTriplet(const ColorProgramTripletParameterRefs& refs) {
  return std::to_string(refs.values[0].index) + ":" +
    std::to_string(refs.values[1].index) + ":" +
    std::to_string(refs.values[2].index);
}

std::uint32_t f32Bits(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

ocl::resource::MessagePackValue valueRefValue(ExportValueRef value) {
  using ocl::resource::MessagePackValue;
  return MessagePackValue::makeMap({
    { "id", unsignedValue(value.id) },
    { "kind", unsignedValue(static_cast<std::uint32_t>(value.kind)) }
  });
}

std::string colorProgramTripletLocationName(ColorProgramTripletLocation location) {
  switch(location) {
    case ColorProgramTripletLocation::current:
      return "current";
    case ColorProgramTripletLocation::scratch:
      return "scratch";
  }
  return "unknown";
}

std::string colorProgramValueKindName(ColorProgramValueKind kind) {
  switch(kind) {
    case ColorProgramValueKind::colorTriplet:
      return "color_triplet";
    case ColorProgramValueKind::numericTriplet:
      return "numeric_triplet";
    case ColorProgramValueKind::maskTriplet:
      return "mask_triplet";
    case ColorProgramValueKind::rankTriplet:
      return "rank_triplet";
  }
  return "unknown";
}

ocl::resource::MessagePackValue colorProgramTripletValueRefValue(
  ColorProgramTripletValueRef value,
  ColorProgramValueKind kind
) {
  using ocl::resource::MessagePackValue;
  return MessagePackValue::makeMap({
    { "location", MessagePackValue::makeString(colorProgramTripletLocationName(value.location)) },
    { "index", unsignedValue(value.index) },
    { "kind", MessagePackValue::makeString(colorProgramValueKindName(kind)) }
  });
}

ocl::resource::MessagePackValue u32ArrayValue(std::span<const std::uint32_t> values) {
  std::vector<ocl::resource::MessagePackValue> encoded;
  encoded.reserve(values.size());
  for(std::uint32_t value : values) {
    encoded.push_back(unsignedValue(value));
  }
  return ocl::resource::MessagePackValue::makeArray(std::move(encoded));
}

std::array<std::uint32_t, 3> parameterTripletIndices(
  const ColorProgramTripletParameterRefs& refs
) {
  return { refs.values[0].index, refs.values[1].index, refs.values[2].index };
}

ocl::resource::MessagePackValue parameterTripletValue(
  const ColorProgramTripletParameterRefs& refs
) {
  const std::array<std::uint32_t, 3> indices = parameterTripletIndices(refs);
  return u32ArrayValue(indices);
}

ocl::resource::MessagePackValue toneCurveValue(const ToneCurveInfo& curve) {
  using ocl::resource::MessagePackValue;
  std::array<std::uint32_t, 7> parameters{};
  for(std::size_t index = 0; index < parameters.size(); ++index) {
    parameters[index] = f32Bits(static_cast<float>(curve.parameters[index]));
  }
  return MessagePackValue::makeMap({
    { "kind", unsignedValue(static_cast<std::uint32_t>(curve.kind)) },
    { "function_type", unsignedValue(static_cast<std::uint32_t>(curve.functionType)) },
    { "table_entry_count", unsignedValue(curve.tableEntryCount) },
    { "gamma", unsignedValue(f32Bits(static_cast<float>(curve.gamma))) },
    { "parameters", u32ArrayValue(parameters) }
  });
}

ocl::resource::MessagePackValue toneCurveArrayValue(
  const std::array<ToneCurveInfo, 3>& curves
) {
  std::vector<ocl::resource::MessagePackValue> encoded;
  encoded.reserve(curves.size());
  for(const ToneCurveInfo& curve : curves) {
    encoded.push_back(toneCurveValue(curve));
  }
  return ocl::resource::MessagePackValue::makeArray(std::move(encoded));
}

ocl::resource::MessagePackValue resourceRefValue(std::uint32_t index) {
  using ocl::resource::MessagePackValue;
  return MessagePackValue::makeMap({
    { "index", unsignedValue(index) },
    { "kind", unsignedValue(3U) }
  });
}

bool transferCurvesUseResource(const ColorProgramOperation& operation) {
  return std::any_of(
    operation.transferCurves.begin(),
    operation.transferCurves.end(),
    [](const ToneCurveInfo& curve) { return curve.kind == ToneCurveKind::table; }
  );
}

ExecutionResult lookupExportValueRef(
  ExportValueRef current,
  const std::vector<std::optional<ExportValueRef>>& scratch,
  ColorProgramTripletValueRef ref,
  ColorProgramValueKind kind,
  ExportValueRef& output
) {
  switch(ref.location) {
    case ColorProgramTripletLocation::current:
      if(ref.index != 0) {
        return invalidColorProgram("ColorAgent value-program export references invalid current index");
      }
      output = current;
      break;
    case ColorProgramTripletLocation::scratch:
      if(ref.index >= scratch.size()) {
        return invalidColorProgram("ColorAgent value-program export references invalid scratch index");
      }
      if(!scratch[ref.index].has_value()) {
        return invalidColorProgram("ColorAgent value-program export reads scratch before definition");
      }
      output = *scratch[ref.index];
      break;
  }
  if(output.kind != kind) {
    return invalidColorProgram("ColorAgent value-program export value kind mismatch");
  }
  return {};
}

ExecutionResult assignExportValueRef(
  ExportValueRef& current,
  std::vector<std::optional<ExportValueRef>>& scratch,
  ColorProgramTripletValueRef ref,
  ExportValueRef value
) {
  switch(ref.location) {
    case ColorProgramTripletLocation::current:
      if(ref.index != 0) {
        return invalidColorProgram("ColorAgent value-program export assigns invalid current index");
      }
      current = value;
      break;
    case ColorProgramTripletLocation::scratch:
      if(ref.index >= scratch.size()) {
        return invalidColorProgram("ColorAgent value-program export assigns invalid scratch index");
      }
      scratch[ref.index] = value;
      break;
  }
  return {};
}

void appendExportPayloadIdentity(
  std::ostringstream& input,
  const ColorProgramOperation& operation,
  const std::optional<ExportValueRef>& right,
  const std::optional<ExportValueRef>& addend,
  const std::optional<ExportValueRef>& center,
  const std::optional<ExportValueRef>& factor,
  const std::optional<ExportValueRef>& second,
  const std::optional<ExportValueRef>& third,
  const std::optional<ExportValueRef>& falseValue,
  const std::optional<ExportValueRef>& trueValue
) {
  switch(operation.kind) {
    case ColorProgramOperationKind::matrix3x3:
      input << "matrix3x3";
      for(float value : operation.matrix.values) {
        input << ":" << f32Bits(value);
      }
      break;
    case ColorProgramOperationKind::transferEncodeTriplet:
    case ColorProgramOperationKind::transferDecodeTriplet:
    case ColorProgramOperationKind::curveSetTriplet:
      input << "curve-op:" << static_cast<std::uint32_t>(operation.kind);
      if(transferCurvesUseResource(operation)) {
        input << ":resource=" << operation.resourceIndex << ":3";
      } else {
        input << ":resource=none";
      }
      for(const ToneCurveInfo& curve : operation.transferCurves) {
        input << ":curve=" << static_cast<std::uint32_t>(curve.kind) << ":" <<
          static_cast<std::uint32_t>(curve.functionType) << ":" << curve.tableEntryCount <<
          ":" << f32Bits(static_cast<float>(curve.gamma));
        for(double parameter : curve.parameters) {
          input << ":" << f32Bits(static_cast<float>(parameter));
        }
      }
      break;
    case ColorProgramOperationKind::clut3dTriplet:
      input << "clut3d:resource=" << operation.resourceIndex <<
        ":grid=" << operation.clut3d.gridPoints[0] << "," <<
        operation.clut3d.gridPoints[1] << "," <<
        operation.clut3d.gridPoints[2] <<
        ":interpolation=" << static_cast<std::uint32_t>(operation.clut3d.interpolation);
      break;
    case ColorProgramOperationKind::componentAffineTriplet:
    case ColorProgramOperationKind::componentOffsetDivideTriplet:
      input << "params:" << canonicalParameterTriplet(operation.componentAffine.scale) <<
        ":" << canonicalParameterTriplet(operation.componentAffine.offset);
      break;
    case ColorProgramOperationKind::componentClampTriplet:
      input << "params:" << canonicalParameterTriplet(operation.componentClamp.minimum) <<
        ":" << canonicalParameterTriplet(operation.componentClamp.maximum);
      break;
    case ColorProgramOperationKind::componentPowerTriplet:
      input << "params:" << canonicalParameterTriplet(operation.componentPower.exponent) <<
        ":none";
      break;
    case ColorProgramOperationKind::componentMixTriplet:
      input << "params:" << canonicalParameterTriplet(operation.componentMix.target) <<
        ":" << canonicalParameterTriplet(operation.componentMix.amount);
      break;
    case ColorProgramOperationKind::componentSmoothstepTriplet:
      input << "params:" << canonicalParameterTriplet(operation.componentSmoothstep.edge0) <<
        ":" << canonicalParameterTriplet(operation.componentSmoothstep.edge1);
      break;
    case ColorProgramOperationKind::componentGreaterEqualTriplet:
      input << "compare:" <<
        static_cast<std::uint32_t>(operation.componentGreaterEqual.predicate) << ":" <<
        canonicalParameterTriplet(operation.componentGreaterEqual.threshold);
      break;
    case ColorProgramOperationKind::componentSelectTriplet:
      input << "params:" << canonicalParameterTriplet(operation.componentSelect.falseValue) <<
        ":" << canonicalParameterTriplet(operation.componentSelect.trueValue);
      break;
    case ColorProgramOperationKind::componentAddTriplet:
    case ColorProgramOperationKind::componentSubtractTriplet:
    case ColorProgramOperationKind::componentMultiplyTriplet:
    case ColorProgramOperationKind::componentDivideTriplet:
      input << "binary:" << canonicalValueRef(*right);
      break;
    case ColorProgramOperationKind::componentMultiplyAddTriplet:
      input << "multiply-add:" << canonicalValueRef(*right) << ":" <<
        canonicalValueRef(*addend);
      break;
    case ColorProgramOperationKind::componentScaleAroundTriplet:
      input << "scale-around:" << canonicalValueRef(*center) << ":" <<
        canonicalValueRef(*factor);
      break;
    case ColorProgramOperationKind::componentConstructTriplet:
      input << "construct:" << canonicalValueRef(*second) << ":" <<
        canonicalValueRef(*third);
      break;
    case ColorProgramOperationKind::componentSelectValueTriplet:
      input << "select-value:" << canonicalValueRef(*falseValue) << ":" <<
        canonicalValueRef(*trueValue);
      break;
    case ColorProgramOperationKind::componentSwizzleTriplet:
      input << "swizzle:" << operation.componentSwizzle.components[0] << ":" <<
        operation.componentSwizzle.components[1] << ":" <<
        operation.componentSwizzle.components[2];
      break;
    case ColorProgramOperationKind::componentAbsTriplet:
    case ColorProgramOperationKind::componentSqrtTriplet:
    case ColorProgramOperationKind::componentExpTriplet:
    case ColorProgramOperationKind::horizontalMinTriplet:
    case ColorProgramOperationKind::horizontalMaxTriplet:
    case ColorProgramOperationKind::vectorLengthTriplet:
    case ColorProgramOperationKind::horizontalSumTriplet:
    case ColorProgramOperationKind::scalarSplatTriplet:
    case ColorProgramOperationKind::stableRankTriplet:
      input << "none";
      break;
  }
}

ocl::resource::MessagePackValue valuePayloadValue(
  const ColorProgramOperation& operation,
  const std::optional<ExportValueRef>& right,
  const std::optional<ExportValueRef>& addend,
  const std::optional<ExportValueRef>& center,
  const std::optional<ExportValueRef>& factor,
  const std::optional<ExportValueRef>& second,
  const std::optional<ExportValueRef>& third,
  const std::optional<ExportValueRef>& falseValue,
  const std::optional<ExportValueRef>& trueValue
) {
  using ocl::resource::MessagePackValue;
  std::vector<std::pair<std::string, MessagePackValue>> fields;
  switch(operation.kind) {
    case ColorProgramOperationKind::matrix3x3: {
      std::array<std::uint32_t, 9> matrix{};
      for(std::size_t index = 0; index < matrix.size(); ++index) {
        matrix[index] = f32Bits(operation.matrix.values[index]);
      }
      fields = {
        { "kind", MessagePackValue::makeString("matrix3x3") },
        { "matrix3x3", u32ArrayValue(matrix) }
      };
      break;
    }
    case ColorProgramOperationKind::transferEncodeTriplet:
    case ColorProgramOperationKind::transferDecodeTriplet:
    case ColorProgramOperationKind::curveSetTriplet:
      fields = {
        { "kind", MessagePackValue::makeString(
            operation.kind == ColorProgramOperationKind::curveSetTriplet
              ? "curve_set"
              : "transfer_curves"
          ) },
        { "curves", toneCurveArrayValue(operation.transferCurves) }
      };
      if(transferCurvesUseResource(operation)) {
        fields.push_back({ "resource", resourceRefValue(operation.resourceIndex) });
      }
      break;
    case ColorProgramOperationKind::clut3dTriplet:
      fields = {
        { "kind", MessagePackValue::makeString("clut3d") },
        { "resource", resourceRefValue(operation.resourceIndex) },
        { "grid_points", u32ArrayValue(operation.clut3d.gridPoints) },
        { "interpolation", unsignedValue(static_cast<std::uint32_t>(operation.clut3d.interpolation)) }
      };
      break;
    case ColorProgramOperationKind::componentAffineTriplet:
    case ColorProgramOperationKind::componentOffsetDivideTriplet:
      fields = {
        { "kind", MessagePackValue::makeString("parameter_triplets") },
        { "first", parameterTripletValue(operation.componentAffine.scale) },
        { "second", parameterTripletValue(operation.componentAffine.offset) }
      };
      break;
    case ColorProgramOperationKind::componentClampTriplet:
      fields = {
        { "kind", MessagePackValue::makeString("parameter_triplets") },
        { "first", parameterTripletValue(operation.componentClamp.minimum) },
        { "second", parameterTripletValue(operation.componentClamp.maximum) }
      };
      break;
    case ColorProgramOperationKind::componentPowerTriplet:
      fields = {
        { "kind", MessagePackValue::makeString("parameter_triplets") },
        { "first", parameterTripletValue(operation.componentPower.exponent) }
      };
      break;
    case ColorProgramOperationKind::componentMixTriplet:
      fields = {
        { "kind", MessagePackValue::makeString("parameter_triplets") },
        { "first", parameterTripletValue(operation.componentMix.target) },
        { "second", parameterTripletValue(operation.componentMix.amount) }
      };
      break;
    case ColorProgramOperationKind::componentSmoothstepTriplet:
      fields = {
        { "kind", MessagePackValue::makeString("parameter_triplets") },
        { "first", parameterTripletValue(operation.componentSmoothstep.edge0) },
        { "second", parameterTripletValue(operation.componentSmoothstep.edge1) }
      };
      break;
    case ColorProgramOperationKind::componentGreaterEqualTriplet:
      fields = {
        { "kind", MessagePackValue::makeString("comparison") },
        { "threshold", parameterTripletValue(operation.componentGreaterEqual.threshold) },
        { "predicate", unsignedValue(static_cast<std::uint32_t>(
          operation.componentGreaterEqual.predicate
        )) }
      };
      break;
    case ColorProgramOperationKind::componentSelectTriplet:
      fields = {
        { "kind", MessagePackValue::makeString("parameter_triplets") },
        { "first", parameterTripletValue(operation.componentSelect.falseValue) },
        { "second", parameterTripletValue(operation.componentSelect.trueValue) }
      };
      break;
    case ColorProgramOperationKind::componentAddTriplet:
    case ColorProgramOperationKind::componentSubtractTriplet:
    case ColorProgramOperationKind::componentMultiplyTriplet:
    case ColorProgramOperationKind::componentDivideTriplet:
      fields = {
        { "kind", MessagePackValue::makeString("binary") },
        { "right", valueRefValue(*right) }
      };
      break;
    case ColorProgramOperationKind::componentMultiplyAddTriplet:
      fields = {
        { "kind", MessagePackValue::makeString("multiply_add") },
        { "right", valueRefValue(*right) },
        { "addend", valueRefValue(*addend) }
      };
      break;
    case ColorProgramOperationKind::componentScaleAroundTriplet:
      fields = {
        { "kind", MessagePackValue::makeString("scale_around") },
        { "center", valueRefValue(*center) },
        { "factor", valueRefValue(*factor) }
      };
      break;
    case ColorProgramOperationKind::componentSelectValueTriplet:
      fields = {
        { "kind", MessagePackValue::makeString("select_value") },
        { "false_value", valueRefValue(*falseValue) },
        { "true_value", valueRefValue(*trueValue) }
      };
      break;
    case ColorProgramOperationKind::componentSwizzleTriplet:
      fields = {
        { "kind", MessagePackValue::makeString("swizzle") },
        { "components", u32ArrayValue(operation.componentSwizzle.components) }
      };
      break;
    case ColorProgramOperationKind::componentConstructTriplet:
      fields = {
        { "kind", MessagePackValue::makeString("construct") },
        { "second_value", valueRefValue(*second) },
        { "third_value", valueRefValue(*third) }
      };
      break;
    case ColorProgramOperationKind::componentAbsTriplet:
    case ColorProgramOperationKind::componentSqrtTriplet:
    case ColorProgramOperationKind::componentExpTriplet:
    case ColorProgramOperationKind::horizontalMinTriplet:
    case ColorProgramOperationKind::horizontalMaxTriplet:
    case ColorProgramOperationKind::vectorLengthTriplet:
    case ColorProgramOperationKind::horizontalSumTriplet:
    case ColorProgramOperationKind::scalarSplatTriplet:
    case ColorProgramOperationKind::stableRankTriplet:
      fields = {{ "kind", MessagePackValue::makeString("none") }};
      break;
  }
  return MessagePackValue::makeMap(std::move(fields));
}

ExecutionResult colorProgramValueProgramValue(
  const ColorProgram& program,
  ocl::resource::MessagePackValue& output,
  std::string* identityOutput = nullptr,
  std::size_t* operationCountOutput = nullptr
) {
  using ocl::resource::MessagePackValue;
  std::vector<MessagePackValue> values;
  std::vector<MessagePackValue> operations;
  std::vector<MessagePackValue> colorProgramValueJoins;
  values.push_back(MessagePackValue::makeMap({
    { "id", unsignedValue(0U) },
    { "kind", unsignedValue(static_cast<std::uint32_t>(program.inputValueKind)) },
    { "origin_kind", unsignedValue(0U) }
  }));
  ExportValueRef current{ 0, program.inputValueKind };
  std::vector<std::optional<ExportValueRef>> scratch(program.scratchTripletCount);
  std::ostringstream identityInput;
  identityInput.imbue(std::locale::classic());
  identityInput << "coloragent-value-program-v0:resources=" << program.resources.size() <<
    ":input=" << canonicalValueRef(current);

  struct PendingOperation {
    std::uint32_t index = 0;
    ColorProgramOperationKind kind = ColorProgramOperationKind::matrix3x3;
    ExportValueRef source;
    ExportValueRef destination;
    ColorProgramValueKind inputKind = ColorProgramValueKind::colorTriplet;
    ColorProgramValueKind outputKind = ColorProgramValueKind::colorTriplet;
    std::uint32_t scalarParameter = 0;
    MessagePackValue payload;
    std::string payloadIdentity;
  };
  std::vector<PendingOperation> pending;

  for(std::size_t index = 0; index < program.operations.size(); ++index) {
    const ColorProgramOperation& operation = program.operations[index];
    ExportValueRef source;
    ExecutionResult sourceStatus = lookupExportValueRef(
      current,
      scratch,
      operation.source,
      operation.inputValueKind,
      source
    );
    if(!sourceStatus.ok()) {
      return sourceStatus;
    }
    std::optional<ExportValueRef> right;
    std::optional<ExportValueRef> addend;
    std::optional<ExportValueRef> center;
    std::optional<ExportValueRef> factor;
    std::optional<ExportValueRef> second;
    std::optional<ExportValueRef> third;
    std::optional<ExportValueRef> falseValue;
    std::optional<ExportValueRef> trueValue;
    if(operation.kind == ColorProgramOperationKind::componentAddTriplet ||
        operation.kind == ColorProgramOperationKind::componentSubtractTriplet ||
        operation.kind == ColorProgramOperationKind::componentMultiplyTriplet ||
        operation.kind == ColorProgramOperationKind::componentDivideTriplet) {
      ExportValueRef dependency;
      ExecutionResult dependencyStatus = lookupExportValueRef(
        current,
        scratch,
        operation.componentBinary.right,
        operation.componentBinary.rightValueKind,
        dependency
      );
      if(!dependencyStatus.ok()) {
        return dependencyStatus;
      }
      right = dependency;
    } else if(operation.kind == ColorProgramOperationKind::componentMultiplyAddTriplet) {
      ExportValueRef dependency;
      ExecutionResult dependencyStatus = lookupExportValueRef(
        current,
        scratch,
        operation.componentMultiplyAdd.right,
        operation.componentMultiplyAdd.rightValueKind,
        dependency
      );
      if(!dependencyStatus.ok()) {
        return dependencyStatus;
      }
      right = dependency;
      dependencyStatus = lookupExportValueRef(
        current,
        scratch,
        operation.componentMultiplyAdd.addend,
        operation.componentMultiplyAdd.addendValueKind,
        dependency
      );
      if(!dependencyStatus.ok()) {
        return dependencyStatus;
      }
      addend = dependency;
    } else if(operation.kind == ColorProgramOperationKind::componentScaleAroundTriplet) {
      ExportValueRef dependency;
      ExecutionResult dependencyStatus = lookupExportValueRef(
        current,
        scratch,
        operation.componentScaleAround.center,
        operation.componentScaleAround.centerValueKind,
        dependency
      );
      if(!dependencyStatus.ok()) {
        return dependencyStatus;
      }
      center = dependency;
      dependencyStatus = lookupExportValueRef(
        current,
        scratch,
        operation.componentScaleAround.factor,
        operation.componentScaleAround.factorValueKind,
        dependency
      );
      if(!dependencyStatus.ok()) {
        return dependencyStatus;
      }
      factor = dependency;
    } else if(operation.kind == ColorProgramOperationKind::componentConstructTriplet) {
      ExportValueRef dependency;
      ExecutionResult dependencyStatus = lookupExportValueRef(
        current,
        scratch,
        operation.componentConstruct.second,
        operation.componentConstruct.secondValueKind,
        dependency
      );
      if(!dependencyStatus.ok()) {
        return dependencyStatus;
      }
      second = dependency;
      dependencyStatus = lookupExportValueRef(
        current,
        scratch,
        operation.componentConstruct.third,
        operation.componentConstruct.thirdValueKind,
        dependency
      );
      if(!dependencyStatus.ok()) {
        return dependencyStatus;
      }
      third = dependency;
    } else if(operation.kind == ColorProgramOperationKind::componentSelectValueTriplet) {
      ExportValueRef dependency;
      ExecutionResult dependencyStatus = lookupExportValueRef(
        current,
        scratch,
        operation.componentSelectValue.falseValue,
        operation.outputValueKind,
        dependency
      );
      if(!dependencyStatus.ok()) {
        return dependencyStatus;
      }
      falseValue = dependency;
      dependencyStatus = lookupExportValueRef(
        current,
        scratch,
        operation.componentSelectValue.trueValue,
        operation.outputValueKind,
        dependency
      );
      if(!dependencyStatus.ok()) {
        return dependencyStatus;
      }
      trueValue = dependency;
    }

    const ExportValueRef destination{ values.size(), operation.outputValueKind };
    ExecutionResult assignStatus =
      assignExportValueRef(current, scratch, operation.destination, destination);
    if(!assignStatus.ok()) {
      return assignStatus;
    }
    values.push_back(MessagePackValue::makeMap({
      { "id", unsignedValue(destination.id) },
      { "kind", unsignedValue(static_cast<std::uint32_t>(destination.kind)) },
      { "origin_kind", unsignedValue(1U) },
      { "origin_operation_index", unsignedValue(static_cast<std::uint32_t>(pending.size())) }
    }));
    colorProgramValueJoins.push_back(MessagePackValue::makeMap({
      { "color_program_operation_index", unsignedValue(index) },
      { "color_program_value",
        colorProgramTripletValueRefValue(operation.destination, operation.outputValueKind) },
      { "value_program_value", valueRefValue(destination) },
      { "value_program_operation_index", unsignedValue(pending.size()) },
      { "operation_kind", unsignedValue(static_cast<std::uint32_t>(operation.kind)) }
    }));
    std::ostringstream payloadIdentity;
    payloadIdentity.imbue(std::locale::classic());
    appendExportPayloadIdentity(
      payloadIdentity,
      operation,
      right,
      addend,
      center,
      factor,
      second,
      third,
      falseValue,
      trueValue
    );
    pending.push_back(PendingOperation{
      static_cast<std::uint32_t>(pending.size()),
      operation.kind,
      source,
      destination,
      operation.inputValueKind,
      operation.outputValueKind,
      operation.scalarParameter.index,
      valuePayloadValue(operation, right, addend, center, factor, second, third, falseValue, trueValue),
      payloadIdentity.str()
    });
  }

  identityInput << ":output=" << canonicalValueRef(current);
  for(const PendingOperation& operation : pending) {
    identityInput << ":op=" << operation.index << ":kind=" <<
      static_cast<std::uint32_t>(operation.kind) << ":src=" <<
      canonicalValueRef(operation.source) << ":dst=" <<
      canonicalValueRef(operation.destination) << ":scalar=" <<
      operation.scalarParameter << ":in-kind=" <<
      static_cast<std::uint32_t>(operation.inputKind) << ":out-kind=" <<
      static_cast<std::uint32_t>(operation.outputKind) << ":payload=" <<
      operation.payloadIdentity;
    operations.push_back(MessagePackValue::makeMap({
      { "operation_index", unsignedValue(operation.index) },
      { "kind", unsignedValue(static_cast<std::uint32_t>(operation.kind)) },
      { "source", valueRefValue(operation.source) },
      { "destination", valueRefValue(operation.destination) },
      { "scalar_parameter", unsignedValue(operation.scalarParameter) },
      { "input_value_kind", unsignedValue(static_cast<std::uint32_t>(operation.inputKind)) },
      { "output_value_kind", unsignedValue(static_cast<std::uint32_t>(operation.outputKind)) },
      { "payload", operation.payload }
    }));
  }

  const std::string identity =
    digest::blake3PrefixedBase58b12("cgv", bytesOfText(identityInput.str()));
  if(identityOutput != nullptr) {
    *identityOutput = identity;
  }
  if(operationCountOutput != nullptr) {
    *operationCountOutput = pending.size();
  }
  output = MessagePackValue::makeMap({
    { "schema", MessagePackValue::makeString("opencolorlab.coloragent.value-program.v0") },
    { "identity", MessagePackValue::makeString(identity) },
    { "resource_buffer_count", unsignedValue(program.resources.size()) },
    { "input", valueRefValue({ 0, program.inputValueKind }) },
    { "output", valueRefValue(current) },
    { "values", MessagePackValue::makeArray(std::move(values)) },
    { "operations", MessagePackValue::makeArray(std::move(operations)) },
    { "color_program_value_joins", MessagePackValue::makeArray(std::move(colorProgramValueJoins)) }
  });
  return {};
}

constexpr std::string_view kGpuOperationTapeInterpreterBackend =
  "metal.operation-tape-interpreter.v0";

std::string payloadSnapshotIdentity(
  std::string_view prefix,
  std::string_view header,
  const std::vector<std::uint8_t>& bytes
) {
  std::vector<std::uint8_t> input = bytesOfText(header);
  input.insert(input.end(), bytes.begin(), bytes.end());
  return digest::blake3PrefixedBase58b12(prefix, input);
}

std::string executableSourceIdentity(
  const ColorProcessorResourceExportMetadata& metadata
) {
  return metadata.executableSourceIdentity.empty()
    ? metadata.normalizedPhosExecutableIdentity
    : metadata.executableSourceIdentity;
}

ExecutionResult computeColorProcessorGpuBindingState(
  const ColorProcessor& processor,
  const ParameterSnapshot& snapshot,
  const ColorProcessorResourceExportMetadata& metadata,
  std::string_view gpuExecutableIdentity,
  std::string& identity,
  std::string& identityInput
) {
  ColorProcessorResourcePlan plan;
  const ExecutionResult planStatus = describeColorProcessorResources(processor, plan);
  if(!planStatus.ok()) {
    return planStatus;
  }
  ColorProcessorResourcePayloadSet payloadSet;
  const ExecutionResult payloadStatus =
    materializeColorProcessorResources(processor, snapshot, payloadSet);
  if(!payloadStatus.ok()) {
    return payloadStatus;
  }
  std::ostringstream input;
  input.imbue(std::locale::classic());
  input << "coloragent-gpu-binding-state-v0"
    << ":gpu-executable=" << gpuExecutableIdentity
    << ":parameter-snapshot=" << snapshot.identity
    << ":context-snapshot=" << metadata.contextSnapshotIdentity;
  for(std::size_t index = 0; index < plan.descriptors.size(); ++index) {
    const ColorProcessorResourceDescriptor& descriptor = plan.descriptors[index];
    const ColorProcessorResourcePayload& payload = payloadSet.payloads[index];
    const std::string payloadIdentity =
      descriptor.kind == ColorProcessorResourceKind::parameterBuffer
        ? snapshot.identity
        : payloadSnapshotIdentity(
            "crv",
            "coloragent-resource-payload-snapshot-v0:descriptor=" + descriptor.identity +
              ":bytes=" + std::to_string(payload.bytes.size()) + "\n",
            payload.bytes
          );
    input << ":payload=" << descriptor.bindingIndex << ":" << descriptor.identity << ":" <<
      payloadIdentity;
  }
  identityInput = input.str();
  identity = digest::blake3PrefixedBase58b12("cgb", bytesOfText(identityInput));
  return {};
}

ExecutionResult describeColorProcessorGpuExecutable(
  const ColorProcessor& processor,
  const ParameterSnapshot& snapshot,
  ColorProcessorGpuExecutable& output,
  const ColorProcessorResourceExportMetadata& metadata
) {
  return compileColorProcessorGpuExecutable(processor, snapshot, output, metadata);
}

ExecutionResult compileColorProcessorGpuExecutable(
  const ColorProcessor& processor,
  const ParameterSnapshot& snapshot,
  ColorProcessorGpuExecutable& output,
  const ColorProcessorResourceExportMetadata& metadata
) {
  ColorProcessorResourcePlan plan;
  const ExecutionResult planStatus = describeColorProcessorResources(processor, plan);
  if(!planStatus.ok()) {
    return planStatus;
  }
  FinalizedColorProgram physicalProgram;
  const ExecutionResult finalization =
    finalizedPhysicalProgramForProcessor(processor, physicalProgram);
  if(!finalization.ok()) {
    return finalization;
  }
  const ExecutionResult snapshotValidation = validateParameterSnapshot(physicalProgram, snapshot);
  if(!snapshotValidation.ok()) {
    return snapshotValidation;
  }
  ocl::resource::MessagePackValue valueProgram;
  std::string valueProgramIdentity;
  std::size_t valueProgramOperationCount = 0;
  const ExecutionResult valueProgramStatus = colorProgramValueProgramValue(
    physicalProgram.program,
    valueProgram,
    &valueProgramIdentity,
    &valueProgramOperationCount
  );
  if(!valueProgramStatus.ok()) {
    return valueProgramStatus;
  }

  output = {};
  output.executionBackend = std::string(kGpuOperationTapeInterpreterBackend);
  output.resourcePlanIdentity = plan.identity;
  output.physicalProgramIdentity = plan.physicalProgramIdentity;
  output.colorProcessorIdentity = processor.identity;
  output.parameterSnapshotIdentity = snapshot.identity;
  output.authoredProgramIdentity = plan.authoredProgramIdentity;
  output.valueProgramIdentity = valueProgramIdentity;
  output.valueProgramOperationCount = valueProgramOperationCount;
  output.executableSourceIdentity = executableSourceIdentity(metadata);
  output.authoredLinkedProgramIdentity = metadata.authoredLinkedProgramIdentity;
  output.normalizedPhosExecutableIdentity = metadata.normalizedPhosExecutableIdentity;
  output.authoredModuleIdentities = metadata.authoredModuleIdentities;
  output.workingContextIdentity = metadata.workingContextIdentity;
  output.contextSnapshotIdentity = metadata.contextSnapshotIdentity;

  std::ostringstream identityInput;
  identityInput.imbue(std::locale::classic());
  identityInput << "coloragent-gpu-executable-v0"
    << ":backend=" << output.executionBackend
    << ":resource-plan=" << output.resourcePlanIdentity
    << ":physical-program=" << output.physicalProgramIdentity
    << ":color-processor=" << output.colorProcessorIdentity
    << ":authored-program=" << output.authoredProgramIdentity
    << ":executable-source=" << output.executableSourceIdentity
    << ":authored-linked-program=" << output.authoredLinkedProgramIdentity
    << ":normalized-phos-executable=" << output.normalizedPhosExecutableIdentity
    << ":working-context=" << output.workingContextIdentity;
  for(const auto& moduleIdentity : output.authoredModuleIdentities) {
    identityInput << ":module=" << moduleIdentity;
  }
  output.identityInput = identityInput.str();
  output.identity = digest::blake3PrefixedBase58b12("cge", bytesOfText(output.identityInput));
  const ExecutionResult bindingStateStatus = computeColorProcessorGpuBindingState(
    processor,
    snapshot,
    metadata,
    output.identity,
    output.bindingStateIdentity,
    output.bindingStateIdentityInput
  );
  if(!bindingStateStatus.ok()) {
    return bindingStateStatus;
  }
  return {};
}

GeneratedCpuBackendContract defaultGeneratedCpuBackendContract() {
  return {};
}

CallableColorFragmentTargetContract defaultMetalCallableColorFragmentTargetContract() {
  return {};
}

CallableColorFragmentGenerationResult generateCallableColorFragment(
  const ColorProcessor& processor,
  const CallableColorFragmentTargetContract& contract,
  CallableColorFragment& output
) {
  if(contract.target != CallableColorFragmentTargetKind::metal ||
     contract.targetFamily != "metal") {
    return callableFragmentGenerationResult(
      CallableColorFragmentGenerationStatus::unsupportedTarget,
      "ColorAgent callable fragment generation currently supports the Metal target contract"
    );
  }
  if(contract.compilerIdentity.empty() ||
     contract.sourceAbi.empty() ||
     contract.valueAbi.empty() ||
     contract.mathContractIdentity.empty() ||
     contract.targetFeaturesIdentity.empty() ||
     contract.compilationOptionsIdentity.empty()) {
    return callableFragmentGenerationResult(
      CallableColorFragmentGenerationStatus::unsupportedTarget,
      "ColorAgent callable fragment target contract is incomplete"
    );
  }

  FinalizedColorProgram physicalProgram;
  const ExecutionResult finalization =
    finalizedPhysicalProgramForProcessor(processor, physicalProgram);
  if(!finalization.ok()) {
    return callableFragmentGenerationResultFromExecution(
      finalization,
      CallableColorFragmentGenerationStatus::invalidProgram
    );
  }
  if(physicalProgram.program.inputValueKind != ColorProgramValueKind::colorTriplet ||
     physicalProgram.program.outputValueKind != ColorProgramValueKind::colorTriplet) {
    return callableFragmentGenerationResult(
      CallableColorFragmentGenerationStatus::unsupportedTransformTopology,
      "ColorAgent callable fragment currently requires colour-triplet input and output values"
    );
  }
  for(const ColorProgramOperation& operation : physicalProgram.program.operations) {
    if(!callableFragmentOperationSupported(operation)) {
      return callableFragmentGenerationResult(
        CallableColorFragmentGenerationStatus::unsupportedTransformTopology,
        "ColorAgent callable fragment currently supports matrix, transfer and 3D CLUT operations only"
      );
    }
  }

  ColorProcessorResourcePlan plan;
  const ExecutionResult planStatus = describeColorProcessorResources(processor, plan);
  if(!planStatus.ok()) {
    return callableFragmentGenerationResultFromExecution(
      planStatus,
      CallableColorFragmentGenerationStatus::invalidProgram
    );
  }
  ocl::resource::MessagePackValue valueProgram;
  std::string valueProgramIdentity;
  std::size_t valueProgramOperationCount = 0;
  const ExecutionResult valueProgramStatus = colorProgramValueProgramValue(
    physicalProgram.program,
    valueProgram,
    &valueProgramIdentity,
    &valueProgramOperationCount
  );
  if(!valueProgramStatus.ok()) {
    return callableFragmentGenerationResultFromExecution(
      valueProgramStatus,
      CallableColorFragmentGenerationStatus::invalidProgram
    );
  }

  const std::string targetContractIdentity = fragmentTargetContractIdentity(contract);
  const std::string callableSymbol = callableFragmentSymbol(
    physicalProgram.identity + ":" + targetContractIdentity + ":" + contract.sourceAbi
  );
  std::string source;
  try {
    source = metalCallableFragmentSource(physicalProgram, callableSymbol);
  } catch(const std::exception& error) {
    return callableFragmentGenerationResult(
      CallableColorFragmentGenerationStatus::sourceGenerationFailure,
      std::string("ColorAgent callable fragment source generation failed: ") + error.what()
    );
  }
  const std::vector<std::uint8_t> sourceBytes(source.begin(), source.end());
  const std::string sourceHash = digest::blake3Base58b12(sourceBytes);
  const auto sourcePreimage = ocl::resource::MessagePackValue::makeMap({
    { "schema", ocl::resource::MessagePackValue::makeString("opencolorlab.coloragent.callable-fragment-source.v0") },
    { "target_contract_identity", ocl::resource::MessagePackValue::makeString(targetContractIdentity) },
    { "physical_program_identity", ocl::resource::MessagePackValue::makeString(physicalProgram.identity) },
    { "callable_symbol", ocl::resource::MessagePackValue::makeString(callableSymbol) },
    { "source_hash", ocl::resource::MessagePackValue::makeString(sourceHash) },
    { "source_byte_length", unsignedValue(sourceBytes.size()) }
  });
  const std::string sourceIdentity = colorAgentCborIdentity("cfs", sourcePreimage);

  CallableColorFragmentParameterDescriptor parameterBlock;
  parameterBlock.parameterCount = physicalProgram.program.parameters.size();
  parameterBlock.byteLength = std::max(
    kCallableFragmentMinimumBlockBytes,
    physicalProgram.program.parameters.size() * sizeof(float)
  );
  parameterBlock.alignment = kCallableFragmentBlockAlignment;
  parameterBlock.names.reserve(physicalProgram.program.parameters.size());
  parameterBlock.byteOffsets.reserve(physicalProgram.program.parameters.size());
  std::vector<ocl::resource::MessagePackValue> parameterNames;
  parameterNames.reserve(physicalProgram.program.parameters.size());
  std::vector<ocl::resource::MessagePackValue> parameterOffsets;
  parameterOffsets.reserve(physicalProgram.program.parameters.size());
  for(std::size_t index = 0; index < physicalProgram.program.parameters.size(); ++index) {
    const ColorProgramParameter& parameter = physicalProgram.program.parameters[index];
    parameterBlock.names.push_back(parameter.name);
    const std::size_t byteOffset = index * sizeof(float);
    parameterBlock.byteOffsets.push_back(byteOffset);
    parameterNames.push_back(ocl::resource::MessagePackValue::makeString(parameter.name));
    parameterOffsets.push_back(unsignedValue(byteOffset));
  }
  const auto parameterPreimage = ocl::resource::MessagePackValue::makeMap({
    { "schema", ocl::resource::MessagePackValue::makeString("opencolorlab.coloragent.callable-fragment-parameters.v0") },
    { "physical_program_identity", ocl::resource::MessagePackValue::makeString(physicalProgram.identity) },
    { "parameter_count", unsignedValue(parameterBlock.parameterCount) },
    { "byte_length", unsignedValue(parameterBlock.byteLength) },
    { "alignment", unsignedValue(parameterBlock.alignment) },
    { "names", ocl::resource::MessagePackValue::makeArray(std::move(parameterNames)) },
    { "byte_offsets", ocl::resource::MessagePackValue::makeArray(std::move(parameterOffsets)) }
  });
  parameterBlock.identity = colorAgentCborIdentity("cfp", parameterPreimage);

  CallableColorFragmentContextDescriptor runtimeContext;
  runtimeContext.byteLength = kCallableFragmentMinimumBlockBytes;
  runtimeContext.alignment = kCallableFragmentBlockAlignment;
  const auto contextPreimage = ocl::resource::MessagePackValue::makeMap({
    { "schema", ocl::resource::MessagePackValue::makeString("opencolorlab.coloragent.callable-fragment-context.v0") },
    { "byte_length", unsignedValue(runtimeContext.byteLength) },
    { "alignment", unsignedValue(runtimeContext.alignment) }
  });
  runtimeContext.identity = colorAgentCborIdentity("cfc", contextPreimage);

  std::vector<CallableColorFragmentResourceDescriptor> fragmentResources;
  fragmentResources.reserve(physicalProgram.program.resources.size());
  std::vector<ocl::resource::MessagePackValue> resourceValues;
  resourceValues.reserve(physicalProgram.program.resources.size());
  for(std::size_t index = 0; index < physicalProgram.program.resources.size(); ++index) {
    const auto found = std::find_if(
      plan.descriptors.begin(),
      plan.descriptors.end(),
      [&](const ColorProcessorResourceDescriptor& descriptor) {
        return descriptor.kind == ColorProcessorResourceKind::dataBuffer &&
          descriptor.logicalIndex == index;
      }
    );
    if(found == plan.descriptors.end()) {
      return callableFragmentGenerationResult(
        CallableColorFragmentGenerationStatus::invalidProgram,
        "ColorAgent callable fragment resource descriptor was not described by the processor resource plan"
      );
    }
    CallableColorFragmentResourceDescriptor descriptor;
    descriptor.identity = found->identity;
    descriptor.localName = "resource" + std::to_string(index);
    descriptor.logicalIndex = found->logicalIndex;
    descriptor.kind = physicalProgram.program.resources[index].kind;
    descriptor.valueType = found->valueType;
    descriptor.byteLength = found->byteLength;
    descriptor.elementCount = found->elementCount;
    descriptor.elementByteStride = found->elementByteStride;
    resourceValues.push_back(ocl::resource::MessagePackValue::makeMap({
      { "identity", ocl::resource::MessagePackValue::makeString(descriptor.identity) },
      { "local_name", ocl::resource::MessagePackValue::makeString(descriptor.localName) },
      { "logical_index", unsignedValue(descriptor.logicalIndex) },
      { "kind", unsignedValue(static_cast<std::uint32_t>(descriptor.kind)) },
      { "value_type", unsignedValue(static_cast<std::uint32_t>(descriptor.valueType)) },
      { "byte_length", unsignedValue(descriptor.byteLength) },
      { "element_count", unsignedValue(descriptor.elementCount) },
      { "element_byte_stride", unsignedValue(descriptor.elementByteStride) }
    }));
    fragmentResources.push_back(std::move(descriptor));
  }

  std::vector<std::string> capabilities{
    "metal.float3",
    "coloragent.value-program.v0",
    "coloragent.matrix3x3",
    "coloragent.transfer-curves"
  };
  if(!fragmentResources.empty()) {
    capabilities.push_back("coloragent.symbolic-f32-resources");
  }
  const bool usesClut = std::any_of(
    physicalProgram.program.operations.begin(),
    physicalProgram.program.operations.end(),
    [](const ColorProgramOperation& operation) {
      return operation.kind == ColorProgramOperationKind::clut3dTriplet;
    }
  );
  if(usesClut) {
    capabilities.push_back("coloragent.clut3d-triplet");
  }

  const std::string diagnosticMapIdentity = digest::blake3PrefixedBase58b12(
    "cfd",
    bytesOfText(
      "opencolorlab.coloragent.callable-fragment-diagnostics.v0:physical=" +
      physicalProgram.identity + ":resource-plan=" + plan.identity
    )
  );
  const std::vector<ocl::resource::MessagePackValue> capabilityValues = [&] {
    std::vector<ocl::resource::MessagePackValue> values;
    values.reserve(capabilities.size());
    for(const std::string& capability : capabilities) {
      values.push_back(ocl::resource::MessagePackValue::makeString(capability));
    }
    return values;
  }();

  const auto identityPreimage = ocl::resource::MessagePackValue::makeMap({
    { "schema", ocl::resource::MessagePackValue::makeString("opencolorlab.coloragent.callable-fragment.v0") },
    { "target_contract_identity", ocl::resource::MessagePackValue::makeString(targetContractIdentity) },
    { "base_color_program_identity", ocl::resource::MessagePackValue::makeString(processor.finalizedProgram.identity.empty()
        ? processor.program.identity
        : processor.finalizedProgram.identity) },
    { "physical_color_program_identity", ocl::resource::MessagePackValue::makeString(physicalProgram.identity) },
    { "color_processor_identity", ocl::resource::MessagePackValue::makeString(processor.identity) },
    { "value_program_identity", ocl::resource::MessagePackValue::makeString(valueProgramIdentity) },
    { "value_program_operation_count", unsignedValue(valueProgramOperationCount) },
    { "input_domain", unsignedValue(static_cast<std::uint32_t>(physicalProgram.program.inputDomain)) },
    { "output_domain", unsignedValue(static_cast<std::uint32_t>(physicalProgram.program.outputDomain)) },
    { "input_value_kind", unsignedValue(static_cast<std::uint32_t>(physicalProgram.program.inputValueKind)) },
    { "output_value_kind", unsignedValue(static_cast<std::uint32_t>(physicalProgram.program.outputValueKind)) },
    { "callable_symbol", ocl::resource::MessagePackValue::makeString(callableSymbol) },
    { "source_identity", ocl::resource::MessagePackValue::makeString(sourceIdentity) },
    { "parameter_block_identity", ocl::resource::MessagePackValue::makeString(parameterBlock.identity) },
    { "parameter_block_byte_length", unsignedValue(parameterBlock.byteLength) },
    { "parameter_block_alignment", unsignedValue(parameterBlock.alignment) },
    { "runtime_context_identity", ocl::resource::MessagePackValue::makeString(runtimeContext.identity) },
    { "runtime_context_byte_length", unsignedValue(runtimeContext.byteLength) },
    { "runtime_context_alignment", unsignedValue(runtimeContext.alignment) },
    { "resources", ocl::resource::MessagePackValue::makeArray(resourceValues) },
    { "required_target_capabilities", ocl::resource::MessagePackValue::makeArray(capabilityValues) },
    { "numeric_policy", ocl::resource::MessagePackValue::makeString(numericPolicyLabel(processor.policy)) },
    { "conformance_policy", ocl::resource::MessagePackValue::makeString(conformanceLabel(processor.policy)) },
    { "diagnostic_map_identity", ocl::resource::MessagePackValue::makeString(diagnosticMapIdentity) }
  });

  output = {};
  output.identityInput = "deterministic-cbor:opencolorlab.coloragent.callable-fragment.v0";
  output.identity = colorAgentCborIdentity("cff", identityPreimage);
  output.targetContractIdentity = targetContractIdentity;
  output.targetContract = contract;
  output.baseColorProgramIdentity = processor.finalizedProgram.identity.empty()
    ? processor.program.identity
    : processor.finalizedProgram.identity;
  output.physicalColorProgramIdentity = physicalProgram.identity;
  output.colorProcessorIdentity = processor.identity;
  output.valueProgramIdentity = valueProgramIdentity;
  output.valueProgramOperationCount = valueProgramOperationCount;
  output.inputDomain = physicalProgram.program.inputDomain;
  output.outputDomain = physicalProgram.program.outputDomain;
  output.inputValueKind = physicalProgram.program.inputValueKind;
  output.outputValueKind = physicalProgram.program.outputValueKind;
  output.callableSymbol = callableSymbol;
  output.sourceIdentity = sourceIdentity;
  output.source = std::move(source);
  output.parameterBlock = std::move(parameterBlock);
  output.runtimeContext = runtimeContext;
  output.resources = std::move(fragmentResources);
  output.requiredTargetCapabilities = std::move(capabilities);
  output.numericPolicy = numericPolicyLabel(processor.policy);
  output.conformancePolicy = conformanceLabel(processor.policy);
  output.diagnosticMapIdentity = diagnosticMapIdentity;
  return {};
}

CallableTargetArtifactGenerationResult compileCallableTargetArtifact(
  const ColorProgram& program,
  const CallableColorFragmentTargetContract& contract,
  std::string_view sourceComputationIdentity
) {
  CallableTargetArtifactGenerationResult result;
  if(program.identity.empty()) {
    result.processorCompilation.status = ExecutionStatus::invalidProgram;
    result.processorCompilation.reason =
      "ColorAgent callable target artifact compilation requires a ColorProgram identity";
    result.fragmentGeneration.status = CallableColorFragmentGenerationStatus::invalidProgram;
    result.fragmentGeneration.reason = result.processorCompilation.reason;
    result.diagnostics.push_back(result.processorCompilation.reason);
    return result;
  }

  ExecutionPolicy policy;
  policy.precision = ExecutionPrecision::fast;
  policy.conformance = ExecutionConformance::bounded;
  ColorProcessor processor;
  result.processorCompilation = compileScalarColorProcessor(program, processor, policy);
  if(!result.processorCompilation.ok()) {
    result.fragmentGeneration.status = CallableColorFragmentGenerationStatus::invalidProgram;
    result.fragmentGeneration.reason = result.processorCompilation.reason;
    result.diagnostics.push_back(result.processorCompilation.reason);
    return result;
  }

  result.fragmentGeneration = generateCallableColorFragment(
    processor,
    contract,
    result.artifact.fragment
  );
  if(!result.fragmentGeneration.ok()) {
    result.diagnostics.push_back(result.fragmentGeneration.reason);
    return result;
  }

  result.artifact.sourceComputationIdentity = sourceComputationIdentity.empty()
    ? program.identity
    : std::string(sourceComputationIdentity);
  result.artifact.targetContractIdentity = result.artifact.fragment.targetContractIdentity;
  const auto preimage = ocl::resource::MessagePackValue::makeMap({
    { "schema", ocl::resource::MessagePackValue::makeString("opencolorlab.coloragent.callable-target-artifact.v0") },
    { "source_computation_identity", ocl::resource::MessagePackValue::makeString(result.artifact.sourceComputationIdentity) },
    { "color_program_identity", ocl::resource::MessagePackValue::makeString(program.identity) },
    { "target_contract_identity", ocl::resource::MessagePackValue::makeString(result.artifact.targetContractIdentity) },
    { "callable_fragment_identity", ocl::resource::MessagePackValue::makeString(result.artifact.fragment.identity) },
    { "callable_source_identity", ocl::resource::MessagePackValue::makeString(result.artifact.fragment.sourceIdentity) },
    { "parameter_block_identity", ocl::resource::MessagePackValue::makeString(result.artifact.fragment.parameterBlock.identity) }
  });
  result.artifact.identity = colorAgentCborIdentity("cfa", preimage);
  return result;
}

std::string generatedCpuCborIdentity(
  std::string_view prefix,
  const ocl::resource::MessagePackValue& preimage
) {
  return colorAgentCborIdentity(prefix, preimage);
}

std::string colorAgentCborIdentity(
  std::string_view prefix,
  const ocl::resource::MessagePackValue& preimage
) {
  const std::vector<std::uint8_t> bytes = ocl::resource::encodeDeterministicCbor(preimage);
  return digest::blake3PrefixedBase58b12(prefix, bytes);
}

ExecutionResult describeGeneratedCpuSchedulePlan(
  const GeneratedCpuBackendContract& contract,
  GeneratedCpuSchedulePlan& output
) {
  if(contract.backend.empty() ||
     contract.scheduleIdentity.empty() ||
     contract.mathContractIdentity.empty() ||
     contract.bufferAbi.empty()) {
    return invalidColorProgram("ColorAgent generated CPU schedule plan requires backend, schedule, math contract and buffer ABI");
  }
  output = {};
  output.backend = contract.backend;
  output.scheduleIdentity = contract.scheduleIdentity;
  output.bufferAbi = contract.bufferAbi;
  output.targetFeaturesIdentity = "coloragent.cpu.target.generic.v0";
  output.traversalIdentity = contract.scheduleIdentity == "coloragent.cpu.scalar-unrolled4-pixel-loop.v0"
    ? "coloragent.cpu.traversal.linear-pixels-unrolled4.v0"
    : "coloragent.cpu.traversal.linear-pixels.v0";
  output.parallelismIdentity = "coloragent.cpu.parallelism.caller-single-thread.v0";
  output.mathContractIdentity = contract.mathContractIdentity;
  output.vectorWidth = contract.scheduleIdentity == "coloragent.cpu.scalar-unrolled4-pixel-loop.v0" ? 4 : 1;
  output.tileWidth = 0;
  output.tileHeight = 1;
  output.rowsPerChunk = 1;

  const auto preimage = ocl::resource::MessagePackValue::makeMap({
    { "schema", ocl::resource::MessagePackValue::makeString("opencolorlab.coloragent.generated-cpu-schedule-plan.v0") },
    { "backend", ocl::resource::MessagePackValue::makeString(output.backend) },
    { "schedule_identity", ocl::resource::MessagePackValue::makeString(output.scheduleIdentity) },
    { "target_features_identity", ocl::resource::MessagePackValue::makeString(output.targetFeaturesIdentity) },
    { "traversal_identity", ocl::resource::MessagePackValue::makeString(output.traversalIdentity) },
    { "parallelism_identity", ocl::resource::MessagePackValue::makeString(output.parallelismIdentity) },
    { "math_contract_identity", ocl::resource::MessagePackValue::makeString(output.mathContractIdentity) },
    { "buffer_abi", ocl::resource::MessagePackValue::makeString(output.bufferAbi) },
    { "vector_width", unsignedValue(output.vectorWidth) },
    { "tile_width", unsignedValue(output.tileWidth) },
    { "tile_height", unsignedValue(output.tileHeight) },
    { "rows_per_chunk", unsignedValue(output.rowsPerChunk) }
  });
  output.identityInput = "deterministic-cbor:opencolorlab.coloragent.generated-cpu-schedule-plan.v0";
  output.identity = generatedCpuCborIdentity("ccs", preimage);
  return {};
}

namespace {

struct GeneratedCpuPreparedProgram {
  const ColorProcessor& processor;
  const ParameterSnapshot& snapshot;
  const GeneratedCpuSchedulePlan& schedulePlan;
};

[[nodiscard]] std::string cppFloat(float value) {
  if(!std::isfinite(value)) {
    throw std::runtime_error("unsupported_program: generated CPU backend requires finite constants");
  }
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::setprecision(9) << value << "f";
  std::string literal = out.str();
  if(literal.find_first_of(".eE") == std::string::npos) {
    literal.insert(literal.size() - 1, ".0");
  }
  return literal;
}

[[nodiscard]] std::string cppDoubleAsFloat(double value) {
  return cppFloat(static_cast<float>(value));
}

struct GeneratedCpuConstant {
  bool known = false;
  std::array<float, 3> value{};
};

struct GeneratedCpuOperationPlan {
  std::vector<ocl::coloragent::ColorProgramTripletValueRef> dependencies;
  GeneratedCpuConstant output;
  bool uniformOutput = false;
  bool splatOutput = false;
};

struct GeneratedCpuPlan {
  std::vector<const ocl::coloragent::ColorProgramOperation*> operations;
  std::vector<const ocl::coloragent::ColorProgramOperation*> uniformOperations;
  std::vector<GeneratedCpuConstant> constantScratch;
  std::vector<bool> uniformScratch;
  std::vector<bool> pixelScratch;
  std::vector<bool> splatScratch;
};

[[nodiscard]] std::string cppRef(
  ocl::coloragent::ColorProgramTripletValueRef ref,
  std::size_t component,
  std::span<const GeneratedCpuConstant> constantScratch = {},
  const std::vector<bool>* uniformScratch = nullptr,
  const std::vector<bool>* splatScratch = nullptr
) {
  if(ref.location == ocl::coloragent::ColorProgramTripletLocation::current) {
    return std::string("c") + std::to_string(component);
  }
  if(ref.index < constantScratch.size() && constantScratch[ref.index].known) {
    return cppFloat(constantScratch[ref.index].value[component]);
  }
  if(uniformScratch != nullptr &&
     ref.index < uniformScratch->size() &&
     (*uniformScratch)[ref.index]) {
    if(splatScratch != nullptr &&
       ref.index < splatScratch->size() &&
       (*splatScratch)[ref.index]) {
      return "uniforms.s" + std::to_string(ref.index);
    }
    return "uniforms.s" + std::to_string(ref.index) + "_" + std::to_string(component);
  }
  if(splatScratch != nullptr &&
     ref.index < splatScratch->size() &&
     (*splatScratch)[ref.index]) {
    return "s" + std::to_string(ref.index);
  }
  return "s" + std::to_string(ref.index) + "_" + std::to_string(component);
}

[[nodiscard]] std::string cppParam(
  const ocl::coloragent::ColorProgram& program,
  const ocl::coloragent::ParameterSnapshot& snapshot,
  const ocl::coloragent::ColorProgramTripletParameterRefs& refs,
  std::size_t component
) {
  const auto index = refs.values[component].index;
  if(index < program.parameters.size() &&
     index < snapshot.values.size() &&
     program.parameters[index].bindingKind == ocl::coloragent::ColorProgramParameterBindingKind::constant) {
    return cppFloat(static_cast<float>(snapshot.values[index]));
  }
  return "params.k" + std::to_string(index);
}

[[nodiscard]] std::string cppParam(
  const ocl::coloragent::ColorProgram& program,
  const ocl::coloragent::ParameterSnapshot& snapshot,
  ocl::coloragent::ColorProgramParameterRef ref
) {
  if(ref.index < program.parameters.size() &&
     ref.index < snapshot.values.size() &&
     program.parameters[ref.index].bindingKind == ocl::coloragent::ColorProgramParameterBindingKind::constant) {
    return cppFloat(static_cast<float>(snapshot.values[ref.index]));
  }
  return "params.k" + std::to_string(ref.index);
}

void emitAssignTriplet(
  std::ostringstream& out,
  ocl::coloragent::ColorProgramTripletValueRef destination,
  const std::array<std::string, 3>& values,
  const std::vector<bool>* uniformScratch = nullptr,
  const std::vector<bool>* splatScratch = nullptr
) {
  if(destination.location == ocl::coloragent::ColorProgramTripletLocation::scratch &&
     splatScratch != nullptr &&
     destination.index < splatScratch->size() &&
     (*splatScratch)[destination.index]) {
    out << "    " << cppRef(destination, 0, {}, uniformScratch, splatScratch) << " = " << values[0] << ";\n";
    return;
  }
  for(std::size_t component = 0; component < 3; ++component) {
    out << "    " << cppRef(destination, component, {}, uniformScratch, splatScratch) << " = " << values[component] << ";\n";
  }
}

[[nodiscard]] std::string cppCompare(
  const std::string& left,
  const std::string& right,
  ocl::coloragent::ColorProgramComparisonPredicate predicate
) {
  switch(predicate) {
    case ocl::coloragent::ColorProgramComparisonPredicate::greaterEqual:
      return "(" + left + " >= " + right + ")";
    case ocl::coloragent::ColorProgramComparisonPredicate::greaterThan:
      return "(" + left + " > " + right + ")";
    case ocl::coloragent::ColorProgramComparisonPredicate::lessEqual:
      return "(" + left + " <= " + right + ")";
    case ocl::coloragent::ColorProgramComparisonPredicate::lessThan:
      return "(" + left + " < " + right + ")";
  }
  return "false";
}

[[nodiscard]] std::string cppTransfer(
  const std::string& value,
  const ocl::coloragent::ToneCurveInfo& curve,
  bool encode
) {
  switch(curve.kind) {
    case ocl::coloragent::ToneCurveKind::identity:
      return "std::max(0.0f, " + value + ")";
    case ocl::coloragent::ToneCurveKind::gamma: {
      const float exponent = encode
        ? static_cast<float>(1.0 / curve.gamma)
        : static_cast<float>(curve.gamma);
      return "std::pow(std::max(0.0f, " + value + "), " + cppFloat(exponent) + ")";
    }
    case ocl::coloragent::ToneCurveKind::table:
    case ocl::coloragent::ToneCurveKind::parametric:
      throw std::runtime_error("unsupported_program: generated CPU backend supports identity/gamma transfer curves only");
  }
  return value;
}

void markLiveValue(
  ocl::coloragent::ColorProgramTripletValueRef ref,
  bool& liveCurrent,
  std::vector<bool>& liveScratch
) {
  if(ref.location == ocl::coloragent::ColorProgramTripletLocation::current) {
    liveCurrent = true;
    return;
  }
  if(ref.index < liveScratch.size()) {
    liveScratch[ref.index] = true;
  }
}

[[nodiscard]] std::vector<ocl::coloragent::ColorProgramTripletValueRef> generatedCpuOperationDependencies(
  const ocl::coloragent::ColorProgramOperation& operation,
  const GeneratedCpuConstant& source = {}
) {
  std::vector<ocl::coloragent::ColorProgramTripletValueRef> dependencies;
  if(operation.kind != ocl::coloragent::ColorProgramOperationKind::scalarSplatTriplet) {
    dependencies.push_back(operation.source);
  }
  switch(operation.kind) {
    case ocl::coloragent::ColorProgramOperationKind::componentAddTriplet:
    case ocl::coloragent::ColorProgramOperationKind::componentSubtractTriplet:
    case ocl::coloragent::ColorProgramOperationKind::componentMultiplyTriplet:
    case ocl::coloragent::ColorProgramOperationKind::componentDivideTriplet:
      dependencies.push_back(operation.componentBinary.right);
      break;
    case ocl::coloragent::ColorProgramOperationKind::componentMultiplyAddTriplet:
      dependencies.push_back(operation.componentMultiplyAdd.right);
      dependencies.push_back(operation.componentMultiplyAdd.addend);
      break;
    case ocl::coloragent::ColorProgramOperationKind::componentScaleAroundTriplet:
      dependencies.push_back(operation.componentScaleAround.center);
      dependencies.push_back(operation.componentScaleAround.factor);
      break;
    case ocl::coloragent::ColorProgramOperationKind::componentConstructTriplet:
      dependencies.push_back(operation.componentConstruct.second);
      dependencies.push_back(operation.componentConstruct.third);
      break;
    case ocl::coloragent::ColorProgramOperationKind::componentSelectValueTriplet:
      if(source.known) {
        for(float mask : source.value) {
          dependencies.push_back(
            mask >= 0.5f
              ? operation.componentSelectValue.trueValue
              : operation.componentSelectValue.falseValue
          );
        }
      } else {
        dependencies.push_back(operation.componentSelectValue.falseValue);
        dependencies.push_back(operation.componentSelectValue.trueValue);
      }
      break;
    default:
      break;
  }
  return dependencies;
}

struct GeneratedCpuValueState {
  bool uniform = false;
  bool splat = false;
};

[[nodiscard]] GeneratedCpuConstant readGeneratedCpuConstant(
  ocl::coloragent::ColorProgramTripletValueRef ref,
  const GeneratedCpuConstant& current,
  std::span<const GeneratedCpuConstant> scratch
);

[[nodiscard]] GeneratedCpuValueState readGeneratedCpuValueState(
  ocl::coloragent::ColorProgramTripletValueRef ref,
  const GeneratedCpuValueState& current,
  std::span<const GeneratedCpuValueState> scratch
) {
  if(ref.location == ocl::coloragent::ColorProgramTripletLocation::current) {
    return current;
  }
  if(ref.index < scratch.size()) {
    return scratch[ref.index];
  }
  return {};
}

void writeGeneratedCpuValueState(
  ocl::coloragent::ColorProgramTripletValueRef ref,
  GeneratedCpuValueState value,
  GeneratedCpuValueState& current,
  std::span<GeneratedCpuValueState> scratch
) {
  if(ref.location == ocl::coloragent::ColorProgramTripletLocation::current) {
    current = value;
    return;
  }
  if(ref.index < scratch.size()) {
    scratch[ref.index] = value;
  }
}

[[nodiscard]] bool generatedCpuDependenciesUniform(
  std::span<const ocl::coloragent::ColorProgramTripletValueRef> dependencies,
  const GeneratedCpuValueState& current,
  std::span<const GeneratedCpuValueState> scratch
) {
  return std::all_of(dependencies.begin(), dependencies.end(), [&](auto dependency) {
    return readGeneratedCpuValueState(dependency, current, scratch).uniform;
  });
}

[[nodiscard]] bool generatedCpuConstantIsSplat(const GeneratedCpuConstant& value) {
  return value.known && value.value[0] == value.value[1] && value.value[0] == value.value[2];
}

[[nodiscard]] bool generatedCpuValueRefsEqual(
  ocl::coloragent::ColorProgramTripletValueRef first,
  ocl::coloragent::ColorProgramTripletValueRef second
) {
  return first.location == second.location && first.index == second.index;
}

[[nodiscard]] bool generatedCpuParameterRefsSplat(
  const ocl::coloragent::ColorProgram& program,
  const ocl::coloragent::ParameterSnapshot& snapshot,
  const ocl::coloragent::ColorProgramTripletParameterRefs& refs
) {
  if(refs.values[0].index == refs.values[1].index &&
     refs.values[0].index == refs.values[2].index) {
    return true;
  }
  const auto constantValue = [&](std::uint32_t index) -> std::optional<float> {
    if(index >= program.parameters.size() || index >= snapshot.values.size()) {
      return std::nullopt;
    }
    if(program.parameters[index].bindingKind != ocl::coloragent::ColorProgramParameterBindingKind::constant) {
      return std::nullopt;
    }
    return static_cast<float>(snapshot.values[index]);
  };
  const auto first = constantValue(refs.values[0].index);
  const auto second = constantValue(refs.values[1].index);
  const auto third = constantValue(refs.values[2].index);
  return first && second && third && *first == *second && *first == *third;
}

[[nodiscard]] bool generatedCpuValueRefSplat(
  ocl::coloragent::ColorProgramTripletValueRef ref,
  const GeneratedCpuConstant& current,
  std::span<const GeneratedCpuConstant> constantScratch,
  const GeneratedCpuValueState& currentState,
  std::span<const GeneratedCpuValueState> scratchState
) {
  const auto constant = readGeneratedCpuConstant(ref, current, constantScratch);
  if(constant.known) {
    return generatedCpuConstantIsSplat(constant);
  }
  return readGeneratedCpuValueState(ref, currentState, scratchState).splat;
}

[[nodiscard]] bool generatedCpuOperationOutputSplat(
  const ocl::coloragent::ColorProgram& program,
  const ocl::coloragent::ColorProgramOperation& operation,
  const ocl::coloragent::ParameterSnapshot& snapshot,
  const GeneratedCpuConstant& current,
  std::span<const GeneratedCpuConstant> constantScratch,
  const GeneratedCpuValueState& currentState,
  std::span<const GeneratedCpuValueState> scratchState
) {
  if(operation.outputValueKind == ocl::coloragent::ColorProgramValueKind::rankTriplet) {
    return false;
  }
  const auto sourceSplat =
    generatedCpuValueRefSplat(operation.source, current, constantScratch, currentState, scratchState);
  switch(operation.kind) {
    case ocl::coloragent::ColorProgramOperationKind::scalarSplatTriplet:
    case ocl::coloragent::ColorProgramOperationKind::horizontalMinTriplet:
    case ocl::coloragent::ColorProgramOperationKind::horizontalMaxTriplet:
    case ocl::coloragent::ColorProgramOperationKind::horizontalSumTriplet:
    case ocl::coloragent::ColorProgramOperationKind::vectorLengthTriplet:
      return true;
    case ocl::coloragent::ColorProgramOperationKind::componentAffineTriplet:
    case ocl::coloragent::ColorProgramOperationKind::componentOffsetDivideTriplet:
      return sourceSplat &&
        generatedCpuParameterRefsSplat(program, snapshot, operation.componentAffine.scale) &&
        generatedCpuParameterRefsSplat(program, snapshot, operation.componentAffine.offset);
    case ocl::coloragent::ColorProgramOperationKind::componentClampTriplet:
      return sourceSplat &&
        generatedCpuParameterRefsSplat(program, snapshot, operation.componentClamp.minimum) &&
        generatedCpuParameterRefsSplat(program, snapshot, operation.componentClamp.maximum);
    case ocl::coloragent::ColorProgramOperationKind::componentPowerTriplet:
      return sourceSplat && generatedCpuParameterRefsSplat(program, snapshot, operation.componentPower.exponent);
    case ocl::coloragent::ColorProgramOperationKind::componentSmoothstepTriplet:
      return sourceSplat &&
        generatedCpuParameterRefsSplat(program, snapshot, operation.componentSmoothstep.edge0) &&
        generatedCpuParameterRefsSplat(program, snapshot, operation.componentSmoothstep.edge1);
    case ocl::coloragent::ColorProgramOperationKind::componentMixTriplet:
      return sourceSplat &&
        generatedCpuParameterRefsSplat(program, snapshot, operation.componentMix.target) &&
        generatedCpuParameterRefsSplat(program, snapshot, operation.componentMix.amount);
    case ocl::coloragent::ColorProgramOperationKind::componentGreaterEqualTriplet:
      return sourceSplat && generatedCpuParameterRefsSplat(program, snapshot, operation.componentGreaterEqual.threshold);
    case ocl::coloragent::ColorProgramOperationKind::componentSelectTriplet:
      return sourceSplat &&
        generatedCpuParameterRefsSplat(program, snapshot, operation.componentSelect.falseValue) &&
        generatedCpuParameterRefsSplat(program, snapshot, operation.componentSelect.trueValue);
    case ocl::coloragent::ColorProgramOperationKind::componentAbsTriplet:
    case ocl::coloragent::ColorProgramOperationKind::componentSqrtTriplet:
    case ocl::coloragent::ColorProgramOperationKind::componentExpTriplet:
      return sourceSplat;
    case ocl::coloragent::ColorProgramOperationKind::componentAddTriplet:
    case ocl::coloragent::ColorProgramOperationKind::componentSubtractTriplet:
    case ocl::coloragent::ColorProgramOperationKind::componentMultiplyTriplet:
    case ocl::coloragent::ColorProgramOperationKind::componentDivideTriplet:
      return sourceSplat &&
        generatedCpuValueRefSplat(
          operation.componentBinary.right,
          current,
          constantScratch,
          currentState,
          scratchState
        );
    case ocl::coloragent::ColorProgramOperationKind::componentMultiplyAddTriplet:
      return sourceSplat &&
        generatedCpuValueRefSplat(operation.componentMultiplyAdd.right, current, constantScratch, currentState, scratchState) &&
        generatedCpuValueRefSplat(operation.componentMultiplyAdd.addend, current, constantScratch, currentState, scratchState);
    case ocl::coloragent::ColorProgramOperationKind::componentScaleAroundTriplet:
      return sourceSplat &&
        generatedCpuValueRefSplat(operation.componentScaleAround.center, current, constantScratch, currentState, scratchState) &&
        generatedCpuValueRefSplat(operation.componentScaleAround.factor, current, constantScratch, currentState, scratchState);
    case ocl::coloragent::ColorProgramOperationKind::componentSelectValueTriplet:
      return sourceSplat &&
        generatedCpuValueRefSplat(operation.componentSelectValue.falseValue, current, constantScratch, currentState, scratchState) &&
        generatedCpuValueRefSplat(operation.componentSelectValue.trueValue, current, constantScratch, currentState, scratchState);
    case ocl::coloragent::ColorProgramOperationKind::componentSwizzleTriplet:
      return sourceSplat ||
        (operation.componentSwizzle.components[0] == operation.componentSwizzle.components[1] &&
          operation.componentSwizzle.components[0] == operation.componentSwizzle.components[2]);
    case ocl::coloragent::ColorProgramOperationKind::componentConstructTriplet:
      return generatedCpuValueRefsEqual(operation.source, operation.componentConstruct.second) &&
        generatedCpuValueRefsEqual(operation.source, operation.componentConstruct.third);
    case ocl::coloragent::ColorProgramOperationKind::matrix3x3:
    case ocl::coloragent::ColorProgramOperationKind::transferEncodeTriplet:
    case ocl::coloragent::ColorProgramOperationKind::transferDecodeTriplet:
    case ocl::coloragent::ColorProgramOperationKind::curveSetTriplet:
    case ocl::coloragent::ColorProgramOperationKind::clut3dTriplet:
    case ocl::coloragent::ColorProgramOperationKind::stableRankTriplet:
      return false;
  }
  return false;
}

[[nodiscard]] bool generatedCpuIdentityMatrix(const ocl::coloragent::ColorProgramOperation& operation) {
  if(operation.kind != ocl::coloragent::ColorProgramOperationKind::matrix3x3) {
    return false;
  }
  constexpr std::array<double, 9> identity = {
    1.0, 0.0, 0.0,
    0.0, 1.0, 0.0,
    0.0, 0.0, 1.0
  };
  for(std::size_t index = 0; index < identity.size(); ++index) {
    if(operation.matrix.values[index] != identity[index]) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] GeneratedCpuConstant readGeneratedCpuConstant(
  ocl::coloragent::ColorProgramTripletValueRef ref,
  const GeneratedCpuConstant& current,
  std::span<const GeneratedCpuConstant> scratch
) {
  if(ref.location == ocl::coloragent::ColorProgramTripletLocation::current) {
    return current;
  }
  if(ref.index < scratch.size()) {
    return scratch[ref.index];
  }
  return {};
}

void writeGeneratedCpuConstant(
  ocl::coloragent::ColorProgramTripletValueRef ref,
  GeneratedCpuConstant value,
  GeneratedCpuConstant& current,
  std::span<GeneratedCpuConstant> scratch
) {
  if(ref.location == ocl::coloragent::ColorProgramTripletLocation::current) {
    current = value;
    return;
  }
  if(ref.index < scratch.size()) {
    scratch[ref.index] = value;
  }
}

[[nodiscard]] std::array<float, 3> generatedCpuSnapshotTriplet(
  const ocl::coloragent::ParameterSnapshot& snapshot,
  const ocl::coloragent::ColorProgramTripletParameterRefs& refs
) {
  const auto read = [&](std::uint32_t index) {
    if(index >= snapshot.values.size()) {
      throw std::runtime_error("unsupported_program: generated CPU parameter reference exceeds snapshot");
    }
    return static_cast<float>(snapshot.values[index]);
  };
  return {
    read(refs.values[0].index),
    read(refs.values[1].index),
    read(refs.values[2].index)
  };
}

[[nodiscard]] bool generatedCpuFoldableParameter(
  const ocl::coloragent::ColorProgram& program,
  ocl::coloragent::ColorProgramParameterRef ref
) {
  return ref.index < program.parameters.size() &&
    program.parameters[ref.index].bindingKind == ocl::coloragent::ColorProgramParameterBindingKind::constant;
}

[[nodiscard]] bool generatedCpuFoldableParameters(
  const ocl::coloragent::ColorProgram& program,
  const ocl::coloragent::ColorProgramTripletParameterRefs& refs
) {
  return std::all_of(refs.values.begin(), refs.values.end(), [&](auto ref) {
    return generatedCpuFoldableParameter(program, ref);
  });
}

[[nodiscard]] bool generatedCpuOperationParametersFoldable(
  const ocl::coloragent::ColorProgram& program,
  const ocl::coloragent::ColorProgramOperation& operation
) {
  switch(operation.kind) {
    case ocl::coloragent::ColorProgramOperationKind::scalarSplatTriplet:
      return generatedCpuFoldableParameter(program, operation.scalarParameter);
    case ocl::coloragent::ColorProgramOperationKind::componentAffineTriplet:
    case ocl::coloragent::ColorProgramOperationKind::componentOffsetDivideTriplet:
      return generatedCpuFoldableParameters(program, operation.componentAffine.scale) &&
        generatedCpuFoldableParameters(program, operation.componentAffine.offset);
    case ocl::coloragent::ColorProgramOperationKind::componentClampTriplet:
      return generatedCpuFoldableParameters(program, operation.componentClamp.minimum) &&
        generatedCpuFoldableParameters(program, operation.componentClamp.maximum);
    case ocl::coloragent::ColorProgramOperationKind::componentPowerTriplet:
      return generatedCpuFoldableParameters(program, operation.componentPower.exponent);
    case ocl::coloragent::ColorProgramOperationKind::componentMixTriplet:
      return generatedCpuFoldableParameters(program, operation.componentMix.target) &&
        generatedCpuFoldableParameters(program, operation.componentMix.amount);
    case ocl::coloragent::ColorProgramOperationKind::componentSmoothstepTriplet:
      return generatedCpuFoldableParameters(program, operation.componentSmoothstep.edge0) &&
        generatedCpuFoldableParameters(program, operation.componentSmoothstep.edge1);
    case ocl::coloragent::ColorProgramOperationKind::componentGreaterEqualTriplet:
      return generatedCpuFoldableParameters(program, operation.componentGreaterEqual.threshold);
    case ocl::coloragent::ColorProgramOperationKind::componentSelectTriplet:
      return generatedCpuFoldableParameters(program, operation.componentSelect.falseValue) &&
        generatedCpuFoldableParameters(program, operation.componentSelect.trueValue);
    default:
      return true;
  }
}

[[nodiscard]] float generatedCpuClamp(float value, float minimum, float maximum) {
  return std::clamp(value, minimum, maximum);
}

[[nodiscard]] float generatedCpuSmoothstep(float edge0, float edge1, float value) {
  const float t = std::clamp((value - edge0) / (edge1 - edge0), 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

[[nodiscard]] bool generatedCpuCompare(
  float left,
  float right,
  ocl::coloragent::ColorProgramComparisonPredicate predicate
) {
  switch(predicate) {
    case ocl::coloragent::ColorProgramComparisonPredicate::greaterEqual: return left >= right;
    case ocl::coloragent::ColorProgramComparisonPredicate::greaterThan: return left > right;
    case ocl::coloragent::ColorProgramComparisonPredicate::lessEqual: return left <= right;
    case ocl::coloragent::ColorProgramComparisonPredicate::lessThan: return left < right;
  }
  return false;
}

[[nodiscard]] GeneratedCpuConstant evaluateGeneratedCpuConstant(
  const ocl::coloragent::ColorProgramOperation& operation,
  const ocl::coloragent::ParameterSnapshot& snapshot,
  const GeneratedCpuConstant& source,
  const GeneratedCpuConstant& right = {},
  const GeneratedCpuConstant& extra = {}
) {
  GeneratedCpuConstant output;
  if(operation.kind == ocl::coloragent::ColorProgramOperationKind::scalarSplatTriplet) {
    if(operation.scalarParameter.index >= snapshot.values.size()) {
      throw std::runtime_error("unsupported_program: generated CPU scalar parameter exceeds snapshot");
    }
    const float value = static_cast<float>(snapshot.values[operation.scalarParameter.index]);
    output.known = true;
    output.value = { value, value, value };
    return output;
  }
  if(operation.kind == ocl::coloragent::ColorProgramOperationKind::componentAffineTriplet) {
    const auto scale = generatedCpuSnapshotTriplet(snapshot, operation.componentAffine.scale);
    const auto offset = generatedCpuSnapshotTriplet(snapshot, operation.componentAffine.offset);
    if(scale[0] == 0.0f && scale[1] == 0.0f && scale[2] == 0.0f) {
      output.known = true;
      output.value = { offset[0], offset[1], offset[2] };
      return output;
    }
  }
  if(operation.kind == ocl::coloragent::ColorProgramOperationKind::componentMixTriplet) {
    const auto target = generatedCpuSnapshotTriplet(snapshot, operation.componentMix.target);
    const auto amount = generatedCpuSnapshotTriplet(snapshot, operation.componentMix.amount);
    if(amount[0] == 1.0f && amount[1] == 1.0f && amount[2] == 1.0f) {
      output.known = true;
      output.value = { target[0], target[1], target[2] };
      return output;
    }
  }
  if(operation.kind == ocl::coloragent::ColorProgramOperationKind::componentSelectTriplet && source.known) {
    const auto trueValue = generatedCpuSnapshotTriplet(snapshot, operation.componentSelect.trueValue);
    const auto falseValue = generatedCpuSnapshotTriplet(snapshot, operation.componentSelect.falseValue);
    output.known = true;
    output.value = {
      source.value[0] >= 0.5f ? trueValue[0] : falseValue[0],
      source.value[1] >= 0.5f ? trueValue[1] : falseValue[1],
      source.value[2] >= 0.5f ? trueValue[2] : falseValue[2]
    };
    return output;
  }
  if(!source.known) {
    return output;
  }
  const auto& value = source.value;
  output.known = true;
  switch(operation.kind) {
    case ocl::coloragent::ColorProgramOperationKind::matrix3x3:
      output.value = {
        static_cast<float>(operation.matrix.values[0]) * value[0] +
          static_cast<float>(operation.matrix.values[1]) * value[1] +
          static_cast<float>(operation.matrix.values[2]) * value[2],
        static_cast<float>(operation.matrix.values[3]) * value[0] +
          static_cast<float>(operation.matrix.values[4]) * value[1] +
          static_cast<float>(operation.matrix.values[5]) * value[2],
        static_cast<float>(operation.matrix.values[6]) * value[0] +
          static_cast<float>(operation.matrix.values[7]) * value[1] +
          static_cast<float>(operation.matrix.values[8]) * value[2]
      };
      break;
    case ocl::coloragent::ColorProgramOperationKind::componentAffineTriplet: {
      const auto scale = generatedCpuSnapshotTriplet(snapshot, operation.componentAffine.scale);
      const auto offset = generatedCpuSnapshotTriplet(snapshot, operation.componentAffine.offset);
      output.value = {
        value[0] * scale[0] + offset[0],
        value[1] * scale[1] + offset[1],
        value[2] * scale[2] + offset[2]
      };
      break;
    }
    case ocl::coloragent::ColorProgramOperationKind::componentOffsetDivideTriplet: {
      const auto scale = generatedCpuSnapshotTriplet(snapshot, operation.componentAffine.scale);
      const auto offset = generatedCpuSnapshotTriplet(snapshot, operation.componentAffine.offset);
      if(scale[0] == 0.0f || scale[1] == 0.0f || scale[2] == 0.0f) return {};
      output.value = {
        (value[0] + offset[0]) / scale[0],
        (value[1] + offset[1]) / scale[1],
        (value[2] + offset[2]) / scale[2]
      };
      break;
    }
    case ocl::coloragent::ColorProgramOperationKind::componentClampTriplet: {
      const auto minimum = generatedCpuSnapshotTriplet(snapshot, operation.componentClamp.minimum);
      const auto maximum = generatedCpuSnapshotTriplet(snapshot, operation.componentClamp.maximum);
      output.value = {
        generatedCpuClamp(value[0], minimum[0], maximum[0]),
        generatedCpuClamp(value[1], minimum[1], maximum[1]),
        generatedCpuClamp(value[2], minimum[2], maximum[2])
      };
      break;
    }
    case ocl::coloragent::ColorProgramOperationKind::componentPowerTriplet: {
      if(value[0] < 0.0f || value[1] < 0.0f || value[2] < 0.0f) return {};
      const auto exponent = generatedCpuSnapshotTriplet(snapshot, operation.componentPower.exponent);
      output.value = {
        std::pow(value[0], exponent[0]),
        std::pow(value[1], exponent[1]),
        std::pow(value[2], exponent[2])
      };
      break;
    }
    case ocl::coloragent::ColorProgramOperationKind::componentMixTriplet: {
      const auto target = generatedCpuSnapshotTriplet(snapshot, operation.componentMix.target);
      const auto amount = generatedCpuSnapshotTriplet(snapshot, operation.componentMix.amount);
      output.value = {
        value[0] * (1.0f - amount[0]) + target[0] * amount[0],
        value[1] * (1.0f - amount[1]) + target[1] * amount[1],
        value[2] * (1.0f - amount[2]) + target[2] * amount[2]
      };
      break;
    }
    case ocl::coloragent::ColorProgramOperationKind::componentSmoothstepTriplet: {
      const auto edge0 = generatedCpuSnapshotTriplet(snapshot, operation.componentSmoothstep.edge0);
      const auto edge1 = generatedCpuSnapshotTriplet(snapshot, operation.componentSmoothstep.edge1);
      output.value = {
        generatedCpuSmoothstep(edge0[0], edge1[0], value[0]),
        generatedCpuSmoothstep(edge0[1], edge1[1], value[1]),
        generatedCpuSmoothstep(edge0[2], edge1[2], value[2])
      };
      break;
    }
    case ocl::coloragent::ColorProgramOperationKind::componentGreaterEqualTriplet: {
      const auto threshold = generatedCpuSnapshotTriplet(snapshot, operation.componentGreaterEqual.threshold);
      output.value = {
        generatedCpuCompare(value[0], threshold[0], operation.componentGreaterEqual.predicate) ? 1.0f : 0.0f,
        generatedCpuCompare(value[1], threshold[1], operation.componentGreaterEqual.predicate) ? 1.0f : 0.0f,
        generatedCpuCompare(value[2], threshold[2], operation.componentGreaterEqual.predicate) ? 1.0f : 0.0f
      };
      break;
    }
    case ocl::coloragent::ColorProgramOperationKind::componentSelectTriplet: {
      const auto trueValue = generatedCpuSnapshotTriplet(snapshot, operation.componentSelect.trueValue);
      const auto falseValue = generatedCpuSnapshotTriplet(snapshot, operation.componentSelect.falseValue);
      output.value = {
        value[0] >= 0.5f ? trueValue[0] : falseValue[0],
        value[1] >= 0.5f ? trueValue[1] : falseValue[1],
        value[2] >= 0.5f ? trueValue[2] : falseValue[2]
      };
      break;
    }
    case ocl::coloragent::ColorProgramOperationKind::componentAddTriplet:
    case ocl::coloragent::ColorProgramOperationKind::componentSubtractTriplet:
    case ocl::coloragent::ColorProgramOperationKind::componentMultiplyTriplet:
    case ocl::coloragent::ColorProgramOperationKind::componentDivideTriplet:
      if(!right.known) return {};
      if(operation.kind == ocl::coloragent::ColorProgramOperationKind::componentAddTriplet) {
        output.value = { value[0] + right.value[0], value[1] + right.value[1], value[2] + right.value[2] };
      } else if(operation.kind == ocl::coloragent::ColorProgramOperationKind::componentSubtractTriplet) {
        output.value = { value[0] - right.value[0], value[1] - right.value[1], value[2] - right.value[2] };
      } else if(operation.kind == ocl::coloragent::ColorProgramOperationKind::componentMultiplyTriplet) {
        output.value = { value[0] * right.value[0], value[1] * right.value[1], value[2] * right.value[2] };
      } else {
        if(right.value[0] == 0.0f || right.value[1] == 0.0f || right.value[2] == 0.0f) return {};
        output.value = { value[0] / right.value[0], value[1] / right.value[1], value[2] / right.value[2] };
      }
      break;
    case ocl::coloragent::ColorProgramOperationKind::componentMultiplyAddTriplet:
      if(!right.known || !extra.known) return {};
      output.value = {
        value[0] * right.value[0] + extra.value[0],
        value[1] * right.value[1] + extra.value[1],
        value[2] * right.value[2] + extra.value[2]
      };
      break;
    case ocl::coloragent::ColorProgramOperationKind::componentConstructTriplet:
      if(!right.known || !extra.known) return {};
      output.value = { value[0], right.value[0], extra.value[0] };
      break;
    case ocl::coloragent::ColorProgramOperationKind::componentSelectValueTriplet:
      if(!right.known || !extra.known) return {};
      output.value = {
        value[0] >= 0.5f ? extra.value[0] : right.value[0],
        value[1] >= 0.5f ? extra.value[1] : right.value[1],
        value[2] >= 0.5f ? extra.value[2] : right.value[2]
      };
      break;
    case ocl::coloragent::ColorProgramOperationKind::componentAbsTriplet:
      output.value = { std::abs(value[0]), std::abs(value[1]), std::abs(value[2]) };
      break;
    case ocl::coloragent::ColorProgramOperationKind::componentSqrtTriplet:
      if(value[0] < 0.0f || value[1] < 0.0f || value[2] < 0.0f) return {};
      output.value = { std::sqrt(value[0]), std::sqrt(value[1]), std::sqrt(value[2]) };
      break;
    case ocl::coloragent::ColorProgramOperationKind::horizontalMinTriplet: {
      const float v = std::min(std::min(value[0], value[1]), value[2]);
      output.value = { v, v, v };
      break;
    }
    case ocl::coloragent::ColorProgramOperationKind::horizontalMaxTriplet: {
      const float v = std::max(std::max(value[0], value[1]), value[2]);
      output.value = { v, v, v };
      break;
    }
    case ocl::coloragent::ColorProgramOperationKind::horizontalSumTriplet: {
      const float v = value[0] + value[1] + value[2];
      output.value = { v, v, v };
      break;
    }
    case ocl::coloragent::ColorProgramOperationKind::vectorLengthTriplet: {
      const float v = std::sqrt(value[0] * value[0] + value[1] * value[1] + value[2] * value[2]);
      output.value = { v, v, v };
      break;
    }
    case ocl::coloragent::ColorProgramOperationKind::stableRankTriplet:
      output.value = {
        static_cast<float>((value[1] < value[0] ? 1 : 0) + (value[2] < value[0] ? 1 : 0)),
        static_cast<float>((value[0] <= value[1] ? 1 : 0) + (value[2] < value[1] ? 1 : 0)),
        static_cast<float>((value[0] <= value[2] ? 1 : 0) + (value[1] <= value[2] ? 1 : 0))
      };
      break;
    case ocl::coloragent::ColorProgramOperationKind::componentSwizzleTriplet:
      output.value = {
        value[operation.componentSwizzle.components[0]],
        value[operation.componentSwizzle.components[1]],
        value[operation.componentSwizzle.components[2]]
      };
      break;
    default:
      output.known = false;
      break;
  }
  return output;
}

[[nodiscard]] GeneratedCpuPlan generatedCpuExecutionPlan(
  const GeneratedCpuPreparedProgram& prepared
) {
  const auto& program = prepared.processor.finalizedPhysicalProgram.program;
  std::vector<GeneratedCpuOperationPlan> operationPlans;
  operationPlans.reserve(program.operations.size());
  GeneratedCpuConstant current;
  std::vector<GeneratedCpuConstant> scratch(program.scratchTripletCount);
  GeneratedCpuValueState currentState;
  std::vector<GeneratedCpuValueState> scratchState(program.scratchTripletCount);
  for(const auto& operation : program.operations) {
    GeneratedCpuOperationPlan plan;
    if(generatedCpuIdentityMatrix(operation) &&
       operation.source.location == ocl::coloragent::ColorProgramTripletLocation::current &&
       operation.destination.location == ocl::coloragent::ColorProgramTripletLocation::current) {
      operationPlans.push_back(std::move(plan));
      continue;
    }
    if(operation.kind != ocl::coloragent::ColorProgramOperationKind::scalarSplatTriplet) {
      plan.dependencies.push_back(operation.source);
    }
    const auto source = readGeneratedCpuConstant(operation.source, current, scratch);
    GeneratedCpuConstant right;
    GeneratedCpuConstant extra;
    switch(operation.kind) {
      case ocl::coloragent::ColorProgramOperationKind::componentAddTriplet:
      case ocl::coloragent::ColorProgramOperationKind::componentSubtractTriplet:
      case ocl::coloragent::ColorProgramOperationKind::componentMultiplyTriplet:
      case ocl::coloragent::ColorProgramOperationKind::componentDivideTriplet:
        plan.dependencies.push_back(operation.componentBinary.right);
        right = readGeneratedCpuConstant(operation.componentBinary.right, current, scratch);
        break;
      case ocl::coloragent::ColorProgramOperationKind::componentMultiplyAddTriplet:
        plan.dependencies.push_back(operation.componentMultiplyAdd.right);
        plan.dependencies.push_back(operation.componentMultiplyAdd.addend);
        right = readGeneratedCpuConstant(operation.componentMultiplyAdd.right, current, scratch);
        extra = readGeneratedCpuConstant(operation.componentMultiplyAdd.addend, current, scratch);
        break;
      case ocl::coloragent::ColorProgramOperationKind::componentScaleAroundTriplet:
        plan.dependencies.push_back(operation.componentScaleAround.center);
        plan.dependencies.push_back(operation.componentScaleAround.factor);
        break;
      case ocl::coloragent::ColorProgramOperationKind::componentConstructTriplet:
        plan.dependencies.push_back(operation.componentConstruct.second);
        plan.dependencies.push_back(operation.componentConstruct.third);
        right = readGeneratedCpuConstant(operation.componentConstruct.second, current, scratch);
        extra = readGeneratedCpuConstant(operation.componentConstruct.third, current, scratch);
        break;
      case ocl::coloragent::ColorProgramOperationKind::componentSelectValueTriplet:
        right = readGeneratedCpuConstant(operation.componentSelectValue.falseValue, current, scratch);
        extra = readGeneratedCpuConstant(operation.componentSelectValue.trueValue, current, scratch);
        if(source.known) {
          for(float mask : source.value) {
            plan.dependencies.push_back(
              mask >= 0.5f
                ? operation.componentSelectValue.trueValue
                : operation.componentSelectValue.falseValue
            );
          }
        } else {
          plan.dependencies.push_back(operation.componentSelectValue.falseValue);
          plan.dependencies.push_back(operation.componentSelectValue.trueValue);
        }
        break;
      default:
        break;
    }
    plan.output = generatedCpuOperationParametersFoldable(program, operation)
      ? evaluateGeneratedCpuConstant(operation, prepared.snapshot, source, right, extra)
      : GeneratedCpuConstant{};
    plan.splatOutput = plan.output.known
      ? generatedCpuConstantIsSplat(plan.output)
      : generatedCpuOperationOutputSplat(program, operation, prepared.snapshot, current, scratch, currentState, scratchState);
    plan.uniformOutput = !plan.output.known &&
      operation.destination.location == ocl::coloragent::ColorProgramTripletLocation::scratch &&
      (operation.kind == ocl::coloragent::ColorProgramOperationKind::scalarSplatTriplet ||
        generatedCpuDependenciesUniform(plan.dependencies, currentState, scratchState));
    writeGeneratedCpuConstant(operation.destination, plan.output, current, scratch);
    writeGeneratedCpuValueState(
      operation.destination,
      { plan.output.known || plan.uniformOutput, plan.splatOutput },
      currentState,
      scratchState
    );
    operationPlans.push_back(std::move(plan));
  }

  std::vector<bool> keep(program.operations.size(), false);
  std::vector<bool> keepUniform(program.operations.size(), false);
  std::vector<bool> liveScratch(program.scratchTripletCount, false);
  bool liveCurrent = true;
  GeneratedCpuPlan plan;
  plan.constantScratch.assign(program.scratchTripletCount, {});
  plan.uniformScratch.assign(program.scratchTripletCount, false);
  plan.pixelScratch.assign(program.scratchTripletCount, false);
  plan.splatScratch.assign(program.scratchTripletCount, false);

  for(std::size_t reverseIndex = program.operations.size(); reverseIndex > 0; --reverseIndex) {
    const std::size_t index = reverseIndex - 1;
    const auto& operation = program.operations[index];
    if(generatedCpuIdentityMatrix(operation) &&
       operation.source.location == ocl::coloragent::ColorProgramTripletLocation::current &&
       operation.destination.location == ocl::coloragent::ColorProgramTripletLocation::current) {
      continue;
    }
    const auto destination = operation.destination;
    const bool liveDestination = destination.location == ocl::coloragent::ColorProgramTripletLocation::current
      ? liveCurrent
      : (destination.index < liveScratch.size() && liveScratch[destination.index]);
    if(!liveDestination) {
      continue;
    }
    if(destination.location == ocl::coloragent::ColorProgramTripletLocation::current) {
      keep[index] = true;
      liveCurrent = false;
    } else if(destination.index < liveScratch.size()) {
      if(operationPlans[index].output.known) {
        plan.constantScratch[destination.index] = operationPlans[index].output;
        plan.splatScratch[destination.index] = operationPlans[index].splatOutput;
        liveScratch[destination.index] = false;
        continue;
      }
      if(operationPlans[index].uniformOutput) {
        keepUniform[index] = true;
        plan.uniformScratch[destination.index] = true;
        plan.splatScratch[destination.index] = operationPlans[index].splatOutput;
        liveScratch[destination.index] = false;
      } else {
        keep[index] = true;
        plan.splatScratch[destination.index] = operationPlans[index].splatOutput;
        liveScratch[destination.index] = false;
      }
    }
    if(!operationPlans[index].output.known) {
      for(auto dependency : operationPlans[index].dependencies) {
        markLiveValue(dependency, liveCurrent, liveScratch);
      }
    }
  }

  plan.operations.reserve(program.operations.size());
  for(std::size_t index = 0; index < program.operations.size(); ++index) {
    if(keepUniform[index]) {
      plan.uniformOperations.push_back(&program.operations[index]);
    }
    if(keep[index]) {
      plan.operations.push_back(&program.operations[index]);
    }
  }
  const auto markPixelScratch = [&](ocl::coloragent::ColorProgramTripletValueRef ref) {
    if(ref.location == ocl::coloragent::ColorProgramTripletLocation::scratch &&
       ref.index < plan.pixelScratch.size() &&
       !plan.constantScratch[ref.index].known &&
       !plan.uniformScratch[ref.index]) {
      plan.pixelScratch[ref.index] = true;
    }
  };
  for(const auto* operation : plan.operations) {
    markPixelScratch(operation->destination);
    if(operation->kind != ocl::coloragent::ColorProgramOperationKind::scalarSplatTriplet) {
      markPixelScratch(operation->source);
    }
    switch(operation->kind) {
      case ocl::coloragent::ColorProgramOperationKind::componentAddTriplet:
      case ocl::coloragent::ColorProgramOperationKind::componentSubtractTriplet:
      case ocl::coloragent::ColorProgramOperationKind::componentMultiplyTriplet:
      case ocl::coloragent::ColorProgramOperationKind::componentDivideTriplet:
        markPixelScratch(operation->componentBinary.right);
        break;
      case ocl::coloragent::ColorProgramOperationKind::componentMultiplyAddTriplet:
        markPixelScratch(operation->componentMultiplyAdd.right);
        markPixelScratch(operation->componentMultiplyAdd.addend);
        break;
      case ocl::coloragent::ColorProgramOperationKind::componentScaleAroundTriplet:
        markPixelScratch(operation->componentScaleAround.center);
        markPixelScratch(operation->componentScaleAround.factor);
        break;
      case ocl::coloragent::ColorProgramOperationKind::componentConstructTriplet:
        markPixelScratch(operation->componentConstruct.second);
        markPixelScratch(operation->componentConstruct.third);
        break;
      case ocl::coloragent::ColorProgramOperationKind::componentSelectValueTriplet:
        markPixelScratch(operation->componentSelectValue.falseValue);
        markPixelScratch(operation->componentSelectValue.trueValue);
        break;
      default:
        break;
    }
  }
  return plan;
}

[[nodiscard]] std::size_t generatedCpuOperationCount(const GeneratedCpuPreparedProgram& prepared) {
  return generatedCpuExecutionPlan(prepared).operations.size();
}

[[nodiscard]] std::string generatedCpuSource(
  const GeneratedCpuPreparedProgram& prepared
) {
  const auto& finalized = prepared.processor.finalizedPhysicalProgram;
  const auto& program = finalized.program;
  const auto plan = generatedCpuExecutionPlan(prepared);
  const bool approximatePowerLut =
    prepared.schedulePlan.mathContractIdentity == "coloragent.cpu.math.approx-pow-lut10-f32.v0" ||
    prepared.schedulePlan.mathContractIdentity == "coloragent.cpu.math.approx-pow-lut12-f32.v0";
  const std::size_t powerLutSteps =
    prepared.schedulePlan.mathContractIdentity == "coloragent.cpu.math.approx-pow-lut10-f32.v0" ? 1024 : 4096;
  const auto powerTableComponentCount = [&](const ocl::coloragent::ColorProgramOperation& operation) {
    return operation.destination.location == ocl::coloragent::ColorProgramTripletLocation::scratch &&
      operation.destination.index < plan.splatScratch.size() &&
      plan.splatScratch[operation.destination.index]
        ? std::size_t{ 1 }
        : std::size_t{ 3 };
  };
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << "#include <algorithm>\n"
      << "#include <cmath>\n"
      << "#include <cstddef>\n"
      << "#include <cstdint>\n";
  if(approximatePowerLut) {
    out << "#include <mutex>\n";
  }
  if(approximatePowerLut) {
    out << "constexpr std::size_t ocl_phos_cpu_native_pow_lut_steps = " << powerLutSteps << ";\n"
        << "constexpr std::size_t ocl_phos_cpu_native_pow_lut_size = " << (powerLutSteps + 1) << ";\n"
        << "static inline void ocl_phos_cpu_native_prepare_pow_lut(float* __restrict table, float exponent) {\n"
        << "  constexpr float inv = 1.0f / static_cast<float>(ocl_phos_cpu_native_pow_lut_steps);\n"
        << "  for(std::size_t i = 0; i < ocl_phos_cpu_native_pow_lut_size; ++i) {\n"
        << "    table[i] = __builtin_powf(static_cast<float>(i) * inv, exponent);\n"
        << "  }\n"
        << "}\n"
        << "static inline __attribute__((always_inline)) float ocl_phos_cpu_native_pow_lut("
        << "const float* __restrict table, float value, float exponent) {\n"
        << "  if(!(value >= 0.0f) || value > 1.0f) return __builtin_powf(value, exponent);\n"
        << "  const float scaled = value * static_cast<float>(ocl_phos_cpu_native_pow_lut_steps);\n"
        << "  const auto index = static_cast<std::size_t>(scaled);\n"
        << "  if(index >= ocl_phos_cpu_native_pow_lut_steps) return table[ocl_phos_cpu_native_pow_lut_steps];\n"
        << "  const float fraction = scaled - static_cast<float>(index);\n"
        << "  return table[index] + (table[index + 1] - table[index]) * fraction;\n"
        << "}\n";
    for(const auto* operation : plan.operations) {
      if(operation->kind != ocl::coloragent::ColorProgramOperationKind::componentPowerTriplet ||
         !generatedCpuFoldableParameters(program, operation->componentPower.exponent)) {
        continue;
      }
      const auto operationIndex = static_cast<std::size_t>(operation - program.operations.data());
      const std::size_t componentCount = powerTableComponentCount(*operation);
      for(std::size_t component = 0; component < componentCount; ++component) {
        out << "static float ocl_phos_cpu_native_pow" << operationIndex << "_" << component
            << "[ocl_phos_cpu_native_pow_lut_size];\n"
            << "static std::once_flag ocl_phos_cpu_native_pow" << operationIndex << "_" << component
            << "_once;\n";
      }
    }
  }
  out << "struct ocl_phos_cpu_native_params {\n";
  for(std::size_t index = 0; index < program.parameters.size(); ++index) {
    out << "  float k" << index << ";\n";
  }
  out << "};\n"
      << "struct ocl_phos_cpu_native_uniforms {\n";
  for(std::size_t index = 0; index < plan.uniformScratch.size(); ++index) {
    if(plan.uniformScratch[index]) {
      if(plan.splatScratch[index]) {
        out << "  float s" << index << ";\n";
      } else {
        out << "  float s" << index << "_0;\n"
            << "  float s" << index << "_1;\n"
            << "  float s" << index << "_2;\n";
      }
    }
  }
  if(approximatePowerLut) {
    for(const auto* operation : plan.operations) {
      if(operation->kind != ocl::coloragent::ColorProgramOperationKind::componentPowerTriplet) {
        continue;
      }
      if(generatedCpuFoldableParameters(program, operation->componentPower.exponent)) {
        continue;
      }
      const auto operationIndex = static_cast<std::size_t>(operation - program.operations.data());
      const std::size_t componentCount = powerTableComponentCount(*operation);
      for(std::size_t component = 0; component < componentCount; ++component) {
        out << "  float pow" << operationIndex << "_" << component
            << "[ocl_phos_cpu_native_pow_lut_size];\n";
      }
    }
  }
  out << "};\n"
      << "static inline std::uint16_t ocl_phos_cpu_native_u16(float value) {\n"
      << "  if(!(value > 0.0f)) return 0;\n"
      << "  if(value >= 1.0f) return 65535;\n"
      << "  return static_cast<std::uint16_t>(value * 65535.0f + 0.5f);\n"
      << "}\n"
      << "static inline __attribute__((always_inline)) void ocl_phos_cpu_native_render_one("
      << "float in0, float in1, float in2, float& out0, float& out1, float& out2, "
      << "const ocl_phos_cpu_native_params& params, const ocl_phos_cpu_native_uniforms& uniforms) {\n"
      << "    float c0 = in0;\n"
      << "    float c1 = in1;\n"
      << "    float c2 = in2;\n";
  for(std::uint32_t index = 0; index < program.scratchTripletCount; ++index) {
    if(plan.pixelScratch[index]) {
      if(plan.splatScratch[index]) {
        out << "    float s" << index << ";\n";
      } else {
        out << "    float s" << index << "_0, s" << index << "_1, s" << index << "_2;\n";
      }
    }
  }
  const auto emitOperation = [&](const ocl::coloragent::ColorProgramOperation& operation, bool emitUniform) {
    const auto operationIndex = static_cast<std::size_t>(&operation - program.operations.data());
    const auto* destinationUniformScratch = emitUniform ? &plan.uniformScratch : nullptr;
    const auto src = [&](std::size_t component) {
      return cppRef(operation.source, component, plan.constantScratch, &plan.uniformScratch, &plan.splatScratch);
    };
    const auto ref = [&](ocl::coloragent::ColorProgramTripletValueRef value, std::size_t component) {
      return cppRef(value, component, plan.constantScratch, &plan.uniformScratch, &plan.splatScratch);
    };
    const auto assignTriplet = [&](ocl::coloragent::ColorProgramTripletValueRef destination,
      const std::array<std::string, 3>& values) {
      emitAssignTriplet(out, destination, values, destinationUniformScratch, &plan.splatScratch);
    };
    const auto dst = operation.destination;
    switch(operation.kind) {
      case ocl::coloragent::ColorProgramOperationKind::matrix3x3:
        assignTriplet(dst, {
          cppDoubleAsFloat(operation.matrix.values[0]) + " * " + src(0) + " + " +
            cppDoubleAsFloat(operation.matrix.values[1]) + " * " + src(1) + " + " +
            cppDoubleAsFloat(operation.matrix.values[2]) + " * " + src(2),
          cppDoubleAsFloat(operation.matrix.values[3]) + " * " + src(0) + " + " +
            cppDoubleAsFloat(operation.matrix.values[4]) + " * " + src(1) + " + " +
            cppDoubleAsFloat(operation.matrix.values[5]) + " * " + src(2),
          cppDoubleAsFloat(operation.matrix.values[6]) + " * " + src(0) + " + " +
            cppDoubleAsFloat(operation.matrix.values[7]) + " * " + src(1) + " + " +
            cppDoubleAsFloat(operation.matrix.values[8]) + " * " + src(2)
        });
        break;
      case ocl::coloragent::ColorProgramOperationKind::transferEncodeTriplet:
      case ocl::coloragent::ColorProgramOperationKind::transferDecodeTriplet:
      case ocl::coloragent::ColorProgramOperationKind::curveSetTriplet: {
        const bool encode = operation.kind == ocl::coloragent::ColorProgramOperationKind::transferEncodeTriplet;
        assignTriplet(dst, {
          cppTransfer(src(0), operation.transferCurves[0], encode),
          cppTransfer(src(1), operation.transferCurves[1], encode),
          cppTransfer(src(2), operation.transferCurves[2], encode)
        });
        break;
      }
      case ocl::coloragent::ColorProgramOperationKind::componentAffineTriplet:
        assignTriplet(dst, {
          src(0) + " * " + cppParam(program, prepared.snapshot, operation.componentAffine.scale, 0) + " + " +
            cppParam(program, prepared.snapshot, operation.componentAffine.offset, 0),
          src(1) + " * " + cppParam(program, prepared.snapshot, operation.componentAffine.scale, 1) + " + " +
            cppParam(program, prepared.snapshot, operation.componentAffine.offset, 1),
          src(2) + " * " + cppParam(program, prepared.snapshot, operation.componentAffine.scale, 2) + " + " +
            cppParam(program, prepared.snapshot, operation.componentAffine.offset, 2)
        });
        break;
      case ocl::coloragent::ColorProgramOperationKind::componentOffsetDivideTriplet:
        assignTriplet(dst, {
          "(" + src(0) + " + " + cppParam(program, prepared.snapshot, operation.componentAffine.offset, 0) + ") / " +
            cppParam(program, prepared.snapshot, operation.componentAffine.scale, 0),
          "(" + src(1) + " + " + cppParam(program, prepared.snapshot, operation.componentAffine.offset, 1) + ") / " +
            cppParam(program, prepared.snapshot, operation.componentAffine.scale, 1),
          "(" + src(2) + " + " + cppParam(program, prepared.snapshot, operation.componentAffine.offset, 2) + ") / " +
            cppParam(program, prepared.snapshot, operation.componentAffine.scale, 2)
        });
        break;
      case ocl::coloragent::ColorProgramOperationKind::componentClampTriplet:
        assignTriplet(dst, {
          "std::clamp(" + src(0) + ", " + cppParam(program, prepared.snapshot, operation.componentClamp.minimum, 0) +
            ", " + cppParam(program, prepared.snapshot, operation.componentClamp.maximum, 0) + ")",
          "std::clamp(" + src(1) + ", " + cppParam(program, prepared.snapshot, operation.componentClamp.minimum, 1) +
            ", " + cppParam(program, prepared.snapshot, operation.componentClamp.maximum, 1) + ")",
          "std::clamp(" + src(2) + ", " + cppParam(program, prepared.snapshot, operation.componentClamp.minimum, 2) +
            ", " + cppParam(program, prepared.snapshot, operation.componentClamp.maximum, 2) + ")"
        });
        break;
      case ocl::coloragent::ColorProgramOperationKind::componentPowerTriplet:
        if(approximatePowerLut && !emitUniform) {
          const bool destinationSplat =
            dst.location == ocl::coloragent::ColorProgramTripletLocation::scratch &&
            dst.index < plan.splatScratch.size() &&
            plan.splatScratch[dst.index];
          const auto power = [&](std::size_t component) {
            const std::size_t tableComponent = destinationSplat ? 0 : component;
            const auto tableName = generatedCpuFoldableParameters(program, operation.componentPower.exponent)
              ? "ocl_phos_cpu_native_pow" + std::to_string(operationIndex) + "_" + std::to_string(tableComponent)
              : "uniforms.pow" + std::to_string(operationIndex) + "_" + std::to_string(tableComponent);
            return "ocl_phos_cpu_native_pow_lut(" + tableName + ", " + src(component) + ", " +
              cppParam(program, prepared.snapshot, operation.componentPower.exponent, component) + ")";
          };
          assignTriplet(dst, { power(0), power(1), power(2) });
        } else {
          assignTriplet(dst, {
            "__builtin_powf(" + src(0) + ", " + cppParam(program, prepared.snapshot, operation.componentPower.exponent, 0) + ")",
            "__builtin_powf(" + src(1) + ", " + cppParam(program, prepared.snapshot, operation.componentPower.exponent, 1) + ")",
            "__builtin_powf(" + src(2) + ", " + cppParam(program, prepared.snapshot, operation.componentPower.exponent, 2) + ")"
          });
        }
        break;
      case ocl::coloragent::ColorProgramOperationKind::componentMixTriplet:
        assignTriplet(dst, {
          src(0) + " * (1.0f - " + cppParam(program, prepared.snapshot, operation.componentMix.amount, 0) + ") + " +
            cppParam(program, prepared.snapshot, operation.componentMix.target, 0) + " * " +
            cppParam(program, prepared.snapshot, operation.componentMix.amount, 0),
          src(1) + " * (1.0f - " + cppParam(program, prepared.snapshot, operation.componentMix.amount, 1) + ") + " +
            cppParam(program, prepared.snapshot, operation.componentMix.target, 1) + " * " +
            cppParam(program, prepared.snapshot, operation.componentMix.amount, 1),
          src(2) + " * (1.0f - " + cppParam(program, prepared.snapshot, operation.componentMix.amount, 2) + ") + " +
            cppParam(program, prepared.snapshot, operation.componentMix.target, 2) + " * " +
            cppParam(program, prepared.snapshot, operation.componentMix.amount, 2)
        });
        break;
      case ocl::coloragent::ColorProgramOperationKind::componentSmoothstepTriplet: {
        const bool destinationSplat =
          dst.location == ocl::coloragent::ColorProgramTripletLocation::scratch &&
          dst.index < plan.splatScratch.size() &&
          plan.splatScratch[dst.index];
        const std::size_t componentCount = destinationSplat ? 1 : 3;
        for(std::size_t component = 0; component < componentCount; ++component) {
          const auto edge0 = cppParam(program, prepared.snapshot, operation.componentSmoothstep.edge0, component);
          const auto edge1 = cppParam(program, prepared.snapshot, operation.componentSmoothstep.edge1, component);
          const auto t = "t" + std::to_string(operationIndex) + "_" + std::to_string(component);
          out << "    const float " << t << " = std::clamp((" << src(component) << " - " << edge0 << ") / ("
              << edge1 << " - " << edge0 << "), 0.0f, 1.0f);\n"
              << "    " << cppRef(dst, component, {}, destinationUniformScratch, &plan.splatScratch) << " = "
              << t << " * " << t << " * (3.0f - 2.0f * "
              << t << ");\n";
        }
        break;
      }
      case ocl::coloragent::ColorProgramOperationKind::componentGreaterEqualTriplet:
        assignTriplet(dst, {
          cppCompare(src(0), cppParam(program, prepared.snapshot, operation.componentGreaterEqual.threshold, 0),
            operation.componentGreaterEqual.predicate) + " ? 1.0f : 0.0f",
          cppCompare(src(1), cppParam(program, prepared.snapshot, operation.componentGreaterEqual.threshold, 1),
            operation.componentGreaterEqual.predicate) + " ? 1.0f : 0.0f",
          cppCompare(src(2), cppParam(program, prepared.snapshot, operation.componentGreaterEqual.threshold, 2),
            operation.componentGreaterEqual.predicate) + " ? 1.0f : 0.0f"
        });
        break;
      case ocl::coloragent::ColorProgramOperationKind::componentSelectTriplet:
        assignTriplet(dst, {
          "(" + src(0) + " >= 0.5f ? " + cppParam(program, prepared.snapshot, operation.componentSelect.trueValue, 0) +
            " : " + cppParam(program, prepared.snapshot, operation.componentSelect.falseValue, 0) + ")",
          "(" + src(1) + " >= 0.5f ? " + cppParam(program, prepared.snapshot, operation.componentSelect.trueValue, 1) +
            " : " + cppParam(program, prepared.snapshot, operation.componentSelect.falseValue, 1) + ")",
          "(" + src(2) + " >= 0.5f ? " + cppParam(program, prepared.snapshot, operation.componentSelect.trueValue, 2) +
            " : " + cppParam(program, prepared.snapshot, operation.componentSelect.falseValue, 2) + ")"
        });
        break;
      case ocl::coloragent::ColorProgramOperationKind::componentAbsTriplet:
        assignTriplet(dst, { "std::abs(" + src(0) + ")", "std::abs(" + src(1) + ")", "std::abs(" + src(2) + ")" });
        break;
      case ocl::coloragent::ColorProgramOperationKind::componentSqrtTriplet:
        assignTriplet(dst, { "__builtin_sqrtf(" + src(0) + ")", "__builtin_sqrtf(" + src(1) + ")", "__builtin_sqrtf(" + src(2) + ")" });
        break;
      case ocl::coloragent::ColorProgramOperationKind::componentExpTriplet:
        assignTriplet(dst, { "std::exp(" + src(0) + ")", "std::exp(" + src(1) + ")", "std::exp(" + src(2) + ")" });
        break;
      case ocl::coloragent::ColorProgramOperationKind::horizontalMinTriplet: {
        const auto value = "v" + std::to_string(operationIndex);
        out << "    const float " << value << " = std::min(std::min(" << src(0) << ", " << src(1)
            << "), " << src(2) << ");\n";
        assignTriplet(dst, { value, value, value });
        break;
      }
      case ocl::coloragent::ColorProgramOperationKind::horizontalMaxTriplet: {
        const auto value = "v" + std::to_string(operationIndex);
        out << "    const float " << value << " = std::max(std::max(" << src(0) << ", " << src(1)
            << "), " << src(2) << ");\n";
        assignTriplet(dst, { value, value, value });
        break;
      }
      case ocl::coloragent::ColorProgramOperationKind::horizontalSumTriplet: {
        const auto value = "v" + std::to_string(operationIndex);
        out << "    const float " << value << " = " << src(0) << " + " << src(1) << " + " << src(2) << ";\n";
        assignTriplet(dst, { value, value, value });
        break;
      }
      case ocl::coloragent::ColorProgramOperationKind::vectorLengthTriplet: {
        const auto value = "v" + std::to_string(operationIndex);
        out << "    const float " << value << " = __builtin_sqrtf(" << src(0) << " * " << src(0) << " + "
            << src(1) << " * " << src(1) << " + " << src(2) << " * " << src(2) << ");\n";
        assignTriplet(dst, { value, value, value });
        break;
      }
      case ocl::coloragent::ColorProgramOperationKind::componentAddTriplet:
      case ocl::coloragent::ColorProgramOperationKind::componentSubtractTriplet:
      case ocl::coloragent::ColorProgramOperationKind::componentMultiplyTriplet:
      case ocl::coloragent::ColorProgramOperationKind::componentDivideTriplet: {
        const char* op = operation.kind == ocl::coloragent::ColorProgramOperationKind::componentAddTriplet ? " + " :
          operation.kind == ocl::coloragent::ColorProgramOperationKind::componentSubtractTriplet ? " - " :
          operation.kind == ocl::coloragent::ColorProgramOperationKind::componentMultiplyTriplet ? " * " : " / ";
        assignTriplet(dst, {
          src(0) + op + ref(operation.componentBinary.right, 0),
          src(1) + op + ref(operation.componentBinary.right, 1),
          src(2) + op + ref(operation.componentBinary.right, 2)
        });
        break;
      }
      case ocl::coloragent::ColorProgramOperationKind::scalarSplatTriplet:
        assignTriplet(dst, {
          cppParam(program, prepared.snapshot, operation.scalarParameter),
          cppParam(program, prepared.snapshot, operation.scalarParameter),
          cppParam(program, prepared.snapshot, operation.scalarParameter)
        });
        break;
      case ocl::coloragent::ColorProgramOperationKind::stableRankTriplet:
        assignTriplet(dst, {
          "static_cast<float>((" + src(1) + " < " + src(0) + " ? 1 : 0) + (" + src(2) + " < " + src(0) + " ? 1 : 0))",
          "static_cast<float>((" + src(0) + " <= " + src(1) + " ? 1 : 0) + (" + src(2) + " < " + src(1) + " ? 1 : 0))",
          "static_cast<float>((" + src(0) + " <= " + src(2) + " ? 1 : 0) + (" + src(1) + " <= " + src(2) + " ? 1 : 0))"
        });
        break;
      case ocl::coloragent::ColorProgramOperationKind::componentSelectValueTriplet:
        if(operation.source.location == ocl::coloragent::ColorProgramTripletLocation::scratch &&
           operation.source.index < plan.constantScratch.size() &&
           plan.constantScratch[operation.source.index].known) {
          assignTriplet(dst, {
            ref(plan.constantScratch[operation.source.index].value[0] >= 0.5f
              ? operation.componentSelectValue.trueValue
              : operation.componentSelectValue.falseValue, 0),
            ref(plan.constantScratch[operation.source.index].value[1] >= 0.5f
              ? operation.componentSelectValue.trueValue
              : operation.componentSelectValue.falseValue, 1),
            ref(plan.constantScratch[operation.source.index].value[2] >= 0.5f
              ? operation.componentSelectValue.trueValue
              : operation.componentSelectValue.falseValue, 2)
          });
        } else {
          assignTriplet(dst, {
            "(" + src(0) + " >= 0.5f ? " + ref(operation.componentSelectValue.trueValue, 0) + " : " + ref(operation.componentSelectValue.falseValue, 0) + ")",
            "(" + src(1) + " >= 0.5f ? " + ref(operation.componentSelectValue.trueValue, 1) + " : " + ref(operation.componentSelectValue.falseValue, 1) + ")",
            "(" + src(2) + " >= 0.5f ? " + ref(operation.componentSelectValue.trueValue, 2) + " : " + ref(operation.componentSelectValue.falseValue, 2) + ")"
          });
        }
        break;
      case ocl::coloragent::ColorProgramOperationKind::componentSwizzleTriplet:
        assignTriplet(dst, {
          src(operation.componentSwizzle.components[0]),
          src(operation.componentSwizzle.components[1]),
          src(operation.componentSwizzle.components[2])
        });
        break;
      case ocl::coloragent::ColorProgramOperationKind::componentMultiplyAddTriplet:
        assignTriplet(dst, {
          src(0) + " * " + ref(operation.componentMultiplyAdd.right, 0) + " + " + ref(operation.componentMultiplyAdd.addend, 0),
          src(1) + " * " + ref(operation.componentMultiplyAdd.right, 1) + " + " + ref(operation.componentMultiplyAdd.addend, 1),
          src(2) + " * " + ref(operation.componentMultiplyAdd.right, 2) + " + " + ref(operation.componentMultiplyAdd.addend, 2)
        });
        break;
      case ocl::coloragent::ColorProgramOperationKind::componentScaleAroundTriplet:
        assignTriplet(dst, {
          ref(operation.componentScaleAround.center, 0) + " + (" + src(0) + " - " + ref(operation.componentScaleAround.center, 0) +
            ") * " + ref(operation.componentScaleAround.factor, 0),
          ref(operation.componentScaleAround.center, 1) + " + (" + src(1) + " - " + ref(operation.componentScaleAround.center, 1) +
            ") * " + ref(operation.componentScaleAround.factor, 1),
          ref(operation.componentScaleAround.center, 2) + " + (" + src(2) + " - " + ref(operation.componentScaleAround.center, 2) +
            ") * " + ref(operation.componentScaleAround.factor, 2)
        });
        break;
      case ocl::coloragent::ColorProgramOperationKind::componentConstructTriplet:
        assignTriplet(dst, {
          src(0),
          ref(operation.componentConstruct.second, 0),
          ref(operation.componentConstruct.third, 0)
        });
        break;
      default:
        throw std::runtime_error("unsupported_program: generated CPU backend does not support operation kind " +
          std::to_string(static_cast<std::uint32_t>(operation.kind)));
    }
  };

  std::vector<bool> pixelOperation(program.operations.size(), false);
  std::vector<int> scratchProducer(program.scratchTripletCount, -1);
  std::vector<std::vector<std::size_t>> scratchConsumers(program.scratchTripletCount);
  std::vector<std::size_t> currentDestinations;
  bool dependencyScheduleAllowed = true;
  const auto operationIndex = [&](const ocl::coloragent::ColorProgramOperation* operation) {
    return static_cast<std::size_t>(operation - program.operations.data());
  };
  for(const auto* operation : plan.operations) {
    const std::size_t index = operationIndex(operation);
    pixelOperation[index] = true;
    if(operation->destination.location == ocl::coloragent::ColorProgramTripletLocation::current) {
      currentDestinations.push_back(index);
    } else if(operation->destination.index < scratchProducer.size()) {
      if(scratchProducer[operation->destination.index] >= 0) {
        dependencyScheduleAllowed = false;
      }
      scratchProducer[operation->destination.index] = static_cast<int>(index);
    } else {
      dependencyScheduleAllowed = false;
    }
    for(auto dependency : generatedCpuOperationDependencies(*operation)) {
      if(dependency.location == ocl::coloragent::ColorProgramTripletLocation::scratch &&
         dependency.index < scratchConsumers.size()) {
        scratchConsumers[dependency.index].push_back(index);
      }
    }
  }
  for(const auto* operation : plan.operations) {
    const std::size_t consumerIndex = operationIndex(operation);
    for(auto dependency : generatedCpuOperationDependencies(*operation)) {
      if(dependency.location != ocl::coloragent::ColorProgramTripletLocation::scratch ||
         dependency.index >= scratchProducer.size()) {
        continue;
      }
      const int producer = scratchProducer[dependency.index];
      if(producer < 0 || static_cast<std::size_t>(producer) >= consumerIndex) {
        continue;
      }
      const bool crossesCurrentWrite = std::any_of(
        currentDestinations.begin(),
        currentDestinations.end(),
        [&](std::size_t currentIndex) {
          return static_cast<std::size_t>(producer) < currentIndex && currentIndex < consumerIndex;
        }
      );
      if(crossesCurrentWrite) {
        dependencyScheduleAllowed = false;
      }
    }
  }
  dependencyScheduleAllowed = dependencyScheduleAllowed && !currentDestinations.empty();

  std::vector<bool> emitted(program.operations.size(), false);
  const auto emitScratchProducer = [&](ocl::coloragent::ColorProgramTripletValueRef ref,
    const std::function<void(std::size_t)>& emitOperationIndex) {
    if(ref.location != ocl::coloragent::ColorProgramTripletLocation::scratch ||
       ref.index >= scratchProducer.size() ||
       plan.constantScratch[ref.index].known ||
       plan.uniformScratch[ref.index]) {
      return;
    }
    const int producer = scratchProducer[ref.index];
    if(producer >= 0) {
      emitOperationIndex(static_cast<std::size_t>(producer));
    }
  };
  std::function<bool(
    ocl::coloragent::ColorProgramTripletValueRef,
    std::vector<bool>&
  )> collectDependencyClosure = [&](ocl::coloragent::ColorProgramTripletValueRef ref,
    std::vector<bool>& closure) -> bool {
    if(ref.location == ocl::coloragent::ColorProgramTripletLocation::current) {
      return true;
    }
    if(ref.index >= scratchProducer.size()) {
      return false;
    }
    if(plan.constantScratch[ref.index].known || plan.uniformScratch[ref.index]) {
      return true;
    }
    const int producer = scratchProducer[ref.index];
    if(producer < 0 || !pixelOperation[static_cast<std::size_t>(producer)]) {
      return false;
    }
    const auto& operation = program.operations[static_cast<std::size_t>(producer)];
    if(operation.destination.location != ocl::coloragent::ColorProgramTripletLocation::scratch) {
      return false;
    }
    if(closure[static_cast<std::size_t>(producer)]) {
      return true;
    }
    closure[static_cast<std::size_t>(producer)] = true;
    for(auto dependency : generatedCpuOperationDependencies(operation)) {
      if(!collectDependencyClosure(dependency, closure)) {
        return false;
      }
    }
    return true;
  };
  const auto hasConsumerOutsideClosure = [&](std::size_t operationIndex,
    const std::vector<bool>& closure,
    std::size_t selectIndex) {
    const auto destination = program.operations[operationIndex].destination;
    if(destination.location != ocl::coloragent::ColorProgramTripletLocation::scratch ||
       destination.index >= scratchConsumers.size()) {
      return true;
    }
    for(std::size_t consumer : scratchConsumers[destination.index]) {
      if(consumer != selectIndex && !closure[consumer]) {
        return true;
      }
    }
    return false;
  };
  const auto canEmitUniformValueSelectBranch = [&](const ocl::coloragent::ColorProgramOperation& operation,
    std::vector<bool>& falseClosure,
    std::vector<bool>& trueClosure) {
    if(operation.kind != ocl::coloragent::ColorProgramOperationKind::componentSelectValueTriplet ||
       operation.source.location != ocl::coloragent::ColorProgramTripletLocation::scratch ||
       operation.source.index >= plan.uniformScratch.size() ||
       !plan.uniformScratch[operation.source.index] ||
       !plan.splatScratch[operation.source.index]) {
      return false;
    }
    falseClosure.assign(program.operations.size(), false);
    trueClosure.assign(program.operations.size(), false);
    if(!collectDependencyClosure(operation.componentSelectValue.falseValue, falseClosure) ||
       !collectDependencyClosure(operation.componentSelectValue.trueValue, trueClosure)) {
      return false;
    }
    return true;
  };
  std::function<void(std::size_t)> emitOperationIndex = [&](std::size_t index) {
    if(index >= program.operations.size() || emitted[index] || !pixelOperation[index]) {
      return;
    }
    const auto& operation = program.operations[index];
    std::vector<bool> falseClosure;
    std::vector<bool> trueClosure;
    if(canEmitUniformValueSelectBranch(operation, falseClosure, trueClosure)) {
      std::vector<bool> precompute(program.operations.size(), false);
      for(std::size_t closureIndex = 0; closureIndex < program.operations.size(); ++closureIndex) {
        if(falseClosure[closureIndex] && trueClosure[closureIndex]) {
          precompute[closureIndex] = true;
        }
        if(falseClosure[closureIndex] && hasConsumerOutsideClosure(closureIndex, falseClosure, index)) {
          precompute[closureIndex] = true;
        }
        if(trueClosure[closureIndex] && hasConsumerOutsideClosure(closureIndex, trueClosure, index)) {
          precompute[closureIndex] = true;
        }
      }
      for(std::size_t closureIndex = 0; closureIndex < program.operations.size(); ++closureIndex) {
        if(precompute[closureIndex]) {
          emitOperationIndex(closureIndex);
        }
      }
      emitted[index] = true;
      const auto ref = [&](ocl::coloragent::ColorProgramTripletValueRef value, std::size_t component) {
        return cppRef(value, component, plan.constantScratch, &plan.uniformScratch, &plan.splatScratch);
      };
      const auto assignSelected = [&](ocl::coloragent::ColorProgramTripletValueRef value) {
        emitAssignTriplet(out, operation.destination, { ref(value, 0), ref(value, 1), ref(value, 2) }, nullptr,
          &plan.splatScratch);
      };
      out << "    if(" << ref(operation.source, 0) << " >= 0.5f) {\n";
      emitScratchProducer(operation.componentSelectValue.trueValue, emitOperationIndex);
      assignSelected(operation.componentSelectValue.trueValue);
      out << "    } else {\n";
      emitScratchProducer(operation.componentSelectValue.falseValue, emitOperationIndex);
      assignSelected(operation.componentSelectValue.falseValue);
      out << "    }\n";
      return;
    }
    for(auto dependency : generatedCpuOperationDependencies(operation)) {
      emitScratchProducer(dependency, emitOperationIndex);
    }
    emitted[index] = true;
    emitOperation(operation, false);
  };
  if(dependencyScheduleAllowed) {
    for(std::size_t index : currentDestinations) {
      emitOperationIndex(index);
    }
  } else {
    for(const auto* operation : plan.operations) {
      emitOperation(*operation, false);
    }
  }
  out << "    out0 = c0;\n"
      << "    out1 = c1;\n"
      << "    out2 = c2;\n"
      << "}\n"
      << "static inline void ocl_phos_cpu_native_prepare_uniforms("
      << "ocl_phos_cpu_native_uniforms& uniforms, const ocl_phos_cpu_native_params& params) {\n";
  for(const auto* operation : plan.uniformOperations) {
    emitOperation(*operation, true);
  }
  if(approximatePowerLut) {
    for(const auto* operation : plan.operations) {
      if(operation->kind != ocl::coloragent::ColorProgramOperationKind::componentPowerTriplet) {
        continue;
      }
      const auto operationIndex = static_cast<std::size_t>(operation - program.operations.data());
      const std::size_t componentCount = powerTableComponentCount(*operation);
      for(std::size_t component = 0; component < componentCount; ++component) {
        if(generatedCpuFoldableParameters(program, operation->componentPower.exponent)) {
          out << "  std::call_once(ocl_phos_cpu_native_pow" << operationIndex << "_" << component
              << "_once, [] {\n"
              << "    ocl_phos_cpu_native_prepare_pow_lut(ocl_phos_cpu_native_pow" << operationIndex << "_"
              << component << ", " << cppParam(program, prepared.snapshot, operation->componentPower.exponent, component)
              << ");\n"
              << "  });\n";
        } else {
          out << "  ocl_phos_cpu_native_prepare_pow_lut(uniforms.pow" << operationIndex << "_" << component
              << ", " << cppParam(program, prepared.snapshot, operation->componentPower.exponent, component)
              << ");\n";
        }
      }
    }
  }
  out << "}\n"
      << "extern \"C\" std::size_t ocl_phos_cpu_native_uniform_byte_size() {\n"
      << "  return sizeof(ocl_phos_cpu_native_uniforms);\n"
      << "}\n"
      << "extern \"C\" int ocl_phos_cpu_native_prepare_uniforms_bytes("
      << "void* __restrict uniform_bytes, const float* __restrict p) {\n"
      << "  if(uniform_bytes == nullptr || p == nullptr) return 1;\n"
      << "  const ocl_phos_cpu_native_params params{\n";
  for(std::size_t index = 0; index < program.parameters.size(); ++index) {
    out << "    p[" << index << "]" << (index + 1 == program.parameters.size() ? "\n" : ",\n");
  }
  out << "  };\n"
      << "  auto& uniforms = *reinterpret_cast<ocl_phos_cpu_native_uniforms*>(uniform_bytes);\n"
      << "  uniforms = ocl_phos_cpu_native_uniforms{};\n"
      << "  ocl_phos_cpu_native_prepare_uniforms(uniforms, params);\n"
      << "  return 0;\n"
      << "}\n"
      << "extern \"C\" int ocl_phos_cpu_native_render_prepared("
      << "const float* __restrict source, float* __restrict destination, std::size_t pixels, "
      << "const float* __restrict p, const void* __restrict uniform_bytes) {\n"
      << "  if((pixels > 0 && (source == nullptr || destination == nullptr)) || p == nullptr || "
      << "uniform_bytes == nullptr) return 1;\n"
      << "  const ocl_phos_cpu_native_params params{\n";
  for(std::size_t index = 0; index < program.parameters.size(); ++index) {
    out << "    p[" << index << "]" << (index + 1 == program.parameters.size() ? "\n" : ",\n");
  }
  out << "  };\n"
      << "  const auto& uniforms = *reinterpret_cast<const ocl_phos_cpu_native_uniforms*>(uniform_bytes);\n"
      << (prepared.schedulePlan.vectorWidth == 4 ? "#pragma clang loop unroll_count(4)\n" : "")
      << "  for(std::size_t i = 0; i < pixels; ++i) {\n"
      << "    ocl_phos_cpu_native_render_one(source[i * 3 + 0], source[i * 3 + 1], source[i * 3 + 2], "
      << "destination[i * 3 + 0], destination[i * 3 + 1], destination[i * 3 + 2], params, uniforms);\n"
      << "  }\n"
      << "  return 0;\n"
      << "}\n"
      << "extern \"C\" int ocl_phos_cpu_native_render(const float* __restrict source, float* __restrict destination, "
      << "std::size_t pixels, const float* __restrict p) {\n"
      << "  ocl_phos_cpu_native_uniforms uniforms{};\n"
      << "  const int status = ocl_phos_cpu_native_prepare_uniforms_bytes(&uniforms, p);\n"
      << "  if(status != 0) return status;\n"
      << "  return ocl_phos_cpu_native_render_prepared(source, destination, pixels, p, &uniforms);\n"
      << "}\n"
      << "extern \"C\" int ocl_phos_cpu_native_render_u8_rgb_prepared(const std::uint8_t* __restrict source, "
      << "std::uint8_t* __restrict destination, std::size_t pixels, std::size_t bands, std::size_t red, "
      << "std::size_t green, std::size_t blue, const float* __restrict p, const void* __restrict uniform_bytes) {\n"
      << "  if((pixels > 0 && (source == nullptr || destination == nullptr)) || p == nullptr || "
      << "uniform_bytes == nullptr) return 1;\n"
      << "  const ocl_phos_cpu_native_params params{\n";
  for(std::size_t index = 0; index < program.parameters.size(); ++index) {
    out << "    p[" << index << "]" << (index + 1 == program.parameters.size() ? "\n" : ",\n");
  }
  out << "  };\n"
      << "  const auto& uniforms = *reinterpret_cast<const ocl_phos_cpu_native_uniforms*>(uniform_bytes);\n"
      << "  constexpr float scale = 1.0f / 255.0f;\n"
      << (prepared.schedulePlan.vectorWidth == 4 ? "#pragma clang loop unroll_count(4)\n" : "")
      << "  for(std::size_t i = 0; i < pixels; ++i) {\n"
      << "    const std::size_t sample = i * bands;\n"
      << "    float out0 = 0.0f, out1 = 0.0f, out2 = 0.0f;\n"
      << "    ocl_phos_cpu_native_render_one(static_cast<float>(source[sample + red]) * scale, "
      << "static_cast<float>(source[sample + green]) * scale, static_cast<float>(source[sample + blue]) * scale, "
      << "out0, out1, out2, params, uniforms);\n"
      << "    const std::uint16_t r = ocl_phos_cpu_native_u16(out0);\n"
      << "    const std::uint16_t g = ocl_phos_cpu_native_u16(out1);\n"
      << "    const std::uint16_t b = ocl_phos_cpu_native_u16(out2);\n"
      << "    const std::size_t output = i * 6;\n"
      << "    destination[output + 0] = static_cast<std::uint8_t>(r & 0xffu);\n"
      << "    destination[output + 1] = static_cast<std::uint8_t>((r >> 8) & 0xffu);\n"
      << "    destination[output + 2] = static_cast<std::uint8_t>(g & 0xffu);\n"
      << "    destination[output + 3] = static_cast<std::uint8_t>((g >> 8) & 0xffu);\n"
      << "    destination[output + 4] = static_cast<std::uint8_t>(b & 0xffu);\n"
      << "    destination[output + 5] = static_cast<std::uint8_t>((b >> 8) & 0xffu);\n"
      << "  }\n"
      << "  return 0;\n"
      << "}\n"
      << "extern \"C\" int ocl_phos_cpu_native_render_u8_rgb(const std::uint8_t* __restrict source, "
      << "std::uint8_t* __restrict destination, std::size_t pixels, std::size_t bands, std::size_t red, "
      << "std::size_t green, std::size_t blue, const float* __restrict p) {\n"
      << "  ocl_phos_cpu_native_uniforms uniforms{};\n"
      << "  const int status = ocl_phos_cpu_native_prepare_uniforms_bytes(&uniforms, p);\n"
      << "  if(status != 0) return status;\n"
      << "  return ocl_phos_cpu_native_render_u8_rgb_prepared(source, destination, pixels, bands, red, green, "
      << "blue, p, &uniforms);\n"
      << "}\n"
      << "extern \"C\" int ocl_phos_cpu_native_render_u8_rgb_interleaved_prepared("
      << "const std::uint8_t* __restrict source, std::uint8_t* __restrict destination, std::size_t pixels, "
      << "const float* __restrict p, const void* __restrict uniform_bytes) {\n"
      << "  if((pixels > 0 && (source == nullptr || destination == nullptr)) || p == nullptr || "
      << "uniform_bytes == nullptr) return 1;\n"
      << "  const ocl_phos_cpu_native_params params{\n";
  for(std::size_t index = 0; index < program.parameters.size(); ++index) {
    out << "    p[" << index << "]" << (index + 1 == program.parameters.size() ? "\n" : ",\n");
  }
  out << "  };\n"
      << "  const auto& uniforms = *reinterpret_cast<const ocl_phos_cpu_native_uniforms*>(uniform_bytes);\n"
      << "  constexpr float scale = 1.0f / 255.0f;\n"
      << (prepared.schedulePlan.vectorWidth == 4 ? "#pragma clang loop unroll_count(4)\n" : "")
      << "  for(std::size_t i = 0; i < pixels; ++i) {\n"
      << "    const std::size_t input = i * 3;\n"
      << "    float out0 = 0.0f, out1 = 0.0f, out2 = 0.0f;\n"
      << "    ocl_phos_cpu_native_render_one(static_cast<float>(source[input + 0]) * scale, "
      << "static_cast<float>(source[input + 1]) * scale, static_cast<float>(source[input + 2]) * scale, "
      << "out0, out1, out2, params, uniforms);\n"
      << "    const std::uint16_t r = ocl_phos_cpu_native_u16(out0);\n"
      << "    const std::uint16_t g = ocl_phos_cpu_native_u16(out1);\n"
      << "    const std::uint16_t b = ocl_phos_cpu_native_u16(out2);\n"
      << "    const std::size_t output = i * 6;\n"
      << "    destination[output + 0] = static_cast<std::uint8_t>(r & 0xffu);\n"
      << "    destination[output + 1] = static_cast<std::uint8_t>((r >> 8) & 0xffu);\n"
      << "    destination[output + 2] = static_cast<std::uint8_t>(g & 0xffu);\n"
      << "    destination[output + 3] = static_cast<std::uint8_t>((g >> 8) & 0xffu);\n"
      << "    destination[output + 4] = static_cast<std::uint8_t>(b & 0xffu);\n"
      << "    destination[output + 5] = static_cast<std::uint8_t>((b >> 8) & 0xffu);\n"
      << "  }\n"
      << "  return 0;\n"
      << "}\n"
      << "extern \"C\" int ocl_phos_cpu_native_render_u8_rgb_interleaved("
      << "const std::uint8_t* __restrict source, std::uint8_t* __restrict destination, std::size_t pixels, "
      << "const float* __restrict p) {\n"
      << "  ocl_phos_cpu_native_uniforms uniforms{};\n"
      << "  const int status = ocl_phos_cpu_native_prepare_uniforms_bytes(&uniforms, p);\n"
      << "  if(status != 0) return status;\n"
      << "  return ocl_phos_cpu_native_render_u8_rgb_interleaved_prepared(source, destination, pixels, p, "
      << "&uniforms);\n"
      << "}\n"
      << "extern \"C\" int ocl_phos_cpu_native_render_u16_rgb_prepared(const std::uint8_t* __restrict source, "
      << "std::uint8_t* __restrict destination, std::size_t pixels, std::size_t bands, std::size_t red, "
      << "std::size_t green, std::size_t blue, const float* __restrict p, const void* __restrict uniform_bytes) {\n"
      << "  if((pixels > 0 && (source == nullptr || destination == nullptr)) || p == nullptr || "
      << "uniform_bytes == nullptr) return 1;\n"
      << "  const ocl_phos_cpu_native_params params{\n";
  for(std::size_t index = 0; index < program.parameters.size(); ++index) {
    out << "    p[" << index << "]" << (index + 1 == program.parameters.size() ? "\n" : ",\n");
  }
  out << "  };\n"
      << "  const auto& uniforms = *reinterpret_cast<const ocl_phos_cpu_native_uniforms*>(uniform_bytes);\n"
      << "  constexpr float scale = 1.0f / 65535.0f;\n"
      << (prepared.schedulePlan.vectorWidth == 4 ? "#pragma clang loop unroll_count(4)\n" : "")
      << "  for(std::size_t i = 0; i < pixels; ++i) {\n"
      << "    const std::size_t sample = i * bands;\n"
      << "    const auto read = [&](std::size_t band) {\n"
      << "      const std::size_t offset = (sample + band) * 2;\n"
      << "      return static_cast<float>(static_cast<std::uint32_t>(source[offset]) | "
      << "(static_cast<std::uint32_t>(source[offset + 1]) << 8)) * scale;\n"
      << "    };\n"
      << "    float out0 = 0.0f, out1 = 0.0f, out2 = 0.0f;\n"
      << "    ocl_phos_cpu_native_render_one(read(red), read(green), read(blue), out0, out1, out2, params, uniforms);\n"
      << "    const std::uint16_t r = ocl_phos_cpu_native_u16(out0);\n"
      << "    const std::uint16_t g = ocl_phos_cpu_native_u16(out1);\n"
      << "    const std::uint16_t b = ocl_phos_cpu_native_u16(out2);\n"
      << "    const std::size_t output = i * 6;\n"
      << "    destination[output + 0] = static_cast<std::uint8_t>(r & 0xffu);\n"
      << "    destination[output + 1] = static_cast<std::uint8_t>((r >> 8) & 0xffu);\n"
      << "    destination[output + 2] = static_cast<std::uint8_t>(g & 0xffu);\n"
      << "    destination[output + 3] = static_cast<std::uint8_t>((g >> 8) & 0xffu);\n"
      << "    destination[output + 4] = static_cast<std::uint8_t>(b & 0xffu);\n"
      << "    destination[output + 5] = static_cast<std::uint8_t>((b >> 8) & 0xffu);\n"
      << "  }\n"
      << "  return 0;\n"
      << "}\n"
      << "extern \"C\" int ocl_phos_cpu_native_render_u16_rgb(const std::uint8_t* __restrict source, "
      << "std::uint8_t* __restrict destination, std::size_t pixels, std::size_t bands, std::size_t red, "
      << "std::size_t green, std::size_t blue, const float* __restrict p) {\n"
      << "  ocl_phos_cpu_native_uniforms uniforms{};\n"
      << "  const int status = ocl_phos_cpu_native_prepare_uniforms_bytes(&uniforms, p);\n"
      << "  if(status != 0) return status;\n"
      << "  return ocl_phos_cpu_native_render_u16_rgb_prepared(source, destination, pixels, bands, red, green, "
      << "blue, p, &uniforms);\n"
      << "}\n"
      << "extern \"C\" int ocl_phos_cpu_native_render_u16_rgb_interleaved_prepared("
      << "const std::uint8_t* __restrict source, std::uint8_t* __restrict destination, std::size_t pixels, "
      << "const float* __restrict p, const void* __restrict uniform_bytes) {\n"
      << "  if((pixels > 0 && (source == nullptr || destination == nullptr)) || p == nullptr || "
      << "uniform_bytes == nullptr) return 1;\n"
      << "  const ocl_phos_cpu_native_params params{\n";
  for(std::size_t index = 0; index < program.parameters.size(); ++index) {
    out << "    p[" << index << "]" << (index + 1 == program.parameters.size() ? "\n" : ",\n");
  }
  out << "  };\n"
      << "  const auto& uniforms = *reinterpret_cast<const ocl_phos_cpu_native_uniforms*>(uniform_bytes);\n"
      << "  constexpr float scale = 1.0f / 65535.0f;\n"
      << (prepared.schedulePlan.vectorWidth == 4 ? "#pragma clang loop unroll_count(4)\n" : "")
      << "  for(std::size_t i = 0; i < pixels; ++i) {\n"
      << "    const std::size_t input = i * 6;\n"
      << "    const float in0 = static_cast<float>(static_cast<std::uint32_t>(source[input + 0]) | "
      << "(static_cast<std::uint32_t>(source[input + 1]) << 8)) * scale;\n"
      << "    const float in1 = static_cast<float>(static_cast<std::uint32_t>(source[input + 2]) | "
      << "(static_cast<std::uint32_t>(source[input + 3]) << 8)) * scale;\n"
      << "    const float in2 = static_cast<float>(static_cast<std::uint32_t>(source[input + 4]) | "
      << "(static_cast<std::uint32_t>(source[input + 5]) << 8)) * scale;\n"
      << "    float out0 = 0.0f, out1 = 0.0f, out2 = 0.0f;\n"
      << "    ocl_phos_cpu_native_render_one(in0, in1, in2, out0, out1, out2, params, uniforms);\n"
      << "    const std::uint16_t r = ocl_phos_cpu_native_u16(out0);\n"
      << "    const std::uint16_t g = ocl_phos_cpu_native_u16(out1);\n"
      << "    const std::uint16_t b = ocl_phos_cpu_native_u16(out2);\n"
      << "    const std::size_t output = i * 6;\n"
      << "    destination[output + 0] = static_cast<std::uint8_t>(r & 0xffu);\n"
      << "    destination[output + 1] = static_cast<std::uint8_t>((r >> 8) & 0xffu);\n"
      << "    destination[output + 2] = static_cast<std::uint8_t>(g & 0xffu);\n"
      << "    destination[output + 3] = static_cast<std::uint8_t>((g >> 8) & 0xffu);\n"
      << "    destination[output + 4] = static_cast<std::uint8_t>(b & 0xffu);\n"
      << "    destination[output + 5] = static_cast<std::uint8_t>((b >> 8) & 0xffu);\n"
      << "  }\n"
      << "  return 0;\n"
      << "}\n"
      << "extern \"C\" int ocl_phos_cpu_native_render_u16_rgb_interleaved("
      << "const std::uint8_t* __restrict source, std::uint8_t* __restrict destination, std::size_t pixels, "
      << "const float* __restrict p) {\n"
      << "  ocl_phos_cpu_native_uniforms uniforms{};\n"
      << "  const int status = ocl_phos_cpu_native_prepare_uniforms_bytes(&uniforms, p);\n"
      << "  if(status != 0) return status;\n"
      << "  return ocl_phos_cpu_native_render_u16_rgb_interleaved_prepared(source, destination, pixels, p, "
      << "&uniforms);\n"
      << "}\n";
  return out.str();
}

std::string fragmentTargetContractIdentity(const CallableColorFragmentTargetContract& contract) {
  const auto preimage = ocl::resource::MessagePackValue::makeMap({
    { "schema", ocl::resource::MessagePackValue::makeString("opencolorlab.coloragent.callable-fragment-target.v0") },
    { "target", unsignedValue(static_cast<std::uint32_t>(contract.target)) },
    { "target_family", ocl::resource::MessagePackValue::makeString(contract.targetFamily) },
    { "compiler_identity", ocl::resource::MessagePackValue::makeString(contract.compilerIdentity) },
    { "source_abi", ocl::resource::MessagePackValue::makeString(contract.sourceAbi) },
    { "value_abi", ocl::resource::MessagePackValue::makeString(contract.valueAbi) },
    { "math_contract_identity", ocl::resource::MessagePackValue::makeString(contract.mathContractIdentity) },
    { "target_features_identity", ocl::resource::MessagePackValue::makeString(contract.targetFeaturesIdentity) },
    { "compilation_options_identity", ocl::resource::MessagePackValue::makeString(contract.compilationOptionsIdentity) }
  });
  return colorAgentCborIdentity("cft", preimage);
}

std::string callableFragmentSymbol(std::string_view identitySeed) {
  const std::string suffix = digest::blake3Base58b12(bytesOfText(identitySeed));
  std::string symbol = "ocl_ca_fragment_";
  for(char ch : suffix) {
    const auto uch = static_cast<unsigned char>(ch);
    symbol.push_back(std::isalnum(uch) ? ch : '_');
  }
  return symbol;
}

std::string metalFloat(double value) {
  if(!std::isfinite(value)) {
    throw std::runtime_error("unsupported_program: Metal callable fragment requires finite constants");
  }
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::setprecision(9) << static_cast<float>(value) << "f";
  std::string literal = out.str();
  if(literal.find_first_of(".eE") == std::string::npos) {
    literal.insert(literal.size() - 1, ".0");
  }
  return literal;
}

std::string metalRef(ColorProgramTripletValueRef ref, std::size_t component) {
  const std::string suffix = component == 0 ? ".x" : component == 1 ? ".y" : ".z";
  if(ref.location == ColorProgramTripletLocation::current) {
    return "c" + suffix;
  }
  return "s" + std::to_string(ref.index) + suffix;
}

std::string metalTripletRef(ColorProgramTripletValueRef ref) {
  if(ref.location == ColorProgramTripletLocation::current) {
    return "c";
  }
  return "s" + std::to_string(ref.index);
}

std::string metalParam(
  const ColorProgram& program,
  ColorProgramParameterRef ref
) {
  if(ref.index >= program.parameters.size()) {
    throw std::runtime_error("unsupported_program: Metal callable fragment parameter reference is out of range");
  }
  return "parameters.k" + std::to_string(ref.index);
}

std::string metalParam(
  const ColorProgram& program,
  const ColorProgramTripletParameterRefs& refs,
  std::size_t component
) {
  return metalParam(program, refs.values[component]);
}

void emitMetalAssignTriplet(
  std::ostringstream& out,
  ColorProgramTripletValueRef destination,
  const std::array<std::string, 3>& values
) {
  out << "  " << metalTripletRef(destination) << " = float3(" <<
    values[0] << ", " << values[1] << ", " << values[2] << ");\n";
}

std::uint32_t metalCurveTableOffset(
  const ColorProgramOperation& operation,
  std::size_t component
) {
  std::uint32_t offset = 0;
  for(std::size_t index = 0; index < component; ++index) {
    const ToneCurveInfo& curve = operation.transferCurves[index];
    if(curve.kind == ToneCurveKind::table) {
      offset += curve.tableEntryCount;
    }
  }
  return offset;
}

std::string metalTransfer(
  const ColorProgramOperation& operation,
  const std::string& value,
  std::size_t component,
  bool encode
) {
  const ToneCurveInfo& curve = operation.transferCurves[component];
  switch(curve.kind) {
    case ToneCurveKind::identity:
      return "max(0.0f, " + value + ")";
    case ToneCurveKind::gamma: {
      const double exponent = encode ? 1.0 / curve.gamma : curve.gamma;
      return "pow(max(0.0f, " + value + "), " + metalFloat(exponent) + ")";
    }
    case ToneCurveKind::table: {
      const std::string helper = encode
        ? "ocl_ca_inverse_sample_table"
        : "ocl_ca_sample_table";
      return helper + "(resource" + std::to_string(operation.resourceIndex) +
        ", " + std::to_string(metalCurveTableOffset(operation, component)) +
        "u, " + std::to_string(curve.tableEntryCount) + "u, " + value + ")";
    }
    case ToneCurveKind::parametric:
      break;
  }

  const std::string v = "max(0.0f, " + value + ")";
  const std::string g = metalFloat(curve.parameters[0]);
  const std::string a = metalFloat(curve.parameters[1]);
  const std::string b = metalFloat(curve.parameters[2]);
  const std::string c = metalFloat(curve.parameters[3]);
  const std::string d = metalFloat(curve.parameters[4]);
  const std::string e = metalFloat(curve.parameters[5]);
  const std::string f = metalFloat(curve.parameters[6]);
  if(!encode) {
    switch(curve.functionType) {
      case 0:
        return "pow(" + v + ", " + g + ")";
      case 1:
        return "((" + a + " != 0.0f && " + v + " >= -" + b + " / " + a +
          ") ? pow(" + a + " * " + v + " + " + b + ", " + g + ") : 0.0f)";
      case 2:
        return "((" + a + " != 0.0f && " + v + " >= -" + b + " / " + a +
          ") ? pow(" + a + " * " + v + " + " + b + ", " + g + ") + " + c + " : " + c + ")";
      case 3:
        return "((" + v + " >= " + d + ") ? pow(" + a + " * " + v + " + " + b +
          ", " + g + ") : " + c + " * " + v + ")";
      case 4:
        return "((" + v + " >= " + d + ") ? pow(" + a + " * " + v + " + " + b +
          ", " + g + ") + " + e + " : " + c + " * " + v + " + " + f + ")";
      default:
        return value;
    }
  }

  switch(curve.functionType) {
    case 0:
      return "pow(" + v + ", 1.0f / " + g + ")";
    case 1:
      return "(pow(" + v + ", 1.0f / " + g + ") - " + b + ") / " + a;
    case 2:
      return "(pow(max(" + v + " - " + c + ", 0.0f), 1.0f / " + g + ") - " + b + ") / " + a;
    case 3:
      return "((" + v + " >= " + c + " * " + d + ") ? (pow(" + v +
        ", 1.0f / " + g + ") - " + b + ") / " + a + " : " + v + " / " + c + ")";
    case 4: {
      const std::string yd = "(pow(" + a + " * " + d + " + " + b + ", " + g + ") + " + e + ")";
      return "((" + v + " >= " + yd + ") ? (pow(max(" + v + " - " + e +
        ", 0.0f), 1.0f / " + g + ") - " + b + ") / " + a +
        " : (" + v + " - " + f + ") / " + c + ")";
    }
    default:
      return value;
  }
}

bool callableFragmentOperationSupported(const ColorProgramOperation& operation) {
  switch(operation.kind) {
    case ColorProgramOperationKind::matrix3x3:
    case ColorProgramOperationKind::transferEncodeTriplet:
    case ColorProgramOperationKind::transferDecodeTriplet:
    case ColorProgramOperationKind::componentAffineTriplet:
    case ColorProgramOperationKind::componentClampTriplet:
    case ColorProgramOperationKind::componentPowerTriplet:
    case ColorProgramOperationKind::componentMixTriplet:
    case ColorProgramOperationKind::componentSmoothstepTriplet:
    case ColorProgramOperationKind::componentGreaterEqualTriplet:
    case ColorProgramOperationKind::componentSelectTriplet:
    case ColorProgramOperationKind::componentOffsetDivideTriplet:
    case ColorProgramOperationKind::componentAbsTriplet:
    case ColorProgramOperationKind::componentSqrtTriplet:
    case ColorProgramOperationKind::horizontalMinTriplet:
    case ColorProgramOperationKind::horizontalMaxTriplet:
    case ColorProgramOperationKind::vectorLengthTriplet:
    case ColorProgramOperationKind::componentAddTriplet:
    case ColorProgramOperationKind::componentSubtractTriplet:
    case ColorProgramOperationKind::componentMultiplyTriplet:
    case ColorProgramOperationKind::componentDivideTriplet:
    case ColorProgramOperationKind::scalarSplatTriplet:
    case ColorProgramOperationKind::stableRankTriplet:
    case ColorProgramOperationKind::componentSelectValueTriplet:
    case ColorProgramOperationKind::horizontalSumTriplet:
    case ColorProgramOperationKind::componentSwizzleTriplet:
    case ColorProgramOperationKind::componentMultiplyAddTriplet:
    case ColorProgramOperationKind::componentScaleAroundTriplet:
    case ColorProgramOperationKind::componentConstructTriplet:
    case ColorProgramOperationKind::componentExpTriplet:
    case ColorProgramOperationKind::clut3dTriplet:
    case ColorProgramOperationKind::curveSetTriplet:
      return true;
  }
  return false;
}

std::string metalCallableFragmentSource(
  const FinalizedColorProgram& physicalProgram,
  std::string_view symbol
) {
  const ColorProgram& program = physicalProgram.program;
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << "#include <metal_stdlib>\n"
      << "using namespace metal;\n\n"
      << "struct ColorAgentFragmentParameters {\n";
  if(program.parameters.empty()) {
    out << "  uint reserved;\n";
  } else {
    for(std::size_t index = 0; index < program.parameters.size(); ++index) {
      out << "  float k" << index << ";\n";
    }
  }
  out << "};\n\n"
      << "struct ColorAgentFragmentContext {\n"
      << "  uint reserved;\n"
      << "};\n\n"
      << "static inline float ocl_ca_sample_table(constant float* table, uint offset, uint count, float value) {\n"
      << "  if(count <= 1u) return max(0.0f, value);\n"
      << "  const float x = clamp(value, 0.0f, 1.0f) * float(count - 1u);\n"
      << "  const uint lo = min(uint(floor(x)), count - 1u);\n"
      << "  const uint hi = min(lo + 1u, count - 1u);\n"
      << "  const float f = x - float(lo);\n"
      << "  return mix(table[offset + lo], table[offset + hi], f);\n"
      << "}\n\n"
      << "static inline float ocl_ca_inverse_sample_table(constant float* table, uint offset, uint count, float value) {\n"
      << "  if(count <= 1u) return max(0.0f, value);\n"
      << "  const float target = clamp(value, 0.0f, 1.0f);\n"
      << "  for(uint index = 1u; index < count; ++index) {\n"
      << "    const float lo = table[offset + index - 1u];\n"
      << "    const float hi = table[offset + index];\n"
      << "    if(target <= hi || index == count - 1u) {\n"
      << "      const float denom = max(hi - lo, 0.000001f);\n"
      << "      const float t = clamp((target - lo) / denom, 0.0f, 1.0f);\n"
      << "      return (float(index) - 1.0f + t) / float(count - 1u);\n"
      << "    }\n"
      << "  }\n"
      << "  return 1.0f;\n"
      << "}\n\n"
      << "static inline uint ocl_ca_clut3d_index(uint3 grid, uint r, uint g, uint b) {\n"
      << "  return ((r * grid.y + g) * grid.z + b) * 3u;\n"
      << "}\n\n"
      << "static inline float3 ocl_ca_clut3d_read(constant float* table, uint3 grid, uint r, uint g, uint b) {\n"
      << "  const uint index = ocl_ca_clut3d_index(grid, min(r, grid.x - 1u), min(g, grid.y - 1u), min(b, grid.z - 1u));\n"
      << "  return float3(table[index], table[index + 1u], table[index + 2u]);\n"
      << "}\n\n"
      << "static inline float3 ocl_ca_clut3d_linear(constant float* table, uint3 grid, float3 value) {\n"
      << "  const float3 scaled = clamp(value, float3(0.0f), float3(1.0f)) * float3(grid - uint3(1u));\n"
      << "  const uint3 lo = min(uint3(floor(scaled)), grid - uint3(1u));\n"
      << "  const uint3 hi = min(lo + uint3(1u), grid - uint3(1u));\n"
      << "  const float3 f = scaled - float3(lo);\n"
      << "  const float3 c00 = mix(ocl_ca_clut3d_read(table, grid, lo.x, lo.y, lo.z), ocl_ca_clut3d_read(table, grid, hi.x, lo.y, lo.z), f.x);\n"
      << "  const float3 c01 = mix(ocl_ca_clut3d_read(table, grid, lo.x, lo.y, hi.z), ocl_ca_clut3d_read(table, grid, hi.x, lo.y, hi.z), f.x);\n"
      << "  const float3 c10 = mix(ocl_ca_clut3d_read(table, grid, lo.x, hi.y, lo.z), ocl_ca_clut3d_read(table, grid, hi.x, hi.y, lo.z), f.x);\n"
      << "  const float3 c11 = mix(ocl_ca_clut3d_read(table, grid, lo.x, hi.y, hi.z), ocl_ca_clut3d_read(table, grid, hi.x, hi.y, hi.z), f.x);\n"
      << "  return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);\n"
      << "}\n\n"
      << "static inline void ocl_ca_add_delta(thread float3& output, float3 from, float3 to, float amount) {\n"
      << "  output += (to - from) * amount;\n"
      << "}\n\n"
      << "static inline float3 ocl_ca_clut3d_tetrahedral(constant float* table, uint3 grid, float3 value) {\n"
      << "  const float3 scaled = clamp(value, float3(0.0f), float3(1.0f)) * float3(grid - uint3(1u));\n"
      << "  const uint3 lo = min(uint3(floor(scaled)), grid - uint3(1u));\n"
      << "  const uint3 hi = min(lo + uint3(1u), grid - uint3(1u));\n"
      << "  const float fx = scaled.x - float(lo.x);\n"
      << "  const float fy = scaled.y - float(lo.y);\n"
      << "  const float fz = scaled.z - float(lo.z);\n"
      << "  const float3 c000 = ocl_ca_clut3d_read(table, grid, lo.x, lo.y, lo.z);\n"
      << "  const float3 c001 = ocl_ca_clut3d_read(table, grid, lo.x, lo.y, hi.z);\n"
      << "  const float3 c010 = ocl_ca_clut3d_read(table, grid, lo.x, hi.y, lo.z);\n"
      << "  const float3 c011 = ocl_ca_clut3d_read(table, grid, lo.x, hi.y, hi.z);\n"
      << "  const float3 c100 = ocl_ca_clut3d_read(table, grid, hi.x, lo.y, lo.z);\n"
      << "  const float3 c101 = ocl_ca_clut3d_read(table, grid, hi.x, lo.y, hi.z);\n"
      << "  const float3 c110 = ocl_ca_clut3d_read(table, grid, hi.x, hi.y, lo.z);\n"
      << "  const float3 c111 = ocl_ca_clut3d_read(table, grid, hi.x, hi.y, hi.z);\n"
      << "  float3 output = c000;\n"
      << "  if(fx >= fy) {\n"
      << "    if(fy >= fz) { ocl_ca_add_delta(output, c000, c100, fx); ocl_ca_add_delta(output, c100, c110, fy); ocl_ca_add_delta(output, c110, c111, fz); }\n"
      << "    else if(fx >= fz) { ocl_ca_add_delta(output, c000, c100, fx); ocl_ca_add_delta(output, c100, c101, fz); ocl_ca_add_delta(output, c101, c111, fy); }\n"
      << "    else { ocl_ca_add_delta(output, c000, c001, fz); ocl_ca_add_delta(output, c001, c101, fx); ocl_ca_add_delta(output, c101, c111, fy); }\n"
      << "  } else {\n"
      << "    if(fx >= fz) { ocl_ca_add_delta(output, c000, c010, fy); ocl_ca_add_delta(output, c010, c110, fx); ocl_ca_add_delta(output, c110, c111, fz); }\n"
      << "    else if(fy >= fz) { ocl_ca_add_delta(output, c000, c010, fy); ocl_ca_add_delta(output, c010, c011, fz); ocl_ca_add_delta(output, c011, c111, fx); }\n"
      << "    else { ocl_ca_add_delta(output, c000, c001, fz); ocl_ca_add_delta(output, c001, c011, fy); ocl_ca_add_delta(output, c011, c111, fx); }\n"
      << "  }\n"
      << "  return output;\n"
      << "}\n\n"
      << "float3 " << symbol << "(float3 input, constant ColorAgentFragmentParameters& parameters, "
      << "constant ColorAgentFragmentContext& context";
  for(std::size_t index = 0; index < program.resources.size(); ++index) {
    out << ", constant float* resource" << index;
  }
  out << ") {\n"
      << "  (void)parameters;\n"
      << "  (void)context;\n"
      << "  float3 c = input;\n";
  for(std::uint32_t index = 0; index < program.scratchTripletCount; ++index) {
    out << "  float3 s" << index << " = float3(0.0f);\n";
  }
  for(const ColorProgramOperation& operation : program.operations) {
    const auto src = [&](std::size_t component) {
      return metalRef(operation.source, component);
    };
    const auto ref = [&](ColorProgramTripletValueRef value, std::size_t component) {
      return metalRef(value, component);
    };
    switch(operation.kind) {
      case ColorProgramOperationKind::matrix3x3:
        emitMetalAssignTriplet(out, operation.destination, {
          metalFloat(operation.matrix.values[0]) + " * " + src(0) + " + " +
            metalFloat(operation.matrix.values[1]) + " * " + src(1) + " + " +
            metalFloat(operation.matrix.values[2]) + " * " + src(2),
          metalFloat(operation.matrix.values[3]) + " * " + src(0) + " + " +
            metalFloat(operation.matrix.values[4]) + " * " + src(1) + " + " +
            metalFloat(operation.matrix.values[5]) + " * " + src(2),
          metalFloat(operation.matrix.values[6]) + " * " + src(0) + " + " +
            metalFloat(operation.matrix.values[7]) + " * " + src(1) + " + " +
            metalFloat(operation.matrix.values[8]) + " * " + src(2)
        });
        break;
      case ColorProgramOperationKind::transferEncodeTriplet:
      case ColorProgramOperationKind::transferDecodeTriplet:
      case ColorProgramOperationKind::curveSetTriplet: {
        const bool encode = operation.kind == ColorProgramOperationKind::transferEncodeTriplet;
        emitMetalAssignTriplet(out, operation.destination, {
          metalTransfer(operation, src(0), 0, encode),
          metalTransfer(operation, src(1), 1, encode),
          metalTransfer(operation, src(2), 2, encode)
        });
        break;
      }
      case ColorProgramOperationKind::componentAffineTriplet:
        emitMetalAssignTriplet(out, operation.destination, {
          src(0) + " * " + metalParam(program, operation.componentAffine.scale, 0) + " + " +
            metalParam(program, operation.componentAffine.offset, 0),
          src(1) + " * " + metalParam(program, operation.componentAffine.scale, 1) + " + " +
            metalParam(program, operation.componentAffine.offset, 1),
          src(2) + " * " + metalParam(program, operation.componentAffine.scale, 2) + " + " +
            metalParam(program, operation.componentAffine.offset, 2)
        });
        break;
      case ColorProgramOperationKind::componentOffsetDivideTriplet:
        emitMetalAssignTriplet(out, operation.destination, {
          "(" + src(0) + " + " + metalParam(program, operation.componentAffine.offset, 0) + ") / " +
            metalParam(program, operation.componentAffine.scale, 0),
          "(" + src(1) + " + " + metalParam(program, operation.componentAffine.offset, 1) + ") / " +
            metalParam(program, operation.componentAffine.scale, 1),
          "(" + src(2) + " + " + metalParam(program, operation.componentAffine.offset, 2) + ") / " +
            metalParam(program, operation.componentAffine.scale, 2)
        });
        break;
      case ColorProgramOperationKind::componentClampTriplet:
        emitMetalAssignTriplet(out, operation.destination, {
          "clamp(" + src(0) + ", " + metalParam(program, operation.componentClamp.minimum, 0) +
            ", " + metalParam(program, operation.componentClamp.maximum, 0) + ")",
          "clamp(" + src(1) + ", " + metalParam(program, operation.componentClamp.minimum, 1) +
            ", " + metalParam(program, operation.componentClamp.maximum, 1) + ")",
          "clamp(" + src(2) + ", " + metalParam(program, operation.componentClamp.minimum, 2) +
            ", " + metalParam(program, operation.componentClamp.maximum, 2) + ")"
        });
        break;
      case ColorProgramOperationKind::componentPowerTriplet:
        emitMetalAssignTriplet(out, operation.destination, {
          "pow(" + src(0) + ", " + metalParam(program, operation.componentPower.exponent, 0) + ")",
          "pow(" + src(1) + ", " + metalParam(program, operation.componentPower.exponent, 1) + ")",
          "pow(" + src(2) + ", " + metalParam(program, operation.componentPower.exponent, 2) + ")"
        });
        break;
      case ColorProgramOperationKind::componentMixTriplet:
        emitMetalAssignTriplet(out, operation.destination, {
          "mix(" + src(0) + ", " + metalParam(program, operation.componentMix.target, 0) +
            ", " + metalParam(program, operation.componentMix.amount, 0) + ")",
          "mix(" + src(1) + ", " + metalParam(program, operation.componentMix.target, 1) +
            ", " + metalParam(program, operation.componentMix.amount, 1) + ")",
          "mix(" + src(2) + ", " + metalParam(program, operation.componentMix.target, 2) +
            ", " + metalParam(program, operation.componentMix.amount, 2) + ")"
        });
        break;
      case ColorProgramOperationKind::componentSmoothstepTriplet:
        emitMetalAssignTriplet(out, operation.destination, {
          "smoothstep(" + metalParam(program, operation.componentSmoothstep.edge0, 0) + ", " +
            metalParam(program, operation.componentSmoothstep.edge1, 0) + ", " + src(0) + ")",
          "smoothstep(" + metalParam(program, operation.componentSmoothstep.edge0, 1) + ", " +
            metalParam(program, operation.componentSmoothstep.edge1, 1) + ", " + src(1) + ")",
          "smoothstep(" + metalParam(program, operation.componentSmoothstep.edge0, 2) + ", " +
            metalParam(program, operation.componentSmoothstep.edge1, 2) + ", " + src(2) + ")"
        });
        break;
      case ColorProgramOperationKind::componentGreaterEqualTriplet: {
        const auto cmp = [&](std::size_t component) {
          const char* op = operation.componentGreaterEqual.predicate == ColorProgramComparisonPredicate::greaterThan ? " > " :
            operation.componentGreaterEqual.predicate == ColorProgramComparisonPredicate::lessEqual ? " <= " :
            operation.componentGreaterEqual.predicate == ColorProgramComparisonPredicate::lessThan ? " < " : " >= ";
          return "(" + src(component) + op +
            metalParam(program, operation.componentGreaterEqual.threshold, component) + " ? 1.0f : 0.0f)";
        };
        emitMetalAssignTriplet(out, operation.destination, { cmp(0), cmp(1), cmp(2) });
        break;
      }
      case ColorProgramOperationKind::componentSelectTriplet:
        emitMetalAssignTriplet(out, operation.destination, {
          "(" + src(0) + " >= 0.5f ? " + metalParam(program, operation.componentSelect.trueValue, 0) +
            " : " + metalParam(program, operation.componentSelect.falseValue, 0) + ")",
          "(" + src(1) + " >= 0.5f ? " + metalParam(program, operation.componentSelect.trueValue, 1) +
            " : " + metalParam(program, operation.componentSelect.falseValue, 1) + ")",
          "(" + src(2) + " >= 0.5f ? " + metalParam(program, operation.componentSelect.trueValue, 2) +
            " : " + metalParam(program, operation.componentSelect.falseValue, 2) + ")"
        });
        break;
      case ColorProgramOperationKind::componentAbsTriplet:
        emitMetalAssignTriplet(out, operation.destination, {
          "abs(" + src(0) + ")",
          "abs(" + src(1) + ")",
          "abs(" + src(2) + ")"
        });
        break;
      case ColorProgramOperationKind::componentSqrtTriplet:
        emitMetalAssignTriplet(out, operation.destination, {
          "sqrt(" + src(0) + ")",
          "sqrt(" + src(1) + ")",
          "sqrt(" + src(2) + ")"
        });
        break;
      case ColorProgramOperationKind::componentExpTriplet:
        emitMetalAssignTriplet(out, operation.destination, {
          "exp(" + src(0) + ")",
          "exp(" + src(1) + ")",
          "exp(" + src(2) + ")"
        });
        break;
      case ColorProgramOperationKind::horizontalMinTriplet: {
        const auto value = "min(min(" + src(0) + ", " + src(1) + "), " + src(2) + ")";
        emitMetalAssignTriplet(out, operation.destination, { value, value, value });
        break;
      }
      case ColorProgramOperationKind::horizontalMaxTriplet: {
        const auto value = "max(max(" + src(0) + ", " + src(1) + "), " + src(2) + ")";
        emitMetalAssignTriplet(out, operation.destination, { value, value, value });
        break;
      }
      case ColorProgramOperationKind::horizontalSumTriplet: {
        const auto value = "(" + src(0) + " + " + src(1) + " + " + src(2) + ")";
        emitMetalAssignTriplet(out, operation.destination, { value, value, value });
        break;
      }
      case ColorProgramOperationKind::vectorLengthTriplet: {
        const auto value = "length(float3(" + src(0) + ", " + src(1) + ", " + src(2) + "))";
        emitMetalAssignTriplet(out, operation.destination, { value, value, value });
        break;
      }
      case ColorProgramOperationKind::componentAddTriplet:
      case ColorProgramOperationKind::componentSubtractTriplet:
      case ColorProgramOperationKind::componentMultiplyTriplet:
      case ColorProgramOperationKind::componentDivideTriplet: {
        const char* op = operation.kind == ColorProgramOperationKind::componentAddTriplet ? " + " :
          operation.kind == ColorProgramOperationKind::componentSubtractTriplet ? " - " :
          operation.kind == ColorProgramOperationKind::componentMultiplyTriplet ? " * " : " / ";
        emitMetalAssignTriplet(out, operation.destination, {
          src(0) + op + ref(operation.componentBinary.right, 0),
          src(1) + op + ref(operation.componentBinary.right, 1),
          src(2) + op + ref(operation.componentBinary.right, 2)
        });
        break;
      }
      case ColorProgramOperationKind::scalarSplatTriplet: {
        const auto value = metalParam(program, operation.scalarParameter);
        emitMetalAssignTriplet(out, operation.destination, { value, value, value });
        break;
      }
      case ColorProgramOperationKind::stableRankTriplet:
        emitMetalAssignTriplet(out, operation.destination, {
          "float((" + src(1) + " < " + src(0) + " ? 1 : 0) + (" + src(2) + " < " + src(0) + " ? 1 : 0))",
          "float((" + src(0) + " <= " + src(1) + " ? 1 : 0) + (" + src(2) + " < " + src(1) + " ? 1 : 0))",
          "float((" + src(0) + " <= " + src(2) + " ? 1 : 0) + (" + src(1) + " <= " + src(2) + " ? 1 : 0))"
        });
        break;
      case ColorProgramOperationKind::componentSelectValueTriplet:
        emitMetalAssignTriplet(out, operation.destination, {
          "(" + src(0) + " >= 0.5f ? " + ref(operation.componentSelectValue.trueValue, 0) +
            " : " + ref(operation.componentSelectValue.falseValue, 0) + ")",
          "(" + src(1) + " >= 0.5f ? " + ref(operation.componentSelectValue.trueValue, 1) +
            " : " + ref(operation.componentSelectValue.falseValue, 1) + ")",
          "(" + src(2) + " >= 0.5f ? " + ref(operation.componentSelectValue.trueValue, 2) +
            " : " + ref(operation.componentSelectValue.falseValue, 2) + ")"
        });
        break;
      case ColorProgramOperationKind::componentSwizzleTriplet:
        emitMetalAssignTriplet(out, operation.destination, {
          src(operation.componentSwizzle.components[0]),
          src(operation.componentSwizzle.components[1]),
          src(operation.componentSwizzle.components[2])
        });
        break;
      case ColorProgramOperationKind::componentMultiplyAddTriplet:
        emitMetalAssignTriplet(out, operation.destination, {
          src(0) + " * " + ref(operation.componentMultiplyAdd.right, 0) + " + " +
            ref(operation.componentMultiplyAdd.addend, 0),
          src(1) + " * " + ref(operation.componentMultiplyAdd.right, 1) + " + " +
            ref(operation.componentMultiplyAdd.addend, 1),
          src(2) + " * " + ref(operation.componentMultiplyAdd.right, 2) + " + " +
            ref(operation.componentMultiplyAdd.addend, 2)
        });
        break;
      case ColorProgramOperationKind::componentScaleAroundTriplet:
        emitMetalAssignTriplet(out, operation.destination, {
          ref(operation.componentScaleAround.center, 0) + " + (" + src(0) + " - " +
            ref(operation.componentScaleAround.center, 0) + ") * " +
            ref(operation.componentScaleAround.factor, 0),
          ref(operation.componentScaleAround.center, 1) + " + (" + src(1) + " - " +
            ref(operation.componentScaleAround.center, 1) + ") * " +
            ref(operation.componentScaleAround.factor, 1),
          ref(operation.componentScaleAround.center, 2) + " + (" + src(2) + " - " +
            ref(operation.componentScaleAround.center, 2) + ") * " +
            ref(operation.componentScaleAround.factor, 2)
        });
        break;
      case ColorProgramOperationKind::componentConstructTriplet:
        emitMetalAssignTriplet(out, operation.destination, {
          src(0),
          ref(operation.componentConstruct.second, 0),
          ref(operation.componentConstruct.third, 0)
        });
        break;
      case ColorProgramOperationKind::clut3dTriplet: {
        const std::string helper =
          operation.clut3d.interpolation == ColorProgramInterpolation::tetrahedral
            ? "ocl_ca_clut3d_tetrahedral"
            : "ocl_ca_clut3d_linear";
        out << "  " << metalTripletRef(operation.destination) << " = " << helper <<
          "(resource" << operation.resourceIndex << ", uint3(" <<
          operation.clut3d.gridPoints[0] << "u, " <<
          operation.clut3d.gridPoints[1] << "u, " <<
          operation.clut3d.gridPoints[2] << "u), " <<
          metalTripletRef(operation.source) << ");\n";
        break;
      }
      default:
        throw std::runtime_error("unsupported_program: Metal callable fragment does not support operation kind " +
          std::to_string(static_cast<std::uint32_t>(operation.kind)));
    }
  }
  out << "  return c;\n"
      << "}\n";
  return out.str();
}

} // namespace

std::optional<ColorProcessorResourceDescriptor> resourceDescriptorByKind(
  const ColorProcessorResourcePlan& plan,
  ColorProcessorResourceKind kind
) {
  const auto found = std::find_if(plan.descriptors.begin(), plan.descriptors.end(), [&](const auto& descriptor) {
    return descriptor.kind == kind;
  });
  if(found == plan.descriptors.end()) {
    return std::nullopt;
  }
  return *found;
}

ExecutionResult describeColorProcessorGeneratedCpuCompileTarget(
  const ColorProcessor& processor,
  const GeneratedCpuBackendContract& contract,
  GeneratedCpuCompileTarget& output
) {
  if(contract.backend.empty() ||
     contract.compilerIdentity.empty() ||
     contract.sourceAbi.empty() ||
     contract.bufferAbi.empty() ||
     contract.scheduleIdentity.empty() ||
     contract.compilationOptionsIdentity.empty()) {
    return invalidColorProgram("ColorAgent generated CPU backend contract is incomplete");
  }
  GeneratedCpuSchedulePlan schedulePlan;
  const ExecutionResult scheduleStatus = describeGeneratedCpuSchedulePlan(contract, schedulePlan);
  if(!scheduleStatus.ok()) {
    return scheduleStatus;
  }

  ColorProcessorResourcePlan plan;
  const ExecutionResult planStatus = describeColorProcessorResources(processor, plan);
  if(!planStatus.ok()) {
    return planStatus;
  }
  FinalizedColorProgram physicalProgram;
  const ExecutionResult finalization =
    finalizedPhysicalProgramForProcessor(processor, physicalProgram);
  if(!finalization.ok()) {
    return finalization;
  }
  ocl::resource::MessagePackValue valueProgram;
  std::string valueProgramIdentity;
  std::size_t valueProgramOperationCount = 0;
  const ExecutionResult valueProgramStatus = colorProgramValueProgramValue(
    physicalProgram.program,
    valueProgram,
    &valueProgramIdentity,
    &valueProgramOperationCount
  );
  if(!valueProgramStatus.ok()) {
    return valueProgramStatus;
  }

  const auto parameterDescriptor =
    resourceDescriptorByKind(plan, ColorProcessorResourceKind::parameterBuffer);
  if(!parameterDescriptor) {
    return invalidColorProgram("ColorAgent generated CPU target requires a parameter layout descriptor");
  }
  const std::size_t resourceBufferCount = std::count_if(
    plan.descriptors.begin(),
    plan.descriptors.end(),
    [](const auto& descriptor) {
      return descriptor.kind == ColorProcessorResourceKind::dataBuffer;
    }
  );

  output = {};
  output.contract = contract;
  output.schedulePlan = schedulePlan;
  output.physicalProgramIdentity = physicalProgram.identity;
  output.valueProgramIdentity = valueProgramIdentity;
  output.valueProgramOperationCount = valueProgramOperationCount;
  output.resourcePlanIdentity = plan.identity;
  output.parameterLayoutIdentity = parameterDescriptor->identity;
  output.resourceLayoutIdentity = plan.identity;
  output.resourceBufferCount = resourceBufferCount;

  const auto preimage = ocl::resource::MessagePackValue::makeMap({
    { "schema", ocl::resource::MessagePackValue::makeString("opencolorlab.coloragent.generated-cpu-compile-target.v0") },
    { "backend", ocl::resource::MessagePackValue::makeString(output.contract.backend) },
    { "compiler_identity", ocl::resource::MessagePackValue::makeString(output.contract.compilerIdentity) },
    { "source_abi", ocl::resource::MessagePackValue::makeString(output.contract.sourceAbi) },
    { "buffer_abi", ocl::resource::MessagePackValue::makeString(output.contract.bufferAbi) },
    { "schedule_identity", ocl::resource::MessagePackValue::makeString(output.contract.scheduleIdentity) },
    { "schedule_plan_identity", ocl::resource::MessagePackValue::makeString(output.schedulePlan.identity) },
    { "compilation_options_identity", ocl::resource::MessagePackValue::makeString(output.contract.compilationOptionsIdentity) },
    { "physical_program_identity", ocl::resource::MessagePackValue::makeString(output.physicalProgramIdentity) },
    { "value_program_identity", ocl::resource::MessagePackValue::makeString(output.valueProgramIdentity) },
    { "value_program_operation_count", unsignedValue(output.valueProgramOperationCount) },
    { "resource_plan_identity", ocl::resource::MessagePackValue::makeString(output.resourcePlanIdentity) },
    { "parameter_layout_identity", ocl::resource::MessagePackValue::makeString(output.parameterLayoutIdentity) },
    { "resource_layout_identity", ocl::resource::MessagePackValue::makeString(output.resourceLayoutIdentity) },
    { "resource_buffer_count", unsignedValue(output.resourceBufferCount) }
  });
  output.identityInput = "deterministic-cbor:opencolorlab.coloragent.generated-cpu-compile-target.v0";
  output.identity = generatedCpuCborIdentity("cct", preimage);
  return {};
}

ExecutionResult describeGeneratedCpuSourceArtifact(
  const GeneratedCpuCompileTarget& target,
  std::span<const std::uint8_t> sourceBytes,
  GeneratedCpuSourceArtifact& output
) {
  if(target.identity.empty()) {
    return invalidColorProgram("ColorAgent generated CPU source artifact requires a compile target identity");
  }
  if(sourceBytes.empty()) {
    return invalidColorProgram("ColorAgent generated CPU source artifact requires source bytes");
  }
  output = {};
  output.compileTargetIdentity = target.identity;
  output.sourceHash = digest::blake3Base58b12(sourceBytes);
  output.sourceByteLength = sourceBytes.size();
  const auto preimage = ocl::resource::MessagePackValue::makeMap({
    { "schema", ocl::resource::MessagePackValue::makeString("opencolorlab.coloragent.generated-cpu-source-artifact.v0") },
    { "backend", ocl::resource::MessagePackValue::makeString(target.contract.backend) },
    { "compiler_identity", ocl::resource::MessagePackValue::makeString(target.contract.compilerIdentity) },
    { "source_abi", ocl::resource::MessagePackValue::makeString(target.contract.sourceAbi) },
    { "buffer_abi", ocl::resource::MessagePackValue::makeString(target.contract.bufferAbi) },
    { "schedule_identity", ocl::resource::MessagePackValue::makeString(target.contract.scheduleIdentity) },
    { "compile_target_identity", ocl::resource::MessagePackValue::makeString(output.compileTargetIdentity) },
    { "source_hash", ocl::resource::MessagePackValue::makeString(output.sourceHash) },
    { "source_byte_length", unsignedValue(output.sourceByteLength) }
  });
  output.identityInput = "deterministic-cbor:opencolorlab.coloragent.generated-cpu-source-artifact.v0";
  output.identity = generatedCpuCborIdentity("ccn", preimage);
  return {};
}


ExecutionResult generateColorProcessorCpuSourcePackage(
  const ColorProcessor& processor,
  const ParameterSnapshot& snapshot,
  const GeneratedCpuBackendContract& contract,
  GeneratedCpuSourcePackage& output
) {
  try {
    GeneratedCpuCompileTarget target;
    const ExecutionResult targetStatus =
      describeColorProcessorGeneratedCpuCompileTarget(processor, contract, target);
    if(!targetStatus.ok()) {
      return targetStatus;
    }
    const auto& program = processor.finalizedPhysicalProgram.program;
    if(snapshot.values.size() < program.parameters.size()) {
      return invalidColorProgram("ColorAgent generated CPU source package requires a complete parameter snapshot");
    }
    const GeneratedCpuPreparedProgram prepared{ processor, snapshot, target.schedulePlan };
    const std::string source = generatedCpuSource(prepared);
    const std::vector<std::uint8_t> sourceBytes(source.begin(), source.end());
    GeneratedCpuSourceArtifact artifact;
    const ExecutionResult artifactStatus = describeGeneratedCpuSourceArtifact(target, sourceBytes, artifact);
    if(!artifactStatus.ok()) {
      return artifactStatus;
    }
    output = {};
    output.compileTarget = std::move(target);
    output.sourceArtifact = std::move(artifact);
    output.source = source;
    output.executedOperationCount = generatedCpuOperationCount(prepared);
  } catch(const std::exception& error) {
    return invalidColorProgram(std::string("ColorAgent generated CPU source package failed: ") + error.what());
  }
  return {};
}

ExecutionResult encodeColorProcessorResourceExportEnvelopeMachineValue(
  const ColorProcessor& processor,
  const ParameterSnapshot& snapshot,
  std::vector<std::uint8_t>& output,
  const ColorProcessorResourceExportMetadata& metadata,
  std::string_view schema,
  const ColorProcessorGpuExecutable* gpuExecutable,
  bool deterministicCbor
) {
  ColorProcessorResourcePlan plan;
  const ExecutionResult planStatus = describeColorProcessorResources(processor, plan);
  if(!planStatus.ok()) {
    return planStatus;
  }
  ColorProcessorResourcePayloadSet payloadSet;
  const ExecutionResult payloadStatus =
    materializeColorProcessorResources(processor, snapshot, payloadSet);
  if(!payloadStatus.ok()) {
    return payloadStatus;
  }
  if(payloadSet.planIdentity != plan.identity) {
    return invalidColorProgram("ColorAgent resource payload plan identity does not match plan");
  }
  if(payloadSet.payloads.size() != plan.descriptors.size()) {
    return invalidColorProgram("ColorAgent resource payload count does not match descriptor count");
  }
  FinalizedColorProgram physicalProgram;
  const ExecutionResult finalization =
    finalizedPhysicalProgramForProcessor(processor, physicalProgram);
  if(!finalization.ok()) {
    return finalization;
  }
  if(physicalProgram.identity != plan.physicalProgramIdentity) {
    return invalidColorProgram("ColorAgent resource export physical program identity drift");
  }
  ocl::resource::MessagePackValue valueProgram;
  std::string valueProgramIdentity;
  std::size_t valueProgramOperationCount = 0;
  const ExecutionResult valueProgramStatus = colorProgramValueProgramValue(
    physicalProgram.program,
    valueProgram,
    &valueProgramIdentity,
    &valueProgramOperationCount
  );
  if(!valueProgramStatus.ok()) {
    return valueProgramStatus;
  }

  std::vector<ocl::resource::MessagePackValue> descriptors;
  descriptors.reserve(plan.descriptors.size());
  std::vector<std::uint8_t> payloadBytes;
  for(std::size_t index = 0; index < plan.descriptors.size(); ++index) {
    const ColorProcessorResourceDescriptor& descriptor = plan.descriptors[index];
    const ColorProcessorResourcePayload& payload = payloadSet.payloads[index];
    if(payload.descriptorIdentity != descriptor.identity) {
      return invalidColorProgram("ColorAgent resource payload descriptor identity does not match");
    }
    const std::size_t payloadOffset = payloadBytes.size();
    payloadBytes.insert(payloadBytes.end(), payload.bytes.begin(), payload.bytes.end());
    descriptors.push_back(
      resourceDescriptorValue(descriptor, payloadOffset, payload.bytes.size())
    );
  }

  std::vector<ocl::resource::MessagePackValue> operationLayouts;
  operationLayouts.reserve(plan.operationLayouts.size());
  for(const ColorProcessorOperationResourceLayout& layout : plan.operationLayouts) {
    operationLayouts.push_back(operationLayoutValue(layout));
  }

  using ocl::resource::MessagePackValue;
  std::vector<std::pair<std::string, MessagePackValue>> fields{
    { "schema", MessagePackValue::makeString(std::string(schema)) },
    { "color_program_identity", MessagePackValue::makeString(plan.authoredProgramIdentity) },
    { "physical_program_identity", MessagePackValue::makeString(plan.physicalProgramIdentity) },
    { "color_processor_identity", MessagePackValue::makeString(processor.identity) },
    { "parameter_snapshot_identity", MessagePackValue::makeString(snapshot.identity) },
    { "resource_plan_identity", MessagePackValue::makeString(plan.identity) },
    { "executable_source_identity", MessagePackValue::makeString(executableSourceIdentity(metadata)) },
    { "authored_linked_program_identity", MessagePackValue::makeString(metadata.authoredLinkedProgramIdentity) },
    { "normalized_phos_executable_identity", MessagePackValue::makeString(metadata.normalizedPhosExecutableIdentity) },
    { "authored_module_identities", stringArrayValue(metadata.authoredModuleIdentities) },
    { "working_context_identity", MessagePackValue::makeString(metadata.workingContextIdentity) },
    { "context_snapshot_identity", MessagePackValue::makeString(metadata.contextSnapshotIdentity) },
    { "scratch_triplet_count", unsignedValue(plan.scratchTripletCount) },
    { "scratch_triplet_byte_length", unsignedValue(plan.scratchTripletByteLength) },
    { "operation_layouts", MessagePackValue::makeArray(std::move(operationLayouts)) },
    { "descriptors", MessagePackValue::makeArray(std::move(descriptors)) },
    { "payload_bytes", MessagePackValue::makeBinary(std::move(payloadBytes)) },
    { "value_program_identity", MessagePackValue::makeString(valueProgramIdentity) },
    { "value_program_operation_count", unsignedValue(valueProgramOperationCount) },
    { "value_program", std::move(valueProgram) }
  };
  if(gpuExecutable != nullptr) {
    fields.push_back({ "gpu_executable_identity", MessagePackValue::makeString(gpuExecutable->identity) });
    fields.push_back({ "gpu_executable_identity_input", MessagePackValue::makeString(gpuExecutable->identityInput) });
    fields.push_back({ "gpu_binding_state_identity", MessagePackValue::makeString(gpuExecutable->bindingStateIdentity) });
    fields.push_back({ "gpu_binding_state_identity_input", MessagePackValue::makeString(gpuExecutable->bindingStateIdentityInput) });
    fields.push_back({ "gpu_execution_backend", MessagePackValue::makeString(gpuExecutable->executionBackend) });
  }
  const MessagePackValue envelope = MessagePackValue::makeMap(std::move(fields));
  try {
    output = deterministicCbor
      ? ocl::resource::encodeDeterministicCbor(envelope)
      : ocl::resource::encodeMessagePack(envelope);
  } catch(const std::exception& error) {
    return invalidColorProgram(
      std::string("ColorAgent resource ") +
        (deterministicCbor ? "CBOR" : "MessagePack") +
        " export failed: " + error.what()
    );
  }
  return {};
}

ExecutionResult encodeColorProcessorResourceExportMessagePack(
  const ColorProcessor& processor,
  const ParameterSnapshot& snapshot,
  std::vector<std::uint8_t>& output,
  const ColorProcessorResourceExportMetadata& metadata
) {
  return encodeColorProcessorResourceExportEnvelopeMachineValue(
    processor,
    snapshot,
    output,
    metadata,
    "opencolorlab.coloragent.resource-export.v1",
    nullptr,
    false
  );
}

ExecutionResult encodeColorProcessorResourceExportCbor(
  const ColorProcessor& processor,
  const ParameterSnapshot& snapshot,
  std::vector<std::uint8_t>& output,
  const ColorProcessorResourceExportMetadata& metadata
) {
  return encodeColorProcessorResourceExportEnvelopeMachineValue(
    processor,
    snapshot,
    output,
    metadata,
    "opencolorlab.coloragent.resource-export.v1",
    nullptr,
    true
  );
}

ExecutionResult encodeColorProcessorGpuExecutableMessagePack(
  const ColorProcessor& processor,
  const ParameterSnapshot& snapshot,
  std::vector<std::uint8_t>& output,
  const ColorProcessorResourceExportMetadata& metadata
) {
  ColorProcessorGpuExecutable executable;
  const ExecutionResult executableStatus =
    compileColorProcessorGpuExecutable(processor, snapshot, executable, metadata);
  if(!executableStatus.ok()) {
    return executableStatus;
  }
  return encodeColorProcessorResourceExportEnvelopeMachineValue(
    processor,
    snapshot,
    output,
    metadata,
    "opencolorlab.coloragent.gpu-executable.v0",
    &executable,
    false
  );
}

ExecutionResult encodeColorProcessorGpuExecutableCbor(
  const ColorProcessor& processor,
  const ParameterSnapshot& snapshot,
  std::vector<std::uint8_t>& output,
  const ColorProcessorResourceExportMetadata& metadata
) {
  ColorProcessorGpuExecutable executable;
  const ExecutionResult executableStatus =
    compileColorProcessorGpuExecutable(processor, snapshot, executable, metadata);
  if(!executableStatus.ok()) {
    return executableStatus;
  }
  return encodeColorProcessorResourceExportEnvelopeMachineValue(
    processor,
    snapshot,
    output,
    metadata,
    "opencolorlab.coloragent.gpu-executable.v0",
    &executable,
    true
  );
}

namespace {

using ocl::resource::MessagePackValue;

MessagePackValue unsignedRuntimeValue(std::uint64_t value) {
  return MessagePackValue::makeUnsigned(value);
}

MessagePackValue runtimeFloat(double value) {
  if(!std::isfinite(value)) {
    throw std::invalid_argument("ColorAgent runtime CBOR float must be finite");
  }
  MessagePackValue out;
  out.type = ocl::resource::MessagePackValueType::floating;
  out.floating = value;
  return out;
}

MessagePackValue parameterRefValue(ColorProgramParameterRef ref) {
  return unsignedRuntimeValue(ref.index);
}

MessagePackValue tripletParameterRefsValue(const ColorProgramTripletParameterRefs& refs) {
  return MessagePackValue::makeArray({
    parameterRefValue(refs.values[0]),
    parameterRefValue(refs.values[1]),
    parameterRefValue(refs.values[2])
  });
}

MessagePackValue tripletValueRefValue(ColorProgramTripletValueRef ref) {
  return MessagePackValue::makeMap({
    { "location", unsignedRuntimeValue(static_cast<std::uint32_t>(ref.location)) },
    { "index", unsignedRuntimeValue(ref.index) }
  });
}

MessagePackValue matrixValue(const Matrix3& matrix) {
  std::vector<MessagePackValue> values;
  values.reserve(matrix.values.size());
  for(double value : matrix.values) {
    values.push_back(runtimeFloat(value));
  }
  return MessagePackValue::makeArray(std::move(values));
}

MessagePackValue runtimeToneCurveValue(const ToneCurveInfo& curve) {
  std::vector<MessagePackValue> parameters;
  parameters.reserve(curve.parameters.size());
  for(double value : curve.parameters) {
    parameters.push_back(runtimeFloat(value));
  }
  std::vector<MessagePackValue> table;
  table.reserve(curve.table.size());
  for(double value : curve.table) {
    table.push_back(runtimeFloat(value));
  }
  return MessagePackValue::makeMap({
    { "kind", unsignedRuntimeValue(static_cast<std::uint32_t>(curve.kind)) },
    { "gamma", runtimeFloat(curve.gamma) },
    { "function_type", unsignedRuntimeValue(curve.functionType) },
    { "parameters", MessagePackValue::makeArray(std::move(parameters)) },
    { "table_entry_count", unsignedRuntimeValue(curve.tableEntryCount) },
    { "table", MessagePackValue::makeArray(std::move(table)) }
  });
}

MessagePackValue toneCurvesValue(const std::array<ToneCurveInfo, 3>& curves) {
  return MessagePackValue::makeArray({
    runtimeToneCurveValue(curves[0]),
    runtimeToneCurveValue(curves[1]),
    runtimeToneCurveValue(curves[2])
  });
}

MessagePackValue resourceValue(const ColorProgramResource& resource) {
  std::vector<MessagePackValue> values;
  values.reserve(resource.f32Values.size());
  for(float value : resource.f32Values) {
    values.push_back(runtimeFloat(value));
  }
  return MessagePackValue::makeMap({
    { "kind", unsignedRuntimeValue(static_cast<std::uint32_t>(resource.kind)) },
    { "label", MessagePackValue::makeString(resource.label) },
    { "f32_values", MessagePackValue::makeArray(std::move(values)) }
  });
}

MessagePackValue operationValue(const ColorProgramOperation& operation) {
  return MessagePackValue::makeMap({
    { "kind", unsignedRuntimeValue(static_cast<std::uint32_t>(operation.kind)) },
    { "label", MessagePackValue::makeString(operation.label) },
    { "semantic_phase", MessagePackValue::makeString(operation.semanticPhase) },
    { "input_domain", unsignedRuntimeValue(static_cast<std::uint32_t>(operation.inputDomain)) },
    { "output_domain", unsignedRuntimeValue(static_cast<std::uint32_t>(operation.outputDomain)) },
    { "input_value_kind", unsignedRuntimeValue(static_cast<std::uint32_t>(operation.inputValueKind)) },
    { "output_value_kind", unsignedRuntimeValue(static_cast<std::uint32_t>(operation.outputValueKind)) },
    { "source", tripletValueRefValue(operation.source) },
    { "destination", tripletValueRefValue(operation.destination) },
    { "matrix", matrixValue(operation.matrix) },
    { "transfer_curves", toneCurvesValue(operation.transferCurves) },
    { "scalar_parameter", parameterRefValue(operation.scalarParameter) },
    { "component_affine_scale", tripletParameterRefsValue(operation.componentAffine.scale) },
    { "component_affine_offset", tripletParameterRefsValue(operation.componentAffine.offset) },
    { "component_clamp_minimum", tripletParameterRefsValue(operation.componentClamp.minimum) },
    { "component_clamp_maximum", tripletParameterRefsValue(operation.componentClamp.maximum) },
    { "component_power_exponent", tripletParameterRefsValue(operation.componentPower.exponent) },
    { "component_mix_target", tripletParameterRefsValue(operation.componentMix.target) },
    { "component_mix_amount", tripletParameterRefsValue(operation.componentMix.amount) },
    { "component_smoothstep_edge0", tripletParameterRefsValue(operation.componentSmoothstep.edge0) },
    { "component_smoothstep_edge1", tripletParameterRefsValue(operation.componentSmoothstep.edge1) },
    { "component_compare_threshold", tripletParameterRefsValue(operation.componentGreaterEqual.threshold) },
    { "component_compare_predicate", unsignedRuntimeValue(static_cast<std::uint32_t>(operation.componentGreaterEqual.predicate)) },
    { "component_select_false", tripletParameterRefsValue(operation.componentSelect.falseValue) },
    { "component_select_true", tripletParameterRefsValue(operation.componentSelect.trueValue) },
    { "component_binary_right", tripletValueRefValue(operation.componentBinary.right) },
    { "component_binary_right_kind", unsignedRuntimeValue(static_cast<std::uint32_t>(operation.componentBinary.rightValueKind)) },
    { "component_multiply_add_right", tripletValueRefValue(operation.componentMultiplyAdd.right) },
    { "component_multiply_add_right_kind", unsignedRuntimeValue(static_cast<std::uint32_t>(operation.componentMultiplyAdd.rightValueKind)) },
    { "component_multiply_add_addend", tripletValueRefValue(operation.componentMultiplyAdd.addend) },
    { "component_multiply_add_addend_kind", unsignedRuntimeValue(static_cast<std::uint32_t>(operation.componentMultiplyAdd.addendValueKind)) },
    { "component_scale_around_center", tripletValueRefValue(operation.componentScaleAround.center) },
    { "component_scale_around_center_kind", unsignedRuntimeValue(static_cast<std::uint32_t>(operation.componentScaleAround.centerValueKind)) },
    { "component_scale_around_factor", tripletValueRefValue(operation.componentScaleAround.factor) },
    { "component_scale_around_factor_kind", unsignedRuntimeValue(static_cast<std::uint32_t>(operation.componentScaleAround.factorValueKind)) },
    { "component_construct_second", tripletValueRefValue(operation.componentConstruct.second) },
    { "component_construct_second_kind", unsignedRuntimeValue(static_cast<std::uint32_t>(operation.componentConstruct.secondValueKind)) },
    { "component_construct_third", tripletValueRefValue(operation.componentConstruct.third) },
    { "component_construct_third_kind", unsignedRuntimeValue(static_cast<std::uint32_t>(operation.componentConstruct.thirdValueKind)) },
    { "component_select_value_false", tripletValueRefValue(operation.componentSelectValue.falseValue) },
    { "component_select_value_true", tripletValueRefValue(operation.componentSelectValue.trueValue) },
    { "component_swizzle", MessagePackValue::makeArray({
      unsignedRuntimeValue(operation.componentSwizzle.components[0]),
      unsignedRuntimeValue(operation.componentSwizzle.components[1]),
      unsignedRuntimeValue(operation.componentSwizzle.components[2])
    }) },
    { "clut3d_grid_points", MessagePackValue::makeArray({
      unsignedRuntimeValue(operation.clut3d.gridPoints[0]),
      unsignedRuntimeValue(operation.clut3d.gridPoints[1]),
      unsignedRuntimeValue(operation.clut3d.gridPoints[2])
    }) },
    { "clut3d_interpolation", unsignedRuntimeValue(static_cast<std::uint32_t>(operation.clut3d.interpolation)) },
    { "resource_index", unsignedRuntimeValue(operation.resourceIndex) }
  });
}

MessagePackValue colorProgramRuntimeValue(const ColorProgram& program) {
  std::vector<MessagePackValue> parameters;
  parameters.reserve(program.parameters.size());
  for(const ColorProgramParameter& parameter : program.parameters) {
    parameters.push_back(MessagePackValue::makeMap({
      { "name", MessagePackValue::makeString(parameter.name) },
      { "default", runtimeFloat(parameter.defaultValue) },
      { "binding_kind", unsignedRuntimeValue(static_cast<std::uint32_t>(parameter.bindingKind)) }
    }));
  }
  std::vector<MessagePackValue> resources;
  resources.reserve(program.resources.size());
  for(const ColorProgramResource& resource : program.resources) {
    resources.push_back(resourceValue(resource));
  }
  std::vector<MessagePackValue> operations;
  operations.reserve(program.operations.size());
  for(const ColorProgramOperation& operation : program.operations) {
    operations.push_back(operationValue(operation));
  }
  return MessagePackValue::makeMap({
    { "identity", MessagePackValue::makeString(program.identity) },
    { "label", MessagePackValue::makeString(program.label) },
    { "input_domain", unsignedRuntimeValue(static_cast<std::uint32_t>(program.inputDomain)) },
    { "output_domain", unsignedRuntimeValue(static_cast<std::uint32_t>(program.outputDomain)) },
    { "input_value_kind", unsignedRuntimeValue(static_cast<std::uint32_t>(program.inputValueKind)) },
    { "output_value_kind", unsignedRuntimeValue(static_cast<std::uint32_t>(program.outputValueKind)) },
    { "scratch_triplet_count", unsignedRuntimeValue(program.scratchTripletCount) },
    { "parameters", MessagePackValue::makeArray(std::move(parameters)) },
    { "resources", MessagePackValue::makeArray(std::move(resources)) },
    { "operations", MessagePackValue::makeArray(std::move(operations)) }
  });
}

const MessagePackValue& requiredField(const MessagePackValue& value, std::string_view field) {
  const MessagePackValue* found = value.field(field);
  if(found == nullptr) {
    throw std::invalid_argument("ColorAgent runtime CBOR missing field: " + std::string(field));
  }
  return *found;
}

void requireMapFieldCount(const MessagePackValue& value, std::size_t count, std::string_view label) {
  if(value.type != ocl::resource::MessagePackValueType::map || value.map.size() != count) {
    throw std::invalid_argument("ColorAgent runtime CBOR malformed map: " + std::string(label));
  }
}

std::string readStringField(const MessagePackValue& value, std::string_view field) {
  const MessagePackValue& item = requiredField(value, field);
  if(item.type != ocl::resource::MessagePackValueType::string) {
    throw std::invalid_argument("ColorAgent runtime CBOR string field has wrong type: " + std::string(field));
  }
  return item.string;
}

std::uint64_t readUnsignedField(const MessagePackValue& value, std::string_view field) {
  const MessagePackValue& item = requiredField(value, field);
  if(item.type != ocl::resource::MessagePackValueType::unsignedInteger) {
    throw std::invalid_argument("ColorAgent runtime CBOR unsigned field has wrong type: " + std::string(field));
  }
  return item.unsignedInteger;
}

double readFloatField(const MessagePackValue& value, std::string_view field) {
  const MessagePackValue& item = requiredField(value, field);
  if(item.type != ocl::resource::MessagePackValueType::floating || !std::isfinite(item.floating)) {
    throw std::invalid_argument("ColorAgent runtime CBOR float field has wrong type: " + std::string(field));
  }
  return item.floating;
}

double readFloatValue(const MessagePackValue& item) {
  if(item.type != ocl::resource::MessagePackValueType::floating || !std::isfinite(item.floating)) {
    throw std::invalid_argument("ColorAgent runtime CBOR expected finite float");
  }
  return item.floating;
}

std::uint32_t readU32Field(const MessagePackValue& value, std::string_view field) {
  const std::uint64_t raw = readUnsignedField(value, field);
  if(raw > std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument("ColorAgent runtime CBOR u32 field overflows: " + std::string(field));
  }
  return static_cast<std::uint32_t>(raw);
}

ColorProgramTripletParameterRefs readTripletParameterRefs(const MessagePackValue& value, std::string_view field) {
  const MessagePackValue& array = requiredField(value, field);
  if(array.type != ocl::resource::MessagePackValueType::array || array.array.size() != 3) {
    throw std::invalid_argument("ColorAgent runtime CBOR triplet parameter refs malformed: " + std::string(field));
  }
  ColorProgramTripletParameterRefs refs;
  for(std::size_t index = 0; index < 3; ++index) {
    if(array.array[index].type != ocl::resource::MessagePackValueType::unsignedInteger ||
       array.array[index].unsignedInteger > std::numeric_limits<std::uint32_t>::max()) {
      throw std::invalid_argument("ColorAgent runtime CBOR parameter ref is not u32");
    }
    refs.values[index].index = static_cast<std::uint32_t>(array.array[index].unsignedInteger);
  }
  return refs;
}

ColorProgramTripletValueRef readTripletValueRef(const MessagePackValue& value, std::string_view field) {
  const MessagePackValue& refValue = requiredField(value, field);
  requireMapFieldCount(refValue, 2, field);
  return {
    static_cast<ColorProgramTripletLocation>(readU32Field(refValue, "location")),
    readU32Field(refValue, "index")
  };
}

Matrix3 readMatrix(const MessagePackValue& value, std::string_view field) {
  const MessagePackValue& array = requiredField(value, field);
  if(array.type != ocl::resource::MessagePackValueType::array || array.array.size() != 9) {
    throw std::invalid_argument("ColorAgent runtime CBOR matrix must contain nine floats");
  }
  Matrix3 matrix;
  for(std::size_t index = 0; index < matrix.values.size(); ++index) {
    matrix.values[index] = readFloatValue(array.array[index]);
  }
  return matrix;
}

ToneCurveInfo readToneCurve(const MessagePackValue& value) {
  requireMapFieldCount(value, 6, "tone_curve");
  ToneCurveInfo curve;
  curve.kind = static_cast<ToneCurveKind>(readU32Field(value, "kind"));
  curve.gamma = readFloatField(value, "gamma");
  curve.functionType = static_cast<std::uint16_t>(readU32Field(value, "function_type"));
  curve.tableEntryCount = readU32Field(value, "table_entry_count");
  const MessagePackValue& parameters = requiredField(value, "parameters");
  if(parameters.type != ocl::resource::MessagePackValueType::array || parameters.array.size() != curve.parameters.size()) {
    throw std::invalid_argument("ColorAgent runtime CBOR tone curve parameter array malformed");
  }
  for(std::size_t index = 0; index < curve.parameters.size(); ++index) {
    curve.parameters[index] = readFloatValue(parameters.array[index]);
  }
  const MessagePackValue& table = requiredField(value, "table");
  if(table.type != ocl::resource::MessagePackValueType::array) {
    throw std::invalid_argument("ColorAgent runtime CBOR tone curve table malformed");
  }
  curve.table.reserve(table.array.size());
  for(const MessagePackValue& sample : table.array) {
    curve.table.push_back(readFloatValue(sample));
  }
  return curve;
}

std::array<ToneCurveInfo, 3> readToneCurves(const MessagePackValue& value, std::string_view field) {
  const MessagePackValue& array = requiredField(value, field);
  if(array.type != ocl::resource::MessagePackValueType::array || array.array.size() != 3) {
    throw std::invalid_argument("ColorAgent runtime CBOR transfer_curves must contain three curves");
  }
  return { readToneCurve(array.array[0]), readToneCurve(array.array[1]), readToneCurve(array.array[2]) };
}

std::array<std::uint32_t, 3> readU32Array3Field(const MessagePackValue& value, std::string_view field) {
  const MessagePackValue& array = requiredField(value, field);
  if(array.type != ocl::resource::MessagePackValueType::array || array.array.size() != 3) {
    throw std::invalid_argument("ColorAgent runtime CBOR u32 triplet field malformed: " + std::string(field));
  }
  std::array<std::uint32_t, 3> output{};
  for(std::size_t index = 0; index < output.size(); ++index) {
    if(array.array[index].type != ocl::resource::MessagePackValueType::unsignedInteger ||
       array.array[index].unsignedInteger > std::numeric_limits<std::uint32_t>::max()) {
      throw std::invalid_argument("ColorAgent runtime CBOR u32 triplet entry is not u32: " + std::string(field));
    }
    output[index] = static_cast<std::uint32_t>(array.array[index].unsignedInteger);
  }
  return output;
}

ColorProgramOperation readOperation(const MessagePackValue& value) {
  requireMapFieldCount(value, 45, "operation");
  ColorProgramOperation operation;
  operation.kind = static_cast<ColorProgramOperationKind>(readU32Field(value, "kind"));
  operation.label = readStringField(value, "label");
  operation.semanticPhase = readStringField(value, "semantic_phase");
  operation.inputDomain = static_cast<ColorProgramDomain>(readU32Field(value, "input_domain"));
  operation.outputDomain = static_cast<ColorProgramDomain>(readU32Field(value, "output_domain"));
  operation.inputValueKind = static_cast<ColorProgramValueKind>(readU32Field(value, "input_value_kind"));
  operation.outputValueKind = static_cast<ColorProgramValueKind>(readU32Field(value, "output_value_kind"));
  operation.source = readTripletValueRef(value, "source");
  operation.destination = readTripletValueRef(value, "destination");
  operation.matrix = readMatrix(value, "matrix");
  operation.transferCurves = readToneCurves(value, "transfer_curves");
  operation.scalarParameter.index = readU32Field(value, "scalar_parameter");
  operation.componentAffine.scale = readTripletParameterRefs(value, "component_affine_scale");
  operation.componentAffine.offset = readTripletParameterRefs(value, "component_affine_offset");
  operation.componentClamp.minimum = readTripletParameterRefs(value, "component_clamp_minimum");
  operation.componentClamp.maximum = readTripletParameterRefs(value, "component_clamp_maximum");
  operation.componentPower.exponent = readTripletParameterRefs(value, "component_power_exponent");
  operation.componentMix.target = readTripletParameterRefs(value, "component_mix_target");
  operation.componentMix.amount = readTripletParameterRefs(value, "component_mix_amount");
  operation.componentSmoothstep.edge0 = readTripletParameterRefs(value, "component_smoothstep_edge0");
  operation.componentSmoothstep.edge1 = readTripletParameterRefs(value, "component_smoothstep_edge1");
  operation.componentGreaterEqual.threshold = readTripletParameterRefs(value, "component_compare_threshold");
  operation.componentGreaterEqual.predicate =
    static_cast<ColorProgramComparisonPredicate>(readU32Field(value, "component_compare_predicate"));
  operation.componentSelect.falseValue = readTripletParameterRefs(value, "component_select_false");
  operation.componentSelect.trueValue = readTripletParameterRefs(value, "component_select_true");
  operation.componentBinary.right = readTripletValueRef(value, "component_binary_right");
  operation.componentBinary.rightValueKind =
    static_cast<ColorProgramValueKind>(readU32Field(value, "component_binary_right_kind"));
  operation.componentMultiplyAdd.right = readTripletValueRef(value, "component_multiply_add_right");
  operation.componentMultiplyAdd.rightValueKind =
    static_cast<ColorProgramValueKind>(readU32Field(value, "component_multiply_add_right_kind"));
  operation.componentMultiplyAdd.addend = readTripletValueRef(value, "component_multiply_add_addend");
  operation.componentMultiplyAdd.addendValueKind =
    static_cast<ColorProgramValueKind>(readU32Field(value, "component_multiply_add_addend_kind"));
  operation.componentScaleAround.center = readTripletValueRef(value, "component_scale_around_center");
  operation.componentScaleAround.centerValueKind =
    static_cast<ColorProgramValueKind>(readU32Field(value, "component_scale_around_center_kind"));
  operation.componentScaleAround.factor = readTripletValueRef(value, "component_scale_around_factor");
  operation.componentScaleAround.factorValueKind =
    static_cast<ColorProgramValueKind>(readU32Field(value, "component_scale_around_factor_kind"));
  operation.componentConstruct.second = readTripletValueRef(value, "component_construct_second");
  operation.componentConstruct.secondValueKind =
    static_cast<ColorProgramValueKind>(readU32Field(value, "component_construct_second_kind"));
  operation.componentConstruct.third = readTripletValueRef(value, "component_construct_third");
  operation.componentConstruct.thirdValueKind =
    static_cast<ColorProgramValueKind>(readU32Field(value, "component_construct_third_kind"));
  operation.componentSelectValue.falseValue = readTripletValueRef(value, "component_select_value_false");
  operation.componentSelectValue.trueValue = readTripletValueRef(value, "component_select_value_true");
  operation.clut3d.gridPoints = readU32Array3Field(value, "clut3d_grid_points");
  operation.clut3d.interpolation =
    static_cast<ColorProgramInterpolation>(readU32Field(value, "clut3d_interpolation"));
  const MessagePackValue& swizzle = requiredField(value, "component_swizzle");
  if(swizzle.type != ocl::resource::MessagePackValueType::array || swizzle.array.size() != 3) {
    throw std::invalid_argument("ColorAgent runtime CBOR swizzle array malformed");
  }
  for(std::size_t index = 0; index < 3; ++index) {
    if(swizzle.array[index].type != ocl::resource::MessagePackValueType::unsignedInteger ||
       swizzle.array[index].unsignedInteger > std::numeric_limits<std::uint32_t>::max()) {
      throw std::invalid_argument("ColorAgent runtime CBOR swizzle component is not u32");
    }
    operation.componentSwizzle.components[index] =
      static_cast<std::uint32_t>(swizzle.array[index].unsignedInteger);
  }
  operation.resourceIndex = readU32Field(value, "resource_index");
  return operation;
}

ColorProgramResource readResource(const MessagePackValue& value) {
  requireMapFieldCount(value, 3, "resource");
  ColorProgramResource resource;
  resource.kind = static_cast<ColorProgramResourceKind>(readU32Field(value, "kind"));
  resource.label = readStringField(value, "label");
  const MessagePackValue& samples = requiredField(value, "f32_values");
  if(samples.type != ocl::resource::MessagePackValueType::array) {
    throw std::invalid_argument("ColorAgent runtime CBOR resource f32_values malformed");
  }
  resource.f32Values.reserve(samples.array.size());
  for(const MessagePackValue& sample : samples.array) {
    resource.f32Values.push_back(static_cast<float>(readFloatValue(sample)));
  }
  return resource;
}

ColorProgram readColorProgramValue(const MessagePackValue& value) {
  requireMapFieldCount(value, 10, "color_program");
  ColorProgram program;
  program.identity = readStringField(value, "identity");
  program.label = readStringField(value, "label");
  program.inputDomain = static_cast<ColorProgramDomain>(readU32Field(value, "input_domain"));
  program.outputDomain = static_cast<ColorProgramDomain>(readU32Field(value, "output_domain"));
  program.inputValueKind = static_cast<ColorProgramValueKind>(readU32Field(value, "input_value_kind"));
  program.outputValueKind = static_cast<ColorProgramValueKind>(readU32Field(value, "output_value_kind"));
  program.scratchTripletCount = readU32Field(value, "scratch_triplet_count");
  const MessagePackValue& parameters = requiredField(value, "parameters");
  if(parameters.type != ocl::resource::MessagePackValueType::array) {
    throw std::invalid_argument("ColorAgent runtime CBOR parameters malformed");
  }
  program.parameters.reserve(parameters.array.size());
  for(const MessagePackValue& item : parameters.array) {
    requireMapFieldCount(item, 3, "parameter");
    program.parameters.push_back({
      readStringField(item, "name"),
      readFloatField(item, "default"),
      static_cast<ColorProgramParameterBindingKind>(readU32Field(item, "binding_kind"))
    });
  }
  const MessagePackValue& resources = requiredField(value, "resources");
  if(resources.type != ocl::resource::MessagePackValueType::array) {
    throw std::invalid_argument("ColorAgent runtime CBOR resources malformed");
  }
  program.resources.reserve(resources.array.size());
  for(const MessagePackValue& item : resources.array) {
    program.resources.push_back(readResource(item));
  }
  const MessagePackValue& operations = requiredField(value, "operations");
  if(operations.type != ocl::resource::MessagePackValueType::array) {
    throw std::invalid_argument("ColorAgent runtime CBOR operations malformed");
  }
  program.operations.reserve(operations.array.size());
  for(const MessagePackValue& item : operations.array) {
    program.operations.push_back(readOperation(item));
  }
  return program;
}

std::uint32_t runtimeWidth(const RuntimeBufferView& view) {
  return view.shape == RuntimeBufferShape::samples ? static_cast<std::uint32_t>(view.sampleCount) : view.width;
}

std::uint32_t runtimeHeight(const RuntimeBufferView& view) {
  return view.shape == RuntimeBufferShape::samples ? 1 : view.height;
}

std::size_t runtimePixelStride(const RuntimeBufferView& view) {
  return view.pixelStride == 0 ? sizeof(float) * 3 : view.pixelStride;
}

std::size_t runtimeRowStride(const RuntimeBufferView& view) {
  return view.rowStride == 0
    ? runtimePixelStride(view) * runtimeWidth(view)
    : view.rowStride;
}

bool runtimeDomainMatchesChannel(ColorProgramDomain domain, RuntimeChannelModel channelModel) {
  if(domain == ColorProgramDomain::d50LinearXyz) {
    return channelModel == RuntimeChannelModel::xyz;
  }
  if(domain == ColorProgramDomain::profileNormalizedTriplet ||
     domain == ColorProgramDomain::profilePcsTriplet) {
    return channelModel == RuntimeChannelModel::triplet;
  }
  return channelModel == RuntimeChannelModel::rgb;
}

ExecutionResult validateRuntimeBuffer(
  const RuntimeBufferView& view,
  ColorProgramDomain expectedDomain,
  bool writable
) {
  if(view.data == nullptr) {
    ExecutionResult result;
    result.status = ExecutionStatus::invalidBuffer;
    result.reason = "ColorAgent runtime BufferView data pointer is null";
    return result;
  }
  if(view.sampleType != RuntimeSampleType::f32) {
    ExecutionResult result;
    result.status = ExecutionStatus::invalidBuffer;
    result.reason = "ColorAgent runtime first slice accepts f32 buffers only";
    return result;
  }
  if(view.domain != expectedDomain || !runtimeDomainMatchesChannel(view.domain, view.channelModel)) {
    ExecutionResult result;
    result.status = ExecutionStatus::invalidBuffer;
    result.reason = "ColorAgent runtime BufferView color space does not match program domain";
    return result;
  }
  const std::uint32_t width = runtimeWidth(view);
  const std::uint32_t height = runtimeHeight(view);
  if(width == 0 || height == 0) {
    ExecutionResult result;
    result.status = ExecutionStatus::invalidBuffer;
    result.reason = "ColorAgent runtime BufferView shape is empty";
    return result;
  }
  const std::size_t pixelStride = runtimePixelStride(view);
  const std::size_t rowStride = runtimeRowStride(view);
  if(pixelStride < sizeof(float) * 3 || rowStride < pixelStride * width) {
    ExecutionResult result;
    result.status = ExecutionStatus::invalidBuffer;
    result.reason = "ColorAgent runtime BufferView stride is too small";
    return result;
  }
  const std::size_t required =
    rowStride * static_cast<std::size_t>(height - 1) +
    pixelStride * static_cast<std::size_t>(width - 1) +
    sizeof(float) * 3;
  if(view.byteLength != 0 && required > view.byteLength) {
    ExecutionResult result;
    result.status = ExecutionStatus::invalidBuffer;
    result.reason = "ColorAgent runtime BufferView byte length is too small";
    return result;
  }
  (void)writable;
  return {};
}

BufferView colorProgramBufferViewFromRuntime(const RuntimeBufferView& view) {
  BufferView output;
  output.data = view.data;
  output.byteLength = view.byteLength;
  output.pixelStride = runtimePixelStride(view);
  output.rowStride = runtimeRowStride(view);
  output.width = runtimeWidth(view);
  output.height = runtimeHeight(view);
  output.format.width = output.width;
  output.format.height = output.height;
  output.format.bitDepth = 32;
  output.format.sampleStorage = SampleStorage::f32;
  output.format.channelLayout = ChannelLayout::rgb;
  output.format.planar = false;
  output.resourceKind = BufferResourceKind::cpuPointer;
  output.synchronizationOwner = BufferSynchronizationOwner::caller;
  output.lifetimeOwner = BufferLifetimeOwner::caller;
  output.region = { 0, 0, output.width, output.height };
  return output;
}

MessagePackValue runtimeReportValue(const RuntimeExecutionReport& report, std::string_view identity) {
  return MessagePackValue::makeMap({
    { "schema", MessagePackValue::makeString(report.schema) },
    { "identity", MessagePackValue::makeString(std::string(identity)) },
    { "status", unsignedRuntimeValue(static_cast<std::uint32_t>(report.status)) },
    { "reason", MessagePackValue::makeString(report.reason) },
    { "backend", MessagePackValue::makeString(report.backend) },
    { "program_identity", MessagePackValue::makeString(report.programIdentity) },
    { "executable_identity", MessagePackValue::makeString(report.executableIdentity) },
    { "parameter_snapshot_identity", MessagePackValue::makeString(report.parameterSnapshotIdentity) },
    { "context_snapshot_identity", MessagePackValue::makeString(report.contextSnapshotIdentity) },
    { "sample_count", unsignedRuntimeValue(report.sampleCount) },
    { "width", unsignedRuntimeValue(report.width) },
    { "height", unsignedRuntimeValue(report.height) },
    { "input", MessagePackValue::makeMap({
      { "shape", unsignedRuntimeValue(static_cast<std::uint32_t>(report.inputShape)) },
      { "sample_type", unsignedRuntimeValue(static_cast<std::uint32_t>(report.inputSampleType)) },
      { "channel_model", unsignedRuntimeValue(static_cast<std::uint32_t>(report.inputChannelModel)) },
      { "domain", unsignedRuntimeValue(static_cast<std::uint32_t>(report.inputDomain)) },
      { "color_space_identity", MessagePackValue::makeString(report.inputColorSpaceIdentity) }
    }) },
    { "output", MessagePackValue::makeMap({
      { "shape", unsignedRuntimeValue(static_cast<std::uint32_t>(report.outputShape)) },
      { "sample_type", unsignedRuntimeValue(static_cast<std::uint32_t>(report.outputSampleType)) },
      { "channel_model", unsignedRuntimeValue(static_cast<std::uint32_t>(report.outputChannelModel)) },
      { "domain", unsignedRuntimeValue(static_cast<std::uint32_t>(report.outputDomain)) },
      { "color_space_identity", MessagePackValue::makeString(report.outputColorSpaceIdentity) }
    }) },
    { "timings", MessagePackValue::makeMap({
      { "render_microseconds", unsignedRuntimeValue(report.timings.renderMicroseconds) }
    }) }
  });
}

void finalizeRuntimeReportIdentity(RuntimeExecutionReport& report) {
  const MessagePackValue identityValue = runtimeReportValue(report, "");
  const std::vector<std::uint8_t> bytes = ocl::resource::encodeDeterministicCbor(identityValue);
  report.identity = digest::blake3PrefixedBase58b12("cer", bytes);
}

} // namespace

RuntimeDevice scalarCpuRuntimeDevice() {
  return {
    RuntimeDeviceKind::scalarCpu,
    "crd-scalar-cpu-reference-v0",
    "scalar-cpu"
  };
}

RuntimeContextSnapshot emptyRuntimeContextSnapshot() {
  return { digest::blake3PrefixedBase58b12("cxs", bytesOfText("coloragent-empty-context-snapshot-v0")) };
}

ExecutionResult encodeColorProgramCbor(
  const ColorProgram& program,
  std::vector<std::uint8_t>& output
) {
  FinalizedColorProgram finalized;
  const ExecutionResult finalization = finalizeColorProgram(program, finalized);
  if(!finalization.ok()) {
    return finalization;
  }
  try {
    const MessagePackValue package = MessagePackValue::makeMap({
      { "schema", MessagePackValue::makeString("opencolorlab.coloragent.color-program.v0") },
      { "color_program_identity", MessagePackValue::makeString(finalized.identity) },
      { "color_program", colorProgramRuntimeValue(finalized.program) }
    });
    output = ocl::resource::encodeDeterministicCbor(package);
  } catch(const std::exception& error) {
    return invalidColorProgram(std::string("ColorAgent runtime ColorProgram CBOR encode failed: ") + error.what());
  }
  return {};
}

ExecutionResult readColorAgentProgramCbor(
  std::span<const std::uint8_t> bytes,
  RuntimeProgram& output
) {
  try {
    const MessagePackValue package = ocl::resource::decodeDeterministicCbor(bytes);
    requireMapFieldCount(package, 3, "color-program-package");
    if(readStringField(package, "schema") != "opencolorlab.coloragent.color-program.v0") {
      return invalidColorProgram("ColorAgent runtime Program CBOR schema is unsupported");
    }
    auto storage = std::make_shared<RuntimeProgramStorage>();
    storage->program = readColorProgramValue(requiredField(package, "color_program"));
    storage->semanticIdentity = readStringField(package, "color_program_identity");
    if(storage->program.identity != storage->semanticIdentity) {
      return invalidColorProgram("ColorAgent runtime Program package identity does not match embedded ColorProgram");
    }
    const ExecutionResult validation = validateColorProgram(storage->program);
    if(!validation.ok()) {
      return validation;
    }
    storage->packageIdentity = digest::blake3PrefixedBase58b12("cpp", bytes);
    output.storage = std::move(storage);
  } catch(const std::exception& error) {
    return invalidColorProgram(std::string("ColorAgent runtime Program CBOR decode failed: ") + error.what());
  }
  return {};
}

ExecutionResult validateColorAgentProgram(const RuntimeProgram& program) {
  if(!program.storage) {
    return invalidColorProgram("ColorAgent runtime Program is empty");
  }
  if(program.storage->semanticIdentity.empty() ||
     program.storage->semanticIdentity != program.storage->program.identity) {
    return invalidColorProgram("ColorAgent runtime Program semantic identity is inconsistent");
  }
  return validateColorProgram(program.storage->program);
}

std::string runtimeProgramIdentity(const RuntimeProgram& program) {
  return program.storage ? program.storage->semanticIdentity : std::string{};
}

std::string runtimeProgramPackageIdentity(const RuntimeProgram& program) {
  return program.storage ? program.storage->packageIdentity : std::string{};
}

ExecutionResult prepareRuntimeExecutable(
  const RuntimeProgram& program,
  const RuntimeDevice& device,
  RuntimeExecutable& output,
  const ExecutionPolicy& policy
) {
  const ExecutionResult validation = validateColorAgentProgram(program);
  if(!validation.ok()) {
    return validation;
  }
  if(device.kind != RuntimeDeviceKind::scalarCpu) {
    ExecutionResult result;
    result.status = ExecutionStatus::unsupported;
    result.reason = "ColorAgent runtime first slice supports scalar CPU preparation only";
    return result;
  }
  ColorProcessor processor;
  const ExecutionResult compiled = compileScalarColorProcessor(program.storage->program, processor, policy);
  if(!compiled.ok()) {
    return compiled;
  }
  auto storage = std::make_shared<RuntimeExecutableStorage>();
  storage->processor = std::move(processor);
  storage->device = device;
  storage->identity = storage->processor.identity;
  output.storage = std::move(storage);
  return {};
}

std::string runtimeExecutableIdentity(const RuntimeExecutable& executable) {
  return executable.storage ? executable.storage->identity : std::string{};
}

ParameterBlock defaultRuntimeParameterBlock(const RuntimeProgram& program) {
  return program.storage ? defaultParameterBlock(program.storage->program) : ParameterBlock{};
}

ExecutionResult setRuntimeParameterValue(
  ParameterBlock& block,
  const RuntimeProgram& program,
  std::uint32_t parameterIndex,
  double value
) {
  if(!program.storage) {
    return invalidColorProgram("ColorAgent runtime Program is empty");
  }
  return setParameterValue(block, program.storage->program, parameterIndex, value);
}

ParameterSnapshot captureRuntimeParameterSnapshot(
  const RuntimeProgram& program,
  const ParameterBlock& block
) {
  return program.storage ? captureParameterSnapshot(program.storage->program, block) : ParameterSnapshot{};
}

ExecutionResult executeRuntimeF32(
  const RuntimeExecutable& executable,
  const ParameterSnapshot& parameters,
  const RuntimeContextSnapshot& context,
  const RuntimeBufferView& source,
  RuntimeBufferView& destination,
  RuntimeExecutionReport& report
) {
  report = {};
  if(!executable.storage) {
    report.status = ExecutionStatus::invalidPolicy;
    report.reason = "ColorAgent runtime Executable is empty";
    finalizeRuntimeReportIdentity(report);
    return { report.status, {}, report.reason };
  }
  report.backend = executable.storage->device.backend;
  report.programIdentity = executable.storage->processor.program.identity;
  report.executableIdentity = executable.storage->identity;
  report.parameterSnapshotIdentity = parameters.identity;
  report.contextSnapshotIdentity = context.identity;
  report.inputShape = source.shape;
  report.outputShape = destination.shape;
  report.inputSampleType = source.sampleType;
  report.outputSampleType = destination.sampleType;
  report.inputChannelModel = source.channelModel;
  report.outputChannelModel = destination.channelModel;
  report.inputDomain = source.domain;
  report.outputDomain = destination.domain;
  report.inputColorSpaceIdentity = source.colorSpaceIdentity;
  report.outputColorSpaceIdentity = destination.colorSpaceIdentity;
  report.sampleCount = source.shape == RuntimeBufferShape::samples
    ? source.sampleCount
    : static_cast<std::uint64_t>(source.width) * source.height;
  report.width = runtimeWidth(source);
  report.height = runtimeHeight(source);

  if(executable.storage->device.kind != RuntimeDeviceKind::scalarCpu) {
    report.status = ExecutionStatus::unsupported;
    report.reason = "ColorAgent runtime first slice executes scalar CPU only";
    finalizeRuntimeReportIdentity(report);
    return { report.status, {}, report.reason };
  }
  const ExecutionResult sourceStatus = validateRuntimeBuffer(
    source,
    executable.storage->processor.program.inputDomain,
    false
  );
  if(!sourceStatus.ok()) {
    report.status = sourceStatus.status;
    report.reason = sourceStatus.reason;
    finalizeRuntimeReportIdentity(report);
    return sourceStatus;
  }
  const ExecutionResult destinationStatus = validateRuntimeBuffer(
    destination,
    executable.storage->processor.program.outputDomain,
    true
  );
  if(!destinationStatus.ok()) {
    report.status = destinationStatus.status;
    report.reason = destinationStatus.reason;
    finalizeRuntimeReportIdentity(report);
    return destinationStatus;
  }
  if(runtimeWidth(source) != runtimeWidth(destination) ||
     runtimeHeight(source) != runtimeHeight(destination)) {
    report.status = ExecutionStatus::invalidBuffer;
    report.reason = "ColorAgent runtime source and destination shapes must match";
    finalizeRuntimeReportIdentity(report);
    return { report.status, {}, report.reason };
  }

  BufferView sourceView = colorProgramBufferViewFromRuntime(source);
  BufferView destinationView = colorProgramBufferViewFromRuntime(destination);
  const auto start = std::chrono::steady_clock::now();
  ExecutionResult execution = executeColorProgramD50LinearXyzBuffer(
    executable.storage->processor.finalizedPhysicalProgram,
    parameters,
    sourceView,
    destinationView,
    executable.storage->processor.policy
  );
  const auto finish = std::chrono::steady_clock::now();
  report.timings.renderMicroseconds = static_cast<std::uint64_t>(
    std::chrono::duration_cast<std::chrono::microseconds>(finish - start).count()
  );
  report.status = execution.status;
  report.reason = execution.reason;
  finalizeRuntimeReportIdentity(report);
  execution.report.transformProgramIdentity = report.programIdentity;
  execution.report.colorProcessorIdentity = report.executableIdentity;
  execution.report.parameterSnapshotIdentity = report.parameterSnapshotIdentity;
  return execution;
}

ExecutionResult encodeRuntimeExecutionReportCbor(
  const RuntimeExecutionReport& report,
  std::vector<std::uint8_t>& output
) {
  try {
    RuntimeExecutionReport finalized = report;
    if(finalized.identity.empty()) {
      finalizeRuntimeReportIdentity(finalized);
    }
    output = ocl::resource::encodeDeterministicCbor(runtimeReportValue(finalized, finalized.identity));
  } catch(const std::exception& error) {
    return invalidColorProgram(std::string("ColorAgent runtime report CBOR encode failed: ") + error.what());
  }
  return {};
}

} // namespace ocl::coloragent
