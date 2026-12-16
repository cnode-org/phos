#include "ocl/coloragent/coloragent.hpp"

#include "ocl/coloragent/detail/icc_lut.hpp"
#include "ocl/coloragent/detail/profile_model.hpp"
#include "ocl/coloragent/detail/transform_compiler.hpp"
#include "ocl/coloragent/detail/transform_program.hpp"
#include "ocl/digest/digest.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <iomanip>
#include <locale>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>

namespace ocl::coloragent {
namespace {

using ocl::coloragent::detail::IccRgbTrcKind;
using ocl::coloragent::detail::ParsedIcc;
using ocl::coloragent::detail::TagRef;
using ocl::coloragent::detail::ToneCurve;
using ocl::coloragent::detail::TransformMatrix3;
using ocl::coloragent::detail::kD50Xyz;

std::optional<ParsedIcc> parseIcc(std::span<const std::uint8_t> bytes);
bool hasSharedRgbTrc(const ParsedIcc& icc);
bool hasSourceToPcsLutTag(const ParsedIcc& icc);
std::string fixedDecimal(double value, int digits);
std::optional<TransformMatrix3> pcsD50ToTargetMatrix(std::string_view targetProfile);
std::optional<TransformMatrix3> pcsD50ToTargetMatrix(const ParsedIcc& targetProfile);
std::optional<std::vector<std::uint8_t>> profileBytesForToken(std::string_view token);
std::shared_ptr<const TransformProgram> buildLutRgbTransformProgram(
  const ParsedIcc& icc,
  const ColorTransformPlan& plan,
  std::string sourceProfileIdentity
);
std::shared_ptr<const TransformProgram> buildRgbToCmykTransformProgram(
  const ParsedIcc& sourceIcc,
  const ColorTransformPlan& plan,
  std::string sourceProfileIdentity
);

std::string curveToken(const ToneCurve& curve);
std::string_view transferEncodingToken(TransferEncoding encoding);
std::string_view channelLayoutToken(ChannelLayout layout);
std::string_view sampleStorageToken(SampleStorage storage);
std::string_view outputRepresentationToken(ColourExecutionOutputRepresentation representation);
std::string_view layerContentRealizationToken(ColourExecutionLayerContentRealizationMode mode);
double s15Fixed16ToDouble(std::int32_t value) {
  return static_cast<double>(value) / 65536.0;
}

std::array<double, 3> xyzToDouble(const std::array<std::int32_t, 3>& xyz) {
  return {
    s15Fixed16ToDouble(xyz[0]),
    s15Fixed16ToDouble(xyz[1]),
    s15Fixed16ToDouble(xyz[2])
  };
}

bool hasBand(const std::vector<std::string>& bands, std::string_view band) {
  return std::find(bands.begin(), bands.end(), band) != bands.end();
}

bool hasRgbBands(const std::vector<std::string>& bands) {
  return hasBand(bands, "R") && hasBand(bands, "G") && hasBand(bands, "B");
}

bool isKnownConduitProfile(std::string_view profile) {
  const std::string canonical = canonicalProfileToken(profile);
  return canonical == kSrgbProfile ||
    canonical == kSrgbLinearProfile ||
    canonical == kAdobeRgbProfile ||
    canonical == kAdobeRgbLinearProfile ||
    canonical == kDisplayP3Profile ||
    canonical == kDisplayP3LinearProfile ||
    canonical == kDciP3Profile ||
    canonical == kDciP3LinearProfile ||
    canonical == kRec2020LinearProfile ||
    canonical == kAces2065LinearProfile ||
    canonical == kAcesAp1LinearProfile ||
    canonical == kRommLinearProfile ||
    canonical == kUsWebCoatedSwopProfile;
}

IccProfileClass iccProfileClassFromSignature(std::string_view signature) {
  if (signature == "scnr") return IccProfileClass::input;
  if (signature == "mntr") return IccProfileClass::display;
  if (signature == "prtr") return IccProfileClass::output;
  if (signature == "link") return IccProfileClass::deviceLink;
  if (signature == "abst") return IccProfileClass::abstract;
  if (signature == "spac") return IccProfileClass::colorSpace;
  if (signature == "nmcl") return IccProfileClass::namedColor;
  if (signature == "cenc") return IccProfileClass::colorEncodingSpace;
  if (signature == "mid ") return IccProfileClass::multiplexIdentification;
  if (signature == "mlnk") return IccProfileClass::multiplexLink;
  if (signature == "mvis") return IccProfileClass::multiplexVisualization;
  throw std::invalid_argument("unsupported ICC profile class signature");
}

IccDataColourSpace dataColourSpaceFromSignature(std::string_view signature) {
  if (signature == "XYZ ") return IccDataColourSpace::xyz;
  if (signature == "Lab ") return IccDataColourSpace::lab;
  if (signature == "Luv ") return IccDataColourSpace::luv;
  if (signature == "YCbr") return IccDataColourSpace::ycbcr;
  if (signature == "Yxy ") return IccDataColourSpace::yxy;
  if (signature == "RGB ") return IccDataColourSpace::rgb;
  if (signature == "GRAY") return IccDataColourSpace::gray;
  if (signature == "HSV ") return IccDataColourSpace::hsv;
  if (signature == "HLS ") return IccDataColourSpace::hls;
  if (signature == "CMYK") return IccDataColourSpace::cmyk;
  if (signature == "CMY ") return IccDataColourSpace::cmy;
  if (signature == "nmcl") return IccDataColourSpace::named;
  if (signature == "LuvK") return IccDataColourSpace::luvK;
  if (signature.size() == 4 && signature.starts_with("MCH")) return IccDataColourSpace::multiChannel;
  if (signature.size() == 4 &&
      signature[1] == 'C' &&
      signature[2] == 'L' &&
      signature[3] == 'R' &&
      ((signature[0] >= '1' && signature[0] <= '9') ||
        (signature[0] >= 'A' && signature[0] <= 'F'))) {
    return IccDataColourSpace::nColour;
  }
  throw std::invalid_argument("unsupported ICC data colour-space signature");
}

ProfileConnectionSpace pcsFromSignature(std::string_view signature) {
  if (signature == "XYZ ") return ProfileConnectionSpace::xyz;
  if (signature == "Lab ") return ProfileConnectionSpace::lab;
  throw std::invalid_argument("unsupported ICC profile connection space");
}

std::uint32_t dataColourSpaceChannelCount(std::string_view signature) {
  if (signature == "GRAY" || signature == "1CLR") return 1;
  if (signature == "RGB " || signature == "XYZ " || signature == "Lab " ||
      signature == "Luv " || signature == "YCbr" || signature == "Yxy " ||
      signature == "HSV " || signature == "HLS " || signature == "CMY " ||
      signature == "3CLR") {
    return 3;
  }
  if (signature == "CMYK" || signature == "LuvK" || signature == "4CLR") return 4;
  if (signature.size() == 4 && signature.starts_with("MCH")) {
    const char suffix = signature[3];
    if (suffix >= '1' && suffix <= '9') return static_cast<std::uint32_t>(suffix - '0');
    if (suffix >= 'A' && suffix <= 'F') return static_cast<std::uint32_t>(10 + suffix - 'A');
  }
  if (signature.size() == 4 &&
      signature[1] == 'C' &&
      signature[2] == 'L' &&
      signature[3] == 'R') {
    const char prefix = signature[0];
    if (prefix >= '1' && prefix <= '9') return static_cast<std::uint32_t>(prefix - '0');
    if (prefix >= 'A' && prefix <= 'F') return static_cast<std::uint32_t>(10 + prefix - 'A');
  }
  return 0;
}

IccProfileFacts iccProfileFactsFromInspection(const ProfileInspection& inspection) {
  return IccProfileFacts{
    ColorProfileId::parse(inspection.identity),
    iccProfileClassFromSignature(inspection.profileClass),
    dataColourSpaceFromSignature(inspection.colorSpace),
    pcsFromSignature(inspection.pcs),
    IccSignature::parse(inspection.profileClass),
    IccSignature::parse(inspection.colorSpace),
    IccSignature::parse(inspection.pcs),
    inspection.versionRaw,
    dataColourSpaceChannelCount(inspection.colorSpace)
  };
}

IccColorSpace iccColorSpaceForProfileBytes(
  std::span<const std::uint8_t> profileBytes,
  std::optional<NamedProfileId> namedEquivalent
) {
  const ProfileValidationResult validated = validateAndNormalizeProfile(profileBytes);
  if (!validated.valid()) {
    throw std::invalid_argument("unsupported ColorAgent target profile");
  }
  const ProfileInspection inspection = inspectProfile(validated.normalizedBytes);
  return IccColorSpace{
    iccProfileFactsFromInspection(inspection),
    std::move(namedEquivalent)
  };
}

ColorSpace colorSpaceForProfile(std::string_view profile) {
  const std::string canonical = canonicalProfileToken(profile);
  if (canonical == kSrgbProfile ||
      canonical == kSrgbLinearProfile ||
      canonical == kRec2020LinearProfile) {
    return NamedColorSpace{
      NamedProfileId::parse(canonical),
      std::nullopt
    };
  }

  std::vector<std::uint8_t> iccProfile;
  if (canonical == kAdobeRgbProfile) {
    iccProfile = adobeRgbProfileIcc();
  } else if (canonical == kAdobeRgbLinearProfile) {
    iccProfile = adobeRgbLinearProfileIcc();
  } else if (canonical == kDisplayP3Profile) {
    iccProfile = displayP3ProfileIcc();
  } else if (canonical == kDisplayP3LinearProfile) {
    iccProfile = displayP3LinearProfileIcc();
  } else if (canonical == kDciP3Profile) {
    iccProfile = dciP3ProfileIcc();
  } else if (canonical == kDciP3LinearProfile) {
    iccProfile = dciP3LinearProfileIcc();
  } else if (canonical == kAces2065LinearProfile) {
    iccProfile = aces2065LinearProfileIcc();
  } else if (canonical == kAcesAp1LinearProfile) {
    iccProfile = acesAp1LinearProfileIcc();
  } else if (canonical == kRommLinearProfile) {
    iccProfile = rommLinearProfileIcc();
  } else if (canonical == kUsWebCoatedSwopProfile) {
    iccProfile = usWebCoatedSwopProfileIcc();
  } else {
    throw std::invalid_argument("unsupported ColorAgent target profile");
  }
  return iccColorSpaceForProfileBytes(iccProfile, NamedProfileId::parse(canonical));
}

std::uint32_t sampleMax(std::uint16_t bitDepth) {
  if (bitDepth == 0 || bitDepth > 16) {
    throw std::invalid_argument("ColorAgent bit depth must be in 1..16");
  }
  return bitDepth == 16 ? 0xffffu : ((1u << bitDepth) - 1u);
}

double normalizedSample(std::uint32_t sample, const ColorFrameFormat& format) {
  return std::clamp(static_cast<double>(sample) / sampleMax(format.bitDepth), 0.0, 1.0);
}

double srgbToLinear(double value) {
  return value <= 0.04045
    ? value / 12.92
    : std::pow((value + 0.055) / 1.055, 2.4);
}

double defaultDecodedColorToLinear(std::uint32_t sample, const ColorFrameFormat& format) {
  const double normalized = normalizedSample(sample, format);
  if (format.sampleStorage == SampleStorage::u16le && format.bitDepth == 16) {
    return normalized;
  }
  return srgbToLinear(normalized);
}

std::array<double, 3> linearSrgbToLinearRec2020(double red, double green, double blue) {
  return {
    0.6274038959346993 * red + 0.3292830383778837 * green + 0.0433130656874170 * blue,
    0.0690972893582321 * red + 0.9195403950754590 * green + 0.0113623155663089 * blue,
    0.0163914388751500 * red + 0.0880133078772253 * green + 0.8955952532476247 * blue
  };
}

std::array<double, 3> linearSrgbToTarget(
  std::string_view targetProfile,
  double red,
  double green,
  double blue
) {
  const std::string canonical = canonicalProfileToken(targetProfile);
  if (canonical == kSrgbLinearProfile) {
    return { red, green, blue };
  }
  if (canonical == kRec2020LinearProfile) {
    return linearSrgbToLinearRec2020(red, green, blue);
  }
  throw std::invalid_argument("unsupported ColorAgent target profile");
}

const TagRef* findTag(const ParsedIcc& icc, std::string_view signature) {
  const auto it = std::find_if(icc.parsed.tags.begin(), icc.parsed.tags.end(), [&](const TagRef& tag) {
    return tag.signature == signature;
  });
  return it == icc.parsed.tags.end() ? nullptr : &*it;
}

std::span<const std::uint8_t> tagBytes(const ParsedIcc& icc, const TagRef& tag) {
  return std::span<const std::uint8_t>(icc.parsed.normalizedBytes).subspan(tag.offset, tag.size);
}

std::optional<std::array<std::int32_t, 3>> xyzFromInspection(const std::optional<ocl::coloragent::XyzNumber>& value) {
  if (!value) {
    return std::nullopt;
  }
  return std::array<std::int32_t, 3>{ value->x, value->y, value->z };
}

std::optional<std::array<std::int32_t, 3>> readXyzTag(const ParsedIcc& icc, std::string_view signature) {
  if (signature == "wtpt") {
    return xyzFromInspection(icc.inspection.mediaWhitePoint);
  }
  if (signature == "rXYZ") {
    return xyzFromInspection(icc.inspection.redColorant);
  }
  if (signature == "gXYZ") {
    return xyzFromInspection(icc.inspection.greenColorant);
  }
  if (signature == "bXYZ") {
    return xyzFromInspection(icc.inspection.blueColorant);
  }
  return std::nullopt;
}

std::optional<ToneCurve> toneCurveFromInspection(const std::optional<ocl::coloragent::ToneCurveInfo>& value) {
  if (!value) {
    return std::nullopt;
  }
  ToneCurve curve;
  curve.gamma = value->gamma;
  curve.functionType = value->functionType;
  curve.parameters = value->parameters;
  curve.table = value->table;
  switch (value->kind) {
    case ocl::coloragent::ToneCurveKind::identity:
      curve.kind = ToneCurve::Kind::identity;
      break;
    case ocl::coloragent::ToneCurveKind::gamma:
      curve.kind = ToneCurve::Kind::gamma;
      break;
    case ocl::coloragent::ToneCurveKind::table:
      curve.kind = ToneCurve::Kind::table;
      break;
    case ocl::coloragent::ToneCurveKind::parametric:
      curve.kind = ToneCurve::Kind::parametric;
      break;
  }
  return curve;
}

ocl::coloragent::ToneCurveInfo toPublicToneCurve(const ToneCurve& curve) {
  ocl::coloragent::ToneCurveInfo output;
  output.gamma = curve.gamma;
  output.functionType = curve.functionType;
  output.parameters = curve.parameters;
  output.tableEntryCount = static_cast<std::uint32_t>(curve.table.size());
  output.table = curve.table;
  switch (curve.kind) {
    case ToneCurve::Kind::identity:
      output.kind = ocl::coloragent::ToneCurveKind::identity;
      break;
    case ToneCurve::Kind::gamma:
      output.kind = ocl::coloragent::ToneCurveKind::gamma;
      break;
    case ToneCurve::Kind::table:
      output.kind = ocl::coloragent::ToneCurveKind::table;
      break;
    case ToneCurve::Kind::parametric:
      output.kind = ocl::coloragent::ToneCurveKind::parametric;
      break;
  }
  return output;
}

ocl::coloragent::Matrix3 toPublicMatrix(const TransformMatrix3& matrix) {
  return { matrix };
}

std::vector<std::uint8_t> bytesOf(std::string_view text) {
  return std::vector<std::uint8_t>(text.begin(), text.end());
}

std::array<ToneCurveInfo, 4> curves4(const std::array<ToneCurveInfo, 3>& curves) {
  std::array<ToneCurveInfo, 4> out{};
  out[0] = curves[0];
  out[1] = curves[1];
  out[2] = curves[2];
  return out;
}

std::uint32_t channelCountForContract(ChannelLayout layout) {
  switch (layout) {
    case ChannelLayout::gray:
      return 1;
    case ChannelLayout::rgb:
    case ChannelLayout::xyz:
    case ChannelLayout::lab:
      return 3;
    case ChannelLayout::rgba:
    case ChannelLayout::cmyk:
      return 4;
  }
  return 0;
}

void setStageContract(
  TransformProgramOperation& operation,
  ChannelLayout input,
  ChannelLayout output
) {
  operation.inputChannelLayout = input;
  operation.outputChannelLayout = output;
  operation.inputChannelCount = channelCountForContract(input);
  operation.outputChannelCount = channelCountForContract(output);
}

std::optional<ToneCurve> readToneCurve(const ParsedIcc& icc, std::string_view signature) {
  if (signature == "rTRC") {
    return toneCurveFromInspection(icc.inspection.redToneCurve);
  }
  if (signature == "gTRC") {
    return toneCurveFromInspection(icc.inspection.greenToneCurve);
  }
  if (signature == "bTRC") {
    return toneCurveFromInspection(icc.inspection.blueToneCurve);
  }
  if (signature == "kTRC") {
    return toneCurveFromInspection(icc.inspection.grayToneCurve);
  }
  return std::nullopt;
}

bool nearly(double actual, double expected, double tolerance) {
  return std::abs(actual - expected) <= tolerance;
}

bool toneCurveLooksLinear(const ToneCurve& curve) {
  switch (curve.kind) {
    case ToneCurve::Kind::identity:
      return true;
    case ToneCurve::Kind::gamma:
      return nearly(curve.gamma, 1.0, 0.01);
    case ToneCurve::Kind::parametric:
      return curve.functionType == 0 && nearly(curve.parameters[0], 1.0, 0.01);
    case ToneCurve::Kind::table:
      if (curve.table.size() < 2) {
        return false;
      }
      for (std::size_t index = 0; index < curve.table.size(); ++index) {
        const double raw = static_cast<double>(index) / static_cast<double>(curve.table.size() - 1);
        if (!nearly(curve.table[index], raw, 0.002)) {
          return false;
        }
      }
      return true;
  }
  return false;
}

bool toneCurveLooksGamma(const ToneCurve& curve, double gamma) {
  if (curve.kind == ToneCurve::Kind::gamma) {
    return nearly(curve.gamma, gamma, 0.04);
  }
  if (curve.kind == ToneCurve::Kind::parametric && curve.functionType == 0) {
    return nearly(curve.parameters[0], gamma, 0.04);
  }
  if (curve.kind != ToneCurve::Kind::table || curve.table.size() < 8) {
    return false;
  }
  for (std::size_t index = 0; index < curve.table.size(); ++index) {
    const double raw = static_cast<double>(index) / static_cast<double>(curve.table.size() - 1);
    if (!nearly(curve.table[index], std::pow(raw, gamma), 0.01)) {
      return false;
    }
  }
  return true;
}

bool toneCurveLooksSrgb(const ToneCurve& curve) {
  if (curve.kind == ToneCurve::Kind::parametric &&
      curve.functionType == 4 &&
      nearly(curve.parameters[0], 2.4, 0.001) &&
      nearly(curve.parameters[1], 0.9478672985781991, 0.001) &&
      nearly(curve.parameters[2], 0.05213270142180095, 0.001) &&
      nearly(curve.parameters[3], 0.07739938080495357, 0.001) &&
      nearly(curve.parameters[4], 0.04045, 0.001) &&
      nearly(curve.parameters[5], 0.0, 0.001) &&
      nearly(curve.parameters[6], 0.0, 0.001)) {
    return true;
  }
  if (curve.kind != ToneCurve::Kind::table || curve.table.size() < 8) {
    return false;
  }
  for (std::size_t index = 0; index < curve.table.size(); ++index) {
    const double raw = static_cast<double>(index) / static_cast<double>(curve.table.size() - 1);
    if (!nearly(curve.table[index], srgbToLinear(raw), 0.01)) {
      return false;
    }
  }
  return true;
}

void summarizeSharedRgbTrc(ParsedIcc& icc) {
  if (!icc.summary.isRgb || !hasSharedRgbTrc(icc)) {
    return;
  }
  icc.summary.hasSharedRgbTrc = true;

  const std::optional<ToneCurve> curve = readToneCurve(icc, "rTRC");
  if (!curve) {
    return;
  }

  if (toneCurveLooksLinear(*curve)) {
    icc.summary.sharedRgbTrcKind = IccRgbTrcKind::linear;
  } else if (toneCurveLooksSrgb(*curve)) {
    icc.summary.sharedRgbTrcKind = IccRgbTrcKind::srgb;
  } else if (toneCurveLooksGamma(*curve, 2.2)) {
    icc.summary.sharedRgbTrcKind = IccRgbTrcKind::gamma;
  } else if (curve->kind == ToneCurve::Kind::gamma ||
             (curve->kind == ToneCurve::Kind::parametric && curve->functionType == 0)) {
    icc.summary.sharedRgbTrcKind = IccRgbTrcKind::gamma;
  } else if (curve->kind == ToneCurve::Kind::table) {
    icc.summary.sharedRgbTrcKind = IccRgbTrcKind::table;
  } else if (curve->kind == ToneCurve::Kind::parametric) {
    icc.summary.sharedRgbTrcKind = IccRgbTrcKind::parametric;
  }

  switch (curve->kind) {
    case ToneCurve::Kind::identity:
      icc.summary.sharedRgbGamma = 1.0;
      break;
    case ToneCurve::Kind::gamma:
      icc.summary.sharedRgbGamma = curve->gamma;
      break;
    case ToneCurve::Kind::table:
      icc.summary.sharedRgbTableSize = static_cast<std::uint32_t>(curve->table.size());
      break;
    case ToneCurve::Kind::parametric:
      icc.summary.sharedRgbParametricFunction = curve->functionType;
      icc.summary.sharedRgbParametricParameters = curve->parameters;
      if (curve->functionType == 0) {
        icc.summary.sharedRgbGamma = curve->parameters[0];
      }
      break;
  }
}

std::optional<TransformMatrix3> rgbMatrixToPcsD50(const ParsedIcc& icc) {
  const auto red = readXyzTag(icc, "rXYZ");
  const auto green = readXyzTag(icc, "gXYZ");
  const auto blue = readXyzTag(icc, "bXYZ");
  if (!red || !green || !blue) {
    return std::nullopt;
  }
  return TransformMatrix3{
    s15Fixed16ToDouble((*red)[0]), s15Fixed16ToDouble((*green)[0]), s15Fixed16ToDouble((*blue)[0]),
    s15Fixed16ToDouble((*red)[1]), s15Fixed16ToDouble((*green)[1]), s15Fixed16ToDouble((*blue)[1]),
    s15Fixed16ToDouble((*red)[2]), s15Fixed16ToDouble((*green)[2]), s15Fixed16ToDouble((*blue)[2])
  };
}

std::optional<TransformMatrix3> invertMatrix(const TransformMatrix3& matrix) {
  const double a = matrix[0];
  const double b = matrix[1];
  const double c = matrix[2];
  const double d = matrix[3];
  const double e = matrix[4];
  const double f = matrix[5];
  const double g = matrix[6];
  const double h = matrix[7];
  const double i = matrix[8];
  const double determinant =
    a * (e * i - f * h) -
    b * (d * i - f * g) +
    c * (d * h - e * g);
  if (std::abs(determinant) < 1e-15) {
    return std::nullopt;
  }
  const double inv = 1.0 / determinant;
  return TransformMatrix3{
    (e * i - f * h) * inv,
    (c * h - b * i) * inv,
    (b * f - c * e) * inv,
    (f * g - d * i) * inv,
    (a * i - c * g) * inv,
    (c * d - a * f) * inv,
    (d * h - e * g) * inv,
    (b * g - a * h) * inv,
    (a * e - b * d) * inv
  };
}

std::optional<TransformMatrix3> pcsD50ToTargetMatrix(std::string_view targetProfile) {
  const std::string canonical = canonicalProfileToken(targetProfile);
  std::vector<std::uint8_t> profile;
  if (canonical == kSrgbProfile || canonical == kSrgbLinearProfile) {
    profile = srgbLinearProfileIcc();
  } else if (canonical == kAdobeRgbProfile || canonical == kAdobeRgbLinearProfile) {
    profile = adobeRgbLinearProfileIcc();
  } else if (canonical == kDisplayP3Profile || canonical == kDisplayP3LinearProfile) {
    profile = displayP3LinearProfileIcc();
  } else if (canonical == kDciP3Profile || canonical == kDciP3LinearProfile) {
    profile = dciP3LinearProfileIcc();
  } else if (canonical == kRec2020LinearProfile) {
    profile = rec2020LinearProfileIcc();
  } else if (canonical == kAces2065LinearProfile) {
    profile = aces2065LinearProfileIcc();
  } else if (canonical == kAcesAp1LinearProfile) {
    profile = acesAp1LinearProfileIcc();
  } else if (canonical == kRommLinearProfile) {
    profile = rommLinearProfileIcc();
  } else {
    return std::nullopt;
  }
  const auto parsed = parseIcc(profile);
  if (!parsed) {
    return std::nullopt;
  }
  const auto matrix = rgbMatrixToPcsD50(*parsed);
  if (!matrix) {
    return std::nullopt;
  }
  return invertMatrix(*matrix);
}

std::optional<TransformMatrix3> pcsD50ToTargetMatrix(const ParsedIcc& targetProfile) {
  if (!targetProfile.summary.isRgb || targetProfile.summary.pcs != "XYZ ") {
    return std::nullopt;
  }
  const auto matrix = rgbMatrixToPcsD50(targetProfile);
  if (!matrix) {
    return std::nullopt;
  }
  return invertMatrix(*matrix);
}

std::optional<std::string> outputTransferFunction(
  std::string_view profile,
  TransferEncoding encoding
) {
  if (encoding == TransferEncoding::linear) {
    return std::string("linear");
  }
  const std::string canonical = canonicalProfileToken(profile);
  if (canonical == kSrgbProfile || canonical == kDisplayP3Profile) {
    return std::string("srgb-iec61966-2-1");
  }
  if (canonical == kAdobeRgbProfile) {
    return std::string("gamma:value=2.199218750");
  }
  if (canonical == kDciP3Profile) {
    return std::string("gamma:value=2.601562500");
  }
  if (canonical == kUsWebCoatedSwopProfile) {
    return std::string("profile-lut-output");
  }
  if (canonical == kSrgbLinearProfile ||
      canonical == kAdobeRgbLinearProfile ||
      canonical == kDisplayP3LinearProfile ||
      canonical == kDciP3LinearProfile ||
      canonical == kRec2020LinearProfile ||
      canonical == kAces2065LinearProfile ||
      canonical == kAcesAp1LinearProfile ||
      canonical == kRommLinearProfile) {
    return std::string("linear");
  }
  return std::nullopt;
}

std::shared_ptr<const ocl::coloragent::TransformProgram> buildTransformProgram(
  const ParsedIcc& icc,
  const ocl::coloragent::ColorTransformPlan& plan,
  std::string sourceProfileIdentity
) {
  if (icc.parsed.status == ocl::coloragent::ProfileValidationStatus::unsupportedProfileModel) {
    return {};
  }
  if (icc.summary.pcs != "XYZ ") {
    return {};
  }

  ocl::coloragent::detail::MatrixShaperTransformProgramBuildRequest request;
  request.plan = &plan;

  if (icc.summary.isGray) {
    const auto curve = readToneCurve(icc, "kTRC");
    if (!curve) {
      return {};
    }
    request.gray = true;
    request.grayCurve = toPublicToneCurve(*curve);
    request.grayCurveToken = curveToken(*curve);
    request.sourceProfileIdentity = std::move(sourceProfileIdentity);
    return ocl::coloragent::detail::buildMatrixShaperTransformProgram(request);
  }

  if (!icc.summary.isRgb) {
    return {};
  }
  if (plan.destination.channelLayout == ChannelLayout::cmyk) {
    return buildRgbToCmykTransformProgram(icc, plan, std::move(sourceProfileIdentity));
  }
  if (hasSourceToPcsLutTag(icc)) {
    if (auto program = buildLutRgbTransformProgram(icc, plan, sourceProfileIdentity)) {
      return program;
    }
  }
  const auto matrix = rgbMatrixToPcsD50(icc);
  const auto redCurve = readToneCurve(icc, "rTRC");
  const auto greenCurve = readToneCurve(icc, "gTRC");
  const auto blueCurve = readToneCurve(icc, "bTRC");
  const auto workingInverse = pcsD50ToTargetMatrix(plan.profile);
  if (!matrix || !redCurve || !greenCurve || !blueCurve || !workingInverse) {
    return {};
  }
  request.sourceProfileIdentity = std::move(sourceProfileIdentity);
  request.rgbCurves = { toPublicToneCurve(*redCurve), toPublicToneCurve(*greenCurve), toPublicToneCurve(*blueCurve) };
  request.sourceToPcsD50 = toPublicMatrix(*matrix);
  request.pcsD50ToDestination = toPublicMatrix(*workingInverse);
  request.rgbCurveTokens = { curveToken(*redCurve), curveToken(*greenCurve), curveToken(*blueCurve) };
  return ocl::coloragent::detail::buildMatrixShaperTransformProgram(request);
}

bool tagsEqual(const ParsedIcc& icc, std::string_view a, std::string_view b) {
  const TagRef* left = findTag(icc, a);
  const TagRef* right = findTag(icc, b);
  if (!left || !right || left->size != right->size) {
    return false;
  }
  const auto leftBytes = tagBytes(icc, *left);
  const auto rightBytes = tagBytes(icc, *right);
  return std::equal(leftBytes.begin(), leftBytes.end(), rightBytes.begin());
}

bool hasSharedRgbTrc(const ParsedIcc& icc) {
  return tagsEqual(icc, "rTRC", "gTRC") && tagsEqual(icc, "rTRC", "bTRC");
}

bool sourceProfileClassCanUseMatrixTrc(std::string_view profileClass) {
  return profileClass == "mntr" || profileClass == "scnr";
}

bool isSourceToPcsLutTag(std::string_view signature) {
  return signature == "A2B0" || signature == "A2B1" || signature == "A2B2";
}

bool hasSourceToPcsLutTag(const ParsedIcc& icc) {
  return std::any_of(icc.parsed.tags.begin(), icc.parsed.tags.end(), [](const TagRef& tag) {
    return isSourceToPcsLutTag(tag.signature);
  });
}

const TagRef* sourceToPcsLutTagForIntent(const ParsedIcc& icc, RenderingIntent intent) {
  std::string_view preferred = "A2B1";
  switch (intent) {
    case RenderingIntent::perceptual:
      preferred = "A2B0";
      break;
    case RenderingIntent::relativeColorimetric:
    case RenderingIntent::absoluteColorimetric:
      preferred = "A2B1";
      break;
    case RenderingIntent::saturation:
      preferred = "A2B2";
      break;
  }
  if (const TagRef* tag = findTag(icc, preferred)) {
    return tag;
  }
  return findTag(icc, "A2B0");
}

const TagRef* pcsToDeviceLutTagForIntent(const ParsedIcc& icc, RenderingIntent intent) {
  std::string_view preferred = "B2A1";
  switch (intent) {
    case RenderingIntent::perceptual:
      preferred = "B2A0";
      break;
    case RenderingIntent::relativeColorimetric:
    case RenderingIntent::absoluteColorimetric:
      preferred = "B2A1";
      break;
    case RenderingIntent::saturation:
      preferred = "B2A2";
      break;
  }
  if (const TagRef* tag = findTag(icc, preferred)) {
    return tag;
  }
  return findTag(icc, "B2A0");
}

bool sourceToPcsLutTagIsExecutable(const ParsedIcc& icc, const TagRef& tag) {
  return detail::parseRgbA2B(tagBytes(icc, tag)).has_value();
}

bool sourceToPcsLutTagsAreExecutable(const ParsedIcc& icc) {
  for (const TagRef& tag : icc.parsed.tags) {
    if (isSourceToPcsLutTag(tag.signature) && !sourceToPcsLutTagIsExecutable(icc, tag)) {
      return false;
    }
  }
  return true;
}

std::size_t parametricParameterCount(std::uint16_t functionType) {
  switch (functionType) {
    case 0:
      return 1;
    case 1:
      return 3;
    case 2:
      return 4;
    case 3:
      return 5;
    case 4:
      return 7;
    default:
      return 0;
  }
}

std::string serializedMatrix(const Matrix3& matrix) {
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::fixed << std::setprecision(9);
  for (std::size_t index = 0; index < matrix.values.size(); ++index) {
    if (index > 0) {
      out << ",";
    }
    out << matrix.values[index];
  }
  return out.str();
}

std::string serializedOffsets(const std::array<double, 3>& offsets) {
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::fixed << std::setprecision(9);
  for (std::size_t index = 0; index < offsets.size(); ++index) {
    if (index > 0) {
      out << ",";
    }
    out << offsets[index];
  }
  return out.str();
}

std::string serializedScalar(double value) {
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::fixed << std::setprecision(9) << value;
  return out.str();
}

std::string serializedCurveShape(const ToneCurveInfo& curve) {
  switch (curve.kind) {
    case ToneCurveKind::identity:
      return "identity";
    case ToneCurveKind::gamma:
      return "gamma:value=" + serializedScalar(curve.gamma);
    case ToneCurveKind::table:
      return "table:length=" + std::to_string(curve.table.size());
    case ToneCurveKind::parametric:
      break;
  }
  const std::size_t parameterCount = parametricParameterCount(curve.functionType);
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << "parametric:type=" << curve.functionType << ";params=";
  out << std::fixed << std::setprecision(9);
  for (std::size_t index = 0; index < parameterCount; ++index) {
    if (index > 0) {
      out << ",";
    }
    out << curve.parameters[index];
  }
  return out.str();
}

std::string_view transformProgramStageRoleToken(TransformProgramStageRole role) {
  switch (role) {
    case TransformProgramStageRole::unspecified:
      return "unspecified";
    case TransformProgramStageRole::sourceTransferCurves:
      return "source-transfer-curves";
    case TransformProgramStageRole::grayToRgbNeutral:
      return "gray-to-rgb-neutral";
    case TransformProgramStageRole::sourceToPcsD50Matrix:
      return "source-to-pcs-d50-matrix";
    case TransformProgramStageRole::pcsD50ToDestinationMatrix:
      return "pcs-d50-to-destination-matrix";
    case TransformProgramStageRole::pcsD50XyzToLab:
      return "pcs-d50-xyz-to-lab";
    case TransformProgramStageRole::destinationToDisplaySrgbMatrix:
      return "destination-to-display-srgb-matrix";
    case TransformProgramStageRole::outputEncoding:
      return "output-encoding";
    case TransformProgramStageRole::iccAtoBInputCurves:
      return "icc-atob-input-curves";
    case TransformProgramStageRole::iccAtoBClut:
      return "icc-atob-clut";
    case TransformProgramStageRole::iccAtoBMiddleCurves:
      return "icc-atob-middle-curves";
    case TransformProgramStageRole::iccAtoBMatrix:
      return "icc-atob-matrix";
    case TransformProgramStageRole::iccAtoBOutputCurves:
      return "icc-atob-output-curves";
    case TransformProgramStageRole::iccBToAInputCurves:
      return "icc-btoa-input-curves";
    case TransformProgramStageRole::iccBToAClut:
      return "icc-btoa-clut";
    case TransformProgramStageRole::iccBToAOutputCurves:
      return "icc-btoa-output-curves";
  }
  return "unknown";
}

std::string serializedClutShape(const TransformProgramClut& clut) {
  std::ostringstream out;
  out << "input=" << clut.inputChannels << ";output=" << clut.outputChannels << ";grid=";
  for (std::size_t index = 0; index < clut.gridPoints.size(); ++index) {
    if (index > 0) {
      out << ",";
    }
    out << clut.gridPoints[index];
  }
  out << ";values=" << clut.values.size();
  return out.str();
}

std::shared_ptr<const TransformProgram> buildLutRgbTransformProgram(
  const ParsedIcc& icc,
  const ColorTransformPlan& plan,
  std::string sourceProfileIdentity
) {
  const TagRef* tag = sourceToPcsLutTagForIntent(icc, plan.renderingIntent);
  if (!tag) {
    return {};
  }
  const auto bytes = tagBytes(icc, *tag);
  if (bytes.size() < 4) {
    return {};
  }

  const std::optional<detail::RgbA2B> a2b = detail::parseRgbA2B(bytes);
  const auto destinationMatrix = pcsD50ToTargetMatrix(plan.profile);
  if (!a2b || !destinationMatrix) {
    return {};
  }

  TransformProgram program;
  program.kind = TransformProgramKind::lutRgb;
  program.sourceProfileIdentity = std::move(sourceProfileIdentity);
  program.destination = plan.destination;
  program.renderingIntent = plan.renderingIntent;
  program.blackPointCompensation = plan.blackPointCompensation;

  const auto transferFunction =
    outputTransferFunction(plan.destination.profile, plan.destination.transferEncoding);
  if (!transferFunction) {
    return {};
  }

  TransformProgramOperation input;
  input.kind = TransformProgramOperationKind::inputTransferCurves;
  input.stageRole = TransformProgramStageRole::iccAtoBInputCurves;
  input.label = "icc-atob-a-curves";
  setStageContract(input, ChannelLayout::rgb, ChannelLayout::rgb);
  input.curves = curves4(a2b->inputCurves);
  program.operations.push_back(std::move(input));

  if (a2b->clut) {
    TransformProgramOperation clutOperation;
    clutOperation.kind = TransformProgramOperationKind::lutClut;
    clutOperation.stageRole = TransformProgramStageRole::iccAtoBClut;
    clutOperation.label = "source-rgb-a2b-clut";
    setStageContract(clutOperation, ChannelLayout::rgb, ChannelLayout::rgb);
    clutOperation.matrix = a2b->inputMatrix;
    clutOperation.clut = detail::transformProgramClutFromA2B(*a2b->clut);
    program.operations.push_back(std::move(clutOperation));
  }

  if (a2b->middleCurves) {
    TransformProgramOperation middleCurvesOperation;
    middleCurvesOperation.kind = TransformProgramOperationKind::inputTransferCurves;
    middleCurvesOperation.stageRole = TransformProgramStageRole::iccAtoBMiddleCurves;
    middleCurvesOperation.label = "icc-atob-m-curves";
    setStageContract(middleCurvesOperation, ChannelLayout::rgb, ChannelLayout::rgb);
    middleCurvesOperation.curves = curves4(*a2b->middleCurves);
    program.operations.push_back(std::move(middleCurvesOperation));
  }

  if (a2b->postClutMatrix) {
    TransformProgramOperation matrixOperation;
    matrixOperation.kind = TransformProgramOperationKind::sourceToPcsD50Matrix;
    matrixOperation.stageRole = TransformProgramStageRole::iccAtoBMatrix;
    matrixOperation.label = "icc-atob-matrix";
    setStageContract(matrixOperation, ChannelLayout::rgb, ChannelLayout::xyz);
    matrixOperation.matrix = a2b->postClutMatrix->matrix;
    matrixOperation.matrixOffsets = a2b->postClutMatrix->offsets;
    program.operations.push_back(std::move(matrixOperation));
  }

  TransformProgramOperation outputCurvesOperation;
  outputCurvesOperation.kind = TransformProgramOperationKind::inputTransferCurves;
  outputCurvesOperation.stageRole = TransformProgramStageRole::iccAtoBOutputCurves;
  outputCurvesOperation.label = "icc-atob-b-curves";
  setStageContract(outputCurvesOperation, ChannelLayout::xyz, ChannelLayout::xyz);
  outputCurvesOperation.curves = curves4(a2b->outputCurves);
  program.operations.push_back(std::move(outputCurvesOperation));

  TransformProgramOperation pcsToDestination;
  pcsToDestination.kind = TransformProgramOperationKind::pcsD50ToDestinationMatrix;
  pcsToDestination.stageRole = TransformProgramStageRole::pcsD50ToDestinationMatrix;
  pcsToDestination.label = "pcs-d50-xyz-to-destination-rgb";
  setStageContract(pcsToDestination, ChannelLayout::xyz, ChannelLayout::rgb);
  pcsToDestination.matrix = toPublicMatrix(*destinationMatrix);
  program.operations.push_back(std::move(pcsToDestination));

  TransformProgramOperation output;
  output.kind = TransformProgramOperationKind::outputEncoding;
  output.stageRole = TransformProgramStageRole::outputEncoding;
  output.label = "destination-output-encoding";
  setStageContract(output, plan.destination.channelLayout, plan.destination.channelLayout);
  output.transferEncoding = plan.destination.transferEncoding;
  output.transferFunction = std::string(*transferFunction);
  program.operations.push_back(std::move(output));

  std::ostringstream serialized;
  serialized
    << "coloragent-transform-program@0\n"
    << plan.identityInput
    << "program_kind=lut-rgb\n"
    << "source_lut_tag=" << tag->signature << "\n"
    << "source_lut_type=" << a2b->typeSignature << "\n"
    << "op0=role:" << transformProgramStageRoleToken(program.operations[0].stageRole) << ";curves="
    << serializedCurveShape(program.operations[0].curves[0]) << ","
    << serializedCurveShape(program.operations[0].curves[1]) << ","
    << serializedCurveShape(program.operations[0].curves[2]) << "\n";
  for (std::size_t index = 1; index < program.operations.size(); ++index) {
    const TransformProgramOperation& operation = program.operations[index];
    if (operation.kind == TransformProgramOperationKind::lutClut) {
      serialized
        << "op" << index << "=role:" << transformProgramStageRoleToken(operation.stageRole)
        << ";clut=" << serializedClutShape(operation.clut)
        << ";matrix=" << serializedMatrix(operation.matrix) << "\n";
    } else if (operation.kind == TransformProgramOperationKind::inputTransferCurves &&
               operation.stageRole == TransformProgramStageRole::iccAtoBMiddleCurves) {
      serialized
        << "op" << index << "=role:" << transformProgramStageRoleToken(operation.stageRole) << ";curves="
        << serializedCurveShape(operation.curves[0]) << ","
        << serializedCurveShape(operation.curves[1]) << ","
        << serializedCurveShape(operation.curves[2]) << "\n";
    } else if (operation.kind == TransformProgramOperationKind::sourceToPcsD50Matrix &&
               operation.stageRole == TransformProgramStageRole::iccAtoBMatrix) {
      serialized
        << "op" << index << "=role:" << transformProgramStageRoleToken(operation.stageRole)
        << ";matrix=" << serializedMatrix(operation.matrix)
        << ";offsets=" << serializedOffsets(operation.matrixOffsets) << "\n";
    } else if (operation.kind == TransformProgramOperationKind::inputTransferCurves &&
               operation.stageRole == TransformProgramStageRole::iccAtoBOutputCurves) {
      serialized
        << "op" << index << "=role:" << transformProgramStageRoleToken(operation.stageRole) << ";curves="
        << serializedCurveShape(operation.curves[0]) << ","
        << serializedCurveShape(operation.curves[1]) << ","
        << serializedCurveShape(operation.curves[2]) << "\n";
    } else if (operation.kind == TransformProgramOperationKind::pcsD50ToDestinationMatrix) {
      serialized
        << "op" << index << "=role:" << transformProgramStageRoleToken(operation.stageRole)
        << ";matrix=" << serializedMatrix(operation.matrix) << "\n";
    }
  }
  serialized
    << "op" << (program.operations.size() - 1) << "=role:"
    << transformProgramStageRoleToken(program.operations.back().stageRole) << ";"
    << "transfer=" << transferEncodingToken(plan.destination.transferEncoding)
    << ";function=" << program.operations.back().transferFunction
    << ";channels=" << channelLayoutToken(plan.destination.channelLayout)
    << ";storage=" << sampleStorageToken(plan.destination.sampleStorage) << "\n";

  program.serialized = serialized.str();
  program.identity = ocl::digest::blake3PrefixedBase58b12("tpg", bytesOf(program.serialized));
  return std::make_shared<const TransformProgram>(std::move(program));
}

std::shared_ptr<const TransformProgram> buildRgbToCmykTransformProgram(
  const ParsedIcc& sourceIcc,
  const ColorTransformPlan& plan,
  std::string sourceProfileIdentity
) {
  if (!sourceIcc.summary.isRgb || sourceIcc.summary.pcs != "XYZ ") {
    return {};
  }
  const auto sourceMatrix = rgbMatrixToPcsD50(sourceIcc);
  const auto redCurve = readToneCurve(sourceIcc, "rTRC");
  const auto greenCurve = readToneCurve(sourceIcc, "gTRC");
  const auto blueCurve = readToneCurve(sourceIcc, "bTRC");
  if (!sourceMatrix || !redCurve || !greenCurve || !blueCurve) {
    return {};
  }

  const std::optional<std::vector<std::uint8_t>> destinationBytes = profileBytesForToken(plan.profile);
  if (!destinationBytes) {
    return {};
  }
  const std::optional<ParsedIcc> destinationIcc = parseIcc(*destinationBytes);
  if (!destinationIcc || destinationIcc->summary.colorSpace != "CMYK" || destinationIcc->summary.pcs != "Lab ") {
    return {};
  }
  const TagRef* tag = pcsToDeviceLutTagForIntent(*destinationIcc, plan.renderingIntent);
  if (!tag) {
    return {};
  }
  const std::optional<detail::DeviceB2A> b2a =
    detail::parsePcsToCmykB2A(tagBytes(*destinationIcc, *tag));
  if (!b2a || !b2a->clut.has_value()) {
    return {};
  }
  const auto transferFunction =
    outputTransferFunction(plan.destination.profile, plan.destination.transferEncoding);
  if (!transferFunction) {
    return {};
  }

  TransformProgram program;
  program.kind = TransformProgramKind::lutPcsToDevice;
  program.sourceProfileIdentity = std::move(sourceProfileIdentity);
  program.destination = plan.destination;
  program.renderingIntent = plan.renderingIntent;
  program.blackPointCompensation = plan.blackPointCompensation;

  const std::array<ToneCurveInfo, 3> sourceCurves{
    toPublicToneCurve(*redCurve),
    toPublicToneCurve(*greenCurve),
    toPublicToneCurve(*blueCurve)
  };
  TransformProgramOperation input;
  input.kind = TransformProgramOperationKind::inputTransferCurves;
  input.stageRole = TransformProgramStageRole::sourceTransferCurves;
  input.label = "source-rgb-transfer-curves";
  setStageContract(input, ChannelLayout::rgb, ChannelLayout::rgb);
  input.curves = curves4(sourceCurves);
  program.operations.push_back(std::move(input));

  TransformProgramOperation sourceToPcs;
  sourceToPcs.kind = TransformProgramOperationKind::sourceToPcsD50Matrix;
  sourceToPcs.stageRole = TransformProgramStageRole::sourceToPcsD50Matrix;
  sourceToPcs.label = "source-rgb-to-pcs-d50-xyz";
  setStageContract(sourceToPcs, ChannelLayout::rgb, ChannelLayout::xyz);
  sourceToPcs.matrix = toPublicMatrix(*sourceMatrix);
  program.operations.push_back(std::move(sourceToPcs));

  TransformProgramOperation xyzToLab;
  xyzToLab.kind = TransformProgramOperationKind::pcsD50XyzToLab;
  xyzToLab.stageRole = TransformProgramStageRole::pcsD50XyzToLab;
  xyzToLab.label = "pcs-d50-xyz-to-lab";
  setStageContract(xyzToLab, ChannelLayout::xyz, ChannelLayout::lab);
  program.operations.push_back(std::move(xyzToLab));

  TransformProgramOperation bCurves;
  bCurves.kind = TransformProgramOperationKind::inputTransferCurves;
  bCurves.stageRole = TransformProgramStageRole::iccBToAInputCurves;
  bCurves.label = "destination-b-curves";
  setStageContract(bCurves, ChannelLayout::lab, ChannelLayout::lab);
  bCurves.curves = curves4(b2a->inputCurves);
  program.operations.push_back(std::move(bCurves));

  TransformProgramOperation clut;
  clut.kind = TransformProgramOperationKind::lutClut;
  clut.stageRole = TransformProgramStageRole::iccBToAClut;
  clut.label = "destination-lab-to-cmyk-clut";
  setStageContract(clut, ChannelLayout::lab, ChannelLayout::cmyk);
  clut.matrix = b2a->inputMatrix;
  clut.clut = detail::transformProgramClutFromA2B(*b2a->clut);
  program.operations.push_back(std::move(clut));

  TransformProgramOperation aCurves;
  aCurves.kind = TransformProgramOperationKind::inputTransferCurves;
  aCurves.stageRole = TransformProgramStageRole::iccBToAOutputCurves;
  aCurves.label = "destination-a-curves";
  setStageContract(aCurves, ChannelLayout::cmyk, ChannelLayout::cmyk);
  aCurves.curves = b2a->outputCurves;
  program.operations.push_back(std::move(aCurves));

  TransformProgramOperation output;
  output.kind = TransformProgramOperationKind::outputEncoding;
  output.stageRole = TransformProgramStageRole::outputEncoding;
  output.label = "destination-output-encoding";
  setStageContract(output, ChannelLayout::cmyk, ChannelLayout::cmyk);
  output.transferEncoding = plan.destination.transferEncoding;
  output.transferFunction = std::string(*transferFunction);
  program.operations.push_back(std::move(output));

  std::ostringstream serialized;
  serialized
    << "coloragent-transform-program@0\n"
    << plan.identityInput
    << "program_kind=lut-pcs-to-device\n"
    << "destination_lut_tag=" << tag->signature << "\n"
    << "destination_lut_type=" << b2a->typeSignature << "\n"
    << "source_matrix=" << serializedMatrix(program.operations[1].matrix) << "\n"
    << "destination_clut=" << serializedClutShape(program.operations[4].clut) << "\n"
    << "op6=output-encoding:"
    << "transfer=" << transferEncodingToken(plan.destination.transferEncoding)
    << ";function=" << program.operations.back().transferFunction
    << ";channels=" << channelLayoutToken(plan.destination.channelLayout)
    << ";storage=" << sampleStorageToken(plan.destination.sampleStorage) << "\n";

  program.serialized = serialized.str();
  program.identity = ocl::digest::blake3PrefixedBase58b12("tpg", bytesOf(program.serialized));
  return std::make_shared<const TransformProgram>(std::move(program));
}

bool neutralMapsToWhite(const ParsedIcc& icc) {
  const auto red = readXyzTag(icc, "rXYZ");
  const auto green = readXyzTag(icc, "gXYZ");
  const auto blue = readXyzTag(icc, "bXYZ");
  const auto white = readXyzTag(icc, "wtpt");
  if (!red || !green || !blue || !white) {
    return false;
  }

  constexpr std::int32_t tolerance = 256;
  for (std::size_t i = 0; i < 3; ++i) {
    const std::int64_t sum =
      static_cast<std::int64_t>((*red)[i]) +
      static_cast<std::int64_t>((*green)[i]) +
      static_cast<std::int64_t>((*blue)[i]);
    if (std::llabs(sum - (*white)[i]) > tolerance) {
      return false;
    }
  }
  return true;
}

std::string fixedDecimal(double value, int digits) {
  const double scale = std::pow(10.0, digits);
  double rounded = std::round(value * scale) / scale;
  if (rounded == 0.0) {
    rounded = 0.0;
  }
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::fixed << std::setprecision(digits) << rounded;
  return out.str();
}

std::string xyToken(const std::array<std::int32_t, 3>& xyz) {
  const std::array<double, 3> values = xyzToDouble(xyz);
  const double sum = values[0] + values[1] + values[2];
  if (!(sum > 0.0)) {
    return fixedDecimal(0.0, 6) + "," + fixedDecimal(0.0, 6);
  }
  return fixedDecimal(values[0] / sum, 6) + "," + fixedDecimal(values[1] / sum, 6);
}

std::string curveToken(const ToneCurve& curve) {
  if (curve.kind == ToneCurve::Kind::table) {
    std::string out = "sampled:length=" + std::to_string(curve.table.size()) + ";values=";
    for (std::size_t index = 0; index < curve.table.size(); ++index) {
      if (index > 0) {
        out += ",";
      }
      out += fixedDecimal(curve.table[index], 9);
    }
    return out;
  }

  std::uint16_t functionType = 0;
  std::array<double, 7> parameters{};
  switch (curve.kind) {
    case ToneCurve::Kind::identity:
      parameters[0] = 1.0;
      break;
    case ToneCurve::Kind::gamma:
      parameters[0] = curve.gamma;
      break;
    case ToneCurve::Kind::parametric:
      functionType = curve.functionType;
      parameters = curve.parameters;
      break;
    case ToneCurve::Kind::table:
      break;
  }

  const std::size_t parameterCount = parametricParameterCount(functionType);
  std::string out = "parametric:type=" + std::to_string(functionType) + ";params=";
  for (std::size_t index = 0; index < parameterCount; ++index) {
    if (index > 0) {
      out += ",";
    }
    out += fixedDecimal(parameters[index], 9);
  }
  return out;
}

std::optional<std::string> separableRgbStoredSampleSpace(const ParsedIcc& icc) {
  if (!sourceProfileClassCanUseMatrixTrc(icc.summary.profileClass) || icc.summary.pcs != "XYZ ") {
    return std::nullopt;
  }
  const auto red = readXyzTag(icc, "rXYZ");
  const auto green = readXyzTag(icc, "gXYZ");
  const auto blue = readXyzTag(icc, "bXYZ");
  const auto redCurve = readToneCurve(icc, "rTRC");
  const auto greenCurve = readToneCurve(icc, "gTRC");
  const auto blueCurve = readToneCurve(icc, "bTRC");
  if (!icc.summary.isRgb || !red || !green || !blue || !redCurve || !greenCurve || !blueCurve) {
    return std::nullopt;
  }
  const auto white = readXyzTag(icc, "wtpt").value_or(kD50Xyz);
  return
    "separable-rgb:red=" + xyToken(*red) +
    ";green=" + xyToken(*green) +
    ";blue=" + xyToken(*blue) +
    ";white=" + xyToken(white) +
    ";trc-red=" + curveToken(*redCurve) +
    ";trc-green=" + curveToken(*greenCurve) +
    ";trc-blue=" + curveToken(*blueCurve);
}

std::optional<std::string> separableGrayStoredSampleSpace(const ParsedIcc& icc) {
  if (!sourceProfileClassCanUseMatrixTrc(icc.summary.profileClass) || icc.summary.pcs != "XYZ ") {
    return std::nullopt;
  }
  const auto curve = readToneCurve(icc, "kTRC");
  if (!icc.summary.isGray || !curve) {
    return std::nullopt;
  }
  const auto white = readXyzTag(icc, "wtpt").value_or(kD50Xyz);
  return "separable-gray:white=" + xyToken(white) + ";trc=" + curveToken(*curve);
}

bool hasRgbBandsForIdentity(const ColorFrameFormat& source) {
  return hasBand(source.bands, "R") && hasBand(source.bands, "G") && hasBand(source.bands, "B");
}

bool hasGrayBandsForIdentity(const ColorFrameFormat& source) {
  return hasBand(source.bands, "L") && !hasRgbBandsForIdentity(source);
}

std::string storedSampleSpaceFromParsedIcc(const ParsedIcc& icc, const ColorFrameFormat& source) {
  if (hasSourceToPcsLutTag(icc)) {
    if (!sourceToPcsLutTagsAreExecutable(icc)) {
      throw std::invalid_argument("source ICC has malformed source-to-PCS LUT evidence");
    }
    return "nonseparable";
  }
  if (hasGrayBandsForIdentity(source)) {
    if (const auto token = separableGrayStoredSampleSpace(icc)) {
      return *token;
    }
    if (icc.summary.isRgb) {
      if (const auto token = separableRgbStoredSampleSpace(icc)) {
        return *token;
      }
    }
    throw std::invalid_argument("source ICC has no executable source-to-PCS transform for grayscale samples");
  }
  if (hasRgbBandsForIdentity(source)) {
    if (const auto token = separableRgbStoredSampleSpace(icc)) {
      return *token;
    }
    throw std::invalid_argument("source ICC has no executable source-to-PCS transform for RGB samples");
  }
  throw std::invalid_argument("source ICC has no executable source-to-PCS transform for source samples");
}

std::string explicitSrgbStoredSampleSpaceFromParsedIcc(const ParsedIcc& icc, const ColorFrameFormat& source) {
  if (hasGrayBandsForIdentity(source)) {
    const auto white = readXyzTag(icc, "wtpt").value_or(kD50Xyz);
    const auto curve = readToneCurve(icc, "rTRC");
    if (!curve) {
      throw std::logic_error("built-in default stored sample-space profile has no RGB transfer curve");
    }
    return "separable-gray:white=" + xyToken(white) + ";trc=" + curveToken(*curve);
  }
  return storedSampleSpaceFromParsedIcc(icc, source);
}

bool xyzClose(
  const std::array<std::int32_t, 3>& actual,
  const std::array<std::int32_t, 3>& expected,
  std::int32_t tolerance
) {
  for (std::size_t i = 0; i < actual.size(); ++i) {
    if (std::llabs(static_cast<std::int64_t>(actual[i]) - expected[i]) > tolerance) {
      return false;
    }
  }
  return true;
}

bool isRec709LikeRgbProfile(const ParsedIcc& icc) {
  const auto red = readXyzTag(icc, "rXYZ");
  const auto green = readXyzTag(icc, "gXYZ");
  const auto blue = readXyzTag(icc, "bXYZ");
  if (!icc.summary.isRgb || !red || !green || !blue) {
    return false;
  }
  constexpr std::int32_t tolerance = 512;
  return
    xyzClose(*red, { 28579, 14582, 913 }, tolerance) &&
    xyzClose(*green, { 25236, 46981, 6364 }, tolerance) &&
    xyzClose(*blue, { 9377, 3973, 46804 }, tolerance);
}

std::string chooseTargetProfile(
  const std::optional<ParsedIcc>& parsed,
  bool sourceProfilePresent,
  const TransformOptions& options
) {
  const std::string requestedProfile = options.destination.profile;
  if (!requestedProfile.empty()) {
    const std::string canonical = canonicalProfileToken(requestedProfile);
    if (!isKnownConduitProfile(canonical)) {
      throw std::invalid_argument("unsupported ColorAgent target profile");
    }
    return canonical;
  }
  if (!parsed) {
    return sourceProfilePresent
      ? std::string(kRec2020LinearProfile)
      : std::string(kSrgbLinearProfile);
  }
  if (parsed->summary.isGray || isRec709LikeRgbProfile(*parsed)) {
    return std::string(kSrgbLinearProfile);
  }
  return std::string(kRec2020LinearProfile);
}

DestinationSpec effectiveDestinationSpec(
  const std::string& profile,
  const TransformOptions& options
) {
  DestinationSpec destination = options.destination;
  destination.profile = profile;
  return destination;
}

std::string_view renderingIntentToken(RenderingIntent intent) {
  switch (intent) {
    case RenderingIntent::perceptual:
      return "perceptual";
    case RenderingIntent::relativeColorimetric:
      return "relative-colorimetric";
    case RenderingIntent::saturation:
      return "saturation";
    case RenderingIntent::absoluteColorimetric:
      return "absolute-colorimetric";
  }
  return "relative-colorimetric";
}

std::string_view transferEncodingToken(TransferEncoding encoding) {
  switch (encoding) {
    case TransferEncoding::linear:
      return "linear";
    case TransferEncoding::profileEncoded:
      return "profile-encoded";
  }
  return "linear";
}

std::string_view channelLayoutToken(ChannelLayout layout) {
  switch (layout) {
    case ChannelLayout::gray:
      return "gray";
    case ChannelLayout::rgb:
      return "rgb";
    case ChannelLayout::rgba:
      return "rgba";
    case ChannelLayout::xyz:
      return "xyz";
    case ChannelLayout::lab:
      return "lab";
    case ChannelLayout::cmyk:
      return "cmyk";
  }
  return "rgb";
}

std::string_view sampleStorageToken(SampleStorage storage) {
  switch (storage) {
    case SampleStorage::u8:
      return "u8";
    case SampleStorage::u16le:
      return "u16le";
    case SampleStorage::f32:
      return "f32";
    case SampleStorage::f64:
      return "f64";
  }
  return "u8";
}

std::string_view outputRepresentationToken(ColourExecutionOutputRepresentation representation) {
  switch (representation) {
    case ColourExecutionOutputRepresentation::rgba8Unorm:
      return "rgba8unorm";
    case ColourExecutionOutputRepresentation::rgba16Float:
      return "rgba16float";
    case ColourExecutionOutputRepresentation::rgba32Float:
      return "rgba32float";
  }
  return "rgba8unorm";
}

std::string_view layerContentRealizationToken(ColourExecutionLayerContentRealizationMode mode) {
  switch (mode) {
    case ColourExecutionLayerContentRealizationMode::coloragentFusedCallable:
      return "coloragent-fused-callable";
    case ColourExecutionLayerContentRealizationMode::backendManagedDestinationRender:
      return "backend-managed-destination-render";
  }
  return "coloragent-fused-callable";
}

ColourSampleReadoutResult colourSampleReadoutFailure(
  ColourSampleReadoutStatus status,
  std::string reason
) {
  ColourSampleReadoutResult result;
  result.status = status;
  result.reason = std::move(reason);
  return result;
}

std::optional<ParsedIcc> parseIcc(std::span<const std::uint8_t> bytes);

std::optional<std::vector<std::uint8_t>> profileBytesForToken(std::string_view token) {
  const std::string canonical = canonicalProfileToken(token);
  if (canonical == kSrgbProfile) {
    return srgbProfileIcc();
  }
  if (canonical == kSrgbLinearProfile) {
    return srgbLinearProfileIcc();
  }
  if (canonical == kAdobeRgbProfile) {
    return adobeRgbProfileIcc();
  }
  if (canonical == kAdobeRgbLinearProfile) {
    return adobeRgbLinearProfileIcc();
  }
  if (canonical == kDisplayP3Profile) {
    return displayP3ProfileIcc();
  }
  if (canonical == kDisplayP3LinearProfile) {
    return displayP3LinearProfileIcc();
  }
  if (canonical == kDciP3Profile) {
    return dciP3ProfileIcc();
  }
  if (canonical == kDciP3LinearProfile) {
    return dciP3LinearProfileIcc();
  }
  if (canonical == kRec2020LinearProfile) {
    return rec2020LinearProfileIcc();
  }
  if (canonical == kAces2065LinearProfile) {
    return aces2065LinearProfileIcc();
  }
  if (canonical == kAcesAp1LinearProfile) {
    return acesAp1LinearProfileIcc();
  }
  if (canonical == kRommLinearProfile) {
    return rommLinearProfileIcc();
  }
  if (canonical == kUsWebCoatedSwopProfile) {
    return usWebCoatedSwopProfileIcc();
  }
  return std::nullopt;
}

std::optional<ParsedIcc> parseSourceProfile(const SourceProfile& sourceProfile) {
  if (!sourceProfile.iccProfile.empty()) {
    return parseIcc(sourceProfile.iccProfile);
  }
  if (!sourceProfile.token.empty()) {
    const std::optional<std::vector<std::uint8_t>> profile = profileBytesForToken(sourceProfile.token);
    if (!profile) {
      return std::nullopt;
    }
    return parseIcc(*profile);
  }
  return std::nullopt;
}

bool finiteRgb(const RgbF64& sample) {
  return std::isfinite(sample.r) && std::isfinite(sample.g) && std::isfinite(sample.b);
}

bool normalizedRgb(const RgbF64& sample) {
  return sample.r >= 0.0 && sample.r <= 1.0 &&
    sample.g >= 0.0 && sample.g <= 1.0 &&
    sample.b >= 0.0 && sample.b <= 1.0;
}

bool namedProfileMaterialMatches(
  const NamedColorSpace& colorSpace,
  const ParsedIcc& material,
  std::string& reason
) {
  const auto expectedMaterial = profileBytesForToken(colorSpace.encoding.str());
  if (!expectedMaterial.has_value()) {
    reason = "named color space has no ColorAgent-resolved ICC material";
    return false;
  }
  const std::string expectedIdentity = iccIdentityForBytes(*expectedMaterial);
  if (expectedIdentity != material.parsed.identity) {
    reason = "profile material contradicts named color space resolved ICC material";
    return false;
  }
  if (colorSpace.exactIccEvidence.has_value() &&
      colorSpace.exactIccEvidence->str() != material.parsed.identity) {
    reason = "profile material contradicts named color space exact ICC evidence";
    return false;
  }
  return true;
}

bool colorSpaceMatchesIccMaterial(
  const ColorSpace& colorSpace,
  const ParsedIcc& material,
  std::string& reason
) {
  return std::visit([&](const auto& value) {
    using T = std::decay_t<decltype(value)>;
    if constexpr (std::is_same_v<T, NamedColorSpace>) {
      return namedProfileMaterialMatches(value, material, reason);
    } else if constexpr (std::is_same_v<T, IccColorSpace>) {
      if (value.profile.identity.str() != material.parsed.identity) {
        reason = "profile material contradicts ICC ColorSpace identity";
        return false;
      }
      return true;
    } else if constexpr (std::is_same_v<T, NclxColorSpace>) {
      reason = "NCLX color space requires explicit owner-resolved ICC material before sample readout";
      return false;
    }
  }, colorSpace);
}

std::string sourceIdentityInput(
  const SourceProfile& sourceProfile,
  const std::optional<ParsedIcc>& parsed
) {
  if (parsed) {
    return parsed->parsed.identity;
  }
  if (!sourceProfile.token.empty()) {
    return "unresolved-token:" + sourceProfile.token;
  }
  return "unparseable-profile";
}

std::string transformIdentityInput(
  const ColorTransformPlan& plan,
  const SourceProfile& sourceProfile,
  const std::optional<ParsedIcc>& parsed
) {
  std::ostringstream out;
  out
    << "coloragent-transform@1\n"
    << "source_profile=" << sourceIdentityInput(sourceProfile, parsed) << "\n"
    << "destination_profile=" << plan.destination.profile << "\n"
    << "destination_encoding=" << transferEncodingToken(plan.destination.transferEncoding) << "\n"
    << "destination_channels=" << channelLayoutToken(plan.destination.channelLayout) << "\n"
    << "destination_storage=" << sampleStorageToken(plan.destination.sampleStorage) << "\n"
    << "rendering_intent=" << renderingIntentToken(plan.renderingIntent) << "\n"
    << "black_point_compensation=" << (plan.blackPointCompensation ? "true" : "false") << "\n";
  return out.str();
}

std::optional<ParsedIcc> parseIcc(std::span<const std::uint8_t> bytes) {
  ocl::coloragent::ParseResult parsed = ocl::coloragent::parseProfile(bytes);
  if (!parsed.parsed()) {
    return std::nullopt;
  }

  ParsedIcc icc;
  icc.parsed = std::move(parsed);
  icc.inspection = ocl::coloragent::inspectParsedProfile(icc.parsed);
  icc.summary.profileClass = icc.inspection.profileClass;
  icc.summary.colorSpace = icc.inspection.colorSpace;
  icc.summary.pcs = icc.inspection.pcs;
  icc.summary.isGray = icc.inspection.isGray;
  icc.summary.isRgb = icc.inspection.isRgb;
  if (const auto white = readXyzTag(icc, "wtpt")) {
    icc.whitePoint = *white;
    icc.summary.hasWhitePoint = true;
    icc.summary.whitePointXyzD50 = xyzToDouble(*white);
  }
  if (icc.inspection.description) {
    icc.summary.description = *icc.inspection.description;
  }
  if (icc.summary.isRgb) {
    const auto red = readXyzTag(icc, "rXYZ");
    const auto green = readXyzTag(icc, "gXYZ");
    const auto blue = readXyzTag(icc, "bXYZ");
    if (red && green && blue) {
      icc.summary.hasRgbColorants = true;
      icc.summary.redXyzD50 = xyzToDouble(*red);
      icc.summary.greenXyzD50 = xyzToDouble(*green);
      icc.summary.blueXyzD50 = xyzToDouble(*blue);
    }
    summarizeSharedRgbTrc(icc);
  }
  icc.summary.neutralMapsToWhite = icc.summary.isRgb && neutralMapsToWhite(icc);
  icc.summary.matrixTrcTransformable =
    icc.parsed.status != ocl::coloragent::ProfileValidationStatus::unsupportedProfileModel &&
    icc.summary.pcs == "XYZ " &&
    ((icc.summary.isGray && readToneCurve(icc, "kTRC").has_value()) ||
     (icc.summary.isRgb &&
      rgbMatrixToPcsD50(icc).has_value() &&
      readToneCurve(icc, "rTRC").has_value() &&
      readToneCurve(icc, "gTRC").has_value() &&
      readToneCurve(icc, "bTRC").has_value()));
  return icc;
}

ExecutionResult unsupportedTransformProgramLowering(std::string reason) {
  ExecutionResult result;
  result.status = ExecutionStatus::unsupported;
  result.reason = std::move(reason);
  return result;
}

ExecutionResult invalidTransformProgramLowering(std::string reason) {
  ExecutionResult result;
  result.status = ExecutionStatus::invalidPolicy;
  result.reason = std::move(reason);
  return result;
}

bool matrixOffsetsAreZero(const TransformProgramOperation& operation) {
  return std::all_of(operation.matrixOffsets.begin(), operation.matrixOffsets.end(), [](double value) {
    return value == 0.0;
  });
}

std::array<ToneCurveInfo, 3> transformOperationCurves3(const TransformProgramOperation& operation) {
  return { operation.curves[0], operation.curves[1], operation.curves[2] };
}

std::optional<std::array<ToneCurveInfo, 3>> rgbProfileTransferCurves(std::string_view profile) {
  const std::optional<std::vector<std::uint8_t>> bytes = profileBytesForToken(profile);
  if (!bytes) {
    return std::nullopt;
  }
  const std::optional<ParsedIcc> parsed = parseIcc(*bytes);
  if (!parsed || !parsed->summary.isRgb) {
    return std::nullopt;
  }
  const auto red = readToneCurve(*parsed, "rTRC");
  const auto green = readToneCurve(*parsed, "gTRC");
  const auto blue = readToneCurve(*parsed, "bTRC");
  if (!red || !green || !blue) {
    return std::nullopt;
  }
  return std::array<ToneCurveInfo, 3>{
    toPublicToneCurve(*red),
    toPublicToneCurve(*green),
    toPublicToneCurve(*blue)
  };
}

ColorProgramOperation loweredColorOperation(
  ColorProgramOperationKind kind,
  std::string label,
  ColorProgramDomain inputDomain,
  ColorProgramDomain outputDomain
) {
  ColorProgramOperation operation;
  operation.kind = kind;
  operation.label = std::move(label);
  operation.inputDomain = inputDomain;
  operation.outputDomain = outputDomain;
  operation.inputValueKind = ColorProgramValueKind::colorTriplet;
  operation.outputValueKind = ColorProgramValueKind::colorTriplet;
  return operation;
}

struct LutRgbLoweringView {
  const TransformProgramOperation* inputCurves = nullptr;
  const TransformProgramOperation* clut = nullptr;
  const TransformProgramOperation* middleCurves = nullptr;
  const TransformProgramOperation* postClutMatrix = nullptr;
  const TransformProgramOperation* outputCurves = nullptr;
  const TransformProgramOperation* pcsToDestination = nullptr;
  const TransformProgramOperation* outputEncoding = nullptr;
};

bool operationStageMatches(
  const TransformProgramOperation& operation,
  ChannelLayout input,
  ChannelLayout output
) {
  return operation.inputChannelLayout == input && operation.outputChannelLayout == output;
}

ExecutionResult validateLutRgbLoweringView(
  const TransformProgram& program,
  LutRgbLoweringView& view
) {
  if (program.destination.channelLayout != ChannelLayout::rgb &&
      program.destination.channelLayout != ChannelLayout::rgba) {
    return unsupportedTransformProgramLowering(
      "ColorAgent RGB LUT TransformProgram lowering currently produces colour triplets for RGB/RGBA destination colour channels"
    );
  }
  if (program.operations.size() < 4 || program.operations.size() > 7) {
    return invalidTransformProgramLowering(
      "ColorAgent RGB LUT TransformProgram lowering received an unexpected operation count"
    );
  }

  std::size_t index = 0;
  view.inputCurves = &program.operations[index++];
  if (view.inputCurves->kind != TransformProgramOperationKind::inputTransferCurves ||
      view.inputCurves->stageRole != TransformProgramStageRole::iccAtoBInputCurves ||
      !operationStageMatches(*view.inputCurves, ChannelLayout::rgb, ChannelLayout::rgb)) {
    return invalidTransformProgramLowering(
      "ColorAgent RGB LUT TransformProgram lowering received incompatible input curve stage"
    );
  }

  if (index < program.operations.size() &&
      program.operations[index].kind == TransformProgramOperationKind::lutClut) {
    view.clut = &program.operations[index++];
    if (view.clut->stageRole != TransformProgramStageRole::iccAtoBClut ||
        !operationStageMatches(*view.clut, ChannelLayout::rgb, ChannelLayout::rgb)) {
      return invalidTransformProgramLowering(
        "ColorAgent RGB LUT TransformProgram lowering received incompatible CLUT stage contract"
      );
    }
    if (!matrixOffsetsAreZero(*view.clut)) {
      return unsupportedTransformProgramLowering(
        "ColorAgent RGB LUT CLUT input matrix lowering does not yet support affine matrix offsets"
      );
    }
    if (view.clut->clut.inputChannels != 3 ||
        view.clut->clut.outputChannels != 3 ||
        view.clut->clut.gridPoints.size() != 3 ||
        view.clut->clut.gridPoints[0] < 2 ||
        view.clut->clut.gridPoints[1] < 2 ||
        view.clut->clut.gridPoints[2] < 2) {
      return unsupportedTransformProgramLowering(
        "ColorAgent RGB LUT TransformProgram lowering supports only explicit 3-to-3 RGB CLUTs"
      );
    }
    const std::size_t expectedValues =
      static_cast<std::size_t>(view.clut->clut.gridPoints[0]) *
      view.clut->clut.gridPoints[1] *
      view.clut->clut.gridPoints[2] *
      view.clut->clut.outputChannels;
    if (view.clut->clut.values.size() != expectedValues) {
      return invalidTransformProgramLowering(
        "ColorAgent RGB LUT TransformProgram lowering received a CLUT value count that does not match its grid"
      );
    }
    if (view.clut->clut.interpolation != TransformProgramInterpolation::linear &&
        view.clut->clut.interpolation != TransformProgramInterpolation::tetrahedral) {
      return unsupportedTransformProgramLowering(
        "ColorAgent RGB LUT TransformProgram lowering received an unsupported CLUT interpolation policy"
      );
    }
  }

  if (index < program.operations.size() &&
      program.operations[index].kind == TransformProgramOperationKind::inputTransferCurves &&
      program.operations[index].stageRole == TransformProgramStageRole::iccAtoBMiddleCurves) {
    view.middleCurves = &program.operations[index++];
    if (!operationStageMatches(*view.middleCurves, ChannelLayout::rgb, ChannelLayout::rgb)) {
      return invalidTransformProgramLowering(
        "ColorAgent RGB LUT TransformProgram lowering received incompatible middle curve stage"
      );
    }
  }

  if (index < program.operations.size() &&
      program.operations[index].kind == TransformProgramOperationKind::sourceToPcsD50Matrix &&
      program.operations[index].stageRole == TransformProgramStageRole::iccAtoBMatrix) {
    view.postClutMatrix = &program.operations[index++];
    if (!operationStageMatches(*view.postClutMatrix, ChannelLayout::rgb, ChannelLayout::xyz)) {
      return invalidTransformProgramLowering(
        "ColorAgent RGB LUT TransformProgram lowering received incompatible post-CLUT matrix stage"
      );
    }
    if (!matrixOffsetsAreZero(*view.postClutMatrix)) {
      return unsupportedTransformProgramLowering(
        "ColorAgent RGB LUT post-CLUT matrix lowering does not yet support affine matrix offsets"
      );
    }
  }

  if ((view.middleCurves == nullptr) != (view.postClutMatrix == nullptr)) {
    return invalidTransformProgramLowering(
      "ColorAgent RGB LUT TransformProgram lowering requires middle curves and post-CLUT matrix to appear together"
    );
  }

  if (index >= program.operations.size()) {
    return invalidTransformProgramLowering(
      "ColorAgent RGB LUT TransformProgram lowering is missing output curve stage"
    );
  }
  view.outputCurves = &program.operations[index++];
  if (view.outputCurves->kind != TransformProgramOperationKind::inputTransferCurves ||
      view.outputCurves->stageRole != TransformProgramStageRole::iccAtoBOutputCurves ||
      !operationStageMatches(*view.outputCurves, ChannelLayout::xyz, ChannelLayout::xyz)) {
    return invalidTransformProgramLowering(
      "ColorAgent RGB LUT TransformProgram lowering received incompatible output curve stage"
    );
  }

  if (index >= program.operations.size()) {
    return invalidTransformProgramLowering(
      "ColorAgent RGB LUT TransformProgram lowering is missing PCS-to-destination matrix stage"
    );
  }
  view.pcsToDestination = &program.operations[index++];
  if (view.pcsToDestination->kind != TransformProgramOperationKind::pcsD50ToDestinationMatrix ||
      view.pcsToDestination->stageRole != TransformProgramStageRole::pcsD50ToDestinationMatrix ||
      !operationStageMatches(*view.pcsToDestination, ChannelLayout::xyz, ChannelLayout::rgb)) {
    return invalidTransformProgramLowering(
      "ColorAgent RGB LUT TransformProgram lowering received incompatible PCS-to-destination matrix stage"
    );
  }
  if (!matrixOffsetsAreZero(*view.pcsToDestination)) {
    return unsupportedTransformProgramLowering(
      "ColorAgent PCS-to-destination matrix lowering does not yet support affine matrix offsets"
    );
  }

  if (index >= program.operations.size()) {
    return invalidTransformProgramLowering(
      "ColorAgent RGB LUT TransformProgram lowering is missing output encoding stage"
    );
  }
  view.outputEncoding = &program.operations[index++];
  if (view.outputEncoding->kind != TransformProgramOperationKind::outputEncoding ||
      view.outputEncoding->stageRole != TransformProgramStageRole::outputEncoding ||
      view.outputEncoding->outputChannelLayout != program.destination.channelLayout ||
      view.outputEncoding->transferEncoding != program.destination.transferEncoding ||
      index != program.operations.size()) {
    return invalidTransformProgramLowering(
      "ColorAgent RGB LUT TransformProgram lowering received incompatible output encoding stage"
    );
  }
  return {};
}

ColorProgramInterpolation colorProgramInterpolation(TransformProgramInterpolation interpolation) {
  return interpolation == TransformProgramInterpolation::tetrahedral
    ? ColorProgramInterpolation::tetrahedral
    : ColorProgramInterpolation::linear;
}

void appendLoweredTransfer(
  ColorProgram& lowered,
  const TransformProgramOperation& operation,
  ColorProgramOperationKind kind,
  ColorProgramDomain inputDomain,
  ColorProgramDomain outputDomain,
  std::string semanticPhase
) {
  ColorProgramOperation curves = loweredColorOperation(
    kind,
    operation.label,
    inputDomain,
    outputDomain
  );
  curves.semanticPhase = std::move(semanticPhase);
  curves.transferCurves = transformOperationCurves3(operation);
  lowered.operations.push_back(std::move(curves));
}

void appendLoweredMatrix(
  ColorProgram& lowered,
  const TransformProgramOperation& operation,
  ColorProgramDomain inputDomain,
  ColorProgramDomain outputDomain,
  std::string semanticPhase
) {
  ColorProgramOperation matrix = loweredColorOperation(
    ColorProgramOperationKind::matrix3x3,
    operation.label,
    inputDomain,
    outputDomain
  );
  matrix.semanticPhase = std::move(semanticPhase);
  matrix.matrix = operation.matrix;
  lowered.operations.push_back(std::move(matrix));
}

void appendLoweredClut3d(
  ColorProgram& lowered,
  const TransformProgramOperation& operation,
  ColorProgramDomain inputDomain,
  ColorProgramDomain outputDomain
) {
  ColorProgramResource resource;
  resource.kind = ColorProgramResourceKind::f32Buffer;
  resource.label = operation.label.empty()
    ? "source-rgb-a2b-clut.clut3d"
    : operation.label + ".clut3d";
  resource.f32Values.reserve(operation.clut.values.size());
  for (double value : operation.clut.values) {
    resource.f32Values.push_back(static_cast<float>(value));
  }
  const std::uint32_t resourceIndex = static_cast<std::uint32_t>(lowered.resources.size());
  lowered.resources.push_back(std::move(resource));

  ColorProgramOperation clut = loweredColorOperation(
    ColorProgramOperationKind::clut3dTriplet,
    operation.label.empty() ? "source-rgb-a2b-clut" : operation.label,
    inputDomain,
    outputDomain
  );
  clut.semanticPhase = "source-lut-clut";
  clut.clut3d.gridPoints = {
    operation.clut.gridPoints[0],
    operation.clut.gridPoints[1],
    operation.clut.gridPoints[2]
  };
  clut.clut3d.interpolation = colorProgramInterpolation(operation.clut.interpolation);
  clut.resourceIndex = resourceIndex;
  lowered.operations.push_back(std::move(clut));
}

ExecutionResult lowerLutRgbTransformProgramToColorProgram(
  const TransformProgram& program,
  ColorProgram& output
) {
  LutRgbLoweringView view;
  const ExecutionResult validation = validateLutRgbLoweringView(program, view);
  if (!validation.ok()) {
    return validation;
  }

  ColorProgram lowered;
  lowered.label = program.identity.empty()
    ? "lowered-lut-rgb-transform-program"
    : "lowered-lut-rgb-transform-program:" + program.identity;
  lowered.inputDomain = ColorProgramDomain::resolvedEncodedRgb;
  lowered.outputDomain = program.destination.transferEncoding == TransferEncoding::profileEncoded
    ? ColorProgramDomain::resolvedEncodedRgb
    : ColorProgramDomain::resolvedLinearRgb;
  lowered.inputValueKind = ColorProgramValueKind::colorTriplet;
  lowered.outputValueKind = ColorProgramValueKind::colorTriplet;

  appendLoweredTransfer(
    lowered,
    *view.inputCurves,
    ColorProgramOperationKind::curveSetTriplet,
    ColorProgramDomain::resolvedEncodedRgb,
    ColorProgramDomain::profileNormalizedTriplet,
    "source-lut-input"
  );

  const ColorProgramDomain clutOutputDomain = ColorProgramDomain::profilePcsTriplet;
  if (view.clut) {
    appendLoweredMatrix(
      lowered,
      *view.clut,
      ColorProgramDomain::profileNormalizedTriplet,
      ColorProgramDomain::profileNormalizedTriplet,
      "source-lut-clut-input-matrix"
    );
    appendLoweredClut3d(
      lowered,
      *view.clut,
      ColorProgramDomain::profileNormalizedTriplet,
      clutOutputDomain
    );
  }

  if (view.middleCurves) {
    appendLoweredTransfer(
      lowered,
      *view.middleCurves,
      ColorProgramOperationKind::curveSetTriplet,
      ColorProgramDomain::profilePcsTriplet,
      ColorProgramDomain::profilePcsTriplet,
      "source-lut-middle"
    );
  }
  if (view.postClutMatrix) {
    appendLoweredMatrix(
      lowered,
      *view.postClutMatrix,
      ColorProgramDomain::profilePcsTriplet,
      ColorProgramDomain::profilePcsTriplet,
      "source-lut-post-clut-matrix"
    );
  }

  appendLoweredTransfer(
    lowered,
    *view.outputCurves,
    ColorProgramOperationKind::curveSetTriplet,
    view.clut
      ? ColorProgramDomain::profilePcsTriplet
      : ColorProgramDomain::profileNormalizedTriplet,
    ColorProgramDomain::d50LinearXyz,
    "source-lut-output"
  );
  appendLoweredMatrix(
    lowered,
    *view.pcsToDestination,
    ColorProgramDomain::d50LinearXyz,
    ColorProgramDomain::resolvedLinearRgb,
    "pcs-to-destination"
  );

  if (view.outputEncoding->transferEncoding == TransferEncoding::profileEncoded) {
    const std::optional<std::array<ToneCurveInfo, 3>> curves =
      rgbProfileTransferCurves(program.destination.profile);
    if (!curves) {
      return unsupportedTransformProgramLowering(
        "ColorAgent profile-encoded RGB LUT TransformProgram lowering requires RGB destination profile transfer curves"
      );
    }
    ColorProgramOperation encode = loweredColorOperation(
      ColorProgramOperationKind::transferEncodeTriplet,
      view.outputEncoding->label.empty() ? "destination-transfer-encode" : view.outputEncoding->label,
      ColorProgramDomain::resolvedLinearRgb,
      ColorProgramDomain::resolvedEncodedRgb
    );
    encode.semanticPhase = "destination-encoding";
    encode.transferCurves = *curves;
    lowered.operations.push_back(std::move(encode));
  } else if (view.outputEncoding->transferEncoding != TransferEncoding::linear) {
    return unsupportedTransformProgramLowering(
      "ColorAgent RGB LUT TransformProgram lowering received an unsupported destination transfer encoding"
    );
  }

  const ExecutionResult finalization = finalizeColorProgram(lowered);
  if (!finalization.ok()) {
    return finalization;
  }
  output = std::move(lowered);
  return {};
}

} // namespace

std::string canonicalProfileToken(std::string_view profile) {
  return std::string(profile);
}

ColorProfileId ColorProfileId::parse(std::string_view value) {
  try {
    ocl::digest::validatePrefixedBase58b12(value, "icc", "ICC profile");
  } catch (const std::invalid_argument& error) {
    throw std::invalid_argument(
      "ColorAgent ICC profile identity '" + std::string(value) + "' is invalid: " + error.what()
    );
  }
  return ColorProfileId(std::string(value));
}

NamedProfileId NamedProfileId::parse(std::string_view value) {
  const std::string canonical = canonicalProfileToken(value);
  if (canonical.empty() || canonical == "unknown" || canonical.starts_with("icc-")) {
    throw std::invalid_argument("ColorAgent named profile identifier is not a validated named profile");
  }
  if (!isKnownConduitProfile(canonical) &&
      canonical != kRec709LinearProfile &&
      canonical != kRommProfile) {
    throw std::invalid_argument("ColorAgent named profile identifier is not recognized");
  }
  return NamedProfileId(canonical);
}

IccSignature IccSignature::parse(std::string_view value) {
  if (value.size() != 4) {
    throw std::invalid_argument("ColorAgent ICC signature must be exactly four bytes");
  }
  return IccSignature(std::array<char, 4>{ value[0], value[1], value[2], value[3] });
}

std::string IccSignature::str() const {
  return std::string(value_.begin(), value_.end());
}

IccProfileClass iccProfileClassForSignature(const IccSignature& signature) {
  return iccProfileClassFromSignature(signature.str());
}

IccDataColourSpace iccDataColourSpaceForSignature(const IccSignature& signature) {
  return dataColourSpaceFromSignature(signature.str());
}

ProfileConnectionSpace profileConnectionSpaceForSignature(const IccSignature& signature) {
  return pcsFromSignature(signature.str());
}

IccColorSpace characterizeIccProfile(
  std::span<const std::uint8_t> encounteredBytes,
  const ProfileValidationPolicy& policy,
  const ProfileRegistry* registry
) {
  const ProfileValidationResult validated = validateAndNormalizeProfile(encounteredBytes, policy);
  if (!validated.valid()) {
    throw std::invalid_argument("ColorAgent ICC ColorSpace requires validated ICC bytes");
  }
  const ProfileInspection inspection = inspectProfile(validated.normalizedBytes, policy);
  std::optional<NamedProfileId> namedEquivalent;
  if (const std::optional<NamedProfileRecognition> recognized = recognizeProfile(inspection, registry)) {
    namedEquivalent = NamedProfileId::parse(recognized->token);
  }
  return IccColorSpace{
    iccProfileFactsFromInspection(inspection),
    std::move(namedEquivalent)
  };
}

NclxColorSpace characterizeNclx(NclxColor nclx) {
  const auto contains = [](std::uint16_t value, std::initializer_list<std::uint16_t> admitted) {
    return std::find(admitted.begin(), admitted.end(), value) != admitted.end();
  };
  if (!contains(nclx.colorPrimaries, { 1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 22 })) {
    throw std::invalid_argument("ColorAgent NCLX color space has reserved, unspecified, or unknown colour primaries");
  }
  if (!contains(nclx.transferCharacteristics, { 1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18 })) {
    throw std::invalid_argument("ColorAgent NCLX color space has reserved, unspecified, or unknown transfer characteristics");
  }
  if (!contains(nclx.matrixCoefficients, { 0, 1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14 })) {
    throw std::invalid_argument("ColorAgent NCLX color space has reserved, unspecified, or unknown matrix coefficients");
  }

  std::optional<NamedProfileId> namedEquivalent;
  if (nclx == kSrgbProfileNclx) {
    namedEquivalent = NamedProfileId::parse(kSrgbProfile);
  } else if (nclx == kSrgbLinearProfileNclx || nclx == kRec709LinearProfileNclx) {
    namedEquivalent = NamedProfileId::parse(kSrgbLinearProfile);
  } else if (nclx == kRec2020LinearProfileNclx) {
    namedEquivalent = NamedProfileId::parse(kRec2020LinearProfile);
  }
  return NclxColorSpace{ nclx, std::move(namedEquivalent) };
}

std::optional<ColorProfileId> canonicalColorProfileIdForNamedProfile(
  const NamedProfileId& profile
) {
  const auto bytes = profileBytesForToken(profile.str());
  if (!bytes) return std::nullopt;
  return characterizeIccProfile(*bytes).profile.identity;
}

std::optional<NamedProfileId> namedProfileForCanonicalIccIdentity(
  const ColorProfileId& identity
) {
  for (const std::string_view token : {
         kSrgbProfile, kSrgbLinearProfile, kAdobeRgbProfile,
         kAdobeRgbLinearProfile, kDisplayP3Profile, kDisplayP3LinearProfile,
         kDciP3Profile, kDciP3LinearProfile, kRec2020LinearProfile,
         kAces2065LinearProfile, kAcesAp1LinearProfile, kRommLinearProfile,
         kUsWebCoatedSwopProfile
       }) {
    const NamedProfileId named = NamedProfileId::parse(token);
    const auto canonical = canonicalColorProfileIdForNamedProfile(named);
    if (canonical && *canonical == identity) return named;
  }
  return std::nullopt;
}

TransferEncoding transferEncodingForNamedProfile(const NamedProfileId& profile) {
  const std::string& token = profile.str();
  if (token == kSrgbLinearProfile || token == kAdobeRgbLinearProfile ||
      token == kDisplayP3LinearProfile || token == kDciP3LinearProfile ||
      token == kRec2020LinearProfile || token == kRec709LinearProfile ||
      token == kAces2065LinearProfile || token == kAcesAp1LinearProfile ||
      token == kRommLinearProfile) {
    return TransferEncoding::linear;
  }
  return TransferEncoding::profileEncoded;
}

std::string canonicalStoredSampleSpace(
  const ColorFrameFormat& source,
  const SourceProfile& sourceProfile
) {
  const auto parsed = parseSourceProfile(sourceProfile);
  if (!parsed) {
    throw std::invalid_argument("source profile was not parseable or resolvable");
  }
  if (!sourceProfile.iccProfile.empty()) {
    return storedSampleSpaceFromParsedIcc(*parsed, source);
  }
  return sourceProfile.token == kSrgbProfile
    ? explicitSrgbStoredSampleSpaceFromParsedIcc(*parsed, source)
    : storedSampleSpaceFromParsedIcc(*parsed, source);
}

std::vector<std::uint8_t> rec709LinearProfileIcc() {
  return srgbLinearProfileIcc();
}

std::array<double, 3> transformLinearRgbToLinearSrgb(
  std::string_view sourceProfile,
  double red,
  double green,
  double blue
) {
  const std::string canonical = canonicalProfileToken(sourceProfile);
  if (canonical == kSrgbLinearProfile) {
    return { red, green, blue };
  }
  if (canonical == kRec2020LinearProfile) {
    return {
      1.6604910021084338 * red - 0.5876411387885492 * green - 0.0728498633198846 * blue,
      -0.1245504745215907 * red + 1.1328998971259596 * green - 0.0083494226043691 * blue,
      -0.0181507633549048 * red - 0.1005788980080069 * green + 1.1187296613629114 * blue
    };
  }
  throw std::invalid_argument("unsupported ColorAgent linear RGB source profile");
}

std::uint8_t encodeLinearSrgbToU8(double value) {
  const double clamped = std::clamp(value, 0.0, 1.0);
  const double encoded = clamped <= 0.0031308
    ? clamped * 12.92
    : 1.055 * std::pow(clamped, 1.0 / 2.4) - 0.055;
  return static_cast<std::uint8_t>(
    std::clamp(std::floor(encoded * 255.0 + 0.5), 0.0, 255.0)
  );
}

ColorTransformPlan compileColorTransform(
  const ColorFrameFormat& source,
  const SourceProfile& sourceProfile,
  const TransformOptions& options
) {
  const bool sourceHasRgb = hasRgbBands(source.bands);
  const bool sourceHasGray = hasBand(source.bands, "L") && !sourceHasRgb;
  const std::optional<ParsedIcc> parsed = parseSourceProfile(sourceProfile);
  const std::string targetProfile = chooseTargetProfile(parsed, true, options);

  ColorTransformPlan plan(colorSpaceForProfile(targetProfile));
  plan.profile = targetProfile;
  plan.destination = effectiveDestinationSpec(targetProfile, options);
  plan.renderingIntent = options.renderingIntent;
  plan.blackPointCompensation = options.blackPointCompensation;
  plan.identityInput = transformIdentityInput(plan, sourceProfile, parsed);

  if (options.renderingIntent != RenderingIntent::relativeColorimetric ||
      options.blackPointCompensation) {
    plan.transformRequired = true;
    plan.reason = "ColorAgent matrix-shaper TransformProgram currently supports only relative-colorimetric intent with black-point compensation disabled";
    return plan;
  }

  if (!parsed) {
    plan.transformRequired = true;
    plan.reason = "source profile was not parseable as an ICC display profile";
    return plan;
  }

  plan.sourceProfileRecognized =
    (sourceHasGray && (parsed->summary.isGray || parsed->summary.isRgb)) ||
    (sourceHasRgb && parsed->summary.isRgb);
  plan.transformRequired = true;
  if (plan.sourceProfileRecognized) {
    plan.transformProgram = buildTransformProgram(*parsed, plan, sourceIdentityInput(sourceProfile, parsed));
    plan.transformAvailable = static_cast<bool>(plan.transformProgram);
    plan.reason = plan.transformAvailable
      ? "source profile compiled to ColorAgent TransformProgram"
      : "source profile is not a supported matrix/TRC display profile";
    return plan;
  }

  plan.reason = "source profile color space does not match source bands";
  return plan;
}

std::string colorSpaceIdentity(
  const ColorSpace& colorSpace
) {
  const auto bytes = encodeColorSpaceCbor(colorSpace);
  return ocl::digest::blake3PrefixedBase58b12("ccz", bytes);
}

namespace {

ColourExecutionPlan colourExecutionFailure(
  ColourExecutionPlanStatus status,
  std::string reason
) {
  ColourExecutionPlan plan;
  plan.status = status;
  plan.reason = std::move(reason);
  return plan;
}

std::optional<ColourExecutionDomainBinding> findDomainBinding(
  const ColourExecutionPlanningRequest& request,
  ColorProgramDomain domain,
  ColorProgramValueKind valueKind
) {
  const auto found = std::find_if(
    request.domainBindings.begin(),
    request.domainBindings.end(),
    [&](const ColourExecutionDomainBinding& binding) {
      return binding.domain == domain && binding.valueKind == valueKind;
    }
  );
  if (found == request.domainBindings.end()) return std::nullopt;
  return *found;
}

struct ResolvedPlanningProfileMaterial {
  std::vector<std::uint8_t> bytes;
  std::string identity;
  ParsedIcc parsed;
};

bool iccMaterialMatchesColorSpace(
  const ParsedIcc& parsed,
  const ColorSpace& colorSpace,
  std::string& reason
) {
  return std::visit([&](const auto& value) {
    using T = std::decay_t<decltype(value)>;
    if constexpr (std::is_same_v<T, NamedColorSpace>) {
      return namedProfileMaterialMatches(value, parsed, reason);
    } else if constexpr (std::is_same_v<T, IccColorSpace>) {
      if (value.profile.identity.str() != parsed.parsed.identity) {
        reason = "supplied ICC material contradicts ICC ColorSpace identity";
        return false;
      }
      return true;
    } else if constexpr (std::is_same_v<T, NclxColorSpace>) {
      return true;
    }
  }, colorSpace);
}

std::optional<std::vector<std::uint8_t>> resolvableProfileMaterialFor(
  const ColorSpace& colorSpace
) {
  return std::visit([](const auto& value) -> std::optional<std::vector<std::uint8_t>> {
    using T = std::decay_t<decltype(value)>;
    if constexpr (std::is_same_v<T, NamedColorSpace>) {
      return profileBytesForToken(value.encoding.str());
    } else if constexpr (std::is_same_v<T, IccColorSpace>) {
      return std::nullopt;
    } else if constexpr (std::is_same_v<T, NclxColorSpace>) {
      if (!value.namedEquivalent.has_value()) return std::nullopt;
      return profileBytesForToken(value.namedEquivalent->str());
    }
  }, colorSpace);
}

std::optional<ResolvedPlanningProfileMaterial> resolvePlanningProfileMaterial(
  const ColorSpace& colorSpace,
  std::span<const std::uint8_t> suppliedMaterial,
  ColourExecutionPlanStatus failureStatus,
  std::string_view label,
  ColourExecutionPlanStatus& status,
  std::string& reason
) {
  status = ColourExecutionPlanStatus::ok;
  reason.clear();

  std::vector<std::uint8_t> material;
  if (!suppliedMaterial.empty()) {
    material.assign(suppliedMaterial.begin(), suppliedMaterial.end());
  } else if (const auto resolved = resolvableProfileMaterialFor(colorSpace)) {
    material = *resolved;
  } else {
    status = failureStatus;
    reason = std::string(label) + " color space has no ColorAgent-resolvable ICC profile material";
    return std::nullopt;
  }

  const std::optional<ParsedIcc> parsed = parseIcc(material);
  if (!parsed.has_value()) {
    status = failureStatus;
    reason = std::string(label) + " profile material is not a validated ICC profile";
    return std::nullopt;
  }

  if (!iccMaterialMatchesColorSpace(*parsed, colorSpace, reason)) {
    status = failureStatus;
    return std::nullopt;
  }

  ResolvedPlanningProfileMaterial out;
  out.bytes = parsed->parsed.normalizedBytes;
  out.identity = parsed->parsed.identity;
  out.parsed = *parsed;
  return out;
}

void completeBindingIdentity(ColorSpaceBinding& binding) {
  if (binding.colorSpace.has_value() && binding.identity.empty()) {
    binding.identity = colorSpaceIdentity(*binding.colorSpace);
  }
  if (!binding.profileMaterial.empty() && binding.profileMaterialIdentity.empty()) {
    if (const std::optional<ParsedIcc> parsed = parseIcc(binding.profileMaterial)) {
      binding.profileMaterialIdentity = parsed->parsed.identity;
      binding.profileMaterial = parsed->parsed.normalizedBytes;
    }
  }
}

void completeDomainBindingIdentity(ColourExecutionDomainBinding& binding) {
  if (binding.colorSpace.has_value() && binding.colorSpaceIdentity.empty()) {
    binding.colorSpaceIdentity = colorSpaceIdentity(*binding.colorSpace);
  }
  if (!binding.profileMaterial.empty() && binding.profileMaterialIdentity.empty()) {
    if (const std::optional<ParsedIcc> parsed = parseIcc(binding.profileMaterial)) {
      binding.profileMaterialIdentity = parsed->parsed.identity;
      binding.profileMaterial = parsed->parsed.normalizedBytes;
    }
  }
}

ColourExecutionTransformArtifact compilePlanningTransformArtifact(
  const ColorSpaceBinding& source,
  const ResolvedPlanningProfileMaterial& sourceMaterial,
  const ColorSpaceBinding& destination,
  const ResolvedPlanningProfileMaterial& destinationMaterial,
  ColourExecutionOutputRepresentation representation,
  RenderingIntent intent,
  bool blackPointCompensation,
  const CallableColorFragmentTargetContract& callableTarget,
  ColourExecutionPlanStatus& status,
  std::string& reason
) {
  ColourExecutionTransformArtifact artifact;
  artifact.source = source;
  artifact.destination = destination;
  status = ColourExecutionPlanStatus::ok;
  reason.clear();

  if (intent != RenderingIntent::relativeColorimetric || blackPointCompensation) {
    status = ColourExecutionPlanStatus::transformUnavailable;
    reason = "ColorAgent exact-material planning transforms currently support only relative-colorimetric intent with black-point compensation disabled";
    return artifact;
  }

  const auto sourceMatrix = rgbMatrixToPcsD50(sourceMaterial.parsed);
  const auto redCurve = readToneCurve(sourceMaterial.parsed, "rTRC");
  const auto greenCurve = readToneCurve(sourceMaterial.parsed, "gTRC");
  const auto blueCurve = readToneCurve(sourceMaterial.parsed, "bTRC");
  const auto destinationMatrix = pcsD50ToTargetMatrix(destinationMaterial.parsed);
  if (!sourceMaterial.parsed.summary.isRgb || sourceMaterial.parsed.summary.pcs != "XYZ " ||
      !sourceMatrix || !redCurve || !greenCurve || !blueCurve || !destinationMatrix) {
    status = ColourExecutionPlanStatus::transformUnavailable;
    reason = "ColorAgent exact-material planning transform requires RGB matrix/TRC ICC source and destination material";
    return artifact;
  }

  std::optional<std::array<ToneCurveInfo, 3>> destinationCurves;
  if (representation == ColourExecutionOutputRepresentation::rgba8Unorm) {
    const auto destinationRedCurve = readToneCurve(destinationMaterial.parsed, "rTRC");
    const auto destinationGreenCurve = readToneCurve(destinationMaterial.parsed, "gTRC");
    const auto destinationBlueCurve = readToneCurve(destinationMaterial.parsed, "bTRC");
    if (!destinationRedCurve || !destinationGreenCurve || !destinationBlueCurve) {
      status = ColourExecutionPlanStatus::transformUnavailable;
      reason = "ColorAgent profile-encoded exact-material planning transform requires RGB destination TRC material";
      return artifact;
    }
    destinationCurves = std::array<ToneCurveInfo, 3>{
      toPublicToneCurve(*destinationRedCurve),
      toPublicToneCurve(*destinationGreenCurve),
      toPublicToneCurve(*destinationBlueCurve)
    };
  }

  TransformProgram transformProgram;
  transformProgram.kind = TransformProgramKind::matrixShaperRgb;
  transformProgram.sourceProfileIdentity = sourceMaterial.identity;
  transformProgram.destination.profile = destinationMaterial.identity;
  transformProgram.destination.transferEncoding =
    representation == ColourExecutionOutputRepresentation::rgba8Unorm
      ? TransferEncoding::profileEncoded
      : TransferEncoding::linear;
  transformProgram.destination.channelLayout = ChannelLayout::rgba;
  transformProgram.destination.sampleStorage =
    representation == ColourExecutionOutputRepresentation::rgba8Unorm
      ? SampleStorage::u8
      : SampleStorage::f32;
  transformProgram.renderingIntent = intent;
  transformProgram.blackPointCompensation = blackPointCompensation;

  TransformProgramOperation inputCurves;
  inputCurves.kind = TransformProgramOperationKind::inputTransferCurves;
  inputCurves.stageRole = TransformProgramStageRole::sourceTransferCurves;
  inputCurves.label = "source-profile-transfer-decode";
  setStageContract(inputCurves, ChannelLayout::rgb, ChannelLayout::rgb);
  inputCurves.curves = curves4(std::array<ToneCurveInfo, 3>{
    toPublicToneCurve(*redCurve),
    toPublicToneCurve(*greenCurve),
    toPublicToneCurve(*blueCurve)
  });
  transformProgram.operations.push_back(std::move(inputCurves));

  TransformProgramOperation sourceToPcs;
  sourceToPcs.kind = TransformProgramOperationKind::sourceToPcsD50Matrix;
  sourceToPcs.stageRole = TransformProgramStageRole::sourceToPcsD50Matrix;
  sourceToPcs.label = "source-rgb-to-pcs-d50-xyz";
  setStageContract(sourceToPcs, ChannelLayout::rgb, ChannelLayout::xyz);
  sourceToPcs.matrix = toPublicMatrix(*sourceMatrix);
  transformProgram.operations.push_back(std::move(sourceToPcs));

  TransformProgramOperation pcsToDestination;
  pcsToDestination.kind = TransformProgramOperationKind::pcsD50ToDestinationMatrix;
  pcsToDestination.stageRole = TransformProgramStageRole::pcsD50ToDestinationMatrix;
  pcsToDestination.label = "pcs-d50-xyz-to-destination-rgb";
  setStageContract(pcsToDestination, ChannelLayout::xyz, ChannelLayout::rgb);
  pcsToDestination.matrix = toPublicMatrix(*destinationMatrix);
  transformProgram.operations.push_back(std::move(pcsToDestination));

  TransformProgramOperation outputEncoding;
  outputEncoding.kind = TransformProgramOperationKind::outputEncoding;
  outputEncoding.stageRole = TransformProgramStageRole::outputEncoding;
  outputEncoding.label = "destination-profile-transfer-encode";
  setStageContract(outputEncoding, ChannelLayout::rgba, ChannelLayout::rgba);
  outputEncoding.transferEncoding = transformProgram.destination.transferEncoding;
  outputEncoding.transferFunction =
    transformProgram.destination.transferEncoding == TransferEncoding::profileEncoded
      ? "profile-trc"
      : "linear";
  if (destinationCurves.has_value()) {
    outputEncoding.curves = curves4(*destinationCurves);
  }
  transformProgram.operations.push_back(std::move(outputEncoding));

  std::ostringstream serialized;
  serialized.imbue(std::locale::classic());
  serialized
    << "coloragent-transform-program@0\n"
    << "source_profile=" << sourceMaterial.identity << "\n"
    << "destination_profile=" << destinationMaterial.identity << "\n"
    << "destination_encoding=" << transferEncodingToken(transformProgram.destination.transferEncoding) << "\n"
    << "destination_channels=" << channelLayoutToken(transformProgram.destination.channelLayout) << "\n"
    << "destination_storage=" << sampleStorageToken(transformProgram.destination.sampleStorage) << "\n"
    << "rendering_intent=" << renderingIntentToken(transformProgram.renderingIntent) << "\n"
    << "black_point_compensation=" << (transformProgram.blackPointCompensation ? "true" : "false") << "\n"
    << "program_kind=matrix-shaper-rgb\n"
    << "op0=input-transfer-curves:rgb:rTRC=" << curveToken(*redCurve)
    << ";gTRC=" << curveToken(*greenCurve)
    << ";bTRC=" << curveToken(*blueCurve) << "\n"
    << "op1=source-to-pcs-d50-matrix:" << serializedMatrix(toPublicMatrix(*sourceMatrix)) << "\n"
    << "op2=pcs-d50-to-destination-matrix:" << serializedMatrix(toPublicMatrix(*destinationMatrix)) << "\n"
    << "op3=output-encoding:transfer=" << transferEncodingToken(transformProgram.destination.transferEncoding)
    << ";function=" << transformProgram.operations.back().transferFunction
    << ";channels=" << channelLayoutToken(transformProgram.destination.channelLayout)
    << ";storage=" << sampleStorageToken(transformProgram.destination.sampleStorage);
  if (destinationCurves.has_value()) {
    serialized
      << ";rTRC=" << curveToken(*readToneCurve(destinationMaterial.parsed, "rTRC"))
      << ";gTRC=" << curveToken(*readToneCurve(destinationMaterial.parsed, "gTRC"))
      << ";bTRC=" << curveToken(*readToneCurve(destinationMaterial.parsed, "bTRC"));
  }
  serialized << "\n";

  transformProgram.serialized = serialized.str();
  transformProgram.identity = ocl::digest::blake3PrefixedBase58b12("tpg", bytesOf(transformProgram.serialized));

  ColorProgram program;
  const ExecutionResult lowering = lowerTransformProgramToColorProgram(transformProgram, program);
  if (!lowering.ok()) {
    status = ColourExecutionPlanStatus::transformUnavailable;
    reason = lowering.reason.empty()
      ? "ColorAgent planning transform lowering failed"
      : lowering.reason;
    return artifact;
  }

  const CallableTargetArtifactGenerationResult callable =
    compileCallableTargetArtifact(program, callableTarget, transformProgram.identity);
  if (!callable.ok()) {
    status = ColourExecutionPlanStatus::callableArtifactUnavailable;
    reason = !callable.processorCompilation.ok()
      ? callable.processorCompilation.reason
      : callable.fragmentGeneration.reason;
    if (reason.empty()) reason = "ColorAgent planning transform callable artifact compilation failed";
    return artifact;
  }

  artifact.transformProgramIdentity = transformProgram.identity;
  artifact.transformProgram = std::make_shared<const TransformProgram>(std::move(transformProgram));
  artifact.callableArtifactIdentity = callable.artifact.identity;
  artifact.callableArtifact = callable.artifact;
  return artifact;
}

std::string colourExecutionPlanIdentityInput(
  const ColourExecutionPlan& plan,
  const ColourExecutionPlanningRequest& request
) {
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << "opencolorlab.coloragent.colour-execution-plan.v0"
      << "\nsource=" << plan.source.identity
      << "\nsource_material=" << plan.source.profileMaterialIdentity
      << "\nlayer_content=" << plan.layerContent.identity
      << "\nlayer_content_material=" << plan.layerContent.profileMaterialIdentity
      << "\nphysical_display=" << plan.physicalDisplay.identity
      << "\nphysical_display_material=" << plan.physicalDisplay.profileMaterialIdentity
      << "\nexecution_domain=" << static_cast<std::uint32_t>(plan.executionDomain.domain)
      << "\nexecution_colorSpace=" << plan.executionDomain.colorSpaceIdentity
      << "\nexecution_material=" << plan.executionDomain.profileMaterialIdentity
      << "\ncore_program=" << plan.coreProgramIdentity
      << "\ncore_callable=" << plan.coreCallableArtifactIdentity
      << "\nsource_transform=" << plan.sourceToExecution.transformProgramIdentity
      << "\nsource_transform_callable=" << plan.sourceToExecution.callableArtifactIdentity
      << "\nbackend=" << request.backendCapabilities.backendIdentity
      << "\noutput_representation=" << outputRepresentationToken(request.outputRepresentation)
      << "\nrendering_intent=" << renderingIntentToken(request.renderingIntent)
      << "\nblack_point_compensation=" << (request.blackPointCompensation ? "true" : "false");
  for (const auto& candidate : plan.terminalCandidates) {
    out << "\nterminal_candidate=" << candidate.identity;
  }
  return out.str();
}

std::string terminalCandidateIdentityInput(
  const ColourExecutionTerminalCandidate& candidate,
  const ColourExecutionPlanningRequest& request
) {
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << "opencolorlab.coloragent.terminal-candidate.v0"
      << "\nrealization=" << layerContentRealizationToken(candidate.realization)
      << "\ninput=" << candidate.input.identity
      << "\ninput_material=" << candidate.input.profileMaterialIdentity
      << "\nlayer_content=" << candidate.layerContent.identity
      << "\nlayer_content_material=" << candidate.layerContent.profileMaterialIdentity
      << "\nphysical_display=" << candidate.physicalDisplay.identity
      << "\nphysical_display_material=" << candidate.physicalDisplay.profileMaterialIdentity
      << "\ntransform=" << candidate.transform.transformProgramIdentity
      << "\ncallable=" << candidate.transform.callableArtifactIdentity
      << "\nbackend=" << request.backendCapabilities.backendIdentity
      << "\noutput_representation=" << outputRepresentationToken(request.outputRepresentation)
      << "\nrendering_intent=" << renderingIntentToken(request.renderingIntent)
      << "\nblack_point_compensation=" << (request.blackPointCompensation ? "true" : "false");
  return out.str();
}

ColourExecutionRepresentationRequirements representationRequirementsFor(
  const ColourExecutionPlanningRequest& request
) {
  ColourExecutionRepresentationRequirements requirements;
  requirements.outputRepresentation = request.outputRepresentation;
  requirements.sampleStorage =
    request.outputRepresentation == ColourExecutionOutputRepresentation::rgba8Unorm
      ? SampleStorage::u8
      : SampleStorage::f32;
  requirements.channelLayout = ChannelLayout::rgba;
  requirements.transferEncoding =
    request.outputRepresentation == ColourExecutionOutputRepresentation::rgba8Unorm
      ? TransferEncoding::profileEncoded
      : TransferEncoding::linear;
  return requirements;
}

void finalizeTerminalCandidateIdentity(
  ColourExecutionTerminalCandidate& candidate,
  const ColourExecutionPlanningRequest& request
) {
  candidate.identityInput = terminalCandidateIdentityInput(candidate, request);
  candidate.identity = ocl::digest::blake3PrefixedBase58b12("cxc", bytesOf(candidate.identityInput));
}

} // namespace

ColourExecutionPlan planColourExecution(const ColourExecutionPlanningRequest& request) {
  if (!request.sourceColorSpace.has_value()) {
    return colourExecutionFailure(
      ColourExecutionPlanStatus::missingSourceColorSpace,
      "ColorAgent colour execution planning requires a typed source ColorSpace"
    );
  }
  if (!request.layerContentColorSpace.has_value()) {
    return colourExecutionFailure(
      ColourExecutionPlanStatus::missingDestinationColorSpace,
      "ColorAgent colour execution planning requires a typed layer-content ColorSpace"
    );
  }
  if (!request.physicalDisplayColorSpace.has_value()) {
    return colourExecutionFailure(
      ColourExecutionPlanStatus::missingDestinationColorSpace,
      "ColorAgent colour execution planning requires a typed physical-display ColorSpace"
    );
  }
  if (std::find(
        request.backendCapabilities.outputRepresentations.begin(),
        request.backendCapabilities.outputRepresentations.end(),
        request.outputRepresentation
      ) == request.backendCapabilities.outputRepresentations.end()) {
    return colourExecutionFailure(
      ColourExecutionPlanStatus::unsupportedBackendCapabilities,
      "ColorAgent backend capabilities do not support the requested output representation"
    );
  }
  if (!request.backendCapabilities.supportsCallableFragments ||
      !request.backendCapabilities.supportsF32Triplets) {
    return colourExecutionFailure(
      ColourExecutionPlanStatus::unsupportedBackendCapabilities,
      "ColorAgent colour execution planning requires callable f32 triplet backend capability"
    );
  }
  if (!request.coreProgram.resources.empty() &&
      !request.backendCapabilities.supportsSymbolicF32Resources) {
    return colourExecutionFailure(
      ColourExecutionPlanStatus::unsupportedBackendCapabilities,
      "ColorAgent backend capabilities do not support symbolic f32 resources required by the core program"
    );
  }
  if (request.coreProgram.identity.empty()) {
    return colourExecutionFailure(
      ColourExecutionPlanStatus::invalidColorProgram,
      "ColorAgent colour execution planning requires a finalized core ColorProgram identity"
    );
  }

  ColourExecutionPlan plan;
  plan.source.colorSpace = request.sourceColorSpace;
  plan.source.provenance = request.sourceProvenance;
  plan.layerContent.colorSpace = request.layerContentColorSpace;
  plan.layerContent.provenance = request.layerContentProvenance;
  plan.physicalDisplay.colorSpace = request.physicalDisplayColorSpace;
  plan.physicalDisplay.provenance = request.physicalDisplayProvenance;
  completeBindingIdentity(plan.source);
  completeBindingIdentity(plan.layerContent);
  completeBindingIdentity(plan.physicalDisplay);

  ColourExecutionPlanStatus materialStatus = ColourExecutionPlanStatus::ok;
  std::string materialReason;
  const auto sourceMaterial = resolvePlanningProfileMaterial(
    *request.sourceColorSpace,
    request.sourceProfileMaterial,
    ColourExecutionPlanStatus::unsupportedSourceColorSpace,
    "source",
    materialStatus,
    materialReason
  );
  if (!sourceMaterial.has_value()) return colourExecutionFailure(materialStatus, materialReason);
  plan.source.profileMaterial = sourceMaterial->bytes;
  plan.source.profileMaterialIdentity = sourceMaterial->identity;

  const auto layerContentMaterial = resolvePlanningProfileMaterial(
    *request.layerContentColorSpace,
    request.layerContentProfileMaterial,
    ColourExecutionPlanStatus::unsupportedDestinationColorSpace,
    "layer-content",
    materialStatus,
    materialReason
  );
  if (!layerContentMaterial.has_value()) return colourExecutionFailure(materialStatus, materialReason);
  plan.layerContent.profileMaterial = layerContentMaterial->bytes;
  plan.layerContent.profileMaterialIdentity = layerContentMaterial->identity;

  const auto physicalDisplayMaterial = resolvePlanningProfileMaterial(
    *request.physicalDisplayColorSpace,
    request.physicalDisplayProfileMaterial,
    ColourExecutionPlanStatus::unsupportedDestinationColorSpace,
    "physical-display",
    materialStatus,
    materialReason
  );
  if (!physicalDisplayMaterial.has_value()) return colourExecutionFailure(materialStatus, materialReason);
  plan.physicalDisplay.profileMaterial = physicalDisplayMaterial->bytes;
  plan.physicalDisplay.profileMaterialIdentity = physicalDisplayMaterial->identity;

  auto executionBinding = findDomainBinding(
    request,
    request.coreProgram.inputDomain,
    request.coreProgram.inputValueKind
  );
  if (!executionBinding.has_value() || !executionBinding->colorSpace.has_value()) {
    return colourExecutionFailure(
      ColourExecutionPlanStatus::unsupportedSourceColorSpace,
      "ColorAgent colour execution planning requires a typed ColorSpace binding for the core program input domain"
    );
  }
  completeDomainBindingIdentity(*executionBinding);
  plan.executionDomain = *executionBinding;
  const auto executionMaterial = resolvePlanningProfileMaterial(
    *plan.executionDomain.colorSpace,
    plan.executionDomain.profileMaterial,
    ColourExecutionPlanStatus::unsupportedSourceColorSpace,
    "execution domain",
    materialStatus,
    materialReason
  );
  if (!executionMaterial.has_value()) return colourExecutionFailure(materialStatus, materialReason);
  plan.executionDomain.profileMaterial = executionMaterial->bytes;
  plan.executionDomain.profileMaterialIdentity = executionMaterial->identity;

  const CallableTargetArtifactGenerationResult coreCallable =
    compileCallableTargetArtifact(
      request.coreProgram,
      request.backendCapabilities.callableTarget,
      request.coreProgram.identity
    );
  if (!coreCallable.ok()) {
    std::string reason = !coreCallable.processorCompilation.ok()
      ? coreCallable.processorCompilation.reason
      : coreCallable.fragmentGeneration.reason;
    if (reason.empty()) reason = "ColorAgent core callable artifact compilation failed";
    return colourExecutionFailure(ColourExecutionPlanStatus::callableArtifactUnavailable, reason);
  }
  plan.coreProgramIdentity = request.coreProgram.identity;
  plan.coreCallableArtifactIdentity = coreCallable.artifact.identity;
  plan.coreCallableArtifact = coreCallable.artifact;

  ColourExecutionPlanStatus transformStatus = ColourExecutionPlanStatus::ok;
  std::string transformReason;
  ColorSpaceBinding executionColorSpace;
  executionColorSpace.colorSpace = plan.executionDomain.colorSpace;
  executionColorSpace.identity = plan.executionDomain.colorSpaceIdentity;
  executionColorSpace.provenance = plan.executionDomain.provenance;
  executionColorSpace.profileMaterial = plan.executionDomain.profileMaterial;
  executionColorSpace.profileMaterialIdentity = plan.executionDomain.profileMaterialIdentity;

  plan.sourceToExecution = compilePlanningTransformArtifact(
    plan.source,
    *sourceMaterial,
    executionColorSpace,
    *executionMaterial,
    ColourExecutionOutputRepresentation::rgba32Float,
    request.renderingIntent,
    request.blackPointCompensation,
    request.backendCapabilities.callableTarget,
    transformStatus,
    transformReason
  );
  if (transformStatus != ColourExecutionPlanStatus::ok) {
    return colourExecutionFailure(transformStatus, transformReason);
  }

  plan.layerContentProfileMaterial = layerContentMaterial->bytes;
  plan.layerContentProfileMaterialIdentity = layerContentMaterial->identity;
  plan.physicalDisplayProfileMaterial = physicalDisplayMaterial->bytes;
  plan.physicalDisplayProfileMaterialIdentity = physicalDisplayMaterial->identity;
  plan.numericRequirements.precision = ExecutionPrecision::fast;
  plan.numericRequirements.conformance = ExecutionConformance::bounded;
  plan.numericRequirements.sampleStorage = SampleStorage::f32;
  plan.numericRequirements.channelLayout = ChannelLayout::rgb;
  plan.numericRequirements.transferEncoding = TransferEncoding::linear;
  plan.fusionConstraints = {
    ColourExecutionFusionConstraint::mayFusePointwise,
    ColourExecutionFusionConstraint::requiresSourceTransform,
    ColourExecutionFusionConstraint::noImplicitDomainSubstitution
  };

  ColourExecutionTerminalCandidate fused;
  fused.realization = ColourExecutionLayerContentRealizationMode::coloragentFusedCallable;
  fused.input = executionColorSpace;
  fused.layerContent = plan.layerContent;
  fused.physicalDisplay = plan.physicalDisplay;
  fused.representationRequirements = representationRequirementsFor(request);
  fused.fusionConstraints = {
    ColourExecutionFusionConstraint::mayFusePointwise,
    ColourExecutionFusionConstraint::requiresTerminalTransform,
    ColourExecutionFusionConstraint::noImplicitDomainSubstitution
  };
  fused.backendCapabilityRequirements = {
    "coloragent.callable-fragment",
    "coloragent.f32-triplets"
  };
  fused.transform = compilePlanningTransformArtifact(
    executionColorSpace,
    *executionMaterial,
    plan.layerContent,
    *layerContentMaterial,
    request.outputRepresentation,
    request.renderingIntent,
    request.blackPointCompensation,
    request.backendCapabilities.callableTarget,
    transformStatus,
    transformReason
  );
  if (transformStatus != ColourExecutionPlanStatus::ok) {
    return colourExecutionFailure(transformStatus, transformReason);
  }
  finalizeTerminalCandidateIdentity(fused, request);
  plan.terminalCandidates.push_back(std::move(fused));

  if (request.backendCapabilities.supportsBackendManagedLayerContentRealization) {
    ColourExecutionTerminalCandidate managed;
    managed.realization = ColourExecutionLayerContentRealizationMode::backendManagedDestinationRender;
    managed.input = executionColorSpace;
    managed.layerContent = plan.layerContent;
    managed.physicalDisplay = plan.physicalDisplay;
    managed.representationRequirements = representationRequirementsFor(request);
    managed.fusionConstraints = {
      ColourExecutionFusionConstraint::backendManagedTerminalTransform,
      ColourExecutionFusionConstraint::noImplicitDomainSubstitution
    };
    managed.backendCapabilityRequirements = {
      "coloragent.backend-managed-destination-render"
    };
    managed.transform.source = executionColorSpace;
    managed.transform.destination = plan.layerContent;
    finalizeTerminalCandidateIdentity(managed, request);
    plan.terminalCandidates.push_back(std::move(managed));
  }

  plan.identityInput = colourExecutionPlanIdentityInput(plan, request);
  plan.identity = ocl::digest::blake3PrefixedBase58b12("cxp", bytesOf(plan.identityInput));
  return plan;
}

namespace {

std::atomic<std::uint64_t> gReadoutPreparationBuildCount{ 0 };
std::atomic<std::uint64_t> gReadoutPreparedReadCount{ 0 };
std::atomic<std::uint64_t> gReadoutIccParseCount{ 0 };
std::atomic<std::uint64_t> gReadoutProfileMaterialByteCopyCount{ 0 };
std::atomic<std::uint64_t> gReadoutResidentByteCount{ 0 };
std::atomic<std::uint64_t> gReadoutResidentHighWaterByteCount{ 0 };
std::atomic<std::uint64_t> gReadoutReleaseCount{ 0 };

void updateReadoutResidentHighWater(std::uint64_t current) {
  std::uint64_t observed = gReadoutResidentHighWaterByteCount.load(std::memory_order_relaxed);
  while (current > observed &&
         !gReadoutResidentHighWaterByteCount.compare_exchange_weak(
           observed,
           current,
           std::memory_order_relaxed,
           std::memory_order_relaxed
         )) {
  }
}

void addReadoutResidentBytes(std::uint64_t bytes) {
  const std::uint64_t current =
    gReadoutResidentByteCount.fetch_add(bytes, std::memory_order_relaxed) + bytes;
  updateReadoutResidentHighWater(current);
}

void releaseReadoutResidentBytes(std::uint64_t bytes) {
  gReadoutResidentByteCount.fetch_sub(bytes, std::memory_order_relaxed);
  gReadoutReleaseCount.fetch_add(1, std::memory_order_relaxed);
}

double evaluateReadoutToneCurve(double value, const ToneCurve& curve) {
  switch (curve.kind) {
    case ToneCurve::Kind::identity:
      return value;
    case ToneCurve::Kind::gamma:
      return std::pow(value, curve.gamma);
    case ToneCurve::Kind::table:
      if (curve.table.size() < 2) {
        return value;
      }
      {
        const double scaled = value * static_cast<double>(curve.table.size() - 1);
        const auto left = static_cast<std::size_t>(std::floor(scaled));
        const std::size_t right = std::min(left + 1, curve.table.size() - 1);
        const double mix = scaled - static_cast<double>(left);
        return curve.table[left] * (1.0 - mix) + curve.table[right] * mix;
      }
    case ToneCurve::Kind::parametric:
      break;
  }

  const double g = curve.parameters[0];
  const double a = curve.parameters[1];
  const double b = curve.parameters[2];
  const double c = curve.parameters[3];
  const double d = curve.parameters[4];
  const double e = curve.parameters[5];
  const double f = curve.parameters[6];
  switch (curve.functionType) {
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

struct PreparedRgbToD50XyzEvaluator {
  std::optional<TransformMatrix3> matrix;
  std::array<ToneCurve, 3> curves{};
  std::optional<detail::RgbA2B> a2b;

  [[nodiscard]] bool valid() const {
    return matrix.has_value() || a2b.has_value();
  }

  [[nodiscard]] std::uint64_t residentBytes() const {
    std::uint64_t bytes = sizeof(PreparedRgbToD50XyzEvaluator);
    if (a2b.has_value()) {
      if (a2b->clut.has_value()) {
        bytes += a2b->clut->gridPoints.size() * sizeof(std::uint32_t);
        bytes += a2b->clut->values.size() * sizeof(double);
      }
      for (const ToneCurveInfo& curve : a2b->inputCurves) {
        bytes += curve.table.size() * sizeof(double);
      }
      if (a2b->middleCurves.has_value()) {
        for (const ToneCurveInfo& curve : *a2b->middleCurves) {
          bytes += curve.table.size() * sizeof(double);
        }
      }
      for (const ToneCurveInfo& curve : a2b->outputCurves) {
        bytes += curve.table.size() * sizeof(double);
      }
    } else {
      for (const ToneCurve& curve : curves) {
        bytes += curve.table.size() * sizeof(double);
      }
    }
    return bytes;
  }

  [[nodiscard]] IccProfileStatus evaluate(RgbF64 sample, D50LinearXyz& output) const {
    if (matrix.has_value()) {
      const std::array<double, 3> linear{
        evaluateReadoutToneCurve(sample.r, curves[0]),
        evaluateReadoutToneCurve(sample.g, curves[1]),
        evaluateReadoutToneCurve(sample.b, curves[2])
      };
      output = {
        (*matrix)[0] * linear[0] + (*matrix)[1] * linear[1] + (*matrix)[2] * linear[2],
        (*matrix)[3] * linear[0] + (*matrix)[4] * linear[1] + (*matrix)[5] * linear[2],
        (*matrix)[6] * linear[0] + (*matrix)[7] * linear[1] + (*matrix)[8] * linear[2]
      };
      return {};
    }
    if (a2b.has_value()) {
      const std::array<double, 3> xyz =
        detail::evaluateRgbA2B(*a2b, { sample.r, sample.g, sample.b });
      output = { xyz[0], xyz[1], xyz[2] };
      return {};
    }
    return { IccProfileStatusCode::writerFailure };
  }
};

std::optional<PreparedRgbToD50XyzEvaluator> buildReadoutEvaluator(const ParsedIcc& icc) {
  if (!icc.summary.isRgb) {
    return std::nullopt;
  }

  if (const auto matrix = rgbMatrixToPcsD50(icc)) {
    const auto redCurve = readToneCurve(icc, "rTRC");
    const auto greenCurve = readToneCurve(icc, "gTRC");
    const auto blueCurve = readToneCurve(icc, "bTRC");
    if (redCurve && greenCurve && blueCurve) {
      PreparedRgbToD50XyzEvaluator evaluator;
      evaluator.matrix = *matrix;
      evaluator.curves = { *redCurve, *greenCurve, *blueCurve };
      return evaluator;
    }
  }

  if (const TagRef* tag = sourceToPcsLutTagForIntent(icc, RenderingIntent::relativeColorimetric)) {
    if (std::optional<detail::RgbA2B> a2b = detail::parseRgbA2B(tagBytes(icc, *tag))) {
      PreparedRgbToD50XyzEvaluator evaluator;
      evaluator.a2b = std::move(*a2b);
      return evaluator;
    }
  }

  return std::nullopt;
}

struct PreparedReadoutMaterial {
  std::string colorSpaceIdentity;
  std::string profileMaterialIdentity;
  std::string bindingRole;
  std::string provenance;
  std::string bindingIdentity;
  std::string bindingIdentityInput;
  ParsedIcc icc;
  PreparedRgbToD50XyzEvaluator evaluator;
};

std::string readoutBindingIdentityInput(
  std::string_view colorSpaceIdentity,
  std::string_view materialIdentity,
  std::string_view role,
  std::string_view provenance
) {
  std::ostringstream out;
  out
    << "coloragent-readout-binding@1\n"
    << "colorSpace=" << colorSpaceIdentity << "\n"
    << "material=" << materialIdentity << "\n"
    << "role=" << role << "\n"
    << "provenance=" << provenance << "\n";
  return out.str();
}

void finalizeReadoutBindingIdentity(PreparedReadoutMaterial& material) {
  material.bindingIdentityInput = readoutBindingIdentityInput(
    material.colorSpaceIdentity,
    material.profileMaterialIdentity,
    material.bindingRole,
    material.provenance
  );
  material.bindingIdentity =
    ocl::digest::blake3PrefixedBase58b12("csb", bytesOf(material.bindingIdentityInput));
}

std::optional<PreparedReadoutMaterial> prepareReadoutMaterial(
  const ColorSpace& colorSpace,
  std::span<const std::uint8_t> profileMaterial,
  std::string role,
  std::string provenance,
  std::string_view label,
  bool requireRgbEvaluator,
  std::string& failureReason
) {
  if (profileMaterial.empty()) {
    failureReason = std::string(label) + " profile material is required";
    return std::nullopt;
  }
  if (profileMaterial.size() > kColourSampleReadoutMaxProfileMaterialBytes) {
    failureReason = std::string(label) + " profile material exceeds ColorAgent prepared readout input bound";
    return std::nullopt;
  }
  gReadoutIccParseCount.fetch_add(1, std::memory_order_relaxed);
  std::optional<ParsedIcc> parsed = parseIcc(profileMaterial);
  if (!parsed.has_value()) {
    failureReason = std::string(label) + " profile material is not a validated ICC profile";
    return std::nullopt;
  }
  gReadoutProfileMaterialByteCopyCount.fetch_add(
    parsed->parsed.normalizedBytes.size(),
    std::memory_order_relaxed
  );
  std::string reason;
  if (!colorSpaceMatchesIccMaterial(colorSpace, *parsed, reason)) {
    failureReason = reason;
    return std::nullopt;
  }

  PreparedReadoutMaterial material;
  material.colorSpaceIdentity = colorSpaceIdentity(colorSpace);
  material.profileMaterialIdentity = parsed->parsed.identity;
  material.bindingRole = std::move(role);
  material.provenance = std::move(provenance);
  material.icc = std::move(*parsed);
  if (requireRgbEvaluator) {
    const auto evaluator = buildReadoutEvaluator(material.icc);
    if (!evaluator.has_value()) {
      failureReason = std::string(label) + " profile cannot evaluate RGB samples to D50 XYZ";
      return std::nullopt;
    }
    material.evaluator = *evaluator;
  }
  finalizeReadoutBindingIdentity(material);
  return material;
}

std::shared_ptr<const TransformProgram> compileReadoutProofProgram(
  std::span<const std::uint8_t> layerContentProfileMaterial,
  RenderingIntent renderingIntent,
  bool blackPointCompensation,
  std::string& reason
) {
  ColorFrameFormat sourceFormat;
  sourceFormat.width = 1;
  sourceFormat.height = 1;
  sourceFormat.bitDepth = 64;
  sourceFormat.sampleStorage = SampleStorage::f64;
  sourceFormat.bands = { "R", "G", "B" };

  SourceProfile sourceProfile;
  sourceProfile.iccProfile = layerContentProfileMaterial;

  TransformOptions options;
  options.destination.profile = std::string(kUsWebCoatedSwopProfile);
  options.destination.transferEncoding = TransferEncoding::profileEncoded;
  options.destination.channelLayout = ChannelLayout::cmyk;
  options.destination.sampleStorage = SampleStorage::u16le;
  options.renderingIntent = renderingIntent;
  options.blackPointCompensation = blackPointCompensation;

  const ColorTransformPlan plan = compileColorTransform(sourceFormat, sourceProfile, options);
  if (!plan.transformProgram) {
    reason = plan.reason.empty()
      ? "ColorAgent proof CMYK transform is unavailable for the supplied layer-content material"
      : plan.reason;
    return {};
  }
  return plan.transformProgram;
}

std::optional<CmykF64> proofCmykFromPreparedProgram(
  const RgbF64& sample,
  const TransformProgram& program,
  std::string& reason
) {
  std::array<double, 3> source{ sample.r, sample.g, sample.b };
  BufferView sourceView;
  sourceView.data = source.data();
  sourceView.byteLength = source.size() * sizeof(double);
  sourceView.pixelStride = source.size() * sizeof(double);
  sourceView.rowStride = sourceView.pixelStride;
  sourceView.width = 1;
  sourceView.height = 1;
  sourceView.format.width = 1;
  sourceView.format.height = 1;
  sourceView.format.bitDepth = 64;
  sourceView.format.sampleStorage = SampleStorage::f64;
  sourceView.format.channelLayout = ChannelLayout::rgb;

  std::array<std::uint8_t, 8> out{};
  BufferView destination;
  destination.data = out.data();
  destination.byteLength = out.size();
  destination.pixelStride = out.size();
  destination.rowStride = destination.pixelStride;
  destination.width = 1;
  destination.height = 1;
  destination.format.width = 1;
  destination.format.height = 1;
  destination.format.bitDepth = 16;
  destination.format.sampleStorage = SampleStorage::u16le;
  destination.format.channelLayout = ChannelLayout::cmyk;

  const ExecutionResult execution = executeTransformProgram(program, sourceView, destination);
  if (!execution.ok()) {
    reason = execution.reason.empty()
      ? "ColorAgent proof CMYK transform execution failed"
      : execution.reason;
    return std::nullopt;
  }
  const auto readU16 = [&](std::size_t channel) {
    const std::size_t offset = channel * 2;
    const auto value =
      static_cast<std::uint16_t>(out[offset]) |
      static_cast<std::uint16_t>(static_cast<std::uint16_t>(out[offset + 1]) << 8);
    return static_cast<double>(value) / 65535.0;
  };
  return CmykF64{ readU16(0), readU16(1), readU16(2), readU16(3) };
}

} // namespace

struct PreparedColourSampleReadoutState {
  ~PreparedColourSampleReadoutState() {
    releaseReadoutResidentBytes(residentBytes);
  }

  std::string identity;
  std::string identityInput;
  PreparedReadoutMaterial layer;
  bool proofRequested = false;
  ColourSampleProofStatus proofStatus = ColourSampleProofStatus::notRequested;
  std::string proofReason;
  std::string proofBindingIdentity;
  std::string proofProfileMaterialIdentity;
  std::string proofProvenance;
  RenderingIntent proofRenderingIntent = RenderingIntent::relativeColorimetric;
  bool proofBlackPointCompensation = false;
  std::shared_ptr<const TransformProgram> proofProgram;
  TransferEncoding sampleEncoding = TransferEncoding::profileEncoded;
  std::string sampleRange = "normalized-0-1";
  std::uint32_t requestedOutputMask =
    static_cast<std::uint32_t>(ColourSampleRequestedOutput::pcsXyzD50) |
    static_cast<std::uint32_t>(ColourSampleRequestedOutput::pcsLabD50);
  std::uint64_t residentBytes = sizeof(PreparedColourSampleReadoutState);
};

namespace {

std::uint64_t residentBytesForReadoutState(const PreparedColourSampleReadoutState& state) {
  std::uint64_t bytes = sizeof(PreparedColourSampleReadoutState);
  bytes += state.identity.capacity() + state.identityInput.capacity();
  bytes += state.layer.colorSpaceIdentity.capacity();
  bytes += state.layer.profileMaterialIdentity.capacity();
  bytes += state.layer.bindingRole.capacity();
  bytes += state.layer.provenance.capacity();
  bytes += state.layer.bindingIdentity.capacity();
  bytes += state.layer.bindingIdentityInput.capacity();
  bytes += state.layer.icc.parsed.normalizedBytes.size();
  bytes += state.layer.evaluator.residentBytes();
  bytes += state.proofReason.capacity();
  bytes += state.proofBindingIdentity.capacity();
  bytes += state.proofProfileMaterialIdentity.capacity();
  bytes += state.proofProvenance.capacity();
  if (state.proofProgram) {
    bytes += sizeof(TransformProgram);
    bytes += state.proofProgram->serialized.size();
    bytes += state.proofProgram->operations.size() * sizeof(TransformProgramOperation);
  }
  return bytes;
}

std::string readoutIdentityInput(const PreparedColourSampleReadoutState& state) {
  std::ostringstream out;
  out
    << "coloragent-prepared-readout@1\n"
    << "layer_binding=" << state.layer.bindingIdentity << "\n"
    << "sample_encoding=" << transferEncodingToken(state.sampleEncoding) << "\n"
    << "sample_representation=rgb-f64\n"
    << "sample_range=" << state.sampleRange << "\n"
    << "proof_requested=" << (state.proofRequested ? "true" : "false") << "\n"
    << "proof_binding=" << (state.proofBindingIdentity.empty() ? "none" : state.proofBindingIdentity) << "\n"
    << "proof_intent=" << renderingIntentToken(state.proofRenderingIntent) << "\n"
    << "proof_bpc=" << (state.proofBlackPointCompensation ? "true" : "false") << "\n"
    << "requested_outputs=" << state.requestedOutputMask << "\n";
  return out.str();
}

void finalizeReadoutIdentity(PreparedColourSampleReadoutState& state) {
  state.identityInput = readoutIdentityInput(state);
  state.identity = ocl::digest::blake3PrefixedBase58b12("csr", bytesOf(state.identityInput));
}

PreparedColourSampleReadoutPreparationResult readoutPreparationFailure(
  ColourSampleReadoutStatus status,
  std::string reason
) {
  PreparedColourSampleReadoutPreparationResult result;
  result.status = status;
  result.reason = std::move(reason);
  return result;
}

} // namespace

PreparedColourSampleReadoutPreparationResult prepareColourSampleReadout(
  const ColourSampleReadoutRequest& request
) {
  if (!request.layerContentColorSpace.has_value()) {
    return readoutPreparationFailure(
      ColourSampleReadoutStatus::missingLayerContentColorSpace,
      "ColorAgent colour sample readout requires layer-content ColorSpace"
    );
  }
  if (request.layerContentProfileMaterial.empty()) {
    return readoutPreparationFailure(
      ColourSampleReadoutStatus::missingLayerContentProfileMaterial,
      "ColorAgent colour sample readout requires exact layer-content profile material"
    );
  }
  if (request.sampleEncoding != TransferEncoding::profileEncoded) {
    return readoutPreparationFailure(
      ColourSampleReadoutStatus::unsupportedLayerContentProfile,
      "ColorAgent colour sample readout currently requires publication-native profile-encoded RGB samples"
    );
  }

  gReadoutPreparationBuildCount.fetch_add(1, std::memory_order_relaxed);

  std::string materialFailureReason;
  std::optional<PreparedReadoutMaterial> layer = prepareReadoutMaterial(
    *request.layerContentColorSpace,
    request.layerContentProfileMaterial,
    "layer-content",
    request.layerContentProvenance,
    "layer-content",
    true,
    materialFailureReason
  );
  if (!layer.has_value()) {
    return readoutPreparationFailure(
      ColourSampleReadoutStatus::unsupportedLayerContentProfile,
      materialFailureReason
    );
  }

  auto state = std::make_shared<PreparedColourSampleReadoutState>();
  state->layer = std::move(*layer);

  if (request.proofCmyk.has_value()) {
    const ColourSampleProofRequest& proof = *request.proofCmyk;
    state->proofRequested = true;
    state->proofStatus = ColourSampleProofStatus::proofUnavailable;
    state->proofProvenance = proof.provenance;
    state->proofRenderingIntent = proof.renderingIntent;
    state->proofBlackPointCompensation = proof.blackPointCompensation;
    state->requestedOutputMask |= static_cast<std::uint32_t>(ColourSampleRequestedOutput::proofCmyk);
    if (!proof.colorSpace.has_value() || proof.profileMaterial.empty()) {
      state->proofStatus = ColourSampleProofStatus::unsupportedProofProfile;
      state->proofReason =
        "ColorAgent proof CMYK readout requires explicit proof color space and profile material";
    } else {
      std::string proofFailureReason;
      std::optional<PreparedReadoutMaterial> proofMaterial = prepareReadoutMaterial(
        *proof.colorSpace,
        proof.profileMaterial,
        "proof-cmyk",
        proof.provenance,
        "proof",
        false,
        proofFailureReason
      );
      if (!proofMaterial.has_value()) {
        state->proofStatus = ColourSampleProofStatus::unsupportedProofProfile;
        state->proofReason = proofFailureReason;
      } else {
        state->proofBindingIdentity = proofMaterial->bindingIdentity;
        state->proofProfileMaterialIdentity = proofMaterial->profileMaterialIdentity;
        if (proofMaterial->icc.summary.colorSpace != "CMYK" ||
            proofMaterial->icc.summary.pcs != "Lab ") {
          state->proofStatus = ColourSampleProofStatus::unsupportedProofProfile;
          state->proofReason =
            "ColorAgent proof CMYK readout requires explicit CMYK ICC material with Lab PCS";
        } else {
          const std::string swopIdentity = iccIdentityForBytes(usWebCoatedSwopProfileIcc());
          if (proofMaterial->profileMaterialIdentity != swopIdentity) {
            state->proofStatus = ColourSampleProofStatus::proofUnavailable;
            state->proofReason =
              "ColorAgent proof CMYK readout currently supports only the bounded SWOP proof profile";
          } else {
            std::string proofReason;
            state->proofProgram = compileReadoutProofProgram(
              state->layer.icc.parsed.normalizedBytes,
              proof.renderingIntent,
              proof.blackPointCompensation,
              proofReason
            );
            if (state->proofProgram) {
              state->proofStatus = ColourSampleProofStatus::ok;
            } else {
              state->proofStatus = ColourSampleProofStatus::proofUnavailable;
              state->proofReason = proofReason;
            }
          }
        }
      }
    }
  }

  finalizeReadoutIdentity(*state);
  state->residentBytes = residentBytesForReadoutState(*state);
  addReadoutResidentBytes(state->residentBytes);

  PreparedColourSampleReadoutPreparationResult result;
  result.readout = PreparedColourSampleReadout(std::move(state));
  return result;
}

const std::string& PreparedColourSampleReadout::identity() const noexcept {
  static const std::string empty;
  return state_ ? state_->identity : empty;
}

const std::string& PreparedColourSampleReadout::identityInput() const noexcept {
  static const std::string empty;
  return state_ ? state_->identityInput : empty;
}

const std::string& PreparedColourSampleReadout::layerContentColorSpaceIdentity() const noexcept {
  static const std::string empty;
  return state_ ? state_->layer.colorSpaceIdentity : empty;
}

const std::string& PreparedColourSampleReadout::layerContentProfileMaterialIdentity() const noexcept {
  static const std::string empty;
  return state_ ? state_->layer.profileMaterialIdentity : empty;
}

const std::string& PreparedColourSampleReadout::layerContentBindingIdentity() const noexcept {
  static const std::string empty;
  return state_ ? state_->layer.bindingIdentity : empty;
}

const std::string& PreparedColourSampleReadout::layerContentProvenance() const noexcept {
  static const std::string empty;
  return state_ ? state_->layer.provenance : empty;
}

const std::string& PreparedColourSampleReadout::proofCmykBindingIdentity() const noexcept {
  static const std::string empty;
  return state_ ? state_->proofBindingIdentity : empty;
}

TransferEncoding PreparedColourSampleReadout::sampleEncoding() const noexcept {
  return state_ ? state_->sampleEncoding : TransferEncoding::profileEncoded;
}

const std::string& PreparedColourSampleReadout::sampleRange() const noexcept {
  static const std::string empty;
  return state_ ? state_->sampleRange : empty;
}

std::uint32_t PreparedColourSampleReadout::requestedOutputMask() const noexcept {
  return state_ ? state_->requestedOutputMask : 0;
}

bool PreparedColourSampleReadout::threadSafeReadOnly() const noexcept {
  return true;
}

ColourSampleReadoutResult readColourSample(
  const PreparedColourSampleReadout& readout,
  RgbF64 sample
) {
  if (!readout.state_) {
    return colourSampleReadoutFailure(
      ColourSampleReadoutStatus::missingLayerContentProfileMaterial,
      "ColorAgent prepared colour sample readout handle is empty"
    );
  }
  if (!finiteRgb(sample) || !normalizedRgb(sample)) {
    return colourSampleReadoutFailure(
      ColourSampleReadoutStatus::invalidSample,
      "ColorAgent colour sample readout requires finite normalized RGB sample values"
    );
  }

  gReadoutPreparedReadCount.fetch_add(1, std::memory_order_relaxed);

  const PreparedColourSampleReadoutState& state = *readout.state_;
  D50LinearXyz xyz{};
  const IccProfileStatus xyzStatus = state.layer.evaluator.evaluate(sample, xyz);
  if (!xyzStatus.ok()) {
    return colourSampleReadoutFailure(
      ColourSampleReadoutStatus::unsupportedLayerContentProfile,
      std::string("ColorAgent layer-content profile cannot evaluate RGB samples to D50 XYZ: ") +
        iccProfileStatusMessage(xyzStatus.code)
    );
  }

  ColourSampleReadoutResult result;
  result.sample = sample;
  result.pcsXyz = xyz;
  result.pcsLab = d50XyzToLab(xyz);
  result.layerContentColorSpaceIdentity = state.layer.colorSpaceIdentity;
  result.layerContentProfileMaterialIdentity = state.layer.profileMaterialIdentity;
  result.layerContentProvenance = state.layer.provenance;

  if (state.proofRequested) {
    result.proofStatus = state.proofStatus;
    result.proofReason = state.proofReason;
    result.proofProfileMaterialIdentity = state.proofProfileMaterialIdentity;
    result.proofProvenance = state.proofProvenance;
    result.proofRenderingIntent = state.proofRenderingIntent;
    result.proofBlackPointCompensation = state.proofBlackPointCompensation;
    if (state.proofStatus == ColourSampleProofStatus::ok && state.proofProgram) {
      std::string proofReason;
      const std::optional<CmykF64> proofValues =
        proofCmykFromPreparedProgram(sample, *state.proofProgram, proofReason);
      if (proofValues.has_value()) {
        result.proofCmyk = *proofValues;
      } else {
        result.proofStatus = ColourSampleProofStatus::proofUnavailable;
        result.proofReason = proofReason;
      }
    }
  }

  return result;
}

PreparedColourSampleReadoutDiagnostics colourSampleReadoutDiagnostics() {
  PreparedColourSampleReadoutDiagnostics diagnostics;
  diagnostics.preparationBuildCount = gReadoutPreparationBuildCount.load(std::memory_order_relaxed);
  diagnostics.preparedReadCount = gReadoutPreparedReadCount.load(std::memory_order_relaxed);
  diagnostics.iccParseCount = gReadoutIccParseCount.load(std::memory_order_relaxed);
  diagnostics.profileMaterialByteCopyCount =
    gReadoutProfileMaterialByteCopyCount.load(std::memory_order_relaxed);
  diagnostics.residentByteCount = gReadoutResidentByteCount.load(std::memory_order_relaxed);
  diagnostics.residentHighWaterByteCount =
    gReadoutResidentHighWaterByteCount.load(std::memory_order_relaxed);
  diagnostics.releaseCount = gReadoutReleaseCount.load(std::memory_order_relaxed);
  return diagnostics;
}

void resetColourSampleReadoutDiagnosticsForTests() {
  gReadoutPreparationBuildCount.store(0, std::memory_order_relaxed);
  gReadoutPreparedReadCount.store(0, std::memory_order_relaxed);
  gReadoutIccParseCount.store(0, std::memory_order_relaxed);
  gReadoutProfileMaterialByteCopyCount.store(0, std::memory_order_relaxed);
  gReadoutResidentByteCount.store(0, std::memory_order_relaxed);
  gReadoutResidentHighWaterByteCount.store(0, std::memory_order_relaxed);
  gReadoutReleaseCount.store(0, std::memory_order_relaxed);
}

ExecutionResult lowerTransformProgramToColorProgram(
  const TransformProgram& program,
  ColorProgram& output
) {
  if (program.kind == TransformProgramKind::lutRgb) {
    return lowerLutRgbTransformProgramToColorProgram(program, output);
  }
  if (program.kind == TransformProgramKind::lutPcsToDevice) {
    return unsupportedTransformProgramLowering(
      "ColorAgent TransformProgram lowering does not yet support PCS-to-device LUT programs; generalized typed value support is required for non-triplet device output"
    );
  }
  if (program.kind != TransformProgramKind::matrixShaperRgb) {
    return unsupportedTransformProgramLowering(
      "ColorAgent TransformProgram lowering currently supports matrix-shaper RGB and 3-to-3 RGB LUT programs"
    );
  }
  if (program.destination.channelLayout != ChannelLayout::rgb &&
      program.destination.channelLayout != ChannelLayout::rgba) {
    return unsupportedTransformProgramLowering(
      "ColorAgent TransformProgram lowering currently produces colour triplets for RGB/RGBA destination colour channels"
    );
  }
  if (program.operations.size() != 4) {
    return invalidTransformProgramLowering(
      "ColorAgent matrix-shaper TransformProgram lowering expects transfer, source matrix, destination matrix and output encoding operations"
    );
  }
  const TransformProgramOperation& inputCurves = program.operations[0];
  const TransformProgramOperation& sourceToPcs = program.operations[1];
  const TransformProgramOperation& pcsToDestination = program.operations[2];
  const TransformProgramOperation& outputEncoding = program.operations[3];
  if (inputCurves.kind != TransformProgramOperationKind::inputTransferCurves ||
      sourceToPcs.kind != TransformProgramOperationKind::sourceToPcsD50Matrix ||
      pcsToDestination.kind != TransformProgramOperationKind::pcsD50ToDestinationMatrix ||
      outputEncoding.kind != TransformProgramOperationKind::outputEncoding) {
    return invalidTransformProgramLowering(
      "ColorAgent matrix-shaper TransformProgram lowering received an unexpected operation topology"
    );
  }
  if (inputCurves.inputChannelLayout != ChannelLayout::rgb ||
      inputCurves.outputChannelLayout != ChannelLayout::rgb ||
      sourceToPcs.inputChannelLayout != ChannelLayout::rgb ||
      sourceToPcs.outputChannelLayout != ChannelLayout::xyz ||
      pcsToDestination.inputChannelLayout != ChannelLayout::xyz ||
      pcsToDestination.outputChannelLayout != ChannelLayout::rgb) {
    return invalidTransformProgramLowering(
      "ColorAgent matrix-shaper TransformProgram lowering received incompatible stage contracts"
    );
  }
  if (!matrixOffsetsAreZero(sourceToPcs) || !matrixOffsetsAreZero(pcsToDestination)) {
    return unsupportedTransformProgramLowering(
      "ColorAgent ColorProgram matrix lowering does not yet support affine matrix offsets"
    );
  }

  ColorProgram lowered;
  lowered.label = program.identity.empty()
    ? "lowered-transform-program"
    : "lowered-transform-program:" + program.identity;
  lowered.inputDomain = ColorProgramDomain::resolvedEncodedRgb;
  lowered.outputDomain = program.destination.transferEncoding == TransferEncoding::profileEncoded
    ? ColorProgramDomain::resolvedEncodedRgb
    : ColorProgramDomain::resolvedLinearRgb;
  lowered.inputValueKind = ColorProgramValueKind::colorTriplet;
  lowered.outputValueKind = ColorProgramValueKind::colorTriplet;

  ColorProgramOperation decode = loweredColorOperation(
    ColorProgramOperationKind::transferDecodeTriplet,
    inputCurves.label.empty() ? "source-transfer-decode" : inputCurves.label,
    ColorProgramDomain::resolvedEncodedRgb,
    ColorProgramDomain::resolvedLinearRgb
  );
  decode.semanticPhase = "source-transfer";
  decode.transferCurves = transformOperationCurves3(inputCurves);
  lowered.operations.push_back(std::move(decode));

  ColorProgramOperation sourceMatrix = loweredColorOperation(
    ColorProgramOperationKind::matrix3x3,
    sourceToPcs.label.empty() ? "source-rgb-to-pcs-d50-xyz" : sourceToPcs.label,
    ColorProgramDomain::resolvedLinearRgb,
    ColorProgramDomain::d50LinearXyz
  );
  sourceMatrix.semanticPhase = "source-to-pcs";
  sourceMatrix.matrix = sourceToPcs.matrix;
  lowered.operations.push_back(std::move(sourceMatrix));

  ColorProgramOperation destinationMatrix = loweredColorOperation(
    ColorProgramOperationKind::matrix3x3,
    pcsToDestination.label.empty() ? "pcs-d50-xyz-to-destination-rgb" : pcsToDestination.label,
    ColorProgramDomain::d50LinearXyz,
    ColorProgramDomain::resolvedLinearRgb
  );
  destinationMatrix.semanticPhase = "pcs-to-destination";
  destinationMatrix.matrix = pcsToDestination.matrix;
  lowered.operations.push_back(std::move(destinationMatrix));

  if (outputEncoding.transferEncoding == TransferEncoding::profileEncoded) {
    std::optional<std::array<ToneCurveInfo, 3>> curves;
    if (outputEncoding.transferFunction == "profile-trc") {
      curves = transformOperationCurves3(outputEncoding);
    } else {
      curves = rgbProfileTransferCurves(program.destination.profile);
    }
    if (!curves.has_value()) {
      return unsupportedTransformProgramLowering(
        "ColorAgent profile-encoded TransformProgram lowering requires RGB destination profile transfer curves"
      );
    }
    ColorProgramOperation encode = loweredColorOperation(
      ColorProgramOperationKind::transferEncodeTriplet,
      outputEncoding.label.empty() ? "destination-transfer-encode" : outputEncoding.label,
      ColorProgramDomain::resolvedLinearRgb,
      ColorProgramDomain::resolvedEncodedRgb
    );
    encode.semanticPhase = "destination-encoding";
    encode.transferCurves = *curves;
    lowered.operations.push_back(std::move(encode));
  } else if (outputEncoding.transferEncoding != TransferEncoding::linear) {
    return unsupportedTransformProgramLowering(
      "ColorAgent TransformProgram lowering received an unsupported destination transfer encoding"
    );
  }

  const ExecutionResult finalization = finalizeColorProgram(lowered);
  if (!finalization.ok()) {
    return finalization;
  }
  output = std::move(lowered);
  return {};
}

std::array<double, 3> transformDecodedRgb(
  const ColorTransformPlan& ingress,
  const ColorFrameFormat& source,
  std::uint32_t red,
  std::uint32_t green,
  std::uint32_t blue
) {
  if (ingress.transformProgram) {
    return executeTransformProgramRgb(
      *ingress.transformProgram,
      normalizedSample(red, source),
      normalizedSample(green, source),
      normalizedSample(blue, source)
    );
  }
  if (ingress.transformRequired) {
    throw std::invalid_argument("source ICC transform is required but unavailable");
  }
  return linearSrgbToTarget(
    ingress.profile,
    defaultDecodedColorToLinear(red, source),
    defaultDecodedColorToLinear(green, source),
    defaultDecodedColorToLinear(blue, source)
  );
}

std::array<double, 3> transformDecodedGray(
  const ColorTransformPlan& ingress,
  const ColorFrameFormat& source,
  std::uint32_t gray
) {
  if (ingress.transformProgram) {
    return executeTransformProgramGray(*ingress.transformProgram, normalizedSample(gray, source));
  }
  if (ingress.transformRequired) {
    throw std::invalid_argument("source ICC transform is required but unavailable");
  }
  const double linear = defaultDecodedColorToLinear(gray, source);
  return linearSrgbToTarget(ingress.profile, linear, linear, linear);
}

double transformDecodedAlpha(
  const ColorFrameFormat& source,
  std::uint32_t alpha
) {
  return normalizedSample(alpha, source);
}

std::array<double, 3> transformFloatRgb(
  const ColorTransformPlan& ingress,
  double red,
  double green,
  double blue
) {
  if (!std::isfinite(red) || !std::isfinite(green) || !std::isfinite(blue)) {
    throw std::invalid_argument("ColorAgent floating-point source sample must be finite");
  }
  if (ingress.transformProgram) {
    return executeTransformProgramRgb(*ingress.transformProgram, red, green, blue);
  }
  if (ingress.transformRequired) {
    throw std::invalid_argument("source ICC transform is required but unavailable");
  }
  return linearSrgbToTarget(ingress.profile, red, green, blue);
}

std::array<double, 3> transformFloatGray(
  const ColorTransformPlan& ingress,
  double gray
) {
  if (!std::isfinite(gray)) {
    throw std::invalid_argument("ColorAgent floating-point source sample must be finite");
  }
  if (ingress.transformProgram) {
    return executeTransformProgramGray(*ingress.transformProgram, gray);
  }
  if (ingress.transformRequired) {
    throw std::invalid_argument("source ICC transform is required but unavailable");
  }
  return linearSrgbToTarget(ingress.profile, gray, gray, gray);
}

} // namespace ocl::coloragent
