#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace ocl::coloragent {

inline constexpr std::string_view kSrgbProfile = "srgb";
inline constexpr std::size_t kSrgbProfileIccSize = 572;
inline constexpr std::string_view kSrgbProfileIccSha256 =
  "6139867fc98f8d0b60d3f2efa38e09ebf789c3a2fba1a0530f5a185911a3b3b9";

inline constexpr std::string_view kSrgbLinearProfile = "srgb@linear";
inline constexpr std::size_t kSrgbLinearProfileIccSize = 520;
inline constexpr std::string_view kSrgbLinearProfileIccSha256 =
  "92ea4a8b2a58154068aafb0b7b8b4f807113a0dbbaffc226b52572fb8600b706";

inline constexpr std::string_view kRec709LinearProfile = kSrgbLinearProfile;
inline constexpr std::size_t kRec709LinearProfileIccSize = kSrgbLinearProfileIccSize;
inline constexpr std::string_view kRec709LinearProfileIccSha256 = kSrgbLinearProfileIccSha256;

inline constexpr std::string_view kRec2020LinearProfile = "rec2020@linear";
inline constexpr std::size_t kRec2020LinearProfileIccSize = 524;
inline constexpr std::string_view kRec2020LinearProfileIccSha256 =
  "bae6d60e747ff5d69e750a66967c86d2f1f79c316eb555badc414c9dbd2215ab";

inline constexpr std::string_view kAdobeRgbProfile = "adobe-rgb";
inline constexpr std::size_t kAdobeRgbProfileIccSize = 512;
inline constexpr std::string_view kAdobeRgbProfileIccSha256 =
  "dfd728fc0c34fd39d152bdfec2e1427ed09816209554d598e5182af6cd9116d6";

inline constexpr std::string_view kAdobeRgbLinearProfile = "adobe-rgb@linear";
inline constexpr std::size_t kAdobeRgbLinearProfileIccSize = 524;
inline constexpr std::string_view kAdobeRgbLinearProfileIccSha256 =
  "dc60aedada261373eee512de2cef0a705e9e02e1eae8b4ebacf54833a638e3fc";

inline constexpr std::string_view kDisplayP3Profile = "display-p3";
inline constexpr std::size_t kDisplayP3ProfileIccSize = 584;
inline constexpr std::string_view kDisplayP3ProfileIccSha256 =
  "195caf778d28c44979c497a76a0edcd8a83f86547f6267ca578dca2b9e0b2486";

inline constexpr std::string_view kDisplayP3LinearProfile = "display-p3@linear";
inline constexpr std::size_t kDisplayP3LinearProfileIccSize = 528;
inline constexpr std::string_view kDisplayP3LinearProfileIccSha256 =
  "68a162945e83638d741e06d8766665b584d4b99e89eff5392a4bb50f52309a5b";

inline constexpr std::string_view kDciP3Profile = "dci-p3";
inline constexpr std::size_t kDciP3ProfileIccSize = 504;
inline constexpr std::string_view kDciP3ProfileIccSha256 =
  "18d124190db4fbe8c1cbf61f98638d1958a9293a39b0f7fd5bec7f2418f1399a";

inline constexpr std::string_view kDciP3LinearProfile = "dci-p3@linear";
inline constexpr std::size_t kDciP3LinearProfileIccSize = 520;
inline constexpr std::string_view kDciP3LinearProfileIccSha256 =
  "094efc827021155b58ecf64e2f74cf31dc802612b63aa08a1fcb0cd43aefeecc";

inline constexpr std::string_view kAces2065LinearProfile = "aces2065-1@linear";
inline constexpr std::size_t kAces2065LinearProfileIccSize = 536;
inline constexpr std::string_view kAces2065LinearProfileIccSha256 =
  "2e46e5ab21860ae8607ec4c7d8c6c942e5d8f62455ce4ef58ee73739d188844b";

inline constexpr std::string_view kAcesAp1LinearProfile = "aces-ap1@linear";
inline constexpr std::size_t kAcesAp1LinearProfileIccSize = 532;
inline constexpr std::string_view kAcesAp1LinearProfileIccSha256 =
  "16acb3341358789cb016984c0c984a2b0c536719ad2f362228f265b0d5778be2";

inline constexpr std::string_view kRommProfile = "romm";
inline constexpr std::string_view kRommLinearProfile = "romm@linear";
inline constexpr std::size_t kRommLinearProfileIccSize = 520;
inline constexpr std::string_view kRommLinearProfileIccSha256 =
  "0afac02f9c1c4dbab2535c8ad207050653a1f01a735c8f18916c2a2375d8e81a";

inline constexpr std::string_view kUsWebCoatedSwopProfile = "us-web-coated-swop";
inline constexpr std::size_t kUsWebCoatedSwopProfileIccSize = 557168;
inline constexpr std::string_view kUsWebCoatedSwopProfileIccSha256 =
  "35f401731df11a4eba3502af632e51d68bc394bcb7d34632a331c1ba3f4a0bf6";

inline constexpr std::size_t kProfileTransferTableSize = 128;
inline constexpr std::uint32_t kDefaultIccRegularGridPointsPerChannel = 32;
inline constexpr std::uint32_t kDefaultIccShaperSamples = 1024;
inline constexpr std::uint32_t kDefaultIccComparisonGridPointsPerChannel = 17;
inline constexpr std::uint32_t kDefaultIccComparisonShaperSamples = 17;
inline constexpr std::uint32_t kMaxIccRegularGridPointsPerChannel = 65;
inline constexpr std::uint32_t kMaxIccShaperSamples = 4096;

struct NclxColor {
  std::uint16_t colorPrimaries = 1;
  std::uint16_t transferCharacteristics = 13;
  std::uint16_t matrixCoefficients = 1;
  bool fullRange = true;
  friend bool operator==(const NclxColor&, const NclxColor&) = default;
};

inline constexpr NclxColor kRec709LinearProfileNclx{ 1, 8, 1, true };
inline constexpr NclxColor kSrgbProfileNclx{ 1, 13, 1, true };
inline constexpr NclxColor kSrgbLinearProfileNclx{ 1, 8, 1, true };
inline constexpr NclxColor kRec2020LinearProfileNclx{ 9, 8, 9, true };

class ColorProfileId {
public:
  static ColorProfileId parse(std::string_view value);
  [[nodiscard]] const std::string& str() const { return value_; }
  friend bool operator==(const ColorProfileId&, const ColorProfileId&) = default;

private:
  explicit ColorProfileId(std::string value) : value_(std::move(value)) {}
  std::string value_;
};

class NamedProfileId {
public:
  static NamedProfileId parse(std::string_view value);
  [[nodiscard]] const std::string& str() const { return value_; }
  friend bool operator==(const NamedProfileId&, const NamedProfileId&) = default;

private:
  explicit NamedProfileId(std::string value) : value_(std::move(value)) {}
  std::string value_;
};

class IccSignature {
public:
  static IccSignature parse(std::string_view value);
  [[nodiscard]] std::string str() const;
  friend bool operator==(const IccSignature&, const IccSignature&) = default;

private:
  explicit IccSignature(std::array<char, 4> value) : value_(value) {}
  std::array<char, 4> value_{};
};

enum class IccProfileClass {
  input,
  display,
  output,
  deviceLink,
  abstract,
  colorSpace,
  namedColor,
  colorEncodingSpace,
  multiplexIdentification,
  multiplexLink,
  multiplexVisualization
};

enum class IccDataColourSpace {
  xyz,
  lab,
  luv,
  ycbcr,
  yxy,
  rgb,
  gray,
  hsv,
  hls,
  cmyk,
  cmy,
  named,
  multiChannel,
  nColour,
  luvK
};

enum class ProfileConnectionSpace {
  xyz,
  lab
};

IccProfileClass iccProfileClassForSignature(const IccSignature& signature);
IccDataColourSpace iccDataColourSpaceForSignature(const IccSignature& signature);
ProfileConnectionSpace profileConnectionSpaceForSignature(const IccSignature& signature);

struct IccProfileFacts {
  ColorProfileId identity;
  IccProfileClass profileClass;
  IccDataColourSpace dataColourSpace;
  ProfileConnectionSpace pcs;
  IccSignature profileClassSignature;
  IccSignature dataColourSpaceSignature;
  IccSignature pcsSignature;
  std::uint32_t versionRaw = 0;
  std::uint32_t channelCount = 0;
};

struct NamedColorSpace {
  NamedProfileId encoding;
  std::optional<ColorProfileId> exactIccEvidence;
};

struct IccColorSpace {
  IccProfileFacts profile;
  std::optional<NamedProfileId> namedEquivalent;
};

struct NclxColorSpace {
  NclxColor nclx;
  std::optional<NamedProfileId> namedEquivalent;
};

using ColorSpace = std::variant<
  NamedColorSpace,
  IccColorSpace,
  NclxColorSpace
>;

[[nodiscard]] std::vector<std::uint8_t> encodeColorSpaceCbor(
  const ColorSpace& colorSpace
);

[[nodiscard]] ColorSpace readColorSpaceCbor(
  std::span<const std::uint8_t> bytes
);

struct SourceProfile {
  std::span<const std::uint8_t> iccProfile;
  std::string token;
};

enum class RenderingIntent {
  perceptual,
  relativeColorimetric,
  saturation,
  absoluteColorimetric
};

enum class SampleStorage {
  u8,
  u16le,
  f32,
  f64
};

enum class TransferEncoding {
  linear,
  profileEncoded
};

enum class ChannelLayout {
  gray,
  rgb,
  rgba,
  xyz,
  lab,
  cmyk
};

struct ColorFrameFormat {
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  std::uint16_t bitDepth = 8;
  SampleStorage sampleStorage = SampleStorage::u8;
  std::vector<std::string> bands;
};

struct PixelFormat {
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  std::uint16_t bitDepth = 8;
  SampleStorage sampleStorage = SampleStorage::u8;
  ChannelLayout channelLayout = ChannelLayout::rgb;
  bool planar = false;
};

enum class BufferResourceKind {
  cpuPointer,
  sharedAllocation,
  externalResource
};

enum class BufferSynchronizationOwner {
  caller,
  coloragent,
  external
};

enum class BufferLifetimeOwner {
  caller,
  coloragent,
  external
};

struct BufferRegion {
  std::uint32_t x = 0;
  std::uint32_t y = 0;
  std::uint32_t width = 0;
  std::uint32_t height = 0;
};

struct BufferPlaneView {
  void* data = nullptr;
  std::uintptr_t externalHandle = 0;
  std::size_t byteOffset = 0;
  std::size_t byteLength = 0;
  std::size_t pixelStride = 0;
  std::size_t rowStride = 0;
};

struct BufferView {
  void* data = nullptr;
  std::uintptr_t externalHandle = 0;
  std::size_t byteLength = 0;
  std::size_t pixelStride = 0;
  std::size_t rowStride = 0;
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  PixelFormat format;
  BufferResourceKind resourceKind = BufferResourceKind::cpuPointer;
  BufferSynchronizationOwner synchronizationOwner = BufferSynchronizationOwner::caller;
  BufferLifetimeOwner lifetimeOwner = BufferLifetimeOwner::caller;
  BufferRegion region;
  std::vector<BufferPlaneView> planes;
  bool inPlaceEligible = false;
};

struct DestinationSpec {
  std::string profile;
  TransferEncoding transferEncoding = TransferEncoding::linear;
  ChannelLayout channelLayout = ChannelLayout::rgb;
  SampleStorage sampleStorage = SampleStorage::f64;
};

struct ExecutionReport {
  std::string executor = "scalar-cpu";
  std::string conformance = "reference";
  std::string transformProgramIdentity;
  std::string physicalProgramIdentity;
  std::string colorProcessorIdentity;
  std::string parameterSnapshotIdentity;
  std::string resourcePlanIdentity;
  std::vector<std::string> resourceDescriptorIdentities;
  std::string numericPolicy;
  std::uint64_t executedOperationCount = 0;
};

enum class ExecutionExecutor {
  automatic,
  scalarCpu,
  cpu,
  gpu
};

enum class ExecutionParallelism {
  callerOwned,
  coloragentOwned
};

enum class ExecutionPrecision {
  strict,
  balanced,
  fast
};

enum class ExecutionConformance {
  reference,
  bounded,
  implementationDefined
};

struct ExecutionPolicy {
  ExecutionExecutor executor = ExecutionExecutor::scalarCpu;
  ExecutionParallelism parallelism = ExecutionParallelism::callerOwned;
  ExecutionPrecision precision = ExecutionPrecision::strict;
  ExecutionConformance conformance = ExecutionConformance::reference;
};

enum class ExecutionStatus {
  ok,
  unsupported,
  invalidPolicy,
  invalidBuffer,
  unavailable,
  unsupportedTransformTopology,
  invalidProgram,
  unsupportedTarget,
  sourceGenerationFailure,
  compilationFailure
};

struct ExecutionResult {
  ExecutionStatus status = ExecutionStatus::ok;
  ExecutionReport report;
  std::string reason;

  [[nodiscard]] bool ok() const {
    return status == ExecutionStatus::ok;
  }
};

enum class TransformSupportDimension {
  supported,
  programTopology,
  profileTransform,
  transferEncoding,
  channelLayout,
  sampleStorage,
  planarLayout,
  resourceKind,
  executionBackend,
  bufferShape
};

struct TransformSupport {
  bool supported = false;
  TransformSupportDimension dimension = TransformSupportDimension::supported;
  std::string reason;
};

struct TransformSpec {
  ColorFrameFormat source;
  SourceProfile sourceProfile;
  DestinationSpec destination;
  RenderingIntent renderingIntent = RenderingIntent::relativeColorimetric;
  bool blackPointCompensation = false;
};

struct TransformOptions {
  DestinationSpec destination;
  RenderingIntent renderingIntent = RenderingIntent::relativeColorimetric;
  bool blackPointCompensation = false;
};

enum class ProfileValidationStatus {
  valid,
  normalized,
  invalid,
  unsupportedProfileModel
};

enum class DiagnosticCode {
  none,
  emptyPayload,
  payloadTooLarge,
  payloadTooSmall,
  missingAcsProfileMagic,
  invalidDeclaredSize,
  trailingBytesRemoved,
  tooManyTags,
  tagTableOutOfBounds,
  tagOutOfBounds,
  invalidVersion,
  invalidProfileClass,
  invalidColorSpace,
  invalidPcs,
  reservedFieldNonZero,
  duplicateTag,
  tagMisaligned,
  tagOverlap,
  missingRequiredTag,
  invalidRequiredTag,
  unsupportedProfile
};

struct Diagnostic {
  DiagnosticCode code = DiagnosticCode::none;
  std::size_t offset = 0;
  std::string message;
};

struct ProfileValidationPolicy {
  std::size_t maxBytes = 64ull * 1024ull * 1024ull;
  std::uint32_t maxTagCount = 4096;
  bool repairTrailingBytes = true;
};

struct ProfileValidationResult {
  ProfileValidationStatus status = ProfileValidationStatus::invalid;
  std::vector<Diagnostic> diagnostics;
  std::vector<std::uint8_t> normalizedBytes;
  std::string identity;

  [[nodiscard]] bool valid() const {
    return status == ProfileValidationStatus::valid ||
      status == ProfileValidationStatus::normalized ||
      status == ProfileValidationStatus::unsupportedProfileModel;
  }
};

struct TagRecord {
  std::string signature;
  std::uint32_t offset = 0;
  std::uint32_t size = 0;
};

enum class ToneCurveKind {
  identity,
  gamma,
  table,
  parametric
};

struct ToneCurveInfo {
  ToneCurveKind kind = ToneCurveKind::identity;
  double gamma = 1.0;
  std::uint16_t functionType = 0;
  std::array<double, 7> parameters{};
  std::uint32_t tableEntryCount = 0;
  std::vector<double> table;
};

struct XyzNumber {
  std::int32_t x = 0;
  std::int32_t y = 0;
  std::int32_t z = 0;
};

struct Matrix3 {
  std::array<double, 9> values{};
};

enum class TransformProgramKind {
  matrixShaperGray,
  matrixShaperRgb,
  lutRgb,
  lutPcsToDevice
};

enum class TransformProgramOperationKind {
  inputTransferCurves,
  grayToRgbNeutral,
  sourceToPcsD50Matrix,
  pcsD50ToDestinationMatrix,
  pcsD50XyzToLab,
  destinationToDisplaySrgbMatrix,
  outputEncoding,
  lutClut
};

enum class TransformProgramStageRole : std::uint32_t {
  unspecified = 0,
  sourceTransferCurves = 1,
  grayToRgbNeutral = 2,
  sourceToPcsD50Matrix = 3,
  pcsD50ToDestinationMatrix = 4,
  pcsD50XyzToLab = 5,
  destinationToDisplaySrgbMatrix = 6,
  outputEncoding = 7,
  iccAtoBInputCurves = 20,
  iccAtoBClut = 21,
  iccAtoBMiddleCurves = 22,
  iccAtoBMatrix = 23,
  iccAtoBOutputCurves = 24,
  iccBToAInputCurves = 30,
  iccBToAClut = 31,
  iccBToAOutputCurves = 32
};

enum class TransformProgramInterpolation {
  none,
  linear,
  tetrahedral
};

struct TransformProgramClut {
  std::uint32_t inputChannels = 0;
  std::uint32_t outputChannels = 0;
  std::vector<std::uint32_t> gridPoints;
  std::vector<double> values;
  TransformProgramInterpolation interpolation = TransformProgramInterpolation::linear;
};

struct TransformProgramOperation {
  TransformProgramOperationKind kind = TransformProgramOperationKind::inputTransferCurves;
  TransformProgramStageRole stageRole = TransformProgramStageRole::unspecified;
  std::string label;
  ChannelLayout inputChannelLayout = ChannelLayout::rgb;
  ChannelLayout outputChannelLayout = ChannelLayout::rgb;
  std::uint32_t inputChannelCount = 0;
  std::uint32_t outputChannelCount = 0;
  std::array<ToneCurveInfo, 4> curves{};
  Matrix3 matrix;
  std::array<double, 3> matrixOffsets{};
  TransformProgramClut clut;
  TransferEncoding transferEncoding = TransferEncoding::linear;
  std::string transferFunction;
};

struct TransformProgram {
  TransformProgramKind kind = TransformProgramKind::matrixShaperRgb;
  std::string identity;
  std::string serialized;
  std::string sourceProfileIdentity;
  DestinationSpec destination;
  RenderingIntent renderingIntent = RenderingIntent::relativeColorimetric;
  bool blackPointCompensation = false;
  std::vector<TransformProgramOperation> operations;
};

struct ColorTransformPlan {
  explicit ColorTransformPlan(ColorSpace colour) : encodedColour(std::move(colour)) {}

  ColorSpace encodedColour;
  std::string profile;
  DestinationSpec destination;
  bool sourceProfileRecognized = false;
  bool transformRequired = false;
  bool transformAvailable = false;
  std::shared_ptr<const TransformProgram> transformProgram;
  std::string reason;
  RenderingIntent renderingIntent = RenderingIntent::relativeColorimetric;
  bool blackPointCompensation = false;
  std::string identityInput;
};

struct ParseResult {
  ProfileValidationStatus status = ProfileValidationStatus::invalid;
  std::vector<Diagnostic> diagnostics;
  std::vector<std::uint8_t> normalizedBytes;
  std::string identity;
  std::uint32_t declaredSize = 0;
  std::uint32_t versionRaw = 0;
  std::array<std::uint16_t, 6> createdAt{};
  std::string preferredCmm;
  std::string profileClass;
  std::string colorSpace;
  std::string pcs;
  std::string manufacturer;
  std::string model;
  std::string creator;
  std::vector<TagRecord> tags;

  [[nodiscard]] bool valid() const {
    return status == ProfileValidationStatus::valid ||
      status == ProfileValidationStatus::normalized ||
      status == ProfileValidationStatus::unsupportedProfileModel;
  }

  [[nodiscard]] bool parsed() const {
    return valid() && !normalizedBytes.empty();
  }
};

struct ProfileInspection {
  std::string identity;
  std::uint32_t versionRaw = 0;
  std::array<std::uint16_t, 6> createdAt{};
  std::string preferredCmm;
  std::string profileClass;
  std::string colorSpace;
  std::string pcs;
  std::string manufacturer;
  std::string model;
  std::string creator;
  std::optional<std::string> description;
  std::optional<std::string> copyright;
  std::optional<XyzNumber> mediaWhitePoint;
  std::optional<XyzNumber> redColorant;
  std::optional<XyzNumber> greenColorant;
  std::optional<XyzNumber> blueColorant;
  std::optional<Matrix3> chromaticAdaptation;
  bool hasChromaticAdaptation = false;
  std::optional<ToneCurveInfo> redToneCurve;
  std::optional<ToneCurveInfo> greenToneCurve;
  std::optional<ToneCurveInfo> blueToneCurve;
  std::optional<ToneCurveInfo> grayToneCurve;
  bool isRgb = false;
  bool isGray = false;
  bool hasMatrixRgb = false;
  bool hasSharedRgbTrc = false;
  std::vector<TagRecord> tags;
};

struct ProfileManifestEntry {
  std::string filename;
  std::string token;
  std::string canonicalStandardName;
  std::string iccIdentity;
  std::string sha256;
  std::size_t byteLength = 0;
  std::string profileClass;
  std::string dataColorSpace;
  std::string pcs;
  std::string expectedGamut;
  std::string expectedTransfer;
  std::string expectedWhite;
  bool requiresChromaticAdaptation = false;
  std::string colorSpace;
  std::string origin;
  std::string redistributionLicense;
  std::vector<std::uint8_t> normalizedBytes;
  ProfileInspection inspection;
};

struct ProfileRegistry {
  std::vector<ProfileManifestEntry> profiles;
};

const ProfileManifestEntry* findProfile(
  const ProfileRegistry& registry,
  const NamedProfileId& profile
);

const ProfileManifestEntry* findProfile(
  const ProfileRegistry& registry,
  const ColorProfileId& identity
);

const ProfileManifestEntry* findProfile(
  const ProfileRegistry& registry,
  NclxColor nclx
);

struct ExternalProfileFixtureEntry {
  std::string fixtureId;
  std::string token;
  std::string commonProfileName;
  std::string sourceSystem;
  std::string sourcePath;
  std::string capturedAt;
  std::string iccIdentity;
  std::string sha256;
  std::size_t byteLength = 0;
  std::string profileClass;
  std::string dataColorSpace;
  std::string pcs;
  std::string expectedGamut;
  std::string expectedTransfer;
  std::string provenance;
  std::string redistributionLicense;
  bool distributedPayload = false;
};

struct ExternalProfileFixtureManifest {
  std::vector<ExternalProfileFixtureEntry> fixtures;
};

struct NamedProfileRecognition {
  std::string token;
  bool exactManifestMatch = false;
  bool structuralMatch = false;
  std::string manifestIdentity;
};

struct XyChromaticity {
  double x = 0.0;
  double y = 0.0;
};

struct ProfileChromaticities {
  std::optional<XyChromaticity> red;
  std::optional<XyChromaticity> green;
  std::optional<XyChromaticity> blue;
  std::optional<XyChromaticity> white;
};

struct ProfileInfoCard {
  std::string displayName;
  std::string profileClassLabel;
  std::string colorSpaceLabel;
  std::string pcsLabel;
  std::string whitePointLabel;
  std::string transferSummary;
  ProfileChromaticities chromaticities;
};

enum class ProfileTransferCurveKind : std::uint32_t {
  identity = 0,
  gamma = 1,
  sampledCurve = 2,
  parametric0 = 10,
  parametric1 = 11,
  parametric2 = 12,
  parametric3 = 13,
  parametric4 = 14
};

struct ProfileTransferCurve {
  ProfileTransferCurveKind kind = ProfileTransferCurveKind::identity;
  std::uint32_t paramCount = 0;
  std::array<float, 8> params = {};
  std::array<float, kProfileTransferTableSize> sampledTable = {};
};

struct MatrixTrcRgbProfile {
  std::array<std::array<float, 4>, 3> rgbToD50Xyz = {{
    {{ 1.0f, 0.0f, 0.0f, 0.0f }},
    {{ 0.0f, 1.0f, 0.0f, 0.0f }},
    {{ 0.0f, 0.0f, 1.0f, 0.0f }}
  }};
  std::array<ProfileTransferCurve, 3> transfer = {};
};

enum class IccSamplingPolicyKind : std::uint32_t {
  none = 0,
  deferred = 1,
  regularRgbGrid = 2
};

enum class IccCarrierRangePolicy : std::uint32_t {
  boundedD50XyzClip = 0,
  boundedD50XyzRejectOutOfRange = 1
};

struct IccSamplingPolicy {
  IccSamplingPolicyKind kind = IccSamplingPolicyKind::none;
  std::uint32_t gridPointsPerChannel = 0;
  std::uint32_t shaperSamples = 0;
  IccCarrierRangePolicy carrierRangePolicy = IccCarrierRangePolicy::boundedD50XyzClip;
};

struct RgbF64 {
  double r = 0.0;
  double g = 0.0;
  double b = 0.0;
};

struct D50LinearXyz {
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
};

struct D50Lab {
  double l = 0.0;
  double a = 0.0;
  double b = 0.0;
};

struct CmykF64 {
  double c = 0.0;
  double m = 0.0;
  double y = 0.0;
  double k = 0.0;
};

[[nodiscard]] D50Lab d50XyzToLab(D50LinearXyz xyz);

enum class ColorProgramTripletLocation : std::uint32_t {
  current = 0,
  scratch = 1
};

struct ColorProgramTripletValueRef {
  ColorProgramTripletLocation location = ColorProgramTripletLocation::current;
  std::uint32_t index = 0;
};

enum class ColorProgramValueKind : std::uint32_t {
  colorTriplet = 1,
  numericTriplet = 2,
  maskTriplet = 3,
  rankTriplet = 4
};

enum class ColorProgramDomain : std::uint32_t {
  d50LinearXyz = 1,
  rec2020LinearRgb = 2,
  resolvedLinearRgb = 3,
  resolvedEncodedRgb = 4,
  profileNormalizedTriplet = 5,
  profilePcsTriplet = 6
};

enum class ColorProgramOperationKind : std::uint32_t {
  matrix3x3 = 1,
  transferEncodeTriplet = 2,
  transferDecodeTriplet = 3,
  componentAffineTriplet = 4,
  componentClampTriplet = 5,
  componentPowerTriplet = 6,
  componentMixTriplet = 7,
  componentSmoothstepTriplet = 8,
  componentGreaterEqualTriplet = 9,
  componentSelectTriplet = 10,
  componentOffsetDivideTriplet = 11,
  componentAbsTriplet = 12,
  componentSqrtTriplet = 13,
  horizontalMinTriplet = 14,
  horizontalMaxTriplet = 15,
  vectorLengthTriplet = 16,
  componentAddTriplet = 17,
  componentSubtractTriplet = 18,
  componentMultiplyTriplet = 19,
  componentDivideTriplet = 20,
  scalarSplatTriplet = 21,
  stableRankTriplet = 22,
  componentSelectValueTriplet = 23,
  horizontalSumTriplet = 24,
  componentSwizzleTriplet = 25,
  componentMultiplyAddTriplet = 26,
  componentScaleAroundTriplet = 27,
  componentConstructTriplet = 28,
  componentExpTriplet = 29,
  clut3dTriplet = 30,
  curveSetTriplet = 31
};

enum class ColorProgramComparisonPredicate : std::uint32_t {
  greaterEqual = 0,
  greaterThan = 1,
  lessEqual = 2,
  lessThan = 3
};

enum class ColorProgramResourceKind : std::uint32_t {
  f32Buffer = 1
};

enum class ColorProgramInterpolation : std::uint32_t {
  linear = 1,
  tetrahedral = 2
};

struct ColorProgramParameterRef {
  std::uint32_t index = 0;
};

enum class ColorProgramParameterBindingKind : std::uint32_t {
  runtime = 1,
  context = 2,
  constant = 3
};

struct ColorProgramParameter {
  std::string name;
  double defaultValue = 0.0;
  ColorProgramParameterBindingKind bindingKind = ColorProgramParameterBindingKind::runtime;
};

struct ColorProgramTripletParameterRefs {
  std::array<ColorProgramParameterRef, 3> values;
};

struct ColorProgramComponentAffine {
  ColorProgramTripletParameterRefs scale;
  ColorProgramTripletParameterRefs offset;
};

struct ColorProgramComponentClamp {
  ColorProgramTripletParameterRefs minimum;
  ColorProgramTripletParameterRefs maximum;
};

struct ColorProgramComponentPower {
  ColorProgramTripletParameterRefs exponent;
};

struct ColorProgramComponentMix {
  ColorProgramTripletParameterRefs target;
  ColorProgramTripletParameterRefs amount;
};

struct ColorProgramComponentSmoothstep {
  ColorProgramTripletParameterRefs edge0;
  ColorProgramTripletParameterRefs edge1;
};

struct ColorProgramComponentGreaterEqual {
  ColorProgramTripletParameterRefs threshold;
  ColorProgramComparisonPredicate predicate = ColorProgramComparisonPredicate::greaterEqual;
};

struct ColorProgramComponentSelect {
  ColorProgramTripletParameterRefs falseValue;
  ColorProgramTripletParameterRefs trueValue;
};

struct ColorProgramComponentBinary {
  ColorProgramTripletValueRef right;
  ColorProgramValueKind rightValueKind = ColorProgramValueKind::colorTriplet;
};

struct ColorProgramComponentMultiplyAdd {
  ColorProgramTripletValueRef right;
  ColorProgramTripletValueRef addend;
  ColorProgramValueKind rightValueKind = ColorProgramValueKind::colorTriplet;
  ColorProgramValueKind addendValueKind = ColorProgramValueKind::colorTriplet;
};

struct ColorProgramComponentScaleAround {
  ColorProgramTripletValueRef center;
  ColorProgramTripletValueRef factor;
  ColorProgramValueKind centerValueKind = ColorProgramValueKind::colorTriplet;
  ColorProgramValueKind factorValueKind = ColorProgramValueKind::colorTriplet;
};

struct ColorProgramComponentConstruct {
  ColorProgramTripletValueRef second;
  ColorProgramTripletValueRef third;
  ColorProgramValueKind secondValueKind = ColorProgramValueKind::numericTriplet;
  ColorProgramValueKind thirdValueKind = ColorProgramValueKind::numericTriplet;
};

struct ColorProgramComponentSelectValue {
  ColorProgramTripletValueRef falseValue;
  ColorProgramTripletValueRef trueValue;
};

struct ColorProgramComponentSwizzle {
  std::array<std::uint32_t, 3> components{ 0, 1, 2 };
};

struct ColorProgramClut3D {
  std::array<std::uint32_t, 3> gridPoints{};
  ColorProgramInterpolation interpolation = ColorProgramInterpolation::linear;
};

struct ColorProgramResource {
  ColorProgramResourceKind kind = ColorProgramResourceKind::f32Buffer;
  std::string label;
  std::vector<float> f32Values;
};

struct ColorProgramOperation {
  ColorProgramOperationKind kind = ColorProgramOperationKind::matrix3x3;
  std::string label;
  std::string semanticPhase;
  ColorProgramDomain inputDomain = ColorProgramDomain::d50LinearXyz;
  ColorProgramDomain outputDomain = ColorProgramDomain::d50LinearXyz;
  ColorProgramValueKind inputValueKind = ColorProgramValueKind::colorTriplet;
  ColorProgramValueKind outputValueKind = ColorProgramValueKind::colorTriplet;
  ColorProgramTripletValueRef source;
  ColorProgramTripletValueRef destination;
  Matrix3 matrix;
  std::array<ToneCurveInfo, 3> transferCurves{};
  ColorProgramParameterRef scalarParameter;
  ColorProgramComponentAffine componentAffine;
  ColorProgramComponentClamp componentClamp;
  ColorProgramComponentPower componentPower;
  ColorProgramComponentMix componentMix;
  ColorProgramComponentSmoothstep componentSmoothstep;
  ColorProgramComponentGreaterEqual componentGreaterEqual;
  ColorProgramComponentSelect componentSelect;
  ColorProgramComponentBinary componentBinary;
  ColorProgramComponentMultiplyAdd componentMultiplyAdd;
  ColorProgramComponentScaleAround componentScaleAround;
  ColorProgramComponentConstruct componentConstruct;
  ColorProgramComponentSelectValue componentSelectValue;
  ColorProgramComponentSwizzle componentSwizzle;
  ColorProgramClut3D clut3d;
  std::uint32_t resourceIndex = 0;
};

struct ColorProgram {
  std::string identity;
  std::string identityInput;
  std::string label;
  ColorProgramDomain inputDomain = ColorProgramDomain::d50LinearXyz;
  ColorProgramDomain outputDomain = ColorProgramDomain::d50LinearXyz;
  ColorProgramValueKind inputValueKind = ColorProgramValueKind::colorTriplet;
  ColorProgramValueKind outputValueKind = ColorProgramValueKind::colorTriplet;
  std::uint32_t scratchTripletCount = 0;
  std::vector<ColorProgramOperation> operations;
  std::vector<ColorProgramParameter> parameters;
  std::vector<ColorProgramResource> resources;
};

struct ColorProgramValueDescriptor {
  ColorProgramValueKind kind = ColorProgramValueKind::colorTriplet;
  ColorProgramDomain domain = ColorProgramDomain::d50LinearXyz;
};

struct FinalizedColorProgram {
  ColorProgram program;
  std::string identity;
  std::string identityInput;
  std::vector<std::optional<ColorProgramValueDescriptor>> scratchTripletDescriptors;
  std::vector<std::size_t> operationConstantByteOffsets;
  std::size_t operationConstantsByteLength = 0;
  std::size_t parameterBufferByteLength = 0;
  std::size_t parameterBufferPhysicalByteLength = 0;
};

struct ParameterBlock {
  std::vector<double> values;
};

struct ParameterSnapshot {
  std::string identity;
  std::vector<double> values;
};

struct ColorProgramExecutionResult {
  ExecutionStatus status = ExecutionStatus::ok;
  D50LinearXyz value;
  std::string reason;

  [[nodiscard]] bool ok() const {
    return status == ExecutionStatus::ok;
  }
};

struct ColorProgramTile {
  std::uint32_t sourceX = 0;
  std::uint32_t sourceY = 0;
  std::uint32_t destinationX = 0;
  std::uint32_t destinationY = 0;
  std::uint32_t width = 0;
  std::uint32_t height = 0;
};

struct ColorProcessor {
  ColorProgram program;
  ColorProgram physicalProgram;
  FinalizedColorProgram finalizedProgram;
  FinalizedColorProgram finalizedPhysicalProgram;
  ExecutionPolicy policy;
  std::string identity;
  bool optimized = false;
};

enum class RuntimeDeviceKind : std::uint32_t {
  scalarCpu = 1,
  metal = 2
};

enum class RuntimeBufferShape : std::uint32_t {
  samples = 1,
  image2d = 2
};

enum class RuntimeSampleType : std::uint32_t {
  f32 = 1
};

enum class RuntimeChannelModel : std::uint32_t {
  rgb = 1,
  xyz = 2,
  triplet = 3
};

struct RuntimeDevice {
  RuntimeDeviceKind kind = RuntimeDeviceKind::scalarCpu;
  std::string identity;
  std::string backend = "scalar-cpu";
};

struct RuntimeProgramStorage;
struct RuntimeExecutableStorage;

struct RuntimeProgram {
  std::shared_ptr<const RuntimeProgramStorage> storage;
};

struct RuntimeExecutable {
  std::shared_ptr<const RuntimeExecutableStorage> storage;
};

struct RuntimeContextSnapshot {
  std::string identity;
};

struct RuntimeBufferView {
  void* data = nullptr;
  std::size_t byteLength = 0;
  std::size_t pixelStride = 0;
  std::size_t rowStride = 0;
  RuntimeBufferShape shape = RuntimeBufferShape::samples;
  RuntimeSampleType sampleType = RuntimeSampleType::f32;
  RuntimeChannelModel channelModel = RuntimeChannelModel::xyz;
  ColorProgramDomain domain = ColorProgramDomain::d50LinearXyz;
  std::string colorSpaceIdentity;
  std::uint64_t sampleCount = 0;
  std::uint32_t width = 0;
  std::uint32_t height = 0;
};

struct RuntimeExecutionTimings {
  std::uint64_t renderMicroseconds = 0;
};

struct RuntimeExecutionReport {
  std::string schema = "opencolorlab.coloragent.execution-report.v0";
  std::string identity;
  ExecutionStatus status = ExecutionStatus::ok;
  std::string reason;
  std::string backend = "scalar-cpu";
  std::string programIdentity;
  std::string executableIdentity;
  std::string parameterSnapshotIdentity;
  std::string contextSnapshotIdentity;
  RuntimeBufferShape inputShape = RuntimeBufferShape::samples;
  RuntimeBufferShape outputShape = RuntimeBufferShape::samples;
  RuntimeSampleType inputSampleType = RuntimeSampleType::f32;
  RuntimeSampleType outputSampleType = RuntimeSampleType::f32;
  RuntimeChannelModel inputChannelModel = RuntimeChannelModel::xyz;
  RuntimeChannelModel outputChannelModel = RuntimeChannelModel::xyz;
  ColorProgramDomain inputDomain = ColorProgramDomain::d50LinearXyz;
  ColorProgramDomain outputDomain = ColorProgramDomain::d50LinearXyz;
  std::string inputColorSpaceIdentity;
  std::string outputColorSpaceIdentity;
  std::uint64_t sampleCount = 0;
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  RuntimeExecutionTimings timings;
};

struct ColorProgramInfo {
  std::string identity;
  std::string label;
  ColorProgramDomain inputDomain = ColorProgramDomain::d50LinearXyz;
  ColorProgramDomain outputDomain = ColorProgramDomain::d50LinearXyz;
  ColorProgramValueKind inputValueKind = ColorProgramValueKind::colorTriplet;
  ColorProgramValueKind outputValueKind = ColorProgramValueKind::colorTriplet;
  std::size_t operationCount = 0;
  std::size_t parameterCount = 0;
  std::size_t resourceCount = 0;
};

struct ColorProgramOperationInfo {
  ColorProgramOperationKind kind = ColorProgramOperationKind::matrix3x3;
  std::string label;
  ColorProgramDomain inputDomain = ColorProgramDomain::d50LinearXyz;
  ColorProgramDomain outputDomain = ColorProgramDomain::d50LinearXyz;
  ColorProgramValueKind inputValueKind = ColorProgramValueKind::colorTriplet;
  ColorProgramValueKind outputValueKind = ColorProgramValueKind::colorTriplet;
};

struct ColorProgramParameterInfo {
  std::string name;
  double defaultValue = 0.0;
  ColorProgramParameterBindingKind bindingKind = ColorProgramParameterBindingKind::runtime;
};

enum class ColorProgramInvalidationKind : std::uint32_t {
  none = 0,
  parameterUpdate = 1,
  resourceUpdate = 2,
  topologyRecompile = 3,
  domainRecompile = 4
};

struct ColorProgramInvalidation {
  ColorProgramInvalidationKind kind = ColorProgramInvalidationKind::none;
  std::string reason;
};

enum class ColorProcessorResourceKind : std::uint32_t {
  operationConstantsBuffer = 1,
  parameterBuffer = 2,
  dataBuffer = 3,
  curveTableBuffer = 4,
  texture3d = 5
};

enum class ColorProcessorResourceValueType : std::uint32_t {
  rawBytes = 0,
  f32 = 1,
  u32 = 2
};

enum class ColorProcessorResourceUpdateKind : std::uint32_t {
  topologyStatic = 0,
  parameterUpdate = 1,
  resourceUpdate = 2
};

struct ColorProcessorResourceDescriptor {
  ColorProcessorResourceKind kind = ColorProcessorResourceKind::parameterBuffer;
  ColorProcessorResourceValueType valueType = ColorProcessorResourceValueType::rawBytes;
  ColorProcessorResourceUpdateKind updateKind = ColorProcessorResourceUpdateKind::topologyStatic;
  std::string name;
  std::uint32_t logicalIndex = 0;
  std::uint32_t bindingIndex = 0;
  std::size_t byteOffset = 0;
  std::size_t byteLength = 0;
  std::size_t elementCount = 0;
  std::size_t elementByteStride = 0;
  std::string identity;
};

struct ColorProcessorOperationResourceLayout {
  std::uint32_t operationIndex = 0;
  ColorProgramOperationKind operationKind = ColorProgramOperationKind::matrix3x3;
  std::string operationLabel;
  std::string operationPhase;
  std::size_t byteOffset = 0;
  std::size_t byteLength = 0;
};

struct ColorProcessorResourcePlan {
  std::string identity;
  std::string authoredProgramIdentity;
  std::string physicalProgramIdentity;
  std::size_t scratchTripletCount = 0;
  std::size_t scratchTripletByteLength = 0;
  std::vector<std::optional<ColorProgramValueDescriptor>> scratchTripletDescriptors;
  std::vector<ColorProcessorOperationResourceLayout> operationLayouts;
  std::vector<ColorProcessorResourceDescriptor> descriptors;
};

struct ColorProcessorResourcePayload {
  std::string descriptorIdentity;
  std::vector<std::uint8_t> bytes;
};

struct ColorProcessorResourcePayloadSet {
  std::string planIdentity;
  std::vector<ColorProcessorResourcePayload> payloads;
};

struct ColorProcessorResourceExportMetadata {
  std::string executableSourceIdentity;
  std::string authoredLinkedProgramIdentity;
  std::string normalizedPhosExecutableIdentity;
  std::vector<std::string> authoredModuleIdentities;
  std::string workingContextIdentity;
  std::string contextSnapshotIdentity;
};

struct ColorProcessorGpuExecutable {
  std::string identity;
  std::string identityInput;
  std::string bindingStateIdentity;
  std::string bindingStateIdentityInput;
  std::string executionBackend;
  std::string resourcePlanIdentity;
  std::string physicalProgramIdentity;
  std::string colorProcessorIdentity;
  std::string parameterSnapshotIdentity;
  std::string authoredProgramIdentity;
  std::string valueProgramIdentity;
  std::size_t valueProgramOperationCount = 0;
  std::string executableSourceIdentity;
  std::string authoredLinkedProgramIdentity;
  std::string normalizedPhosExecutableIdentity;
  std::vector<std::string> authoredModuleIdentities;
  std::string workingContextIdentity;
  std::string contextSnapshotIdentity;
};

enum class CallableColorFragmentTargetKind : std::uint32_t {
  metal = 1
};

struct CallableColorFragmentTargetContract {
  CallableColorFragmentTargetKind target = CallableColorFragmentTargetKind::metal;
  std::string targetFamily = "metal";
  std::string compilerIdentity = "metal-shading-language";
  std::string sourceAbi = "coloragent.metal.callable-fragment.v0";
  std::string valueAbi = "coloragent.float3-colour-local.v0";
  std::string mathContractIdentity = "coloragent.metal.math.strict-f32.v0";
  std::string targetFeaturesIdentity = "coloragent.metal.target.generic.v0";
  std::string compilationOptionsIdentity = "cco-default-v0";
};

enum class CallableColorFragmentGenerationStatus {
  ok,
  unsupportedTransformTopology,
  invalidProgram,
  unsupportedTarget,
  sourceGenerationFailure,
  compilationFailure
};

struct CallableColorFragmentGenerationResult {
  CallableColorFragmentGenerationStatus status = CallableColorFragmentGenerationStatus::ok;
  ExecutionReport report;
  std::string reason;

  [[nodiscard]] bool ok() const {
    return status == CallableColorFragmentGenerationStatus::ok;
  }
};

struct CallableColorFragmentParameterDescriptor {
  std::string identity;
  std::size_t parameterCount = 0;
  std::size_t byteLength = 0;
  std::size_t alignment = 1;
  std::vector<std::string> names;
  std::vector<std::size_t> byteOffsets;
};

struct CallableColorFragmentContextDescriptor {
  std::string identity;
  std::size_t byteLength = 0;
  std::size_t alignment = 1;
};

struct CallableColorFragmentResourceDescriptor {
  std::string identity;
  std::string localName;
  std::uint32_t logicalIndex = 0;
  ColorProgramResourceKind kind = ColorProgramResourceKind::f32Buffer;
  ColorProcessorResourceValueType valueType = ColorProcessorResourceValueType::f32;
  std::size_t byteLength = 0;
  std::size_t elementCount = 0;
  std::size_t elementByteStride = 0;
};

struct CallableColorFragment {
  std::string schema = "opencolorlab.coloragent.callable-fragment.v0";
  std::string identity;
  std::string identityInput;
  std::string targetContractIdentity;
  CallableColorFragmentTargetContract targetContract;
  std::string baseColorProgramIdentity;
  std::string physicalColorProgramIdentity;
  std::string colorProcessorIdentity;
  std::string valueProgramIdentity;
  std::size_t valueProgramOperationCount = 0;
  ColorProgramDomain inputDomain = ColorProgramDomain::d50LinearXyz;
  ColorProgramDomain outputDomain = ColorProgramDomain::d50LinearXyz;
  ColorProgramValueKind inputValueKind = ColorProgramValueKind::colorTriplet;
  ColorProgramValueKind outputValueKind = ColorProgramValueKind::colorTriplet;
  std::string callableSymbol;
  std::string sourceIdentity;
  std::string source;
  CallableColorFragmentParameterDescriptor parameterBlock;
  CallableColorFragmentContextDescriptor runtimeContext;
  std::vector<CallableColorFragmentResourceDescriptor> resources;
  std::vector<std::string> requiredTargetCapabilities;
  std::string numericPolicy;
  std::string conformancePolicy;
  std::string diagnosticMapIdentity;
};

struct CallableTargetArtifact {
  std::string schema = "opencolorlab.coloragent.callable-target-artifact.v0";
  std::string identity;
  std::string sourceComputationIdentity;
  std::string targetContractIdentity;
  CallableColorFragment fragment;
};

struct CallableTargetArtifactGenerationResult {
  CallableTargetArtifact artifact;
  ExecutionResult processorCompilation;
  CallableColorFragmentGenerationResult fragmentGeneration;
  std::vector<std::string> diagnostics;

  [[nodiscard]] bool ok() const {
    return processorCompilation.ok() && fragmentGeneration.ok() && diagnostics.empty();
  }
};

enum class ColourExecutionPlanStatus {
  ok,
  missingSourceColorSpace,
  missingDestinationColorSpace,
  unsupportedSourceColorSpace,
  unsupportedDestinationColorSpace,
  invalidColorProgram,
  unsupportedBackendCapabilities,
  transformUnavailable,
  callableArtifactUnavailable
};

enum class ColourExecutionOutputRepresentation {
  rgba8Unorm,
  rgba16Float,
  rgba32Float
};

enum class ColourExecutionLayerContentRealizationMode {
  coloragentFusedCallable,
  backendManagedDestinationRender
};

enum class ColourExecutionFusionConstraint {
  mayFusePointwise,
  requiresSourceTransform,
  requiresTerminalTransform,
  backendManagedTerminalTransform,
  noImplicitDomainSubstitution
};

struct ColorSpaceBinding {
  std::optional<ColorSpace> colorSpace;
  std::string identity;
  std::string provenance;
  std::vector<std::uint8_t> profileMaterial;
  std::string profileMaterialIdentity;
};

struct ColourExecutionDomainBinding {
  std::string portIdentity;
  ColorProgramDomain domain = ColorProgramDomain::resolvedLinearRgb;
  ColorProgramValueKind valueKind = ColorProgramValueKind::colorTriplet;
  std::optional<ColorSpace> colorSpace;
  std::string colorSpaceIdentity;
  std::string provenance;
  std::vector<std::uint8_t> profileMaterial;
  std::string profileMaterialIdentity;
};

struct ColourExecutionBackendCapabilities {
  std::string backendIdentity = "coloragent.backend.generic.v0";
  CallableColorFragmentTargetContract callableTarget;
  bool supportsCallableFragments = true;
  bool supportsF32Triplets = true;
  bool supportsSymbolicF32Resources = false;
  bool supportsBackendManagedLayerContentRealization = false;
  std::vector<ColourExecutionOutputRepresentation> outputRepresentations{
    ColourExecutionOutputRepresentation::rgba8Unorm
  };
};

struct ColourExecutionNumericRequirements {
  ExecutionPrecision precision = ExecutionPrecision::fast;
  ExecutionConformance conformance = ExecutionConformance::bounded;
  SampleStorage sampleStorage = SampleStorage::f32;
  ChannelLayout channelLayout = ChannelLayout::rgb;
  TransferEncoding transferEncoding = TransferEncoding::linear;
};

struct ColourExecutionRepresentationRequirements {
  ColourExecutionOutputRepresentation outputRepresentation =
    ColourExecutionOutputRepresentation::rgba8Unorm;
  SampleStorage sampleStorage = SampleStorage::u8;
  ChannelLayout channelLayout = ChannelLayout::rgba;
  TransferEncoding transferEncoding = TransferEncoding::profileEncoded;
};

struct ColourExecutionPlanningRequest {
  std::optional<ColorSpace> sourceColorSpace;
  std::optional<ColorSpace> layerContentColorSpace;
  std::optional<ColorSpace> physicalDisplayColorSpace;
  std::string sourceProvenance;
  std::string layerContentProvenance;
  std::string physicalDisplayProvenance;
  std::vector<std::uint8_t> sourceProfileMaterial;
  std::vector<std::uint8_t> layerContentProfileMaterial;
  std::vector<std::uint8_t> physicalDisplayProfileMaterial;
  ColorProgram coreProgram;
  ParameterSnapshot parameterSnapshot;
  std::vector<ColourExecutionDomainBinding> domainBindings;
  RenderingIntent renderingIntent = RenderingIntent::relativeColorimetric;
  bool blackPointCompensation = false;
  ColourExecutionOutputRepresentation outputRepresentation =
    ColourExecutionOutputRepresentation::rgba8Unorm;
  ColourExecutionBackendCapabilities backendCapabilities;
};

struct ColourExecutionTransformArtifact {
  ColorSpaceBinding source;
  ColorSpaceBinding destination;
  std::string transformProgramIdentity;
  std::shared_ptr<const TransformProgram> transformProgram;
  std::string callableArtifactIdentity;
  CallableTargetArtifact callableArtifact;
};

struct ColourExecutionTerminalCandidate {
  ColourExecutionLayerContentRealizationMode realization =
    ColourExecutionLayerContentRealizationMode::coloragentFusedCallable;
  std::string identity;
  std::string identityInput;
  ColorSpaceBinding input;
  ColorSpaceBinding layerContent;
  ColorSpaceBinding physicalDisplay;
  ColourExecutionTransformArtifact transform;
  ColourExecutionRepresentationRequirements representationRequirements;
  std::vector<ColourExecutionFusionConstraint> fusionConstraints;
  std::vector<std::string> backendCapabilityRequirements;
};

struct ColourExecutionPlan {
  ColourExecutionPlanStatus status = ColourExecutionPlanStatus::ok;
  std::string reason;
  std::string identity;
  std::string identityInput;
  ColorSpaceBinding source;
  ColorSpaceBinding layerContent;
  ColorSpaceBinding physicalDisplay;
  ColourExecutionDomainBinding executionDomain;
  std::string coreProgramIdentity;
  std::string coreCallableArtifactIdentity;
  CallableTargetArtifact coreCallableArtifact;
  ColourExecutionTransformArtifact sourceToExecution;
  ColourExecutionNumericRequirements numericRequirements;
  std::vector<ColourExecutionTerminalCandidate> terminalCandidates;
  std::vector<ColourExecutionFusionConstraint> fusionConstraints;
  std::vector<std::uint8_t> layerContentProfileMaterial;
  std::string layerContentProfileMaterialIdentity;
  std::vector<std::uint8_t> physicalDisplayProfileMaterial;
  std::string physicalDisplayProfileMaterialIdentity;

  [[nodiscard]] bool ok() const {
    return status == ColourExecutionPlanStatus::ok;
  }
};

enum class ColourSampleReadoutStatus {
  ok,
  missingLayerContentColorSpace,
  missingLayerContentProfileMaterial,
  unsupportedLayerContentProfile,
  invalidSample
};

enum class ColourSampleProofStatus {
  notRequested,
  ok,
  unsupportedProofProfile,
  proofUnavailable
};

inline constexpr std::size_t kColourSampleReadoutMaxProfileMaterialBytes = 64ull * 1024ull * 1024ull;

enum class ColourSampleRequestedOutput : std::uint32_t {
  pcsXyzD50 = 1u << 0,
  pcsLabD50 = 1u << 1,
  proofCmyk = 1u << 2
};

struct ColourSampleProofRequest {
  std::optional<ColorSpace> colorSpace;
  std::vector<std::uint8_t> profileMaterial;
  std::string provenance;
  RenderingIntent renderingIntent = RenderingIntent::relativeColorimetric;
  bool blackPointCompensation = false;
};

struct ColourSampleReadoutRequest {
  TransferEncoding sampleEncoding = TransferEncoding::profileEncoded;
  std::optional<ColorSpace> layerContentColorSpace;
  std::vector<std::uint8_t> layerContentProfileMaterial;
  std::string layerContentProvenance;
  std::optional<ColourSampleProofRequest> proofCmyk;
};

struct ColourSampleReadoutResult {
  ColourSampleReadoutStatus status = ColourSampleReadoutStatus::ok;
  std::string reason;
  RgbF64 sample;
  D50LinearXyz pcsXyz;
  D50Lab pcsLab;
  ColourSampleProofStatus proofStatus = ColourSampleProofStatus::notRequested;
  std::string proofReason;
  std::optional<CmykF64> proofCmyk;
  std::string layerContentColorSpaceIdentity;
  std::string layerContentProfileMaterialIdentity;
  std::string layerContentProvenance;
  std::string proofProfileMaterialIdentity;
  std::string proofProvenance;
  RenderingIntent proofRenderingIntent = RenderingIntent::relativeColorimetric;
  bool proofBlackPointCompensation = false;

  [[nodiscard]] bool ok() const {
    return status == ColourSampleReadoutStatus::ok;
  }
};

struct PreparedColourSampleReadoutState;

struct PreparedColourSampleReadoutDiagnostics {
  std::uint64_t preparationBuildCount = 0;
  std::uint64_t preparedReadCount = 0;
  std::uint64_t iccParseCount = 0;
  std::uint64_t profileMaterialByteCopyCount = 0;
  std::uint64_t residentByteCount = 0;
  std::uint64_t residentHighWaterByteCount = 0;
  std::uint64_t releaseCount = 0;
};

struct PreparedColourSampleReadout {
  PreparedColourSampleReadout() = default;
  explicit PreparedColourSampleReadout(std::shared_ptr<const PreparedColourSampleReadoutState> state)
    : state_(std::move(state)) {}

  [[nodiscard]] bool valid() const noexcept {
    return state_ != nullptr;
  }

  [[nodiscard]] const std::string& identity() const noexcept;
  [[nodiscard]] const std::string& identityInput() const noexcept;
  [[nodiscard]] const std::string& layerContentColorSpaceIdentity() const noexcept;
  [[nodiscard]] const std::string& layerContentProfileMaterialIdentity() const noexcept;
  [[nodiscard]] const std::string& layerContentBindingIdentity() const noexcept;
  [[nodiscard]] const std::string& layerContentProvenance() const noexcept;
  [[nodiscard]] const std::string& proofCmykBindingIdentity() const noexcept;
  [[nodiscard]] TransferEncoding sampleEncoding() const noexcept;
  [[nodiscard]] const std::string& sampleRange() const noexcept;
  [[nodiscard]] std::uint32_t requestedOutputMask() const noexcept;
  [[nodiscard]] bool threadSafeReadOnly() const noexcept;

private:
  std::shared_ptr<const PreparedColourSampleReadoutState> state_;

  friend ColourSampleReadoutResult readColourSample(
    const PreparedColourSampleReadout& readout,
    RgbF64 sample
  );
};

struct PreparedColourSampleReadoutPreparationResult {
  ColourSampleReadoutStatus status = ColourSampleReadoutStatus::ok;
  std::string reason;
  PreparedColourSampleReadout readout;

  [[nodiscard]] bool ok() const {
    return status == ColourSampleReadoutStatus::ok && readout.valid();
  }
};

struct GeneratedCpuBackendContract {
  std::string backend = "cpu-native";
  std::string compilerIdentity = "clang++-O3-dynamiclib";
  std::string sourceAbi = "coloragent.generated-cpu.cpp.kernel.v1";
  std::string bufferAbi = "coloragent.cpu.interleaved-f32-u16rgb.v0";
  std::string scheduleIdentity = "coloragent.cpu.scalar-pixel-loop.v0";
  std::string mathContractIdentity = "coloragent.cpu.math.strict-f32-libm.v0";
  std::string compilationOptionsIdentity = "cco-default-v0";
};

struct GeneratedCpuSchedulePlan {
  std::string identity;
  std::string identityInput;
  std::string backend = "cpu-native";
  std::string scheduleIdentity = "coloragent.cpu.scalar-pixel-loop.v0";
  std::string targetFeaturesIdentity = "coloragent.cpu.target.generic.v0";
  std::string traversalIdentity = "coloragent.cpu.traversal.linear-pixels.v0";
  std::string parallelismIdentity = "coloragent.cpu.parallelism.caller-single-thread.v0";
  std::string mathContractIdentity = "coloragent.cpu.math.strict-f32-libm.v0";
  std::string bufferAbi = "coloragent.cpu.interleaved-f32-u16rgb.v0";
  std::uint32_t vectorWidth = 1;
  std::uint32_t tileWidth = 0;
  std::uint32_t tileHeight = 1;
  std::uint32_t rowsPerChunk = 1;
};

struct GeneratedCpuCompileTarget {
  std::string identity;
  std::string identityInput;
  GeneratedCpuBackendContract contract;
  GeneratedCpuSchedulePlan schedulePlan;
  std::string physicalProgramIdentity;
  std::string valueProgramIdentity;
  std::size_t valueProgramOperationCount = 0;
  std::string resourcePlanIdentity;
  std::string parameterLayoutIdentity;
  std::string resourceLayoutIdentity;
  std::size_t resourceBufferCount = 0;
};

struct GeneratedCpuSourceArtifact {
  std::string identity;
  std::string identityInput;
  std::string compileTargetIdentity;
  std::string sourceHash;
  std::size_t sourceByteLength = 0;
};

struct GeneratedCpuSourcePackage {
  GeneratedCpuCompileTarget compileTarget;
  GeneratedCpuSourceArtifact sourceArtifact;
  std::string source;
  std::size_t executedOperationCount = 0;
};

enum class ProfileGamutCoordinateSpace : std::uint32_t {
  xyz = 0,
  xyy = 1,
  lab = 2,
  luv = 3,
  yuv = 4
};

struct ProfileGamutOptions {
  ProfileGamutCoordinateSpace coordinateSpace = ProfileGamutCoordinateSpace::lab;
  // Number of samples per axis on each RGB cube face. Valid range is 2..65.
  std::uint32_t gridPointsPerAxis = 17;
};

struct ProfileGamutVertex {
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
  double sourceR = 0.0;
  double sourceG = 0.0;
  double sourceB = 0.0;
  // Bounded preview sRGB colour for rendering this sampled PCS colour.
  double displayR = 0.0;
  double displayG = 0.0;
  double displayB = 0.0;
};

struct ProfileGamutTriangle {
  std::uint32_t a = 0;
  std::uint32_t b = 0;
  std::uint32_t c = 0;
};

struct ProfileGamutLineSegment {
  std::uint32_t a = 0;
  std::uint32_t b = 0;
};

struct ProfileGamutBounds {
  ProfileGamutVertex minimum;
  ProfileGamutVertex maximum;
};

struct ProfileGamutMesh {
  std::string identity;
  ProfileGamutCoordinateSpace coordinateSpace = ProfileGamutCoordinateSpace::lab;
  std::uint32_t gridPointsPerAxis = 0;
  ProfileChromaticities chromaticities;
  // Bounds are computed over converted vertices in coordinateSpace.
  ProfileGamutBounds bounds;
  // Vertices are six independent sampled RGB cube faces. Shared RGB cube
  // edges/corners are intentionally duplicated per face to keep stable face
  // topology for renderers and wire overlays.
  std::vector<ProfileGamutVertex> vertices;
  // Triangles index vertices and cover every sampled face cell.
  std::vector<ProfileGamutTriangle> triangles;
  // Outline segments index the outer sampled boundary of each face.
  std::vector<ProfileGamutLineSegment> outlineSegments;
};

enum class IccProfileStatusCode : std::uint32_t {
  ok = 0,
  nullPointer = 1,
  missingSamplingPolicy = 2,
  unsupportedTransferCurve = 3,
  outputBufferTooSmall = 4,
  writerFailure = 5,
  samplingPolicyOutOfRange = 6,
  invalidSample = 7
};

struct IccProfileStatus {
  IccProfileStatusCode code = IccProfileStatusCode::ok;

  [[nodiscard]] bool ok() const {
    return code == IccProfileStatusCode::ok;
  }
};

struct IccProfileArtifact {
  std::string identity;
  std::vector<std::uint8_t> normalizedBytes;
};

using D50XyzTransformSampler = IccProfileStatus (*)(
  D50LinearXyz sourceD50Xyz,
  D50LinearXyz& output,
  void* userdata
);

[[nodiscard]] const char* iccProfileStatusMessage(IccProfileStatusCode code);

[[nodiscard]] IccSamplingPolicy defaultIccSamplingPolicy();
[[nodiscard]] IccSamplingPolicy defaultIccComparisonSamplingPolicy();

[[nodiscard]] IccProfileStatus validateIccSamplingPolicy(IccSamplingPolicy samplingPolicy);

[[nodiscard]] IccProfileStatus writeMatrixTrcRgbProfileIccArtifact(
  MatrixTrcRgbProfile source,
  IccProfileArtifact& output
);

[[nodiscard]] IccProfileStatus writeMatrixTrcRgbProfileIcc(
  MatrixTrcRgbProfile source,
  std::vector<std::uint8_t>& output
);

[[nodiscard]] IccProfileStatus writeSampledRgbD50XyzProfileIccArtifact(
  MatrixTrcRgbProfile source,
  IccSamplingPolicy samplingPolicy,
  D50XyzTransformSampler sampler,
  void* userdata,
  IccProfileArtifact& output
);

[[nodiscard]] IccProfileStatus writeSampledRgbD50XyzProfileIcc(
  MatrixTrcRgbProfile source,
  IccSamplingPolicy samplingPolicy,
  D50XyzTransformSampler sampler,
  void* userdata,
  std::vector<std::uint8_t>& output
);

[[nodiscard]] IccProfileStatus writeSampledRgbD50XyzColorProgramIccArtifact(
  MatrixTrcRgbProfile source,
  IccSamplingPolicy samplingPolicy,
  const FinalizedColorProgram& program,
  const ParameterSnapshot& snapshot,
  IccProfileArtifact& output
);

[[nodiscard]] IccProfileStatus writeSampledRgbD50XyzColorProgramIcc(
  MatrixTrcRgbProfile source,
  IccSamplingPolicy samplingPolicy,
  const FinalizedColorProgram& program,
  const ParameterSnapshot& snapshot,
  std::vector<std::uint8_t>& output
);

[[nodiscard]] IccProfileStatus evaluateRgbToD50XyzIcc(
  std::span<const std::uint8_t> profileBytes,
  std::span<const RgbF64> input,
  std::span<D50LinearXyz> output
);

[[nodiscard]] IccProfileStatus buildProfileGamutMesh(
  std::span<const std::uint8_t> profileBytes,
  ProfileGamutOptions options,
  ProfileGamutMesh& output
);

ParseResult parseProfile(
  std::span<const std::uint8_t> encounteredBytes,
  const ProfileValidationPolicy& policy = {}
);

ProfileValidationResult validateAndNormalizeProfile(
  std::span<const std::uint8_t> encounteredBytes,
  const ProfileValidationPolicy& policy = {}
);

std::string iccIdentityForBytes(std::span<const std::uint8_t> iccBytes);

ProfileInspection inspectParsedProfile(const ParseResult& parsed);

ProfileInspection inspectProfile(
  std::span<const std::uint8_t> encounteredBytes,
  const ProfileValidationPolicy& policy = {}
);

ProfileRegistry loadProfileRegistry(
  const std::filesystem::path& profileDirectory,
  const ProfileValidationPolicy& policy = {}
);

ExternalProfileFixtureManifest loadExternalProfileFixtureManifest(
  const std::filesystem::path& manifestPath
);

std::optional<NamedProfileRecognition> recognizeProfile(
  const ProfileInspection& inspection,
  const ProfileRegistry* registry = nullptr
);

IccColorSpace characterizeIccProfile(
  std::span<const std::uint8_t> encounteredBytes,
  const ProfileValidationPolicy& policy = {},
  const ProfileRegistry* registry = nullptr
);

NclxColorSpace characterizeNclx(NclxColor nclx);

std::optional<ColorProfileId> canonicalColorProfileIdForNamedProfile(
  const NamedProfileId& profile
);

std::optional<NamedProfileId> namedProfileForCanonicalIccIdentity(
  const ColorProfileId& identity
);

TransferEncoding transferEncodingForNamedProfile(const NamedProfileId& profile);

ProfileChromaticities profileChromaticities(const ProfileInspection& inspection);

ProfileInfoCard profileInfoCard(const ProfileInspection& inspection);

ProfileInfoCard profileInfoCard(
  const ProfileInspection& inspection,
  const std::optional<NamedProfileRecognition>& recognition
);

std::string canonicalProfileToken(std::string_view profile);

std::string canonicalStoredSampleSpace(
  const ColorFrameFormat& source,
  const SourceProfile& sourceProfile
);

std::vector<std::uint8_t> srgbProfileIcc();
std::vector<std::uint8_t> srgbLinearProfileIcc();
std::vector<std::uint8_t> rec709LinearProfileIcc();
std::vector<std::uint8_t> rec2020LinearProfileIcc();
std::vector<std::uint8_t> adobeRgbProfileIcc();
std::vector<std::uint8_t> adobeRgbLinearProfileIcc();
std::vector<std::uint8_t> displayP3ProfileIcc();
std::vector<std::uint8_t> displayP3LinearProfileIcc();
std::vector<std::uint8_t> dciP3ProfileIcc();
std::vector<std::uint8_t> dciP3LinearProfileIcc();
std::vector<std::uint8_t> aces2065LinearProfileIcc();
std::vector<std::uint8_t> acesAp1LinearProfileIcc();
std::vector<std::uint8_t> rommLinearProfileIcc();
std::vector<std::uint8_t> usWebCoatedSwopProfileIcc();

std::array<double, 3> transformLinearRgbToLinearSrgb(
  std::string_view sourceProfile,
  double red,
  double green,
  double blue
);

std::uint8_t encodeLinearSrgbToU8(double value);

ColorTransformPlan compileColorTransform(
  const ColorFrameFormat& source,
  const SourceProfile& sourceProfile,
  const TransformOptions& options = {}
);

std::array<double, 3> transformDecodedRgb(
  const ColorTransformPlan& transform,
  const ColorFrameFormat& source,
  std::uint32_t red,
  std::uint32_t green,
  std::uint32_t blue
);

std::array<double, 3> transformDecodedGray(
  const ColorTransformPlan& transform,
  const ColorFrameFormat& source,
  std::uint32_t gray
);

double transformDecodedAlpha(
  const ColorFrameFormat& source,
  std::uint32_t alpha
);

std::array<double, 3> transformFloatRgb(
  const ColorTransformPlan& transform,
  double red,
  double green,
  double blue
);

std::array<double, 3> transformFloatGray(
  const ColorTransformPlan& transform,
  double gray
);

ExecutionResult executeTransformProgram(
  const TransformProgram& program,
  const BufferView& source,
  BufferView& destination,
  const ExecutionPolicy& policy = {}
);

TransformSupport validateTransformBuffers(
  const TransformProgram& program,
  const BufferView& source,
  const BufferView& destination,
  const ExecutionPolicy& policy = {}
);

std::size_t transformProgramOperationCount(const TransformProgram& program);

std::optional<TransformProgramOperationKind> transformProgramOperationKind(
  const TransformProgram& program,
  std::size_t index
);

[[nodiscard]] ExecutionResult lowerTransformProgramToColorProgram(
  const TransformProgram& program,
  ColorProgram& output
);

bool durableRenderingEligible(const ExecutionPolicy& policy, const ExecutionResult& result);

[[nodiscard]] ExecutionResult validateColorProgram(const ColorProgram& program);

[[nodiscard]] ExecutionResult finalizeColorProgram(ColorProgram& program);

[[nodiscard]] ExecutionResult finalizeColorProgram(
  const ColorProgram& program,
  FinalizedColorProgram& output
);

[[nodiscard]] ColorProgramInfo colorProgramInfo(const ColorProgram& program);

[[nodiscard]] std::optional<ColorProgramOperationInfo> colorProgramOperationInfo(
  const ColorProgram& program,
  std::size_t index
);

[[nodiscard]] std::optional<ColorProgramParameterInfo> colorProgramParameterInfo(
  const ColorProgram& program,
  std::size_t index
);

[[nodiscard]] ParameterBlock defaultParameterBlock(const ColorProgram& program);

[[nodiscard]] ExecutionResult setParameterValue(
  ParameterBlock& block,
  const ColorProgram& program,
  std::uint32_t parameterIndex,
  double value
);

[[nodiscard]] ParameterSnapshot captureParameterSnapshot(
  const ColorProgram& program,
  const ParameterBlock& block
);

[[nodiscard]] ColorProgramExecutionResult executeColorProgramD50LinearXyz(
  const ColorProgram& program,
  const ParameterSnapshot& snapshot,
  D50LinearXyz input
);

[[nodiscard]] ColorProgramExecutionResult executeColorProgramD50LinearXyz(
  const FinalizedColorProgram& program,
  const ParameterSnapshot& snapshot,
  D50LinearXyz input
);

[[nodiscard]] ExecutionResult executeColorProgramD50LinearXyzBuffer(
  const ColorProgram& program,
  const ParameterSnapshot& snapshot,
  const BufferView& source,
  BufferView& destination,
  const ExecutionPolicy& policy = {}
);

[[nodiscard]] ExecutionResult executeColorProgramD50LinearXyzBuffer(
  const FinalizedColorProgram& program,
  const ParameterSnapshot& snapshot,
  const BufferView& source,
  BufferView& destination,
  const ExecutionPolicy& policy = {}
);

[[nodiscard]] ExecutionResult executeColorProgramD50LinearXyzTile(
  const ColorProgram& program,
  const ParameterSnapshot& snapshot,
  const BufferView& source,
  BufferView& destination,
  ColorProgramTile tile,
  const ExecutionPolicy& policy = {}
);

[[nodiscard]] ExecutionResult executeColorProgramD50LinearXyzTile(
  const FinalizedColorProgram& program,
  const ParameterSnapshot& snapshot,
  const BufferView& source,
  BufferView& destination,
  ColorProgramTile tile,
  const ExecutionPolicy& policy = {}
);

[[nodiscard]] ExecutionResult compileScalarColorProcessor(
  const ColorProgram& program,
  ColorProcessor& output,
  const ExecutionPolicy& policy = {}
);

[[nodiscard]] ColorProgramExecutionResult executeColorProcessorD50LinearXyz(
  const ColorProcessor& processor,
  const ParameterSnapshot& snapshot,
  D50LinearXyz input
);

[[nodiscard]] ColorProgramInvalidation classifyColorProgramParameterChange(
  const ColorProgram& program,
  std::uint32_t parameterIndex
);

[[nodiscard]] ColorProgramInvalidation classifyColorProgramResourceChange(
  const ColorProgram& program,
  std::uint32_t resourceIndex
);

[[nodiscard]] ColorProgramInvalidation classifyColorProgramTopologyChange(
  const ColorProgram& program
);

[[nodiscard]] ExecutionResult describeColorProcessorResources(
  const ColorProcessor& processor,
  ColorProcessorResourcePlan& output
);

[[nodiscard]] ExecutionResult describeColorProcessorConformance(
  const ColorProcessor& processor,
  const ParameterSnapshot& snapshot,
  ExecutionReport& output
);

[[nodiscard]] ExecutionResult materializeColorProcessorResources(
  const ColorProcessor& processor,
  const ParameterSnapshot& snapshot,
  ColorProcessorResourcePayloadSet& output
);

[[nodiscard]] ExecutionResult describeColorProcessorGpuExecutable(
  const ColorProcessor& processor,
  const ParameterSnapshot& snapshot,
  ColorProcessorGpuExecutable& output,
  const ColorProcessorResourceExportMetadata& metadata = {}
);

[[nodiscard]] ExecutionResult compileColorProcessorGpuExecutable(
  const ColorProcessor& processor,
  const ParameterSnapshot& snapshot,
  ColorProcessorGpuExecutable& output,
  const ColorProcessorResourceExportMetadata& metadata = {}
);

[[nodiscard]] GeneratedCpuBackendContract defaultGeneratedCpuBackendContract();

[[nodiscard]] CallableColorFragmentTargetContract defaultMetalCallableColorFragmentTargetContract();

[[nodiscard]] CallableColorFragmentGenerationResult generateCallableColorFragment(
  const ColorProcessor& processor,
  const CallableColorFragmentTargetContract& contract,
  CallableColorFragment& output
);

[[nodiscard]] CallableTargetArtifactGenerationResult compileCallableTargetArtifact(
  const ColorProgram& program,
  const CallableColorFragmentTargetContract& contract,
  std::string_view sourceComputationIdentity = {}
);

[[nodiscard]] std::string colorSpaceIdentity(
  const ColorSpace& colorSpace
);

[[nodiscard]] ColourExecutionPlan planColourExecution(
  const ColourExecutionPlanningRequest& request
);

[[nodiscard]] PreparedColourSampleReadoutPreparationResult prepareColourSampleReadout(
  const ColourSampleReadoutRequest& request
);

[[nodiscard]] ColourSampleReadoutResult readColourSample(
  const PreparedColourSampleReadout& readout,
  RgbF64 sample
);

[[nodiscard]] PreparedColourSampleReadoutDiagnostics colourSampleReadoutDiagnostics();

void resetColourSampleReadoutDiagnosticsForTests();

[[nodiscard]] ExecutionResult describeGeneratedCpuSchedulePlan(
  const GeneratedCpuBackendContract& contract,
  GeneratedCpuSchedulePlan& output
);

[[nodiscard]] ExecutionResult describeColorProcessorGeneratedCpuCompileTarget(
  const ColorProcessor& processor,
  const GeneratedCpuBackendContract& contract,
  GeneratedCpuCompileTarget& output
);

[[nodiscard]] ExecutionResult describeGeneratedCpuSourceArtifact(
  const GeneratedCpuCompileTarget& target,
  std::span<const std::uint8_t> sourceBytes,
  GeneratedCpuSourceArtifact& output
);

[[nodiscard]] ExecutionResult generateColorProcessorCpuSourcePackage(
  const ColorProcessor& processor,
  const ParameterSnapshot& snapshot,
  const GeneratedCpuBackendContract& contract,
  GeneratedCpuSourcePackage& output
);

[[nodiscard]] ExecutionResult encodeColorProcessorResourceExportMessagePack(
  const ColorProcessor& processor,
  const ParameterSnapshot& snapshot,
  std::vector<std::uint8_t>& output,
  const ColorProcessorResourceExportMetadata& metadata = {}
);

[[nodiscard]] ExecutionResult encodeColorProcessorResourceExportCbor(
  const ColorProcessor& processor,
  const ParameterSnapshot& snapshot,
  std::vector<std::uint8_t>& output,
  const ColorProcessorResourceExportMetadata& metadata = {}
);

[[nodiscard]] ExecutionResult encodeColorProcessorGpuExecutableMessagePack(
  const ColorProcessor& processor,
  const ParameterSnapshot& snapshot,
  std::vector<std::uint8_t>& output,
  const ColorProcessorResourceExportMetadata& metadata = {}
);

[[nodiscard]] ExecutionResult encodeColorProcessorGpuExecutableCbor(
  const ColorProcessor& processor,
  const ParameterSnapshot& snapshot,
  std::vector<std::uint8_t>& output,
  const ColorProcessorResourceExportMetadata& metadata = {}
);

[[nodiscard]] RuntimeDevice scalarCpuRuntimeDevice();

[[nodiscard]] RuntimeContextSnapshot emptyRuntimeContextSnapshot();

[[nodiscard]] ExecutionResult encodeColorProgramCbor(
  const ColorProgram& program,
  std::vector<std::uint8_t>& output
);

[[nodiscard]] ExecutionResult readColorAgentProgramCbor(
  std::span<const std::uint8_t> bytes,
  RuntimeProgram& output
);

[[nodiscard]] ExecutionResult validateColorAgentProgram(const RuntimeProgram& program);

[[nodiscard]] std::string runtimeProgramIdentity(const RuntimeProgram& program);

[[nodiscard]] std::string runtimeProgramPackageIdentity(const RuntimeProgram& program);

[[nodiscard]] ExecutionResult prepareRuntimeExecutable(
  const RuntimeProgram& program,
  const RuntimeDevice& device,
  RuntimeExecutable& output,
  const ExecutionPolicy& policy = {}
);

[[nodiscard]] std::string runtimeExecutableIdentity(const RuntimeExecutable& executable);

[[nodiscard]] ParameterBlock defaultRuntimeParameterBlock(const RuntimeProgram& program);

[[nodiscard]] ExecutionResult setRuntimeParameterValue(
  ParameterBlock& block,
  const RuntimeProgram& program,
  std::uint32_t parameterIndex,
  double value
);

[[nodiscard]] ParameterSnapshot captureRuntimeParameterSnapshot(
  const RuntimeProgram& program,
  const ParameterBlock& block
);

[[nodiscard]] ExecutionResult executeRuntimeF32(
  const RuntimeExecutable& executable,
  const ParameterSnapshot& parameters,
  const RuntimeContextSnapshot& context,
  const RuntimeBufferView& source,
  RuntimeBufferView& destination,
  RuntimeExecutionReport& report
);

[[nodiscard]] ExecutionResult encodeRuntimeExecutionReportCbor(
  const RuntimeExecutionReport& report,
  std::vector<std::uint8_t>& output
);

} // namespace ocl::coloragent
