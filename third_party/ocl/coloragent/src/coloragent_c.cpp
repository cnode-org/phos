#include "ocl/coloragent/coloragent_c.h"

#include "ocl/coloragent/coloragent.hpp"
#include "ocl/digest/digest.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <new>
#include <limits>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

struct ocl_coloragent {
};

struct ocl_coloragent_profile {
  ocl::coloragent::ProfileValidationResult validation;
  ocl::coloragent::ProfileInspection inspection;
  std::optional<ocl::coloragent::NamedProfileRecognition> recognition;
};

struct ocl_coloragent_prepared_presentation_destination_binding {
  std::string role;
  std::string provenance;
  std::string bindingIdentity;
};

struct ocl_coloragent_prepared_presentation_destination {
  std::string observationId;
  std::string destinationIdentity;
  std::string outputRepresentation;
  std::string outputRange;
  std::uint32_t renderingIntent = OCL_COLORAGENT_RENDERING_INTENT_RELATIVE_COLORIMETRIC;
  std::uint32_t blackPointCompensation = 0;
  std::vector<std::uint8_t> materialBytes;
  std::string materialIdentity;
  std::vector<std::uint8_t> colorSpaceCbor;
  std::string colorSpaceIdentity;
  ocl_coloragent_prepared_presentation_destination_binding layerContent;
  ocl_coloragent_prepared_presentation_destination_binding physicalDisplay;
};

struct ocl_coloragent_transform {
  ocl_coloragent_transform(
    ocl::coloragent::ColorFrameFormat sourceValue,
    ocl::coloragent::ColorTransformPlan planValue
  ) : source(std::move(sourceValue)), plan(std::move(planValue)) {}

  ocl::coloragent::ColorFrameFormat source;
  ocl::coloragent::ColorTransformPlan plan;
};

struct ocl_coloragent_callable_fragment {
  ocl::coloragent::CallableColorFragment fragment;
  ocl::coloragent::ColorProcessorResourcePayloadSet resourcePayloads;
};

namespace {

ocl_coloragent_icc_profile_status toC(ocl::coloragent::IccProfileStatus status) {
  return static_cast<ocl_coloragent_icc_profile_status>(
    static_cast<std::uint32_t>(status.code)
  );
}

ocl_coloragent_callable_generation_status callableGenerationStatusToC(
  ocl::coloragent::CallableColorFragmentGenerationStatus status
) {
  switch(status) {
    case ocl::coloragent::CallableColorFragmentGenerationStatus::ok:
      return OCL_COLORAGENT_CALLABLE_GENERATION_OK;
    case ocl::coloragent::CallableColorFragmentGenerationStatus::unsupportedTransformTopology:
      return OCL_COLORAGENT_CALLABLE_GENERATION_UNSUPPORTED_TRANSFORM_TOPOLOGY;
    case ocl::coloragent::CallableColorFragmentGenerationStatus::invalidProgram:
      return OCL_COLORAGENT_CALLABLE_GENERATION_INVALID_PROGRAM;
    case ocl::coloragent::CallableColorFragmentGenerationStatus::unsupportedTarget:
      return OCL_COLORAGENT_CALLABLE_GENERATION_UNSUPPORTED_TARGET;
    case ocl::coloragent::CallableColorFragmentGenerationStatus::sourceGenerationFailure:
      return OCL_COLORAGENT_CALLABLE_GENERATION_SOURCE_GENERATION_FAILURE;
    case ocl::coloragent::CallableColorFragmentGenerationStatus::compilationFailure:
      return OCL_COLORAGENT_CALLABLE_GENERATION_COMPILATION_FAILURE;
  }
  return OCL_COLORAGENT_CALLABLE_GENERATION_COMPILATION_FAILURE;
}

ocl::coloragent::ProfileTransferCurve fromC(ocl_coloragent_profile_transfer_curve value) {
  ocl::coloragent::ProfileTransferCurve output;
  output.kind = static_cast<ocl::coloragent::ProfileTransferCurveKind>(value.kind);
  output.paramCount = value.param_count;
  for(std::size_t index = 0; index < output.params.size(); ++index) {
    output.params[index] = value.params[index];
  }
  for(std::size_t index = 0; index < output.sampledTable.size(); ++index) {
    output.sampledTable[index] = value.sampled_table[index];
  }
  return output;
}

std::size_t cSampleBytes(ocl::coloragent::SampleStorage storage) {
  switch(storage) {
    case ocl::coloragent::SampleStorage::u8: return 1;
    case ocl::coloragent::SampleStorage::u16le: return 2;
    case ocl::coloragent::SampleStorage::f32: return 4;
    case ocl::coloragent::SampleStorage::f64: return 8;
  }
  return 0;
}

std::vector<std::byte> expandGraySourceToRgb(
  const void* sourceData,
  std::size_t sourceByteLength,
  std::size_t sourcePixelStrideBytes,
  std::size_t sourceRowStrideBytes,
  std::uint32_t width,
  std::uint32_t height,
  std::size_t sampleBytes
) {
  const auto* sourceBytes = static_cast<const std::byte*>(sourceData);
  std::vector<std::byte> output(
    static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * sampleBytes * 3
  );
  const std::size_t outputPixelStride = sampleBytes * 3;
  const std::size_t outputRowStride = static_cast<std::size_t>(width) * outputPixelStride;
  for(std::uint32_t y = 0; y < height; ++y) {
    for(std::uint32_t x = 0; x < width; ++x) {
      const std::size_t sourceOffset =
        static_cast<std::size_t>(y) * sourceRowStrideBytes +
        static_cast<std::size_t>(x) * sourcePixelStrideBytes;
      if(sourceOffset + sampleBytes > sourceByteLength) {
        throw std::invalid_argument("ColorAgent gray source buffer is too small for wrapper RGB expansion");
      }
      std::byte* destination =
        output.data() +
        static_cast<std::size_t>(y) * outputRowStride +
        static_cast<std::size_t>(x) * outputPixelStride;
      std::memcpy(destination, sourceBytes + sourceOffset, sampleBytes);
      std::memcpy(destination + sampleBytes, sourceBytes + sourceOffset, sampleBytes);
      std::memcpy(destination + sampleBytes * 2, sourceBytes + sourceOffset, sampleBytes);
    }
  }
  return output;
}

ocl::coloragent::MatrixTrcRgbProfile fromC(const ocl_coloragent_matrix_trc_rgb_profile& value) {
  ocl::coloragent::MatrixTrcRgbProfile output;
  for(std::size_t row = 0; row < 3; ++row) {
    for(std::size_t column = 0; column < 4; ++column) {
      output.rgbToD50Xyz[row][column] = value.rgb_to_d50_xyz[row][column];
    }
    output.transfer[row] = fromC(value.transfer[row]);
  }
  return output;
}

ocl::coloragent::IccSamplingPolicy fromC(ocl_coloragent_icc_sampling_policy value) {
  return {
    static_cast<ocl::coloragent::IccSamplingPolicyKind>(value.kind),
    value.grid_points_per_channel,
    value.shaper_samples,
    static_cast<ocl::coloragent::IccCarrierRangePolicy>(value.carrier_range_policy)
  };
}

ocl_coloragent_icc_sampling_policy toC(ocl::coloragent::IccSamplingPolicy value) {
  return {
    static_cast<std::uint32_t>(value.kind),
    value.gridPointsPerChannel,
    value.shaperSamples,
    static_cast<std::uint32_t>(value.carrierRangePolicy)
  };
}

ocl::coloragent::RenderingIntent renderingIntentFromC(std::uint32_t value) {
  switch(value) {
    case OCL_COLORAGENT_RENDERING_INTENT_PERCEPTUAL:
      return ocl::coloragent::RenderingIntent::perceptual;
    case OCL_COLORAGENT_RENDERING_INTENT_RELATIVE_COLORIMETRIC:
      return ocl::coloragent::RenderingIntent::relativeColorimetric;
    case OCL_COLORAGENT_RENDERING_INTENT_SATURATION:
      return ocl::coloragent::RenderingIntent::saturation;
    case OCL_COLORAGENT_RENDERING_INTENT_ABSOLUTE_COLORIMETRIC:
      return ocl::coloragent::RenderingIntent::absoluteColorimetric;
  }
  throw std::invalid_argument("ColorAgent C transform options contain unsupported rendering intent");
}

ocl::coloragent::TransferEncoding transferEncodingFromC(std::uint32_t value) {
  switch(value) {
    case OCL_COLORAGENT_TRANSFER_ENCODING_LINEAR:
      return ocl::coloragent::TransferEncoding::linear;
    case OCL_COLORAGENT_TRANSFER_ENCODING_PROFILE_ENCODED:
      return ocl::coloragent::TransferEncoding::profileEncoded;
  }
  throw std::invalid_argument("ColorAgent C transform options contain unsupported destination transfer encoding");
}

ocl::coloragent::ChannelLayout channelLayoutFromC(std::uint32_t value) {
  switch(value) {
    case OCL_COLORAGENT_CHANNEL_LAYOUT_GRAY:
      return ocl::coloragent::ChannelLayout::gray;
    case OCL_COLORAGENT_CHANNEL_LAYOUT_RGB:
      return ocl::coloragent::ChannelLayout::rgb;
    case OCL_COLORAGENT_CHANNEL_LAYOUT_RGBA:
      return ocl::coloragent::ChannelLayout::rgba;
    case OCL_COLORAGENT_CHANNEL_LAYOUT_CMYK:
      return ocl::coloragent::ChannelLayout::cmyk;
    case OCL_COLORAGENT_CHANNEL_LAYOUT_XYZ:
      return ocl::coloragent::ChannelLayout::xyz;
    case OCL_COLORAGENT_CHANNEL_LAYOUT_LAB:
      return ocl::coloragent::ChannelLayout::lab;
  }
  throw std::invalid_argument("ColorAgent C transform options contain unsupported destination channel layout");
}

ocl::coloragent::SampleStorage descriptorSampleStorageFromC(std::uint32_t value) {
  switch(value) {
    case OCL_COLORAGENT_DESCRIPTOR_SAMPLE_STORAGE_U8:
      return ocl::coloragent::SampleStorage::u8;
    case OCL_COLORAGENT_DESCRIPTOR_SAMPLE_STORAGE_U16LE:
      return ocl::coloragent::SampleStorage::u16le;
    case OCL_COLORAGENT_DESCRIPTOR_SAMPLE_STORAGE_F32:
      return ocl::coloragent::SampleStorage::f32;
    case OCL_COLORAGENT_DESCRIPTOR_SAMPLE_STORAGE_F64:
      return ocl::coloragent::SampleStorage::f64;
  }
  throw std::invalid_argument("ColorAgent C transform options contain unsupported destination sample storage");
}

std::uint32_t descriptorSampleStorageToC(ocl::coloragent::SampleStorage value) {
  switch(value) {
    case ocl::coloragent::SampleStorage::u8:
      return OCL_COLORAGENT_DESCRIPTOR_SAMPLE_STORAGE_U8;
    case ocl::coloragent::SampleStorage::u16le:
      return OCL_COLORAGENT_DESCRIPTOR_SAMPLE_STORAGE_U16LE;
    case ocl::coloragent::SampleStorage::f32:
      return OCL_COLORAGENT_DESCRIPTOR_SAMPLE_STORAGE_F32;
    case ocl::coloragent::SampleStorage::f64:
      return OCL_COLORAGENT_DESCRIPTOR_SAMPLE_STORAGE_F64;
  }
  return OCL_COLORAGENT_DESCRIPTOR_SAMPLE_STORAGE_UNSPECIFIED;
}

std::uint32_t transferEncodingToC(ocl::coloragent::TransferEncoding value) {
  switch(value) {
    case ocl::coloragent::TransferEncoding::linear:
      return OCL_COLORAGENT_TRANSFER_ENCODING_LINEAR;
    case ocl::coloragent::TransferEncoding::profileEncoded:
      return OCL_COLORAGENT_TRANSFER_ENCODING_PROFILE_ENCODED;
  }
  return OCL_COLORAGENT_TRANSFER_ENCODING_UNSPECIFIED;
}

std::uint32_t channelLayoutToC(ocl::coloragent::ChannelLayout value) {
  switch(value) {
    case ocl::coloragent::ChannelLayout::gray:
      return OCL_COLORAGENT_CHANNEL_LAYOUT_GRAY;
    case ocl::coloragent::ChannelLayout::rgb:
      return OCL_COLORAGENT_CHANNEL_LAYOUT_RGB;
    case ocl::coloragent::ChannelLayout::rgba:
      return OCL_COLORAGENT_CHANNEL_LAYOUT_RGBA;
    case ocl::coloragent::ChannelLayout::xyz:
      return OCL_COLORAGENT_CHANNEL_LAYOUT_XYZ;
    case ocl::coloragent::ChannelLayout::lab:
      return OCL_COLORAGENT_CHANNEL_LAYOUT_LAB;
    case ocl::coloragent::ChannelLayout::cmyk:
      return OCL_COLORAGENT_CHANNEL_LAYOUT_CMYK;
  }
  return OCL_COLORAGENT_CHANNEL_LAYOUT_UNSPECIFIED;
}

std::uint32_t renderingIntentToC(ocl::coloragent::RenderingIntent value) {
  switch(value) {
    case ocl::coloragent::RenderingIntent::perceptual:
      return OCL_COLORAGENT_RENDERING_INTENT_PERCEPTUAL;
    case ocl::coloragent::RenderingIntent::relativeColorimetric:
      return OCL_COLORAGENT_RENDERING_INTENT_RELATIVE_COLORIMETRIC;
    case ocl::coloragent::RenderingIntent::saturation:
      return OCL_COLORAGENT_RENDERING_INTENT_SATURATION;
    case ocl::coloragent::RenderingIntent::absoluteColorimetric:
      return OCL_COLORAGENT_RENDERING_INTENT_ABSOLUTE_COLORIMETRIC;
  }
  return OCL_COLORAGENT_RENDERING_INTENT_RELATIVE_COLORIMETRIC;
}

std::uint32_t transformProgramKindToC(ocl::coloragent::TransformProgramKind kind) {
  switch(kind) {
    case ocl::coloragent::TransformProgramKind::matrixShaperGray:
      return OCL_COLORAGENT_TRANSFORM_PROGRAM_MATRIX_SHAPER_GRAY;
    case ocl::coloragent::TransformProgramKind::matrixShaperRgb:
      return OCL_COLORAGENT_TRANSFORM_PROGRAM_MATRIX_SHAPER_RGB;
    case ocl::coloragent::TransformProgramKind::lutRgb:
      return OCL_COLORAGENT_TRANSFORM_PROGRAM_LUT_RGB;
    case ocl::coloragent::TransformProgramKind::lutPcsToDevice:
      return OCL_COLORAGENT_TRANSFORM_PROGRAM_LUT_PCS_TO_DEVICE;
  }
  return OCL_COLORAGENT_TRANSFORM_PROGRAM_UNKNOWN;
}

std::size_t transformProgramParametricParameterCount(std::uint32_t functionType) {
  switch(functionType) {
    case 0: return 1;
    case 1: return 3;
    case 2: return 4;
    case 3: return 5;
    case 4: return 7;
    default: return 0;
  }
}

ocl_coloragent_transform_program_tone_curve transformProgramToneCurveToC(
  const ocl::coloragent::ToneCurveInfo& value
) {
  ocl_coloragent_transform_program_tone_curve output{};
  output.gamma = value.gamma;
  output.function_type = value.functionType;
  output.parameter_count = value.kind == ocl::coloragent::ToneCurveKind::parametric
    ? transformProgramParametricParameterCount(value.functionType)
    : 0;
  for(std::size_t index = 0; index < value.parameters.size(); ++index) {
    output.parameters[index] = value.parameters[index];
  }
  output.table_entry_count = value.tableEntryCount;
  switch(value.kind) {
    case ocl::coloragent::ToneCurveKind::identity:
      output.kind = OCL_COLORAGENT_PROFILE_TRANSFER_IDENTITY;
      output.parameter_count = 1;
      output.parameters[0] = 1.0;
      break;
    case ocl::coloragent::ToneCurveKind::gamma:
      output.kind = OCL_COLORAGENT_PROFILE_TRANSFER_GAMMA;
      output.parameter_count = 1;
      output.parameters[0] = value.gamma;
      break;
    case ocl::coloragent::ToneCurveKind::table:
      output.kind = OCL_COLORAGENT_PROFILE_TRANSFER_SAMPLED_CURVE;
      break;
    case ocl::coloragent::ToneCurveKind::parametric:
      output.kind = OCL_COLORAGENT_PROFILE_TRANSFER_PARAMETRIC_0 + value.functionType;
      break;
  }
  return output;
}

ocl_coloragent_transform_program_matrix3 transformProgramMatrixToC(
  const ocl::coloragent::Matrix3& value
) {
  ocl_coloragent_transform_program_matrix3 output{};
  for(std::size_t index = 0; index < value.values.size(); ++index) {
    output.values[index] = value.values[index];
  }
  return output;
}

ocl_coloragent_xy_chromaticity xyChromaticityToC(
  const std::optional<ocl::coloragent::XyChromaticity>& value
) {
  if(!value) {
    return {};
  }
  return { 1u, value->x, value->y };
}

ocl_coloragent_profile_chromaticities profileChromaticitiesToC(
  const ocl::coloragent::ProfileChromaticities& value
) {
  return {
    xyChromaticityToC(value.red),
    xyChromaticityToC(value.green),
    xyChromaticityToC(value.blue),
    xyChromaticityToC(value.white)
  };
}

ocl_coloragent_profile_gamut_vertex gamutVertexToC(
  const ocl::coloragent::ProfileGamutVertex& value
) {
  return {
    value.x,
    value.y,
    value.z,
    value.sourceR,
    value.sourceG,
    value.sourceB,
    value.displayR,
    value.displayG,
    value.displayB
  };
}

ocl::coloragent::ProfileGamutCoordinateSpace gamutCoordinateSpaceFromC(std::uint32_t value) {
  switch(value) {
    case OCL_COLORAGENT_PROFILE_GAMUT_XYZ:
      return ocl::coloragent::ProfileGamutCoordinateSpace::xyz;
    case OCL_COLORAGENT_PROFILE_GAMUT_XYY:
      return ocl::coloragent::ProfileGamutCoordinateSpace::xyy;
    case OCL_COLORAGENT_PROFILE_GAMUT_LAB:
      return ocl::coloragent::ProfileGamutCoordinateSpace::lab;
    case OCL_COLORAGENT_PROFILE_GAMUT_LUV:
      return ocl::coloragent::ProfileGamutCoordinateSpace::luv;
    case OCL_COLORAGENT_PROFILE_GAMUT_YUV:
      return ocl::coloragent::ProfileGamutCoordinateSpace::yuv;
    default:
      throw std::invalid_argument("unknown gamut coordinate space");
  }
}

std::uint32_t gamutCoordinateSpaceToC(ocl::coloragent::ProfileGamutCoordinateSpace value) {
  switch(value) {
    case ocl::coloragent::ProfileGamutCoordinateSpace::xyz:
      return OCL_COLORAGENT_PROFILE_GAMUT_XYZ;
    case ocl::coloragent::ProfileGamutCoordinateSpace::xyy:
      return OCL_COLORAGENT_PROFILE_GAMUT_XYY;
    case ocl::coloragent::ProfileGamutCoordinateSpace::lab:
      return OCL_COLORAGENT_PROFILE_GAMUT_LAB;
    case ocl::coloragent::ProfileGamutCoordinateSpace::luv:
      return OCL_COLORAGENT_PROFILE_GAMUT_LUV;
    case ocl::coloragent::ProfileGamutCoordinateSpace::yuv:
      return OCL_COLORAGENT_PROFILE_GAMUT_YUV;
  }
  return OCL_COLORAGENT_PROFILE_GAMUT_XYZ;
}

ocl::coloragent::ProfileInfoCard profileInfoCardFor(const ocl_coloragent_profile* profile) {
  return ocl::coloragent::profileInfoCard(profile->inspection, profile->recognition);
}

ocl::coloragent::SourceProfile sourceProfileFromC(
  const ocl_coloragent_profile* sourceProfile
) {
  if(sourceProfile == nullptr) {
    throw std::invalid_argument("ColorAgent C transform compilation requires a source profile handle");
  }
  ocl::coloragent::SourceProfile sourceProfileView;
  sourceProfileView.iccProfile =
    std::span<const std::uint8_t>(sourceProfile->validation.normalizedBytes);
  return sourceProfileView;
}

ocl::coloragent::TransformOptions transformOptionsFromC(
  ocl_coloragent_transform_compile_options value
) {
  ocl::coloragent::TransformOptions options;
  if(value.destination_profile != nullptr) {
    options.destination.profile = value.destination_profile;
  }
  if(value.destination_transfer_encoding != OCL_COLORAGENT_TRANSFER_ENCODING_UNSPECIFIED) {
    options.destination.transferEncoding =
      transferEncodingFromC(value.destination_transfer_encoding);
  }
  if(value.destination_channel_layout != OCL_COLORAGENT_CHANNEL_LAYOUT_UNSPECIFIED) {
    options.destination.channelLayout =
      channelLayoutFromC(value.destination_channel_layout);
  }
  if(value.destination_sample_storage != OCL_COLORAGENT_DESCRIPTOR_SAMPLE_STORAGE_UNSPECIFIED) {
    options.destination.sampleStorage =
      descriptorSampleStorageFromC(value.destination_sample_storage);
  }
  options.renderingIntent = renderingIntentFromC(value.rendering_intent);
  options.blackPointCompensation = value.black_point_compensation != 0;
  return options;
}

bool bufferViewFits(std::size_t len, std::size_t stride, std::size_t pixelCount, std::size_t channels) {
  if(pixelCount == 0) {
    return true;
  }
  if(stride < channels) {
    return false;
  }
  if(pixelCount - 1 > std::numeric_limits<std::size_t>::max() / stride) {
    return false;
  }
  const std::size_t lastOffset = (pixelCount - 1) * stride;
  if(lastOffset > std::numeric_limits<std::size_t>::max() - channels) {
    return false;
  }
  return len >= lastOffset + channels;
}

bool rowWidthFits(std::size_t width, std::size_t pixelStride, std::size_t channels, std::size_t& rowWidth) {
  if(width == 0) {
    rowWidth = 0;
    return true;
  }
  if(pixelStride < channels) {
    return false;
  }
  if(width - 1 > std::numeric_limits<std::size_t>::max() / pixelStride) {
    return false;
  }
  const std::size_t lastOffset = (width - 1) * pixelStride;
  if(lastOffset > std::numeric_limits<std::size_t>::max() - channels) {
    return false;
  }
  rowWidth = lastOffset + channels;
  return true;
}

bool imageViewFits(
  std::size_t len,
  std::size_t pixelStride,
  std::size_t rowStride,
  std::uint32_t width,
  std::uint32_t height,
  std::size_t channels
) {
  if(width == 0 || height == 0) {
    return true;
  }
  std::size_t rowWidth = 0;
  if(!rowWidthFits(width, pixelStride, channels, rowWidth) || rowStride < rowWidth) {
    return false;
  }
  if(static_cast<std::size_t>(height - 1) > std::numeric_limits<std::size_t>::max() / rowStride) {
    return false;
  }
  const std::size_t lastRowOffset = static_cast<std::size_t>(height - 1) * rowStride;
  if(lastRowOffset > std::numeric_limits<std::size_t>::max() - rowWidth) {
    return false;
  }
  return len >= lastRowOffset + rowWidth;
}

bool sameDimensions(ocl_coloragent_u8_image_view source, ocl_coloragent_rgb_f64_image_view output) {
  return source.width == output.width && source.height == output.height;
}

bool sameDimensions(ocl_coloragent_u16le_image_view source, ocl_coloragent_rgb_f64_image_view output) {
  return source.width == output.width && source.height == output.height;
}

bool sameDimensions(ocl_coloragent_f32_image_view source, ocl_coloragent_rgb_f64_image_view output) {
  return source.width == output.width && source.height == output.height;
}

bool sameDimensions(ocl_coloragent_f64_image_view source, ocl_coloragent_rgb_f64_image_view output) {
  return source.width == output.width && source.height == output.height;
}

bool sameDimensions(ocl_coloragent_u8_image_view source, ocl_coloragent_rgba_u8_image_view output) {
  return source.width == output.width && source.height == output.height;
}

bool sameDimensions(ocl_coloragent_u16le_image_view source, ocl_coloragent_rgba_u8_image_view output) {
  return source.width == output.width && source.height == output.height;
}

bool sameDimensions(ocl_coloragent_f32_image_view source, ocl_coloragent_rgba_u8_image_view output) {
  return source.width == output.width && source.height == output.height;
}

bool sameDimensions(ocl_coloragent_f64_image_view source, ocl_coloragent_rgba_u8_image_view output) {
  return source.width == output.width && source.height == output.height;
}

bool sameDimensions(ocl_coloragent_const_rgb_f64_image_view source, ocl_coloragent_rgba_u8_image_view output) {
  return source.width == output.width && source.height == output.height;
}

bool sameDimensions(ocl_coloragent_const_f64_image_view source, ocl_coloragent_rgba_u8_image_view output) {
  return source.width == output.width && source.height == output.height;
}

bool transformSourceStorageMatches(
  const ocl_coloragent_transform* transform,
  ocl::coloragent::SampleStorage storage
) {
  return transform->source.sampleStorage == storage;
}

bool transformOutputCanWriteRgbaU8(const ocl_coloragent_transform* transform) {
  if(transform == nullptr || !transform->plan.transformProgram) {
    return false;
  }
  const ocl::coloragent::DestinationSpec& destination =
    transform->plan.transformProgram->destination;
  return destination.channelLayout == ocl::coloragent::ChannelLayout::rgba &&
    destination.sampleStorage == ocl::coloragent::SampleStorage::u8;
}

ocl::coloragent::ColorFrameFormat fromC(const ocl_coloragent_color_frame_format& value) {
  ocl::coloragent::ColorFrameFormat output;
  output.width = value.width;
  output.height = value.height;
  output.bitDepth = value.bit_depth;
  switch(value.sample_storage) {
    case OCL_COLORAGENT_SAMPLE_STORAGE_U8:
      output.sampleStorage = ocl::coloragent::SampleStorage::u8;
      break;
    case OCL_COLORAGENT_SAMPLE_STORAGE_U16LE:
      output.sampleStorage = ocl::coloragent::SampleStorage::u16le;
      break;
    case OCL_COLORAGENT_SAMPLE_STORAGE_F32:
      output.sampleStorage = ocl::coloragent::SampleStorage::f32;
      break;
    case OCL_COLORAGENT_SAMPLE_STORAGE_F64:
      output.sampleStorage = ocl::coloragent::SampleStorage::f64;
      break;
    default:
      throw std::invalid_argument("ColorAgent C frame format contains unsupported sample storage");
  }
  output.bands.reserve(value.band_count);
  for(std::size_t index = 0; index < value.band_count; ++index) {
    if(value.bands == nullptr || value.bands[index] == nullptr) {
      throw std::invalid_argument("ColorAgent C frame format contains a null band");
    }
    output.bands.emplace_back(value.bands[index]);
  }
  return output;
}

std::size_t copyString(const std::string& value, char* output, std::size_t outputLen) {
  if(output != nullptr && outputLen > 0) {
    const std::size_t copyLen = value.size() < outputLen - 1 ? value.size() : outputLen - 1;
    std::memcpy(output, value.data(), copyLen);
    output[copyLen] = '\0';
  }
  return value.size();
}

ocl_coloragent_icc_profile_status copyBytes(
  std::span<const std::uint8_t> bytes,
  std::uint8_t* output,
  std::size_t outputLen
) {
  if(output == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(outputLen < bytes.size()) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  if(!bytes.empty()) {
    std::memcpy(output, bytes.data(), bytes.size());
  }
  return OCL_COLORAGENT_ICC_PROFILE_OK;
}

std::vector<std::uint8_t> bytesOfText(std::string_view text) {
  return { text.begin(), text.end() };
}

bool validRenderingIntent(std::uint32_t value) {
  switch(value) {
    case OCL_COLORAGENT_RENDERING_INTENT_PERCEPTUAL:
    case OCL_COLORAGENT_RENDERING_INTENT_RELATIVE_COLORIMETRIC:
    case OCL_COLORAGENT_RENDERING_INTENT_SATURATION:
    case OCL_COLORAGENT_RENDERING_INTENT_ABSOLUTE_COLORIMETRIC:
      return true;
    default:
      return false;
  }
}

std::string bindingIdentityInput(
  std::string_view materialIdentity,
  std::string_view colorSpaceIdentity,
  std::string_view role,
  std::string_view provenance
) {
  std::ostringstream out;
  out
    << "coloragent-prepared-presentation-destination-binding@1\n"
    << "role=" << role << "\n"
    << "provenance=" << provenance << "\n"
    << "material=" << materialIdentity << "\n"
    << "colorSpace=" << colorSpaceIdentity << "\n";
  return out.str();
}

std::string bindingIdentity(
  std::string_view materialIdentity,
  std::string_view colorSpaceIdentity,
  std::string_view role,
  std::string_view provenance
) {
  return ocl::digest::blake3PrefixedBase58b12(
    "cpb",
    bytesOfText(bindingIdentityInput(materialIdentity, colorSpaceIdentity, role, provenance))
  );
}

std::string presentationDestinationIdentityInput(
  std::string_view layerBindingIdentity,
  std::string_view physicalDisplayBindingIdentity,
  std::string_view outputRepresentation,
  std::string_view outputRange,
  std::uint32_t renderingIntent,
  std::uint32_t blackPointCompensation
) {
  std::ostringstream out;
  out
    << "coloragent-prepared-presentation-destination@2\n"
    << "layer_content_binding=" << layerBindingIdentity << "\n"
    << "physical_display_binding=" << physicalDisplayBindingIdentity << "\n"
    << "output_representation=" << outputRepresentation << "\n"
    << "output_range=" << outputRange << "\n"
    << "rendering_intent=" << renderingIntent << "\n"
    << "black_point_compensation=" << blackPointCompensation << "\n";
  return out.str();
}

std::string presentationDestinationIdentity(
  std::string_view layerBindingIdentity,
  std::string_view physicalDisplayBindingIdentity,
  std::string_view outputRepresentation,
  std::string_view outputRange,
  std::uint32_t renderingIntent,
  std::uint32_t blackPointCompensation
) {
  return ocl::digest::blake3PrefixedBase58b12(
    "cpd",
    bytesOfText(
      presentationDestinationIdentityInput(
        layerBindingIdentity,
        physicalDisplayBindingIdentity,
        outputRepresentation,
        outputRange,
        renderingIntent,
        blackPointCompensation
      )
    )
  );
}

ocl_coloragent_icc_profile_status copyArtifact(
  const ocl::coloragent::IccProfileArtifact& artifact,
  std::uint8_t* output,
  std::size_t outputLen,
  std::size_t* written,
  char* identity,
  std::size_t identityLen,
  std::size_t* identityWritten
) {
  if(written != nullptr) {
    *written = artifact.normalizedBytes.size();
  }
  if(identityWritten != nullptr) {
    *identityWritten = artifact.identity.size();
  }
  if(output != nullptr && outputLen < artifact.normalizedBytes.size()) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  if(identity != nullptr && identityLen <= artifact.identity.size()) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  if(output != nullptr && !artifact.normalizedBytes.empty()) {
    std::memcpy(output, artifact.normalizedBytes.data(), artifact.normalizedBytes.size());
  }
  copyString(artifact.identity, identity, identityLen);
  return OCL_COLORAGENT_ICC_PROFILE_OK;
}

bool knownExecutionPolicy(ocl_coloragent_execution_policy policy) {
  return
    policy.executor <= OCL_COLORAGENT_EXECUTION_EXECUTOR_GPU &&
    policy.parallelism <= OCL_COLORAGENT_EXECUTION_PARALLELISM_COLORAGENT_OWNED &&
    policy.precision <= OCL_COLORAGENT_EXECUTION_PRECISION_FAST &&
    policy.conformance <= OCL_COLORAGENT_EXECUTION_CONFORMANCE_IMPLEMENTATION_DEFINED;
}

bool scalarReferencePolicySupported(ocl_coloragent_execution_policy policy) {
  return
    (policy.executor == OCL_COLORAGENT_EXECUTION_EXECUTOR_AUTOMATIC ||
     policy.executor == OCL_COLORAGENT_EXECUTION_EXECUTOR_SCALAR_CPU ||
     policy.executor == OCL_COLORAGENT_EXECUTION_EXECUTOR_CPU) &&
    policy.parallelism == OCL_COLORAGENT_EXECUTION_PARALLELISM_CALLER_OWNED &&
    policy.precision == OCL_COLORAGENT_EXECUTION_PRECISION_STRICT &&
    policy.conformance == OCL_COLORAGENT_EXECUTION_CONFORMANCE_REFERENCE;
}

std::uint32_t resolvedExecutorForReport(ocl_coloragent_execution_policy policy) {
  if(policy.executor == OCL_COLORAGENT_EXECUTION_EXECUTOR_AUTOMATIC ||
     policy.executor == OCL_COLORAGENT_EXECUTION_EXECUTOR_CPU) {
    return OCL_COLORAGENT_EXECUTION_EXECUTOR_SCALAR_CPU;
  }
  return policy.executor;
}

ocl::coloragent::ExecutionPolicy executionPolicyFromC(ocl_coloragent_execution_policy value) {
  ocl::coloragent::ExecutionPolicy output;
  switch(value.executor) {
    case OCL_COLORAGENT_EXECUTION_EXECUTOR_AUTOMATIC:
      output.executor = ocl::coloragent::ExecutionExecutor::automatic;
      break;
    case OCL_COLORAGENT_EXECUTION_EXECUTOR_SCALAR_CPU:
      output.executor = ocl::coloragent::ExecutionExecutor::scalarCpu;
      break;
    case OCL_COLORAGENT_EXECUTION_EXECUTOR_CPU:
      output.executor = ocl::coloragent::ExecutionExecutor::cpu;
      break;
    case OCL_COLORAGENT_EXECUTION_EXECUTOR_GPU:
      output.executor = ocl::coloragent::ExecutionExecutor::gpu;
      break;
    default:
      throw std::invalid_argument("ColorAgent C execution policy contains unsupported executor");
  }
  switch(value.parallelism) {
    case OCL_COLORAGENT_EXECUTION_PARALLELISM_CALLER_OWNED:
      output.parallelism = ocl::coloragent::ExecutionParallelism::callerOwned;
      break;
    case OCL_COLORAGENT_EXECUTION_PARALLELISM_COLORAGENT_OWNED:
      output.parallelism = ocl::coloragent::ExecutionParallelism::coloragentOwned;
      break;
    default:
      throw std::invalid_argument("ColorAgent C execution policy contains unsupported parallelism");
  }
  switch(value.precision) {
    case OCL_COLORAGENT_EXECUTION_PRECISION_STRICT:
      output.precision = ocl::coloragent::ExecutionPrecision::strict;
      break;
    case OCL_COLORAGENT_EXECUTION_PRECISION_BALANCED:
      output.precision = ocl::coloragent::ExecutionPrecision::balanced;
      break;
    case OCL_COLORAGENT_EXECUTION_PRECISION_FAST:
      output.precision = ocl::coloragent::ExecutionPrecision::fast;
      break;
    default:
      throw std::invalid_argument("ColorAgent C execution policy contains unsupported precision");
  }
  switch(value.conformance) {
    case OCL_COLORAGENT_EXECUTION_CONFORMANCE_REFERENCE:
      output.conformance = ocl::coloragent::ExecutionConformance::reference;
      break;
    case OCL_COLORAGENT_EXECUTION_CONFORMANCE_BOUNDED:
      output.conformance = ocl::coloragent::ExecutionConformance::bounded;
      break;
    case OCL_COLORAGENT_EXECUTION_CONFORMANCE_IMPLEMENTATION_DEFINED:
      output.conformance = ocl::coloragent::ExecutionConformance::implementationDefined;
      break;
    default:
      throw std::invalid_argument("ColorAgent C execution policy contains unsupported conformance");
  }
  return output;
}

std::uint32_t executionStatusToC(ocl::coloragent::ExecutionStatus status) {
  switch(status) {
    case ocl::coloragent::ExecutionStatus::ok:
      return OCL_COLORAGENT_EXECUTION_STATUS_OK;
    case ocl::coloragent::ExecutionStatus::unsupported:
      return OCL_COLORAGENT_EXECUTION_STATUS_UNSUPPORTED;
    case ocl::coloragent::ExecutionStatus::invalidPolicy:
      return OCL_COLORAGENT_EXECUTION_STATUS_INVALID_POLICY;
    case ocl::coloragent::ExecutionStatus::invalidBuffer:
      return OCL_COLORAGENT_EXECUTION_STATUS_INVALID_BUFFER;
    case ocl::coloragent::ExecutionStatus::unavailable:
      return OCL_COLORAGENT_EXECUTION_STATUS_UNAVAILABLE;
    case ocl::coloragent::ExecutionStatus::unsupportedTransformTopology:
      return OCL_COLORAGENT_EXECUTION_STATUS_UNSUPPORTED_TRANSFORM_TOPOLOGY;
    case ocl::coloragent::ExecutionStatus::invalidProgram:
      return OCL_COLORAGENT_EXECUTION_STATUS_INVALID_PROGRAM;
    case ocl::coloragent::ExecutionStatus::unsupportedTarget:
      return OCL_COLORAGENT_EXECUTION_STATUS_UNSUPPORTED_TARGET;
    case ocl::coloragent::ExecutionStatus::sourceGenerationFailure:
      return OCL_COLORAGENT_EXECUTION_STATUS_SOURCE_GENERATION_FAILURE;
    case ocl::coloragent::ExecutionStatus::compilationFailure:
      return OCL_COLORAGENT_EXECUTION_STATUS_COMPILATION_FAILURE;
  }
  return OCL_COLORAGENT_EXECUTION_STATUS_UNAVAILABLE;
}

ocl_coloragent_callable_generation_status callableStatusToC(
  const ocl::coloragent::ExecutionResult& result,
  ocl_coloragent_callable_generation_status fallback
) {
  if(result.ok()) {
    return OCL_COLORAGENT_CALLABLE_GENERATION_OK;
  }
  switch(result.status) {
    case ocl::coloragent::ExecutionStatus::ok:
      return OCL_COLORAGENT_CALLABLE_GENERATION_OK;
    case ocl::coloragent::ExecutionStatus::unsupported:
    case ocl::coloragent::ExecutionStatus::unsupportedTransformTopology:
      return OCL_COLORAGENT_CALLABLE_GENERATION_UNSUPPORTED_TRANSFORM_TOPOLOGY;
    case ocl::coloragent::ExecutionStatus::invalidPolicy:
    case ocl::coloragent::ExecutionStatus::invalidBuffer:
    case ocl::coloragent::ExecutionStatus::invalidProgram:
      return OCL_COLORAGENT_CALLABLE_GENERATION_INVALID_PROGRAM;
    case ocl::coloragent::ExecutionStatus::unavailable:
    case ocl::coloragent::ExecutionStatus::unsupportedTarget:
      return OCL_COLORAGENT_CALLABLE_GENERATION_UNSUPPORTED_TARGET;
    case ocl::coloragent::ExecutionStatus::sourceGenerationFailure:
      return OCL_COLORAGENT_CALLABLE_GENERATION_SOURCE_GENERATION_FAILURE;
    case ocl::coloragent::ExecutionStatus::compilationFailure:
      return OCL_COLORAGENT_CALLABLE_GENERATION_COMPILATION_FAILURE;
  }
  return fallback;
}

ocl_coloragent_callable_generation_status callableLoweringStatusToC(
  const ocl::coloragent::ExecutionResult& result
) {
  return callableStatusToC(result, OCL_COLORAGENT_CALLABLE_GENERATION_INVALID_PROGRAM);
}

ocl_coloragent_callable_generation_status callableProcessorCompileStatusToC(
  const ocl::coloragent::ExecutionResult& result
) {
  if(result.ok()) {
    return OCL_COLORAGENT_CALLABLE_GENERATION_OK;
  }
  switch(result.status) {
    case ocl::coloragent::ExecutionStatus::ok:
      return OCL_COLORAGENT_CALLABLE_GENERATION_OK;
    case ocl::coloragent::ExecutionStatus::unsupported:
    case ocl::coloragent::ExecutionStatus::unavailable:
    case ocl::coloragent::ExecutionStatus::unsupportedTarget:
      return OCL_COLORAGENT_CALLABLE_GENERATION_UNSUPPORTED_TARGET;
    case ocl::coloragent::ExecutionStatus::sourceGenerationFailure:
      return OCL_COLORAGENT_CALLABLE_GENERATION_SOURCE_GENERATION_FAILURE;
    case ocl::coloragent::ExecutionStatus::compilationFailure:
      return OCL_COLORAGENT_CALLABLE_GENERATION_COMPILATION_FAILURE;
    case ocl::coloragent::ExecutionStatus::unsupportedTransformTopology:
      return OCL_COLORAGENT_CALLABLE_GENERATION_UNSUPPORTED_TRANSFORM_TOPOLOGY;
    case ocl::coloragent::ExecutionStatus::invalidPolicy:
    case ocl::coloragent::ExecutionStatus::invalidBuffer:
    case ocl::coloragent::ExecutionStatus::invalidProgram:
      return OCL_COLORAGENT_CALLABLE_GENERATION_INVALID_PROGRAM;
  }
  return OCL_COLORAGENT_CALLABLE_GENERATION_UNSUPPORTED_TARGET;
}

ocl_coloragent_callable_generation_status callableFragmentStatusToC(
  const ocl::coloragent::CallableColorFragmentGenerationResult& result
) {
  if(result.ok()) {
    return OCL_COLORAGENT_CALLABLE_GENERATION_OK;
  }
  return callableGenerationStatusToC(result.status);
}

std::uint32_t transformProgramOperationKindToC(ocl::coloragent::TransformProgramOperationKind kind) {
  switch(kind) {
    case ocl::coloragent::TransformProgramOperationKind::inputTransferCurves:
      return OCL_COLORAGENT_TRANSFORM_PROGRAM_OPERATION_INPUT_TRANSFER_CURVES;
    case ocl::coloragent::TransformProgramOperationKind::grayToRgbNeutral:
      return OCL_COLORAGENT_TRANSFORM_PROGRAM_OPERATION_GRAY_TO_RGB_NEUTRAL;
    case ocl::coloragent::TransformProgramOperationKind::sourceToPcsD50Matrix:
      return OCL_COLORAGENT_TRANSFORM_PROGRAM_OPERATION_SOURCE_TO_PCS_D50_MATRIX;
    case ocl::coloragent::TransformProgramOperationKind::pcsD50ToDestinationMatrix:
      return OCL_COLORAGENT_TRANSFORM_PROGRAM_OPERATION_PCS_D50_TO_DESTINATION_MATRIX;
    case ocl::coloragent::TransformProgramOperationKind::pcsD50XyzToLab:
      return OCL_COLORAGENT_TRANSFORM_PROGRAM_OPERATION_PCS_D50_XYZ_TO_LAB;
    case ocl::coloragent::TransformProgramOperationKind::destinationToDisplaySrgbMatrix:
      return OCL_COLORAGENT_TRANSFORM_PROGRAM_OPERATION_DESTINATION_TO_DISPLAY_SRGB_MATRIX;
    case ocl::coloragent::TransformProgramOperationKind::outputEncoding:
      return OCL_COLORAGENT_TRANSFORM_PROGRAM_OPERATION_OUTPUT_ENCODING;
    case ocl::coloragent::TransformProgramOperationKind::lutClut:
      return OCL_COLORAGENT_TRANSFORM_PROGRAM_OPERATION_LUT_CLUT;
  }
  return OCL_COLORAGENT_TRANSFORM_PROGRAM_OPERATION_UNKNOWN;
}

std::uint32_t transformProgramStageRoleToC(ocl::coloragent::TransformProgramStageRole role) {
  switch(role) {
    case ocl::coloragent::TransformProgramStageRole::unspecified:
      return OCL_COLORAGENT_TRANSFORM_PROGRAM_STAGE_ROLE_UNSPECIFIED;
    case ocl::coloragent::TransformProgramStageRole::sourceTransferCurves:
      return OCL_COLORAGENT_TRANSFORM_PROGRAM_STAGE_ROLE_SOURCE_TRANSFER_CURVES;
    case ocl::coloragent::TransformProgramStageRole::grayToRgbNeutral:
      return OCL_COLORAGENT_TRANSFORM_PROGRAM_STAGE_ROLE_GRAY_TO_RGB_NEUTRAL;
    case ocl::coloragent::TransformProgramStageRole::sourceToPcsD50Matrix:
      return OCL_COLORAGENT_TRANSFORM_PROGRAM_STAGE_ROLE_SOURCE_TO_PCS_D50_MATRIX;
    case ocl::coloragent::TransformProgramStageRole::pcsD50ToDestinationMatrix:
      return OCL_COLORAGENT_TRANSFORM_PROGRAM_STAGE_ROLE_PCS_D50_TO_DESTINATION_MATRIX;
    case ocl::coloragent::TransformProgramStageRole::pcsD50XyzToLab:
      return OCL_COLORAGENT_TRANSFORM_PROGRAM_STAGE_ROLE_PCS_D50_XYZ_TO_LAB;
    case ocl::coloragent::TransformProgramStageRole::destinationToDisplaySrgbMatrix:
      return OCL_COLORAGENT_TRANSFORM_PROGRAM_STAGE_ROLE_DESTINATION_TO_DISPLAY_SRGB_MATRIX;
    case ocl::coloragent::TransformProgramStageRole::outputEncoding:
      return OCL_COLORAGENT_TRANSFORM_PROGRAM_STAGE_ROLE_OUTPUT_ENCODING;
    case ocl::coloragent::TransformProgramStageRole::iccAtoBInputCurves:
      return OCL_COLORAGENT_TRANSFORM_PROGRAM_STAGE_ROLE_ICC_ATOB_INPUT_CURVES;
    case ocl::coloragent::TransformProgramStageRole::iccAtoBClut:
      return OCL_COLORAGENT_TRANSFORM_PROGRAM_STAGE_ROLE_ICC_ATOB_CLUT;
    case ocl::coloragent::TransformProgramStageRole::iccAtoBMiddleCurves:
      return OCL_COLORAGENT_TRANSFORM_PROGRAM_STAGE_ROLE_ICC_ATOB_MIDDLE_CURVES;
    case ocl::coloragent::TransformProgramStageRole::iccAtoBMatrix:
      return OCL_COLORAGENT_TRANSFORM_PROGRAM_STAGE_ROLE_ICC_ATOB_MATRIX;
    case ocl::coloragent::TransformProgramStageRole::iccAtoBOutputCurves:
      return OCL_COLORAGENT_TRANSFORM_PROGRAM_STAGE_ROLE_ICC_ATOB_OUTPUT_CURVES;
    case ocl::coloragent::TransformProgramStageRole::iccBToAInputCurves:
      return OCL_COLORAGENT_TRANSFORM_PROGRAM_STAGE_ROLE_ICC_BTOA_INPUT_CURVES;
    case ocl::coloragent::TransformProgramStageRole::iccBToAClut:
      return OCL_COLORAGENT_TRANSFORM_PROGRAM_STAGE_ROLE_ICC_BTOA_CLUT;
    case ocl::coloragent::TransformProgramStageRole::iccBToAOutputCurves:
      return OCL_COLORAGENT_TRANSFORM_PROGRAM_STAGE_ROLE_ICC_BTOA_OUTPUT_CURVES;
  }
  return OCL_COLORAGENT_TRANSFORM_PROGRAM_STAGE_ROLE_UNKNOWN;
}

std::uint32_t colorProgramDomainToC(ocl::coloragent::ColorProgramDomain domain) {
  switch(domain) {
    case ocl::coloragent::ColorProgramDomain::d50LinearXyz:
      return OCL_COLORAGENT_COLOR_PROGRAM_DOMAIN_D50_LINEAR_XYZ;
    case ocl::coloragent::ColorProgramDomain::rec2020LinearRgb:
      return OCL_COLORAGENT_COLOR_PROGRAM_DOMAIN_REC2020_LINEAR_RGB;
    case ocl::coloragent::ColorProgramDomain::resolvedLinearRgb:
      return OCL_COLORAGENT_COLOR_PROGRAM_DOMAIN_RESOLVED_LINEAR_RGB;
    case ocl::coloragent::ColorProgramDomain::resolvedEncodedRgb:
      return OCL_COLORAGENT_COLOR_PROGRAM_DOMAIN_RESOLVED_ENCODED_RGB;
    case ocl::coloragent::ColorProgramDomain::profileNormalizedTriplet:
      return OCL_COLORAGENT_COLOR_PROGRAM_DOMAIN_PROFILE_NORMALIZED_TRIPLET;
    case ocl::coloragent::ColorProgramDomain::profilePcsTriplet:
      return OCL_COLORAGENT_COLOR_PROGRAM_DOMAIN_PROFILE_PCS_TRIPLET;
  }
  return OCL_COLORAGENT_COLOR_PROGRAM_DOMAIN_UNKNOWN;
}

std::uint32_t colorProgramValueKindToC(ocl::coloragent::ColorProgramValueKind kind) {
  switch(kind) {
    case ocl::coloragent::ColorProgramValueKind::colorTriplet:
      return OCL_COLORAGENT_COLOR_PROGRAM_VALUE_COLOR_TRIPLET;
    case ocl::coloragent::ColorProgramValueKind::numericTriplet:
      return OCL_COLORAGENT_COLOR_PROGRAM_VALUE_NUMERIC_TRIPLET;
    case ocl::coloragent::ColorProgramValueKind::maskTriplet:
      return OCL_COLORAGENT_COLOR_PROGRAM_VALUE_MASK_TRIPLET;
    case ocl::coloragent::ColorProgramValueKind::rankTriplet:
      return OCL_COLORAGENT_COLOR_PROGRAM_VALUE_RANK_TRIPLET;
  }
  return OCL_COLORAGENT_COLOR_PROGRAM_VALUE_UNKNOWN;
}

std::uint32_t colorProgramResourceKindToC(ocl::coloragent::ColorProgramResourceKind kind) {
  switch(kind) {
    case ocl::coloragent::ColorProgramResourceKind::f32Buffer:
      return OCL_COLORAGENT_COLOR_PROGRAM_RESOURCE_F32_BUFFER;
  }
  return OCL_COLORAGENT_COLOR_PROGRAM_RESOURCE_UNKNOWN;
}

std::uint32_t colorProcessorResourceValueTypeToC(ocl::coloragent::ColorProcessorResourceValueType value) {
  switch(value) {
    case ocl::coloragent::ColorProcessorResourceValueType::rawBytes:
      return OCL_COLORAGENT_COLOR_PROCESSOR_RESOURCE_VALUE_RAW_BYTES;
    case ocl::coloragent::ColorProcessorResourceValueType::f32:
      return OCL_COLORAGENT_COLOR_PROCESSOR_RESOURCE_VALUE_F32;
    case ocl::coloragent::ColorProcessorResourceValueType::u32:
      return OCL_COLORAGENT_COLOR_PROCESSOR_RESOURCE_VALUE_U32;
  }
  return OCL_COLORAGENT_COLOR_PROCESSOR_RESOURCE_VALUE_UNKNOWN;
}

std::uint32_t callableFragmentTargetKindToC(ocl::coloragent::CallableColorFragmentTargetKind target) {
  switch(target) {
    case ocl::coloragent::CallableColorFragmentTargetKind::metal:
      return OCL_COLORAGENT_CALLABLE_FRAGMENT_TARGET_METAL;
  }
  return OCL_COLORAGENT_CALLABLE_FRAGMENT_TARGET_UNKNOWN;
}

std::uint32_t transformProgramTransferFunctionToC(std::string_view function) {
  if(function == "linear") {
    return OCL_COLORAGENT_TRANSFORM_PROGRAM_TRANSFER_FUNCTION_LINEAR;
  }
  if(function == "srgb-iec61966-2-1") {
    return OCL_COLORAGENT_TRANSFORM_PROGRAM_TRANSFER_FUNCTION_SRGB_IEC61966_2_1;
  }
  return OCL_COLORAGENT_TRANSFORM_PROGRAM_TRANSFER_FUNCTION_UNKNOWN;
}

ocl::coloragent::BufferResourceKind bufferResourceKindFromC(std::uint32_t value) {
  switch(value) {
    case OCL_COLORAGENT_BUFFER_RESOURCE_CPU_POINTER:
      return ocl::coloragent::BufferResourceKind::cpuPointer;
    case OCL_COLORAGENT_BUFFER_RESOURCE_SHARED_ALLOCATION:
      return ocl::coloragent::BufferResourceKind::sharedAllocation;
    case OCL_COLORAGENT_BUFFER_RESOURCE_EXTERNAL_RESOURCE:
      return ocl::coloragent::BufferResourceKind::externalResource;
  }
  throw std::invalid_argument("ColorAgent C BufferView contains unsupported resource kind");
}

ocl::coloragent::BufferSynchronizationOwner bufferSynchronizationOwnerFromC(std::uint32_t value) {
  switch(value) {
    case OCL_COLORAGENT_BUFFER_SYNCHRONIZATION_CALLER:
      return ocl::coloragent::BufferSynchronizationOwner::caller;
    case OCL_COLORAGENT_BUFFER_SYNCHRONIZATION_COLORAGENT:
      return ocl::coloragent::BufferSynchronizationOwner::coloragent;
    case OCL_COLORAGENT_BUFFER_SYNCHRONIZATION_EXTERNAL:
      return ocl::coloragent::BufferSynchronizationOwner::external;
  }
  throw std::invalid_argument("ColorAgent C BufferView contains unsupported synchronization owner");
}

ocl::coloragent::BufferLifetimeOwner bufferLifetimeOwnerFromC(std::uint32_t value) {
  switch(value) {
    case OCL_COLORAGENT_BUFFER_LIFETIME_CALLER:
      return ocl::coloragent::BufferLifetimeOwner::caller;
    case OCL_COLORAGENT_BUFFER_LIFETIME_COLORAGENT:
      return ocl::coloragent::BufferLifetimeOwner::coloragent;
    case OCL_COLORAGENT_BUFFER_LIFETIME_EXTERNAL:
      return ocl::coloragent::BufferLifetimeOwner::external;
  }
  throw std::invalid_argument("ColorAgent C BufferView contains unsupported lifetime owner");
}

ocl::coloragent::PixelFormat pixelFormatFromC(ocl_coloragent_pixel_format value) {
  ocl::coloragent::PixelFormat output;
  output.width = value.width;
  output.height = value.height;
  output.bitDepth = value.bit_depth;
  output.sampleStorage = descriptorSampleStorageFromC(value.sample_storage);
  output.channelLayout = channelLayoutFromC(value.channel_layout);
  output.planar = value.planar != 0;
  return output;
}

ocl::coloragent::BufferPlaneView bufferPlaneFromC(ocl_coloragent_buffer_plane_view value) {
  return {
    value.data,
    value.external_handle,
    value.byte_offset,
    value.byte_length,
    value.pixel_stride,
    value.row_stride
  };
}

ocl::coloragent::BufferView bufferViewFromC(const ocl_coloragent_buffer_view& value) {
  ocl::coloragent::BufferView output;
  output.data = value.data;
  output.externalHandle = value.external_handle;
  output.byteLength = value.byte_length;
  output.pixelStride = value.pixel_stride;
  output.rowStride = value.row_stride;
  output.width = value.width;
  output.height = value.height;
  output.format = pixelFormatFromC(value.format);
  output.resourceKind = bufferResourceKindFromC(value.resource_kind);
  output.synchronizationOwner = bufferSynchronizationOwnerFromC(value.synchronization_owner);
  output.lifetimeOwner = bufferLifetimeOwnerFromC(value.lifetime_owner);
  output.region = {
    value.region.x,
    value.region.y,
    value.region.width,
    value.region.height
  };
  if(value.plane_count != 0) {
    if(value.planes == nullptr) {
      throw std::invalid_argument("ColorAgent C BufferView contains null planes");
    }
    output.planes.reserve(value.plane_count);
    for(std::size_t index = 0; index < value.plane_count; ++index) {
      output.planes.push_back(bufferPlaneFromC(value.planes[index]));
    }
  }
  output.inPlaceEligible = value.in_place_eligible != 0;
  return output;
}

ocl_coloragent_execution_report_info executionReportInfoFromResult(
  const ocl::coloragent::ExecutionResult& result,
  ocl_coloragent_execution_policy policy
) {
  const ocl::coloragent::ExecutionPolicy cppPolicy = executionPolicyFromC(policy);
  return {
    executionStatusToC(result.status),
    resolvedExecutorForReport(policy),
    policy.parallelism,
    policy.precision,
    policy.conformance,
    ocl::coloragent::durableRenderingEligible(cppPolicy, result) ? 1u : 0u
  };
}

ocl_coloragent_icc_profile_status executeDescriptor(
  const ocl_coloragent_transform* transform,
  const ocl_coloragent_buffer_view* source,
  ocl_coloragent_buffer_view* destination,
  ocl_coloragent_execution_policy policy,
  ocl_coloragent_execution_report_info* report
) {
  if(transform == nullptr || source == nullptr || destination == nullptr || report == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  *report = {};
  if(!knownExecutionPolicy(policy)) {
    report->status = OCL_COLORAGENT_EXECUTION_STATUS_INVALID_POLICY;
    return OCL_COLORAGENT_ICC_PROFILE_OK;
  }
  if(!transform->plan.transformProgram) {
    report->status = OCL_COLORAGENT_EXECUTION_STATUS_UNAVAILABLE;
    return OCL_COLORAGENT_ICC_PROFILE_OK;
  }
  try {
    ocl::coloragent::BufferView cppSource = bufferViewFromC(*source);
    ocl::coloragent::BufferView cppDestination = bufferViewFromC(*destination);
    const ocl::coloragent::ExecutionResult result = ocl::coloragent::executeTransformProgram(
      *transform->plan.transformProgram,
      cppSource,
      cppDestination,
      executionPolicyFromC(policy)
    );
    *report = executionReportInfoFromResult(result, policy);
    return OCL_COLORAGENT_ICC_PROFILE_OK;
  } catch(...) {
    report->status = OCL_COLORAGENT_EXECUTION_STATUS_INVALID_BUFFER;
    return OCL_COLORAGENT_ICC_PROFILE_OK;
  }
}

struct SamplerBridge {
  ocl_coloragent_d50_xyz_transform_sampler sampler = nullptr;
  void* userdata = nullptr;
};

ocl::coloragent::IccProfileStatus sampleFromC(
  ocl::coloragent::D50LinearXyz input,
  ocl::coloragent::D50LinearXyz& output,
  void* userdata
) {
  auto* bridge = static_cast<SamplerBridge*>(userdata);
  if(bridge == nullptr || bridge->sampler == nullptr) {
    return { ocl::coloragent::IccProfileStatusCode::nullPointer };
  }
  ocl_coloragent_d50_xyz cOutput{};
  const std::uint32_t status = bridge->sampler(
    ocl_coloragent_d50_xyz{ input.x, input.y, input.z },
    &cOutput,
    bridge->userdata
  );
  if(status != OCL_COLORAGENT_ICC_PROFILE_OK) {
    return {
      static_cast<ocl::coloragent::IccProfileStatusCode>(status)
    };
  }
  output = { cOutput.x, cOutput.y, cOutput.z };
  return {};
}

ocl_coloragent_icc_profile_status executeToRgbF64Descriptor(
  const ocl_coloragent_transform* transform,
  const void* sourceData,
  std::size_t sourceByteLength,
  std::size_t sourcePixelStrideBytes,
  std::size_t sourceRowStrideBytes,
  std::uint32_t width,
  std::uint32_t height,
  std::uint32_t sourceLayout,
  ocl::coloragent::SampleStorage sourceStorage,
  ocl_coloragent_rgb_f64_buffer_view output,
  std::size_t outputPixelStrideBytes,
  std::size_t outputRowStrideBytes
) {
  const std::size_t sourceSampleBytes = cSampleBytes(sourceStorage);
  std::vector<std::byte> expandedSource;
  const void* sourceDataForView = sourceData;
  std::size_t sourceByteLengthForView = sourceByteLength;
  std::size_t sourcePixelStrideForView = sourcePixelStrideBytes;
  std::size_t sourceRowStrideForView = sourceRowStrideBytes;
  std::uint32_t sourceLayoutForView = sourceLayout;
  if(sourceLayout == OCL_COLORAGENT_CHANNEL_LAYOUT_GRAY &&
      sourceData != nullptr &&
      transform->plan.transformProgram &&
      transform->plan.transformProgram->kind == ocl::coloragent::TransformProgramKind::matrixShaperRgb) {
    expandedSource = expandGraySourceToRgb(
      sourceData,
      sourceByteLength,
      sourcePixelStrideBytes,
      sourceRowStrideBytes,
      width,
      height,
      sourceSampleBytes
    );
    sourceDataForView = expandedSource.data();
    sourceByteLengthForView = expandedSource.size();
    sourcePixelStrideForView = sourceSampleBytes * 3;
    sourceRowStrideForView = static_cast<std::size_t>(width) * sourcePixelStrideForView;
    sourceLayoutForView = OCL_COLORAGENT_CHANNEL_LAYOUT_RGB;
  }

  ocl_coloragent_buffer_view sourceView{};
  sourceView.data = const_cast<void*>(sourceDataForView);
  sourceView.byte_length = sourceByteLengthForView;
  sourceView.pixel_stride = sourcePixelStrideForView;
  sourceView.row_stride = sourceRowStrideForView;
  sourceView.width = width;
  sourceView.height = height;
  sourceView.format.width = width;
  sourceView.format.height = height;
  sourceView.format.bit_depth = transform->source.bitDepth;
  sourceView.format.sample_storage = descriptorSampleStorageToC(sourceStorage);
  sourceView.format.channel_layout = sourceLayoutForView;
  sourceView.resource_kind = OCL_COLORAGENT_BUFFER_RESOURCE_CPU_POINTER;
  sourceView.synchronization_owner = OCL_COLORAGENT_BUFFER_SYNCHRONIZATION_CALLER;
  sourceView.lifetime_owner = OCL_COLORAGENT_BUFFER_LIFETIME_CALLER;

  ocl_coloragent_buffer_view outputView{};
  outputView.data = output.data;
  outputView.byte_length = output.len * sizeof(double);
  outputView.pixel_stride = outputPixelStrideBytes;
  outputView.row_stride = outputRowStrideBytes;
  outputView.width = width;
  outputView.height = height;
  outputView.format.width = width;
  outputView.format.height = height;
  outputView.format.bit_depth = 64;
  outputView.format.sample_storage = OCL_COLORAGENT_DESCRIPTOR_SAMPLE_STORAGE_F64;
  outputView.format.channel_layout = OCL_COLORAGENT_CHANNEL_LAYOUT_RGB;
  outputView.resource_kind = OCL_COLORAGENT_BUFFER_RESOURCE_CPU_POINTER;
  outputView.synchronization_owner = OCL_COLORAGENT_BUFFER_SYNCHRONIZATION_CALLER;
  outputView.lifetime_owner = OCL_COLORAGENT_BUFFER_LIFETIME_CALLER;

  ocl_coloragent_execution_policy policy{};
  (void)ocl_coloragent_transform_default_execution_policy(&policy);
  ocl_coloragent_execution_report_info report{};
  const ocl_coloragent_icc_profile_status status =
    executeDescriptor(transform, &sourceView, &outputView, policy, &report);
  if(status != OCL_COLORAGENT_ICC_PROFILE_OK) {
    return status;
  }
  return report.status == OCL_COLORAGENT_EXECUTION_STATUS_OK
    ? OCL_COLORAGENT_ICC_PROFILE_OK
    : OCL_COLORAGENT_ICC_PROFILE_WRITER_FAILURE;
}

ocl_coloragent_icc_profile_status executeBufferToRgbF64Descriptor(
  const ocl_coloragent_transform* transform,
  const void* sourceData,
  std::size_t sourceByteLength,
  std::size_t sourcePixelStrideBytes,
  std::uint32_t pixelCount,
  std::uint32_t sourceLayout,
  ocl::coloragent::SampleStorage sourceStorage,
  ocl_coloragent_rgb_f64_buffer_view output
) {
  return executeToRgbF64Descriptor(
    transform,
    sourceData,
    sourceByteLength,
    sourcePixelStrideBytes,
    static_cast<std::size_t>(pixelCount) * sourcePixelStrideBytes,
    pixelCount,
    1,
    sourceLayout,
    sourceStorage,
    output,
    output.stride * sizeof(double),
    output.stride * static_cast<std::size_t>(output.pixel_count) * sizeof(double)
  );
}

ocl_coloragent_icc_profile_status executeImageToRgbF64Descriptor(
  const ocl_coloragent_transform* transform,
  const void* sourceData,
  std::size_t sourceByteLength,
  std::size_t sourcePixelStrideBytes,
  std::size_t sourceRowStrideBytes,
  std::uint32_t width,
  std::uint32_t height,
  std::uint32_t sourceLayout,
  ocl::coloragent::SampleStorage sourceStorage,
  ocl_coloragent_rgb_f64_image_view output
) {
  return executeToRgbF64Descriptor(
    transform,
    sourceData,
    sourceByteLength,
    sourcePixelStrideBytes,
    sourceRowStrideBytes,
    width,
    height,
    sourceLayout,
    sourceStorage,
    { output.data, output.len, output.pixel_stride, width * height },
    output.pixel_stride * sizeof(double),
    output.row_stride * sizeof(double)
  );
}

ocl_coloragent_icc_profile_status executeToRgbaU8Descriptor(
  const ocl_coloragent_transform* transform,
  const void* sourceData,
  std::size_t sourceByteLength,
  std::size_t sourcePixelStrideBytes,
  std::size_t sourceRowStrideBytes,
  std::uint32_t width,
  std::uint32_t height,
  std::uint32_t sourceLayout,
  ocl::coloragent::SampleStorage sourceStorage,
  void* outputData,
  std::size_t outputByteLength,
  std::size_t outputPixelStrideBytes,
  std::size_t outputRowStrideBytes
) {
  const std::size_t sourceSampleBytes = cSampleBytes(sourceStorage);
  std::vector<std::byte> expandedSource;
  const void* sourceDataForView = sourceData;
  std::size_t sourceByteLengthForView = sourceByteLength;
  std::size_t sourcePixelStrideForView = sourcePixelStrideBytes;
  std::size_t sourceRowStrideForView = sourceRowStrideBytes;
  std::uint32_t sourceLayoutForView = sourceLayout;
  if(sourceLayout == OCL_COLORAGENT_CHANNEL_LAYOUT_GRAY &&
      sourceData != nullptr &&
      transform->plan.transformProgram &&
      transform->plan.transformProgram->kind == ocl::coloragent::TransformProgramKind::matrixShaperRgb) {
    expandedSource = expandGraySourceToRgb(
      sourceData,
      sourceByteLength,
      sourcePixelStrideBytes,
      sourceRowStrideBytes,
      width,
      height,
      sourceSampleBytes
    );
    sourceDataForView = expandedSource.data();
    sourceByteLengthForView = expandedSource.size();
    sourcePixelStrideForView = sourceSampleBytes * 3;
    sourceRowStrideForView = static_cast<std::size_t>(width) * sourcePixelStrideForView;
    sourceLayoutForView = OCL_COLORAGENT_CHANNEL_LAYOUT_RGB;
  }

  ocl_coloragent_buffer_view sourceView{};
  sourceView.data = const_cast<void*>(sourceDataForView);
  sourceView.byte_length = sourceByteLengthForView;
  sourceView.pixel_stride = sourcePixelStrideForView;
  sourceView.row_stride = sourceRowStrideForView;
  sourceView.width = width;
  sourceView.height = height;
  sourceView.format.width = width;
  sourceView.format.height = height;
  sourceView.format.bit_depth = transform->source.bitDepth;
  sourceView.format.sample_storage = descriptorSampleStorageToC(sourceStorage);
  sourceView.format.channel_layout = sourceLayoutForView;
  sourceView.resource_kind = OCL_COLORAGENT_BUFFER_RESOURCE_CPU_POINTER;
  sourceView.synchronization_owner = OCL_COLORAGENT_BUFFER_SYNCHRONIZATION_CALLER;
  sourceView.lifetime_owner = OCL_COLORAGENT_BUFFER_LIFETIME_CALLER;

  ocl_coloragent_buffer_view outputView{};
  outputView.data = outputData;
  outputView.byte_length = outputByteLength;
  outputView.pixel_stride = outputPixelStrideBytes;
  outputView.row_stride = outputRowStrideBytes;
  outputView.width = width;
  outputView.height = height;
  outputView.format.width = width;
  outputView.format.height = height;
  outputView.format.bit_depth = 8;
  outputView.format.sample_storage = OCL_COLORAGENT_DESCRIPTOR_SAMPLE_STORAGE_U8;
  outputView.format.channel_layout = OCL_COLORAGENT_CHANNEL_LAYOUT_RGBA;
  outputView.resource_kind = OCL_COLORAGENT_BUFFER_RESOURCE_CPU_POINTER;
  outputView.synchronization_owner = OCL_COLORAGENT_BUFFER_SYNCHRONIZATION_CALLER;
  outputView.lifetime_owner = OCL_COLORAGENT_BUFFER_LIFETIME_CALLER;

  ocl_coloragent_execution_policy policy{};
  (void)ocl_coloragent_transform_default_execution_policy(&policy);
  ocl_coloragent_execution_report_info report{};
  const ocl_coloragent_icc_profile_status status =
    executeDescriptor(transform, &sourceView, &outputView, policy, &report);
  if(status != OCL_COLORAGENT_ICC_PROFILE_OK) {
    return status;
  }
  if(report.status != OCL_COLORAGENT_EXECUTION_STATUS_OK) {
    return OCL_COLORAGENT_ICC_PROFILE_WRITER_FAILURE;
  }
  return OCL_COLORAGENT_ICC_PROFILE_OK;
}

ocl_coloragent_icc_profile_status executeBufferToRgbaU8Descriptor(
  const ocl_coloragent_transform* transform,
  const void* sourceData,
  std::size_t sourceByteLength,
  std::size_t sourcePixelStrideBytes,
  std::uint32_t pixelCount,
  std::uint32_t sourceLayout,
  ocl::coloragent::SampleStorage sourceStorage,
  ocl_coloragent_rgba_u8_buffer_view output
) {
  return executeToRgbaU8Descriptor(
    transform,
    sourceData,
    sourceByteLength,
    sourcePixelStrideBytes,
    static_cast<std::size_t>(pixelCount) * sourcePixelStrideBytes,
    pixelCount,
    1,
    sourceLayout,
    sourceStorage,
    output.data,
    output.len,
    output.stride,
    output.stride * static_cast<std::size_t>(output.pixel_count)
  );
}

ocl_coloragent_icc_profile_status executeImageToRgbaU8Descriptor(
  const ocl_coloragent_transform* transform,
  const void* sourceData,
  std::size_t sourceByteLength,
  std::size_t sourcePixelStrideBytes,
  std::size_t sourceRowStrideBytes,
  std::uint32_t width,
  std::uint32_t height,
  std::uint32_t sourceLayout,
  ocl::coloragent::SampleStorage sourceStorage,
  ocl_coloragent_rgba_u8_image_view output
) {
  return executeToRgbaU8Descriptor(
    transform,
    sourceData,
    sourceByteLength,
    sourcePixelStrideBytes,
    sourceRowStrideBytes,
    width,
    height,
    sourceLayout,
    sourceStorage,
    output.data,
    output.len,
    output.pixel_stride,
    output.row_stride
  );
}

ocl_coloragent_icc_profile_status transformRgbU8Buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u8_buffer_view source,
  ocl_coloragent_rgb_f64_buffer_view output,
  std::size_t sourceChannels
) {
  if(transform == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(!transformSourceStorageMatches(transform, ocl::coloragent::SampleStorage::u8)) {
    return OCL_COLORAGENT_ICC_PROFILE_WRITER_FAILURE;
  }
  if(source.pixel_count != output.pixel_count) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  if(source.pixel_count == 0) {
    return OCL_COLORAGENT_ICC_PROFILE_OK;
  }
  if(source.data == nullptr || output.data == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(
    !bufferViewFits(source.len, source.stride, source.pixel_count, sourceChannels) ||
    !bufferViewFits(output.len, output.stride, output.pixel_count, 3)
  ) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  return executeBufferToRgbF64Descriptor(
    transform,
    source.data,
    source.len,
    source.stride,
    source.pixel_count,
    sourceChannels == 4 ? OCL_COLORAGENT_CHANNEL_LAYOUT_RGBA : OCL_COLORAGENT_CHANNEL_LAYOUT_RGB,
    ocl::coloragent::SampleStorage::u8,
    output
  );
}

ocl_coloragent_icc_profile_status transformGrayU8Buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u8_buffer_view source,
  ocl_coloragent_rgb_f64_buffer_view output
) {
  if(transform == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(!transformSourceStorageMatches(transform, ocl::coloragent::SampleStorage::u8)) {
    return OCL_COLORAGENT_ICC_PROFILE_WRITER_FAILURE;
  }
  if(source.pixel_count != output.pixel_count) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  if(source.pixel_count == 0) {
    return OCL_COLORAGENT_ICC_PROFILE_OK;
  }
  if(source.data == nullptr || output.data == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(
    !bufferViewFits(source.len, source.stride, source.pixel_count, 1) ||
    !bufferViewFits(output.len, output.stride, output.pixel_count, 3)
  ) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  return executeBufferToRgbF64Descriptor(
    transform,
    source.data,
    source.len,
    source.stride,
    source.pixel_count,
    OCL_COLORAGENT_CHANNEL_LAYOUT_GRAY,
    ocl::coloragent::SampleStorage::u8,
    output
  );
}

ocl_coloragent_icc_profile_status transformRgbU16LeBuffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u16le_buffer_view source,
  ocl_coloragent_rgb_f64_buffer_view output,
  std::size_t sourceChannels
) {
  if(transform == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(!transformSourceStorageMatches(transform, ocl::coloragent::SampleStorage::u16le)) {
    return OCL_COLORAGENT_ICC_PROFILE_WRITER_FAILURE;
  }
  if(source.pixel_count != output.pixel_count) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  if(source.pixel_count == 0) {
    return OCL_COLORAGENT_ICC_PROFILE_OK;
  }
  if(source.data == nullptr || output.data == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(
    !bufferViewFits(source.len, source.stride, source.pixel_count, sourceChannels * 2) ||
    !bufferViewFits(output.len, output.stride, output.pixel_count, 3)
  ) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  return executeBufferToRgbF64Descriptor(
    transform,
    source.data,
    source.len,
    source.stride,
    source.pixel_count,
    sourceChannels == 4 ? OCL_COLORAGENT_CHANNEL_LAYOUT_RGBA : OCL_COLORAGENT_CHANNEL_LAYOUT_RGB,
    ocl::coloragent::SampleStorage::u16le,
    output
  );
}

ocl_coloragent_icc_profile_status transformGrayU16LeBuffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u16le_buffer_view source,
  ocl_coloragent_rgb_f64_buffer_view output
) {
  if(transform == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(!transformSourceStorageMatches(transform, ocl::coloragent::SampleStorage::u16le)) {
    return OCL_COLORAGENT_ICC_PROFILE_WRITER_FAILURE;
  }
  if(source.pixel_count != output.pixel_count) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  if(source.pixel_count == 0) {
    return OCL_COLORAGENT_ICC_PROFILE_OK;
  }
  if(source.data == nullptr || output.data == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(
    !bufferViewFits(source.len, source.stride, source.pixel_count, 2) ||
    !bufferViewFits(output.len, output.stride, output.pixel_count, 3)
  ) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  return executeBufferToRgbF64Descriptor(
    transform,
    source.data,
    source.len,
    source.stride,
    source.pixel_count,
    OCL_COLORAGENT_CHANNEL_LAYOUT_GRAY,
    ocl::coloragent::SampleStorage::u16le,
    output
  );
}

ocl_coloragent_icc_profile_status transformRgbU8Image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u8_image_view source,
  ocl_coloragent_rgb_f64_image_view output,
  std::size_t sourceChannels
) {
  if(transform == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(!transformSourceStorageMatches(transform, ocl::coloragent::SampleStorage::u8)) {
    return OCL_COLORAGENT_ICC_PROFILE_WRITER_FAILURE;
  }
  if(!sameDimensions(source, output)) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  if(source.width == 0 || source.height == 0) {
    return OCL_COLORAGENT_ICC_PROFILE_OK;
  }
  if(source.data == nullptr || output.data == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(
    !imageViewFits(source.len, source.pixel_stride, source.row_stride, source.width, source.height, sourceChannels) ||
    !imageViewFits(output.len, output.pixel_stride, output.row_stride, output.width, output.height, 3)
  ) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  return executeImageToRgbF64Descriptor(
    transform,
    source.data,
    source.len,
    source.pixel_stride,
    source.row_stride,
    source.width,
    source.height,
    sourceChannels == 4 ? OCL_COLORAGENT_CHANNEL_LAYOUT_RGBA : OCL_COLORAGENT_CHANNEL_LAYOUT_RGB,
    ocl::coloragent::SampleStorage::u8,
    output
  );
}

ocl_coloragent_icc_profile_status transformGrayU8Image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u8_image_view source,
  ocl_coloragent_rgb_f64_image_view output
) {
  if(transform == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(!transformSourceStorageMatches(transform, ocl::coloragent::SampleStorage::u8)) {
    return OCL_COLORAGENT_ICC_PROFILE_WRITER_FAILURE;
  }
  if(!sameDimensions(source, output)) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  if(source.width == 0 || source.height == 0) {
    return OCL_COLORAGENT_ICC_PROFILE_OK;
  }
  if(source.data == nullptr || output.data == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(
    !imageViewFits(source.len, source.pixel_stride, source.row_stride, source.width, source.height, 1) ||
    !imageViewFits(output.len, output.pixel_stride, output.row_stride, output.width, output.height, 3)
  ) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  return executeImageToRgbF64Descriptor(
    transform,
    source.data,
    source.len,
    source.pixel_stride,
    source.row_stride,
    source.width,
    source.height,
    OCL_COLORAGENT_CHANNEL_LAYOUT_GRAY,
    ocl::coloragent::SampleStorage::u8,
    output
  );
}

ocl_coloragent_icc_profile_status transformRgbU16LeImage(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u16le_image_view source,
  ocl_coloragent_rgb_f64_image_view output,
  std::size_t sourceChannels
) {
  if(transform == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(!transformSourceStorageMatches(transform, ocl::coloragent::SampleStorage::u16le)) {
    return OCL_COLORAGENT_ICC_PROFILE_WRITER_FAILURE;
  }
  if(!sameDimensions(source, output)) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  if(source.width == 0 || source.height == 0) {
    return OCL_COLORAGENT_ICC_PROFILE_OK;
  }
  if(source.data == nullptr || output.data == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(
    !imageViewFits(source.len, source.pixel_stride, source.row_stride, source.width, source.height, sourceChannels * 2) ||
    !imageViewFits(output.len, output.pixel_stride, output.row_stride, output.width, output.height, 3)
  ) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  return executeImageToRgbF64Descriptor(
    transform,
    source.data,
    source.len,
    source.pixel_stride,
    source.row_stride,
    source.width,
    source.height,
    sourceChannels == 4 ? OCL_COLORAGENT_CHANNEL_LAYOUT_RGBA : OCL_COLORAGENT_CHANNEL_LAYOUT_RGB,
    ocl::coloragent::SampleStorage::u16le,
    output
  );
}

ocl_coloragent_icc_profile_status transformGrayU16LeImage(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u16le_image_view source,
  ocl_coloragent_rgb_f64_image_view output
) {
  if(transform == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(!transformSourceStorageMatches(transform, ocl::coloragent::SampleStorage::u16le)) {
    return OCL_COLORAGENT_ICC_PROFILE_WRITER_FAILURE;
  }
  if(!sameDimensions(source, output)) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  if(source.width == 0 || source.height == 0) {
    return OCL_COLORAGENT_ICC_PROFILE_OK;
  }
  if(source.data == nullptr || output.data == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(
    !imageViewFits(source.len, source.pixel_stride, source.row_stride, source.width, source.height, 2) ||
    !imageViewFits(output.len, output.pixel_stride, output.row_stride, output.width, output.height, 3)
  ) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  return executeImageToRgbF64Descriptor(
    transform,
    source.data,
    source.len,
    source.pixel_stride,
    source.row_stride,
    source.width,
    source.height,
    OCL_COLORAGENT_CHANNEL_LAYOUT_GRAY,
    ocl::coloragent::SampleStorage::u16le,
    output
  );
}

template<typename FloatView>
bool finiteFloatBufferView(FloatView source, std::size_t sourceChannels) {
  for(std::size_t index = 0; index < source.pixel_count; ++index) {
    const auto* sourcePixel = source.data + index * source.stride;
    for(std::size_t channel = 0; channel < sourceChannels; ++channel) {
      if(!std::isfinite(static_cast<double>(sourcePixel[channel]))) {
        return false;
      }
    }
  }
  return true;
}

template<typename FloatView>
ocl_coloragent_icc_profile_status transformRgbFloatBuffer(
  const ocl_coloragent_transform* transform,
  FloatView source,
  ocl_coloragent_rgb_f64_buffer_view output,
  std::size_t sourceChannels,
  ocl::coloragent::SampleStorage storage
) {
  if(transform == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(!transformSourceStorageMatches(transform, storage)) {
    return OCL_COLORAGENT_ICC_PROFILE_WRITER_FAILURE;
  }
  if(source.pixel_count != output.pixel_count) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  if(source.pixel_count == 0) {
    return OCL_COLORAGENT_ICC_PROFILE_OK;
  }
  if(source.data == nullptr || output.data == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(
    !bufferViewFits(source.len, source.stride, source.pixel_count, sourceChannels) ||
    !bufferViewFits(output.len, output.stride, output.pixel_count, 3)
  ) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  if(!finiteFloatBufferView(source, sourceChannels)) {
    return OCL_COLORAGENT_ICC_PROFILE_INVALID_SAMPLE;
  }
  return executeBufferToRgbF64Descriptor(
    transform,
    source.data,
    source.len * sizeof(*source.data),
    source.stride * sizeof(*source.data),
    source.pixel_count,
    sourceChannels == 4 ? OCL_COLORAGENT_CHANNEL_LAYOUT_RGBA : OCL_COLORAGENT_CHANNEL_LAYOUT_RGB,
    storage,
    output
  );
}

template<typename FloatView>
ocl_coloragent_icc_profile_status transformGrayFloatBuffer(
  const ocl_coloragent_transform* transform,
  FloatView source,
  ocl_coloragent_rgb_f64_buffer_view output,
  ocl::coloragent::SampleStorage storage
) {
  if(transform == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(!transformSourceStorageMatches(transform, storage)) {
    return OCL_COLORAGENT_ICC_PROFILE_WRITER_FAILURE;
  }
  if(source.pixel_count != output.pixel_count) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  if(source.pixel_count == 0) {
    return OCL_COLORAGENT_ICC_PROFILE_OK;
  }
  if(source.data == nullptr || output.data == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(
    !bufferViewFits(source.len, source.stride, source.pixel_count, 1) ||
    !bufferViewFits(output.len, output.stride, output.pixel_count, 3)
  ) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  if(!finiteFloatBufferView(source, 1)) {
    return OCL_COLORAGENT_ICC_PROFILE_INVALID_SAMPLE;
  }
  return executeBufferToRgbF64Descriptor(
    transform,
    source.data,
    source.len * sizeof(*source.data),
    source.stride * sizeof(*source.data),
    source.pixel_count,
    OCL_COLORAGENT_CHANNEL_LAYOUT_GRAY,
    storage,
    output
  );
}

template<typename FloatImageView>
bool finiteFloatImageView(FloatImageView source, std::size_t sourceChannels) {
  for(std::uint32_t row = 0; row < source.height; ++row) {
    const auto* sourceRow = source.data + static_cast<std::size_t>(row) * source.row_stride;
    for(std::uint32_t column = 0; column < source.width; ++column) {
      const auto* sourcePixel = sourceRow + static_cast<std::size_t>(column) * source.pixel_stride;
      for(std::size_t channel = 0; channel < sourceChannels; ++channel) {
        if(!std::isfinite(static_cast<double>(sourcePixel[channel]))) {
          return false;
        }
      }
    }
  }
  return true;
}

template<typename FloatImageView, typename FloatBufferView>
ocl_coloragent_icc_profile_status transformRgbFloatImage(
  const ocl_coloragent_transform* transform,
  FloatImageView source,
  ocl_coloragent_rgb_f64_image_view output,
  std::size_t sourceChannels,
  ocl::coloragent::SampleStorage storage
) {
  if(transform == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(!transformSourceStorageMatches(transform, storage)) {
    return OCL_COLORAGENT_ICC_PROFILE_WRITER_FAILURE;
  }
  if(!sameDimensions(source, output)) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  if(source.width == 0 || source.height == 0) {
    return OCL_COLORAGENT_ICC_PROFILE_OK;
  }
  if(source.data == nullptr || output.data == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(
    !imageViewFits(source.len, source.pixel_stride, source.row_stride, source.width, source.height, sourceChannels) ||
    !imageViewFits(output.len, output.pixel_stride, output.row_stride, output.width, output.height, 3)
  ) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  if(!finiteFloatImageView(source, sourceChannels)) {
    return OCL_COLORAGENT_ICC_PROFILE_INVALID_SAMPLE;
  }
  return executeImageToRgbF64Descriptor(
    transform,
    source.data,
    source.len * sizeof(*source.data),
    source.pixel_stride * sizeof(*source.data),
    source.row_stride * sizeof(*source.data),
    source.width,
    source.height,
    sourceChannels == 4 ? OCL_COLORAGENT_CHANNEL_LAYOUT_RGBA : OCL_COLORAGENT_CHANNEL_LAYOUT_RGB,
    storage,
    output
  );
}

template<typename FloatImageView, typename FloatBufferView>
ocl_coloragent_icc_profile_status transformGrayFloatImage(
  const ocl_coloragent_transform* transform,
  FloatImageView source,
  ocl_coloragent_rgb_f64_image_view output,
  ocl::coloragent::SampleStorage storage
) {
  if(transform == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(!transformSourceStorageMatches(transform, storage)) {
    return OCL_COLORAGENT_ICC_PROFILE_WRITER_FAILURE;
  }
  if(!sameDimensions(source, output)) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  if(source.width == 0 || source.height == 0) {
    return OCL_COLORAGENT_ICC_PROFILE_OK;
  }
  if(source.data == nullptr || output.data == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(
    !imageViewFits(source.len, source.pixel_stride, source.row_stride, source.width, source.height, 1) ||
    !imageViewFits(output.len, output.pixel_stride, output.row_stride, output.width, output.height, 3)
  ) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  if(!finiteFloatImageView(source, 1)) {
    return OCL_COLORAGENT_ICC_PROFILE_INVALID_SAMPLE;
  }
  return executeImageToRgbF64Descriptor(
    transform,
    source.data,
    source.len * sizeof(*source.data),
    source.pixel_stride * sizeof(*source.data),
    source.row_stride * sizeof(*source.data),
    source.width,
    source.height,
    OCL_COLORAGENT_CHANNEL_LAYOUT_GRAY,
    storage,
    output
  );
}

ocl_coloragent_icc_profile_status transformU8ToRgbaU8Buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u8_buffer_view source,
  ocl_coloragent_rgba_u8_buffer_view output,
  std::size_t sourceChannels
) {
  if(transform == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(!transformSourceStorageMatches(transform, ocl::coloragent::SampleStorage::u8)) {
    return OCL_COLORAGENT_ICC_PROFILE_WRITER_FAILURE;
  }
  if(source.pixel_count != output.pixel_count) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  if(source.pixel_count == 0) {
    return OCL_COLORAGENT_ICC_PROFILE_OK;
  }
  if(source.data == nullptr || output.data == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(
    !bufferViewFits(source.len, source.stride, source.pixel_count, sourceChannels) ||
    !bufferViewFits(output.len, output.stride, output.pixel_count, 4)
  ) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  if(!transformOutputCanWriteRgbaU8(transform)) {
    return OCL_COLORAGENT_ICC_PROFILE_WRITER_FAILURE;
  }
  return executeBufferToRgbaU8Descriptor(
    transform,
    source.data,
    source.len,
    source.stride,
    source.pixel_count,
    sourceChannels == 1
      ? OCL_COLORAGENT_CHANNEL_LAYOUT_GRAY
      : (sourceChannels == 4 ? OCL_COLORAGENT_CHANNEL_LAYOUT_RGBA : OCL_COLORAGENT_CHANNEL_LAYOUT_RGB),
    ocl::coloragent::SampleStorage::u8,
    output
  );
}

ocl_coloragent_icc_profile_status transformU16LeToRgbaU8Buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u16le_buffer_view source,
  ocl_coloragent_rgba_u8_buffer_view output,
  std::size_t sourceChannels
) {
  if(transform == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(!transformSourceStorageMatches(transform, ocl::coloragent::SampleStorage::u16le)) {
    return OCL_COLORAGENT_ICC_PROFILE_WRITER_FAILURE;
  }
  if(source.pixel_count != output.pixel_count) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  if(source.pixel_count == 0) {
    return OCL_COLORAGENT_ICC_PROFILE_OK;
  }
  if(source.data == nullptr || output.data == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(
    !bufferViewFits(source.len, source.stride, source.pixel_count, sourceChannels * 2) ||
    !bufferViewFits(output.len, output.stride, output.pixel_count, 4)
  ) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  if(!transformOutputCanWriteRgbaU8(transform)) {
    return OCL_COLORAGENT_ICC_PROFILE_WRITER_FAILURE;
  }
  return executeBufferToRgbaU8Descriptor(
    transform,
    source.data,
    source.len,
    source.stride,
    source.pixel_count,
    sourceChannels == 1
      ? OCL_COLORAGENT_CHANNEL_LAYOUT_GRAY
      : (sourceChannels == 4 ? OCL_COLORAGENT_CHANNEL_LAYOUT_RGBA : OCL_COLORAGENT_CHANNEL_LAYOUT_RGB),
    ocl::coloragent::SampleStorage::u16le,
    output
  );
}

ocl_coloragent_icc_profile_status transformU8ToRgbaU8Image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u8_image_view source,
  ocl_coloragent_rgba_u8_image_view output,
  std::size_t sourceChannels
) {
  if(transform == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(!transformSourceStorageMatches(transform, ocl::coloragent::SampleStorage::u8)) {
    return OCL_COLORAGENT_ICC_PROFILE_WRITER_FAILURE;
  }
  if(!sameDimensions(source, output)) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  if(source.width == 0 || source.height == 0) {
    return OCL_COLORAGENT_ICC_PROFILE_OK;
  }
  if(source.data == nullptr || output.data == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(
    !imageViewFits(source.len, source.pixel_stride, source.row_stride, source.width, source.height, sourceChannels) ||
    !imageViewFits(output.len, output.pixel_stride, output.row_stride, output.width, output.height, 4)
  ) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  if(!transformOutputCanWriteRgbaU8(transform)) {
    return OCL_COLORAGENT_ICC_PROFILE_WRITER_FAILURE;
  }
  return executeImageToRgbaU8Descriptor(
    transform,
    source.data,
    source.len,
    source.pixel_stride,
    source.row_stride,
    source.width,
    source.height,
    sourceChannels == 1
      ? OCL_COLORAGENT_CHANNEL_LAYOUT_GRAY
      : (sourceChannels == 4 ? OCL_COLORAGENT_CHANNEL_LAYOUT_RGBA : OCL_COLORAGENT_CHANNEL_LAYOUT_RGB),
    ocl::coloragent::SampleStorage::u8,
    output
  );
}

ocl_coloragent_icc_profile_status transformU16LeToRgbaU8Image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u16le_image_view source,
  ocl_coloragent_rgba_u8_image_view output,
  std::size_t sourceChannels
) {
  if(transform == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(!transformSourceStorageMatches(transform, ocl::coloragent::SampleStorage::u16le)) {
    return OCL_COLORAGENT_ICC_PROFILE_WRITER_FAILURE;
  }
  if(!sameDimensions(source, output)) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  if(source.width == 0 || source.height == 0) {
    return OCL_COLORAGENT_ICC_PROFILE_OK;
  }
  if(source.data == nullptr || output.data == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(
    !imageViewFits(source.len, source.pixel_stride, source.row_stride, source.width, source.height, sourceChannels * 2) ||
    !imageViewFits(output.len, output.pixel_stride, output.row_stride, output.width, output.height, 4)
  ) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  if(!transformOutputCanWriteRgbaU8(transform)) {
    return OCL_COLORAGENT_ICC_PROFILE_WRITER_FAILURE;
  }
  return executeImageToRgbaU8Descriptor(
    transform,
    source.data,
    source.len,
    source.pixel_stride,
    source.row_stride,
    source.width,
    source.height,
    sourceChannels == 1
      ? OCL_COLORAGENT_CHANNEL_LAYOUT_GRAY
      : (sourceChannels == 4 ? OCL_COLORAGENT_CHANNEL_LAYOUT_RGBA : OCL_COLORAGENT_CHANNEL_LAYOUT_RGB),
    ocl::coloragent::SampleStorage::u16le,
    output
  );
}

template<typename FloatView>
ocl_coloragent_icc_profile_status transformFloatToRgbaU8Buffer(
  const ocl_coloragent_transform* transform,
  FloatView source,
  ocl_coloragent_rgba_u8_buffer_view output,
  std::size_t sourceChannels,
  ocl::coloragent::SampleStorage storage
) {
  if(transform == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(!transformSourceStorageMatches(transform, storage)) {
    return OCL_COLORAGENT_ICC_PROFILE_WRITER_FAILURE;
  }
  if(source.pixel_count != output.pixel_count) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  if(source.pixel_count == 0) {
    return OCL_COLORAGENT_ICC_PROFILE_OK;
  }
  if(source.data == nullptr || output.data == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(
    !bufferViewFits(source.len, source.stride, source.pixel_count, sourceChannels) ||
    !bufferViewFits(output.len, output.stride, output.pixel_count, 4)
  ) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  if(!transformOutputCanWriteRgbaU8(transform)) {
    return OCL_COLORAGENT_ICC_PROFILE_WRITER_FAILURE;
  }
  if(!finiteFloatBufferView(source, sourceChannels)) {
    return OCL_COLORAGENT_ICC_PROFILE_INVALID_SAMPLE;
  }
  return executeBufferToRgbaU8Descriptor(
    transform,
    source.data,
    source.len * sizeof(*source.data),
    source.stride * sizeof(*source.data),
    source.pixel_count,
    sourceChannels == 1
      ? OCL_COLORAGENT_CHANNEL_LAYOUT_GRAY
      : (sourceChannels == 4 ? OCL_COLORAGENT_CHANNEL_LAYOUT_RGBA : OCL_COLORAGENT_CHANNEL_LAYOUT_RGB),
    storage,
    output
  );
}

template<typename FloatImageView, typename FloatBufferView>
ocl_coloragent_icc_profile_status transformFloatToRgbaU8Image(
  const ocl_coloragent_transform* transform,
  FloatImageView source,
  ocl_coloragent_rgba_u8_image_view output,
  std::size_t sourceChannels,
  ocl::coloragent::SampleStorage storage
) {
  if(transform == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(!transformSourceStorageMatches(transform, storage)) {
    return OCL_COLORAGENT_ICC_PROFILE_WRITER_FAILURE;
  }
  if(!sameDimensions(source, output)) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  if(source.width == 0 || source.height == 0) {
    return OCL_COLORAGENT_ICC_PROFILE_OK;
  }
  if(source.data == nullptr || output.data == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(
    !imageViewFits(source.len, source.pixel_stride, source.row_stride, source.width, source.height, sourceChannels) ||
    !imageViewFits(output.len, output.pixel_stride, output.row_stride, output.width, output.height, 4)
  ) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  if(!transformOutputCanWriteRgbaU8(transform)) {
    return OCL_COLORAGENT_ICC_PROFILE_WRITER_FAILURE;
  }
  if(!finiteFloatImageView(source, sourceChannels)) {
    return OCL_COLORAGENT_ICC_PROFILE_INVALID_SAMPLE;
  }
  return executeImageToRgbaU8Descriptor(
    transform,
    source.data,
    source.len * sizeof(*source.data),
    source.pixel_stride * sizeof(*source.data),
    source.row_stride * sizeof(*source.data),
    source.width,
    source.height,
    sourceChannels == 1
      ? OCL_COLORAGENT_CHANNEL_LAYOUT_GRAY
      : (sourceChannels == 4 ? OCL_COLORAGENT_CHANNEL_LAYOUT_RGBA : OCL_COLORAGENT_CHANNEL_LAYOUT_RGB),
    storage,
    output
  );
}

bool alphaViewFits(ocl_coloragent_u8_buffer_view alpha, std::uint32_t pixelCount) {
  if(alpha.data == nullptr && alpha.pixel_count == 0) {
    return true;
  }
  return alpha.pixel_count == pixelCount && bufferViewFits(alpha.len, alpha.stride, alpha.pixel_count, 1);
}

std::uint8_t alphaValueAt(ocl_coloragent_u8_buffer_view alpha, std::size_t index) {
  return alpha.data == nullptr ? 255 : *(alpha.data + index * alpha.stride);
}

bool alphaImageViewFits(ocl_coloragent_u8_image_view alpha, std::uint32_t width, std::uint32_t height) {
  if(alpha.data == nullptr && alpha.width == 0 && alpha.height == 0) {
    return true;
  }
  return alpha.width == width &&
    alpha.height == height &&
    imageViewFits(alpha.len, alpha.pixel_stride, alpha.row_stride, alpha.width, alpha.height, 1);
}

ocl_coloragent_icc_profile_status linearRgbF64ToDisplaySrgbRgbaU8Buffer(
  const char* sourceProfile,
  ocl_coloragent_const_rgb_f64_buffer_view source,
  ocl_coloragent_u8_buffer_view alpha,
  ocl_coloragent_rgba_u8_buffer_view output
) {
  if(sourceProfile == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(source.pixel_count != output.pixel_count) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  if(source.pixel_count == 0) {
    return OCL_COLORAGENT_ICC_PROFILE_OK;
  }
  if(source.data == nullptr || output.data == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(alpha.data == nullptr && alpha.pixel_count != 0) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(
    !bufferViewFits(source.len, source.stride, source.pixel_count, 3) ||
    !alphaViewFits(alpha, source.pixel_count) ||
    !bufferViewFits(output.len, output.stride, output.pixel_count, 4)
  ) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  try {
    for(std::size_t index = 0; index < source.pixel_count; ++index) {
      const double* sourcePixel = source.data + index * source.stride;
      const std::array<double, 3> linearSrgb =
        ocl::coloragent::transformLinearRgbToLinearSrgb(
          sourceProfile,
          sourcePixel[0],
          sourcePixel[1],
          sourcePixel[2]
        );
      std::uint8_t* outputPixel = output.data + index * output.stride;
      outputPixel[0] = ocl::coloragent::encodeLinearSrgbToU8(linearSrgb[0]);
      outputPixel[1] = ocl::coloragent::encodeLinearSrgbToU8(linearSrgb[1]);
      outputPixel[2] = ocl::coloragent::encodeLinearSrgbToU8(linearSrgb[2]);
      outputPixel[3] = alphaValueAt(alpha, index);
    }
    return OCL_COLORAGENT_ICC_PROFILE_OK;
  } catch(...) {
    return OCL_COLORAGENT_ICC_PROFILE_WRITER_FAILURE;
  }
}

ocl_coloragent_icc_profile_status linearGrayF64ToDisplaySrgbRgbaU8Buffer(
  const char* sourceProfile,
  ocl_coloragent_const_f64_buffer_view source,
  ocl_coloragent_u8_buffer_view alpha,
  ocl_coloragent_rgba_u8_buffer_view output
) {
  if(sourceProfile == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(source.pixel_count != output.pixel_count) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  if(source.pixel_count == 0) {
    return OCL_COLORAGENT_ICC_PROFILE_OK;
  }
  if(source.data == nullptr || output.data == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(alpha.data == nullptr && alpha.pixel_count != 0) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(
    !bufferViewFits(source.len, source.stride, source.pixel_count, 1) ||
    !alphaViewFits(alpha, source.pixel_count) ||
    !bufferViewFits(output.len, output.stride, output.pixel_count, 4)
  ) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  try {
    for(std::size_t index = 0; index < source.pixel_count; ++index) {
      const double gray = *(source.data + index * source.stride);
      const std::array<double, 3> linearSrgb =
        ocl::coloragent::transformLinearRgbToLinearSrgb(sourceProfile, gray, gray, gray);
      std::uint8_t* outputPixel = output.data + index * output.stride;
      outputPixel[0] = ocl::coloragent::encodeLinearSrgbToU8(linearSrgb[0]);
      outputPixel[1] = ocl::coloragent::encodeLinearSrgbToU8(linearSrgb[1]);
      outputPixel[2] = ocl::coloragent::encodeLinearSrgbToU8(linearSrgb[2]);
      outputPixel[3] = alphaValueAt(alpha, index);
    }
    return OCL_COLORAGENT_ICC_PROFILE_OK;
  } catch(...) {
    return OCL_COLORAGENT_ICC_PROFILE_WRITER_FAILURE;
  }
}

ocl_coloragent_icc_profile_status linearRgbF64ToDisplaySrgbRgbaU8Image(
  const char* sourceProfile,
  ocl_coloragent_const_rgb_f64_image_view source,
  ocl_coloragent_u8_image_view alpha,
  ocl_coloragent_rgba_u8_image_view output
) {
  if(sourceProfile == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(!sameDimensions(source, output)) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  if(source.width == 0 || source.height == 0) {
    return OCL_COLORAGENT_ICC_PROFILE_OK;
  }
  if(source.data == nullptr || output.data == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(alpha.data == nullptr && (alpha.width != 0 || alpha.height != 0)) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(
    !imageViewFits(source.len, source.pixel_stride, source.row_stride, source.width, source.height, 3) ||
    !alphaImageViewFits(alpha, source.width, source.height) ||
    !imageViewFits(output.len, output.pixel_stride, output.row_stride, output.width, output.height, 4)
  ) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  std::size_t sourceRowLen = 0;
  std::size_t alphaRowLen = 0;
  std::size_t outputRowLen = 0;
  rowWidthFits(source.width, source.pixel_stride, 3, sourceRowLen);
  if(alpha.data != nullptr) {
    rowWidthFits(alpha.width, alpha.pixel_stride, 1, alphaRowLen);
  }
  rowWidthFits(output.width, output.pixel_stride, 4, outputRowLen);
  for(std::uint32_t row = 0; row < source.height; ++row) {
    const ocl_coloragent_u8_buffer_view alphaRow = alpha.data == nullptr
      ? ocl_coloragent_u8_buffer_view{ nullptr, 0, 0, 0 }
      : ocl_coloragent_u8_buffer_view{
        alpha.data + static_cast<std::size_t>(row) * alpha.row_stride,
        alphaRowLen,
        alpha.pixel_stride,
        alpha.width
      };
    const ocl_coloragent_icc_profile_status status = linearRgbF64ToDisplaySrgbRgbaU8Buffer(
      sourceProfile,
      {
        source.data + static_cast<std::size_t>(row) * source.row_stride,
        sourceRowLen,
        source.pixel_stride,
        source.width
      },
      alphaRow,
      { output.data + static_cast<std::size_t>(row) * output.row_stride, outputRowLen, output.pixel_stride, output.width }
    );
    if(status != OCL_COLORAGENT_ICC_PROFILE_OK) {
      return status;
    }
  }
  return OCL_COLORAGENT_ICC_PROFILE_OK;
}

ocl_coloragent_icc_profile_status linearGrayF64ToDisplaySrgbRgbaU8Image(
  const char* sourceProfile,
  ocl_coloragent_const_f64_image_view source,
  ocl_coloragent_u8_image_view alpha,
  ocl_coloragent_rgba_u8_image_view output
) {
  if(sourceProfile == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(!sameDimensions(source, output)) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  if(source.width == 0 || source.height == 0) {
    return OCL_COLORAGENT_ICC_PROFILE_OK;
  }
  if(source.data == nullptr || output.data == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(alpha.data == nullptr && (alpha.width != 0 || alpha.height != 0)) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(
    !imageViewFits(source.len, source.pixel_stride, source.row_stride, source.width, source.height, 1) ||
    !alphaImageViewFits(alpha, source.width, source.height) ||
    !imageViewFits(output.len, output.pixel_stride, output.row_stride, output.width, output.height, 4)
  ) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  std::size_t sourceRowLen = 0;
  std::size_t alphaRowLen = 0;
  std::size_t outputRowLen = 0;
  rowWidthFits(source.width, source.pixel_stride, 1, sourceRowLen);
  if(alpha.data != nullptr) {
    rowWidthFits(alpha.width, alpha.pixel_stride, 1, alphaRowLen);
  }
  rowWidthFits(output.width, output.pixel_stride, 4, outputRowLen);
  for(std::uint32_t row = 0; row < source.height; ++row) {
    const ocl_coloragent_u8_buffer_view alphaRow = alpha.data == nullptr
      ? ocl_coloragent_u8_buffer_view{ nullptr, 0, 0, 0 }
      : ocl_coloragent_u8_buffer_view{
        alpha.data + static_cast<std::size_t>(row) * alpha.row_stride,
        alphaRowLen,
        alpha.pixel_stride,
        alpha.width
      };
    const ocl_coloragent_icc_profile_status status = linearGrayF64ToDisplaySrgbRgbaU8Buffer(
      sourceProfile,
      {
        source.data + static_cast<std::size_t>(row) * source.row_stride,
        sourceRowLen,
        source.pixel_stride,
        source.width
      },
      alphaRow,
      { output.data + static_cast<std::size_t>(row) * output.row_stride, outputRowLen, output.pixel_stride, output.width }
    );
    if(status != OCL_COLORAGENT_ICC_PROFILE_OK) {
      return status;
    }
  }
  return OCL_COLORAGENT_ICC_PROFILE_OK;
}

} // namespace

extern "C" {

const char* ocl_coloragent_contract_version(void) {
  return "coloragent-contract@0";
}

const char* ocl_coloragent_implementation_version(void) {
  return "ocl-coloragent-native@0.1.0";
}

const char* ocl_coloragent_icc_profile_status_message(uint32_t status) {
  return ocl::coloragent::iccProfileStatusMessage(
    static_cast<ocl::coloragent::IccProfileStatusCode>(status)
  );
}

const char* ocl_coloragent_callable_generation_status_message(uint32_t status) {
  switch(static_cast<ocl_coloragent_callable_generation_status>(status)) {
    case OCL_COLORAGENT_CALLABLE_GENERATION_OK:
      return "ok";
    case OCL_COLORAGENT_CALLABLE_GENERATION_NULL_POINTER:
      return "null pointer";
    case OCL_COLORAGENT_CALLABLE_GENERATION_UNSUPPORTED_TRANSFORM_TOPOLOGY:
      return "unsupported transform topology";
    case OCL_COLORAGENT_CALLABLE_GENERATION_INVALID_PROGRAM:
      return "invalid program";
    case OCL_COLORAGENT_CALLABLE_GENERATION_UNSUPPORTED_TARGET:
      return "unsupported target or target capability";
    case OCL_COLORAGENT_CALLABLE_GENERATION_SOURCE_GENERATION_FAILURE:
      return "source generation failure";
    case OCL_COLORAGENT_CALLABLE_GENERATION_COMPILATION_FAILURE:
      return "compilation failure";
  }
  return "unknown callable generation status";
}

ocl_coloragent_icc_profile_status ocl_coloragent_new(ocl_coloragent** output) {
  if(output == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  *output = nullptr;
  try {
    *output = new ocl_coloragent();
    return OCL_COLORAGENT_ICC_PROFILE_OK;
  } catch(...) {
    return OCL_COLORAGENT_ICC_PROFILE_WRITER_FAILURE;
  }
}

void ocl_coloragent_free(ocl_coloragent* agent) {
  delete agent;
}

ocl_coloragent_icc_profile_status ocl_coloragent_profile_validate(
  ocl_coloragent* agent,
  const uint8_t* profileBytes,
  size_t profileLen,
  ocl_coloragent_profile** output
) {
  if(agent == nullptr || profileBytes == nullptr || profileLen == 0 || output == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  *output = nullptr;
  try {
    ocl::coloragent::ProfileValidationResult validation =
      ocl::coloragent::validateAndNormalizeProfile(std::span<const std::uint8_t>(profileBytes, profileLen));
    if(!validation.valid()) {
      return OCL_COLORAGENT_ICC_PROFILE_WRITER_FAILURE;
    }
    auto* profile = new ocl_coloragent_profile();
    profile->validation = std::move(validation);
    profile->inspection = ocl::coloragent::inspectProfile(
      std::span<const std::uint8_t>(profile->validation.normalizedBytes)
    );
    profile->recognition = ocl::coloragent::recognizeProfile(profile->inspection);
    *output = profile;
    return OCL_COLORAGENT_ICC_PROFILE_OK;
  } catch(...) {
    return OCL_COLORAGENT_ICC_PROFILE_WRITER_FAILURE;
  }
}

void ocl_coloragent_profile_free(ocl_coloragent_profile* profile) {
  delete profile;
}

size_t ocl_coloragent_profile_identity(
  const ocl_coloragent_profile* profile,
  char* output,
  size_t outputLen
) {
  if(profile == nullptr) {
    return 0;
  }
  return copyString(profile->validation.identity, output, outputLen);
}

size_t ocl_coloragent_profile_byte_len(const ocl_coloragent_profile* profile) {
  return profile == nullptr ? 0 : profile->validation.normalizedBytes.size();
}

ocl_coloragent_icc_profile_status ocl_coloragent_profile_copy_bytes(
  const ocl_coloragent_profile* profile,
  uint8_t* output,
  size_t outputLen
) {
  if(profile == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  return copyBytes(profile->validation.normalizedBytes, output, outputLen);
}

ocl_coloragent_icc_profile_status ocl_coloragent_prepare_presentation_destination_from_icc(
  ocl_coloragent* agent,
  const char* destinationObservationId,
  const uint8_t* profileBytes,
  size_t profileLen,
  const char* layerContentRole,
  const char* layerContentProvenance,
  const char* physicalDisplayRole,
  const char* physicalDisplayProvenance,
  const char* outputRepresentation,
  const char* outputRange,
  uint32_t renderingIntent,
  uint32_t blackPointCompensation,
  ocl_coloragent_prepared_presentation_destination** output
) {
  if(agent == nullptr || destinationObservationId == nullptr ||
      profileBytes == nullptr || profileLen == 0 ||
      layerContentRole == nullptr || layerContentProvenance == nullptr ||
      physicalDisplayRole == nullptr || physicalDisplayProvenance == nullptr ||
      outputRepresentation == nullptr || outputRange == nullptr || output == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  *output = nullptr;
  if(destinationObservationId[0] == '\0' ||
      layerContentRole[0] == '\0' || layerContentProvenance[0] == '\0' ||
      physicalDisplayRole[0] == '\0' || physicalDisplayProvenance[0] == '\0' ||
      outputRepresentation[0] == '\0' || outputRange[0] == '\0' ||
      !validRenderingIntent(renderingIntent) || blackPointCompensation > 1u) {
    return OCL_COLORAGENT_ICC_PROFILE_INVALID_SAMPLE;
  }
  if(profileLen > OCL_COLORAGENT_PREPARED_PRESENTATION_DESTINATION_MAX_ICC_BYTES) {
    return OCL_COLORAGENT_ICC_PROFILE_INVALID_SAMPLE;
  }
  try {
    ocl::coloragent::ProfileValidationResult validation =
      ocl::coloragent::validateAndNormalizeProfile(std::span<const std::uint8_t>(profileBytes, profileLen));
    if(!validation.valid()) {
      return OCL_COLORAGENT_ICC_PROFILE_WRITER_FAILURE;
    }
    ocl::coloragent::ColorSpace colorSpace{
      ocl::coloragent::characterizeIccProfile(validation.normalizedBytes)
    };
    auto* destination = new ocl_coloragent_prepared_presentation_destination();
    destination->observationId = destinationObservationId;
    destination->outputRepresentation = outputRepresentation;
    destination->outputRange = outputRange;
    destination->renderingIntent = renderingIntent;
    destination->blackPointCompensation = blackPointCompensation;
    destination->materialBytes = std::move(validation.normalizedBytes);
    destination->materialIdentity = std::move(validation.identity);
    destination->colorSpaceCbor =
      ocl::coloragent::encodeColorSpaceCbor(colorSpace);
    destination->colorSpaceIdentity =
      ocl::coloragent::colorSpaceIdentity(colorSpace);
    destination->layerContent = {
      layerContentRole,
      layerContentProvenance,
      bindingIdentity(
        destination->materialIdentity,
        destination->colorSpaceIdentity,
        layerContentRole,
        layerContentProvenance
      )
    };
    destination->physicalDisplay = {
      physicalDisplayRole,
      physicalDisplayProvenance,
      bindingIdentity(
        destination->materialIdentity,
        destination->colorSpaceIdentity,
        physicalDisplayRole,
        physicalDisplayProvenance
      )
    };
    destination->destinationIdentity = presentationDestinationIdentity(
      destination->layerContent.bindingIdentity,
      destination->physicalDisplay.bindingIdentity,
      destination->outputRepresentation,
      destination->outputRange,
      destination->renderingIntent,
      destination->blackPointCompensation
    );
    *output = destination;
    return OCL_COLORAGENT_ICC_PROFILE_OK;
  } catch(...) {
    return OCL_COLORAGENT_ICC_PROFILE_WRITER_FAILURE;
  }
}

void ocl_coloragent_prepared_presentation_destination_free(
  ocl_coloragent_prepared_presentation_destination* destination
) {
  delete destination;
}

ocl_coloragent_icc_profile_status ocl_coloragent_prepared_presentation_destination_borrow_view(
  const ocl_coloragent_prepared_presentation_destination* destination,
  ocl_coloragent_prepared_presentation_destination_view* output
) {
  if(destination == nullptr || output == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  *output = {
    destination->observationId.c_str(),
    destination->destinationIdentity.c_str(),
    destination->outputRepresentation.c_str(),
    destination->outputRange.c_str(),
    destination->renderingIntent,
    destination->blackPointCompensation,
    {
      destination->layerContent.role.c_str(),
      destination->layerContent.provenance.c_str(),
      destination->layerContent.bindingIdentity.c_str(),
      destination->materialIdentity.c_str(),
      destination->materialBytes.data(),
      destination->materialBytes.size(),
      destination->colorSpaceIdentity.c_str(),
      destination->colorSpaceCbor.data(),
      destination->colorSpaceCbor.size()
    },
    {
      destination->physicalDisplay.role.c_str(),
      destination->physicalDisplay.provenance.c_str(),
      destination->physicalDisplay.bindingIdentity.c_str(),
      destination->materialIdentity.c_str(),
      destination->materialBytes.data(),
      destination->materialBytes.size(),
      destination->colorSpaceIdentity.c_str(),
      destination->colorSpaceCbor.data(),
      destination->colorSpaceCbor.size()
    }
  };
  return OCL_COLORAGENT_ICC_PROFILE_OK;
}

ocl_coloragent_icc_profile_status ocl_coloragent_profile_inspect(
  const ocl_coloragent_profile* profile,
  ocl_coloragent_profile_inspection* output
) {
  if(profile == nullptr || output == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  *output = {
    profile->inspection.versionRaw,
    profile->inspection.createdAt[0],
    profile->inspection.createdAt[1],
    profile->inspection.createdAt[2],
    profile->inspection.createdAt[3],
    profile->inspection.createdAt[4],
    profile->inspection.createdAt[5],
    profile->inspection.isRgb ? 1u : 0u,
    profile->inspection.isGray ? 1u : 0u,
    profile->inspection.hasMatrixRgb ? 1u : 0u,
    profile->inspection.hasSharedRgbTrc ? 1u : 0u,
    profile->inspection.hasChromaticAdaptation ? 1u : 0u,
    profile->inspection.tags.size()
  };
  return OCL_COLORAGENT_ICC_PROFILE_OK;
}

size_t ocl_coloragent_profile_class(
  const ocl_coloragent_profile* profile,
  char* output,
  size_t outputLen
) {
  return profile == nullptr ? 0 : copyString(profile->inspection.profileClass, output, outputLen);
}

size_t ocl_coloragent_profile_preferred_cmm(
  const ocl_coloragent_profile* profile,
  char* output,
  size_t outputLen
) {
  return profile == nullptr ? 0 : copyString(profile->inspection.preferredCmm, output, outputLen);
}

size_t ocl_coloragent_profile_color_space(
  const ocl_coloragent_profile* profile,
  char* output,
  size_t outputLen
) {
  return profile == nullptr ? 0 : copyString(profile->inspection.colorSpace, output, outputLen);
}

size_t ocl_coloragent_profile_pcs(
  const ocl_coloragent_profile* profile,
  char* output,
  size_t outputLen
) {
  return profile == nullptr ? 0 : copyString(profile->inspection.pcs, output, outputLen);
}

size_t ocl_coloragent_profile_manufacturer(
  const ocl_coloragent_profile* profile,
  char* output,
  size_t outputLen
) {
  return profile == nullptr ? 0 : copyString(profile->inspection.manufacturer, output, outputLen);
}

size_t ocl_coloragent_profile_model(
  const ocl_coloragent_profile* profile,
  char* output,
  size_t outputLen
) {
  return profile == nullptr ? 0 : copyString(profile->inspection.model, output, outputLen);
}

size_t ocl_coloragent_profile_creator(
  const ocl_coloragent_profile* profile,
  char* output,
  size_t outputLen
) {
  return profile == nullptr ? 0 : copyString(profile->inspection.creator, output, outputLen);
}

size_t ocl_coloragent_profile_description(
  const ocl_coloragent_profile* profile,
  char* output,
  size_t outputLen
) {
  if(profile == nullptr || !profile->inspection.description) {
    return 0;
  }
  return copyString(*profile->inspection.description, output, outputLen);
}

size_t ocl_coloragent_profile_copyright(
  const ocl_coloragent_profile* profile,
  char* output,
  size_t outputLen
) {
  if(profile == nullptr || !profile->inspection.copyright) {
    return 0;
  }
  return copyString(*profile->inspection.copyright, output, outputLen);
}

size_t ocl_coloragent_profile_display_name(
  const ocl_coloragent_profile* profile,
  char* output,
  size_t outputLen
) {
  if(profile == nullptr) {
    return 0;
  }
  return copyString(profileInfoCardFor(profile).displayName, output, outputLen);
}

size_t ocl_coloragent_profile_class_label(
  const ocl_coloragent_profile* profile,
  char* output,
  size_t outputLen
) {
  if(profile == nullptr) {
    return 0;
  }
  return copyString(profileInfoCardFor(profile).profileClassLabel, output, outputLen);
}

size_t ocl_coloragent_profile_color_space_label(
  const ocl_coloragent_profile* profile,
  char* output,
  size_t outputLen
) {
  if(profile == nullptr) {
    return 0;
  }
  return copyString(profileInfoCardFor(profile).colorSpaceLabel, output, outputLen);
}

size_t ocl_coloragent_profile_pcs_label(
  const ocl_coloragent_profile* profile,
  char* output,
  size_t outputLen
) {
  if(profile == nullptr) {
    return 0;
  }
  return copyString(profileInfoCardFor(profile).pcsLabel, output, outputLen);
}

size_t ocl_coloragent_profile_white_point_label(
  const ocl_coloragent_profile* profile,
  char* output,
  size_t outputLen
) {
  if(profile == nullptr) {
    return 0;
  }
  return copyString(profileInfoCardFor(profile).whitePointLabel, output, outputLen);
}

size_t ocl_coloragent_profile_transfer_summary(
  const ocl_coloragent_profile* profile,
  char* output,
  size_t outputLen
) {
  if(profile == nullptr) {
    return 0;
  }
  return copyString(profileInfoCardFor(profile).transferSummary, output, outputLen);
}

ocl_coloragent_icc_profile_status ocl_coloragent_profile_get_chromaticities(
  const ocl_coloragent_profile* profile,
  ocl_coloragent_profile_chromaticities* output
) {
  if(profile == nullptr || output == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  *output = profileChromaticitiesToC(ocl::coloragent::profileChromaticities(profile->inspection));
  return OCL_COLORAGENT_ICC_PROFILE_OK;
}

ocl_coloragent_icc_profile_status ocl_coloragent_profile_recognition_flags(
  const ocl_coloragent_profile* profile,
  ocl_coloragent_profile_recognition* output
) {
  if(profile == nullptr || output == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  *output = {
    profile->recognition ? 1u : 0u,
    profile->recognition && profile->recognition->exactManifestMatch ? 1u : 0u,
    profile->recognition && profile->recognition->structuralMatch ? 1u : 0u
  };
  return OCL_COLORAGENT_ICC_PROFILE_OK;
}

size_t ocl_coloragent_profile_recognized_token(
  const ocl_coloragent_profile* profile,
  char* output,
  size_t outputLen
) {
  if(profile == nullptr || !profile->recognition) {
    return 0;
  }
  return copyString(profile->recognition->token, output, outputLen);
}

ocl_coloragent_icc_profile_status ocl_coloragent_profile_build_gamut_mesh(
  const ocl_coloragent_profile* profile,
  ocl_coloragent_profile_gamut_options options,
  ocl_coloragent_profile_gamut_mesh_info* info,
  ocl_coloragent_profile_gamut_vertex* vertices,
  size_t verticesLen,
  ocl_coloragent_profile_gamut_triangle* triangles,
  size_t trianglesLen,
  ocl_coloragent_profile_gamut_line_segment* outlineSegments,
  size_t outlineSegmentsLen
) {
  if(profile == nullptr || info == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  try {
    ocl::coloragent::ProfileGamutOptions cppOptions;
    cppOptions.coordinateSpace = gamutCoordinateSpaceFromC(options.coordinate_space);
    cppOptions.gridPointsPerAxis = options.grid_points_per_axis;
    ocl::coloragent::ProfileGamutMesh mesh;
    const ocl::coloragent::IccProfileStatus status = ocl::coloragent::buildProfileGamutMesh(
      std::span<const std::uint8_t>(profile->validation.normalizedBytes),
      cppOptions,
      mesh
    );
    if(!status.ok()) {
      return toC(status);
    }
    *info = {
      gamutCoordinateSpaceToC(mesh.coordinateSpace),
      mesh.gridPointsPerAxis,
      {
        gamutVertexToC(mesh.bounds.minimum),
        gamutVertexToC(mesh.bounds.maximum)
      },
      mesh.vertices.size(),
      mesh.triangles.size(),
      mesh.outlineSegments.size()
    };
    if(verticesLen < mesh.vertices.size() ||
       trianglesLen < mesh.triangles.size() ||
       outlineSegmentsLen < mesh.outlineSegments.size()) {
      return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
    }
    if(!mesh.vertices.empty() && vertices == nullptr) {
      return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
    }
    if(!mesh.triangles.empty() && triangles == nullptr) {
      return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
    }
    if(!mesh.outlineSegments.empty() && outlineSegments == nullptr) {
      return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
    }
    for(std::size_t index = 0; index < mesh.vertices.size(); ++index) {
      vertices[index] = gamutVertexToC(mesh.vertices[index]);
    }
    for(std::size_t index = 0; index < mesh.triangles.size(); ++index) {
      triangles[index] = {
        mesh.triangles[index].a,
        mesh.triangles[index].b,
        mesh.triangles[index].c
      };
    }
    for(std::size_t index = 0; index < mesh.outlineSegments.size(); ++index) {
      outlineSegments[index] = {
        mesh.outlineSegments[index].a,
        mesh.outlineSegments[index].b
      };
    }
    return OCL_COLORAGENT_ICC_PROFILE_OK;
  } catch(...) {
    return OCL_COLORAGENT_ICC_PROFILE_WRITER_FAILURE;
  }
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_compile_with_options(
  ocl_coloragent* agent,
  const ocl_coloragent_color_frame_format* source,
  const ocl_coloragent_profile* sourceProfile,
  ocl_coloragent_transform_compile_options options,
  ocl_coloragent_transform** output
) {
  if(agent == nullptr || source == nullptr || output == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  *output = nullptr;
  try {
    ocl::coloragent::ColorFrameFormat cppSource = fromC(*source);
    const ocl::coloragent::SourceProfile cppSourceProfile =
      sourceProfileFromC(sourceProfile);
    const ocl::coloragent::TransformOptions cppOptions = transformOptionsFromC(options);
    auto* transform = new ocl_coloragent_transform(
      cppSource,
      ocl::coloragent::compileColorTransform(cppSource, cppSourceProfile, cppOptions)
    );
    *output = transform;
    return OCL_COLORAGENT_ICC_PROFILE_OK;
  } catch(...) {
    return OCL_COLORAGENT_ICC_PROFILE_WRITER_FAILURE;
  }
}

void ocl_coloragent_transform_free(ocl_coloragent_transform* transform) {
  delete transform;
}

size_t ocl_coloragent_transform_profile(
  const ocl_coloragent_transform* transform,
  char* output,
  size_t outputLen
) {
  if(transform == nullptr) {
    return 0;
  }
  return copyString(transform->plan.profile, output, outputLen);
}

size_t ocl_coloragent_transform_reason(
  const ocl_coloragent_transform* transform,
  char* output,
  size_t outputLen
) {
  if(transform == nullptr) {
    return 0;
  }
  return copyString(transform->plan.reason, output, outputLen);
}

size_t ocl_coloragent_transform_identity_input(
  const ocl_coloragent_transform* transform,
  char* output,
  size_t outputLen
) {
  if(transform == nullptr) {
    return 0;
  }
  return copyString(transform->plan.identityInput, output, outputLen);
}

size_t ocl_coloragent_transform_program_identity(
  const ocl_coloragent_transform* transform,
  char* output,
  size_t outputLen
) {
  if(transform == nullptr || !transform->plan.transformProgram) {
    return 0;
  }
  return copyString(transform->plan.transformProgram->identity, output, outputLen);
}

size_t ocl_coloragent_transform_program_serialized(
  const ocl_coloragent_transform* transform,
  char* output,
  size_t outputLen
) {
  if(transform == nullptr || !transform->plan.transformProgram) {
    return 0;
  }
  return copyString(transform->plan.transformProgram->serialized, output, outputLen);
}

size_t ocl_coloragent_transform_program_operation_count(
  const ocl_coloragent_transform* transform
) {
  if(transform == nullptr || !transform->plan.transformProgram) {
    return 0;
  }
  return ocl::coloragent::transformProgramOperationCount(*transform->plan.transformProgram);
}

uint32_t ocl_coloragent_transform_program_operation_kind_at(
  const ocl_coloragent_transform* transform,
  size_t index
) {
  if(transform == nullptr || !transform->plan.transformProgram) {
    return OCL_COLORAGENT_TRANSFORM_PROGRAM_OPERATION_UNKNOWN;
  }
  const std::optional<ocl::coloragent::TransformProgramOperationKind> kind =
    ocl::coloragent::transformProgramOperationKind(*transform->plan.transformProgram, index);
  return kind
    ? transformProgramOperationKindToC(*kind)
    : OCL_COLORAGENT_TRANSFORM_PROGRAM_OPERATION_UNKNOWN;
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_program_describe(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_transform_program_info* output
) {
  if(transform == nullptr || output == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  *output = {};
  if(!transform->plan.transformProgram) {
    output->kind = OCL_COLORAGENT_TRANSFORM_PROGRAM_UNKNOWN;
    return OCL_COLORAGENT_ICC_PROFILE_OK;
  }
  const ocl::coloragent::TransformProgram& program = *transform->plan.transformProgram;
  output->kind = transformProgramKindToC(program.kind);
  output->destination_transfer_encoding = transferEncodingToC(program.destination.transferEncoding);
  output->destination_channel_layout = channelLayoutToC(program.destination.channelLayout);
  output->destination_sample_storage = descriptorSampleStorageToC(program.destination.sampleStorage);
  output->rendering_intent = renderingIntentToC(program.renderingIntent);
  output->black_point_compensation = program.blackPointCompensation ? 1u : 0u;
  output->operation_count = program.operations.size();
  return OCL_COLORAGENT_ICC_PROFILE_OK;
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_program_operation_info_at(
  const ocl_coloragent_transform* transform,
  size_t index,
  ocl_coloragent_transform_program_operation_info* output
) {
  if(transform == nullptr || output == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  *output = {};
  if(!transform->plan.transformProgram || index >= transform->plan.transformProgram->operations.size()) {
    output->kind = OCL_COLORAGENT_TRANSFORM_PROGRAM_OPERATION_UNKNOWN;
    return OCL_COLORAGENT_ICC_PROFILE_OK;
  }
  const ocl::coloragent::TransformProgramOperation& operation =
    transform->plan.transformProgram->operations[index];
  output->kind = transformProgramOperationKindToC(operation.kind);
  output->stage_role = transformProgramStageRoleToC(operation.stageRole);
  output->input_channel_layout = channelLayoutToC(operation.inputChannelLayout);
  output->output_channel_layout = channelLayoutToC(operation.outputChannelLayout);
  output->input_channel_count = operation.inputChannelCount;
  output->output_channel_count = operation.outputChannelCount;
  output->transfer_encoding = transferEncodingToC(operation.transferEncoding);
  output->transfer_function = transformProgramTransferFunctionToC(operation.transferFunction);
  for(std::size_t curve = 0; curve < operation.curves.size(); ++curve) {
    output->curves[curve] = transformProgramToneCurveToC(operation.curves[curve]);
  }
  output->matrix = transformProgramMatrixToC(operation.matrix);
  for(std::size_t index = 0; index < operation.matrixOffsets.size(); ++index) {
    output->matrix_offsets[index] = operation.matrixOffsets[index];
  }
  return OCL_COLORAGENT_ICC_PROFILE_OK;
}

ocl_coloragent_callable_generation_status ocl_coloragent_transform_generate_metal_callable_fragment(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_execution_policy policy,
  ocl_coloragent_callable_fragment** output
) {
  if(transform == nullptr || output == nullptr) {
    return OCL_COLORAGENT_CALLABLE_GENERATION_NULL_POINTER;
  }
  *output = nullptr;
  if(!knownExecutionPolicy(policy) || !transform->plan.transformProgram) {
    return OCL_COLORAGENT_CALLABLE_GENERATION_INVALID_PROGRAM;
  }
  try {
    ocl::coloragent::ColorProgram program;
    const ocl::coloragent::ExecutionResult lowerStatus =
      ocl::coloragent::lowerTransformProgramToColorProgram(*transform->plan.transformProgram, program);
    if(!lowerStatus.ok()) {
      return callableLoweringStatusToC(lowerStatus);
    }
    ocl::coloragent::ColorProcessor processor;
    const ocl::coloragent::ExecutionResult compileStatus =
      ocl::coloragent::compileScalarColorProcessor(program, processor, executionPolicyFromC(policy));
    if(!compileStatus.ok()) {
      return callableProcessorCompileStatusToC(compileStatus);
    }
    auto* handle = new ocl_coloragent_callable_fragment{};
    const ocl::coloragent::CallableColorFragmentGenerationResult fragmentStatus =
      ocl::coloragent::generateCallableColorFragment(
        processor,
        ocl::coloragent::defaultMetalCallableColorFragmentTargetContract(),
        handle->fragment
    );
    if(!fragmentStatus.ok()) {
      delete handle;
      return callableFragmentStatusToC(fragmentStatus);
    }
    const ocl::coloragent::ParameterSnapshot snapshot = ocl::coloragent::captureParameterSnapshot(
      program,
      ocl::coloragent::defaultParameterBlock(program)
    );
    const ocl::coloragent::ExecutionResult payloadStatus =
      ocl::coloragent::materializeColorProcessorResources(processor, snapshot, handle->resourcePayloads);
    if(!payloadStatus.ok()) {
      delete handle;
      return callableStatusToC(
        payloadStatus,
        OCL_COLORAGENT_CALLABLE_GENERATION_INVALID_PROGRAM
      );
    }
    *output = handle;
    return OCL_COLORAGENT_CALLABLE_GENERATION_OK;
  } catch(const std::bad_alloc&) {
    return OCL_COLORAGENT_CALLABLE_GENERATION_COMPILATION_FAILURE;
  } catch(const std::exception&) {
    return OCL_COLORAGENT_CALLABLE_GENERATION_COMPILATION_FAILURE;
  }
}

void ocl_coloragent_callable_fragment_free(ocl_coloragent_callable_fragment* fragment) {
  delete fragment;
}

ocl_coloragent_icc_profile_status ocl_coloragent_callable_fragment_describe(
  const ocl_coloragent_callable_fragment* fragment,
  ocl_coloragent_callable_fragment_info* output
) {
  if(fragment == nullptr || output == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  *output = {};
  output->target = callableFragmentTargetKindToC(fragment->fragment.targetContract.target);
  output->input_domain = colorProgramDomainToC(fragment->fragment.inputDomain);
  output->output_domain = colorProgramDomainToC(fragment->fragment.outputDomain);
  output->input_value_kind = colorProgramValueKindToC(fragment->fragment.inputValueKind);
  output->output_value_kind = colorProgramValueKindToC(fragment->fragment.outputValueKind);
  output->value_program_operation_count = fragment->fragment.valueProgramOperationCount;
  output->parameter_count = fragment->fragment.parameterBlock.parameterCount;
  output->parameter_byte_length = fragment->fragment.parameterBlock.byteLength;
  output->parameter_alignment = fragment->fragment.parameterBlock.alignment;
  output->runtime_context_byte_length = fragment->fragment.runtimeContext.byteLength;
  output->runtime_context_alignment = fragment->fragment.runtimeContext.alignment;
  output->resource_count = fragment->fragment.resources.size();
  output->required_target_capability_count = fragment->fragment.requiredTargetCapabilities.size();
  return OCL_COLORAGENT_ICC_PROFILE_OK;
}

size_t ocl_coloragent_callable_fragment_identity(
  const ocl_coloragent_callable_fragment* fragment,
  char* output,
  size_t outputLen
) {
  return fragment == nullptr ? 0 : copyString(fragment->fragment.identity, output, outputLen);
}

size_t ocl_coloragent_callable_fragment_target_contract_identity(
  const ocl_coloragent_callable_fragment* fragment,
  char* output,
  size_t outputLen
) {
  return fragment == nullptr ? 0 : copyString(fragment->fragment.targetContractIdentity, output, outputLen);
}

size_t ocl_coloragent_callable_fragment_base_color_program_identity(
  const ocl_coloragent_callable_fragment* fragment,
  char* output,
  size_t outputLen
) {
  return fragment == nullptr ? 0 : copyString(fragment->fragment.baseColorProgramIdentity, output, outputLen);
}

size_t ocl_coloragent_callable_fragment_physical_color_program_identity(
  const ocl_coloragent_callable_fragment* fragment,
  char* output,
  size_t outputLen
) {
  return fragment == nullptr ? 0 : copyString(fragment->fragment.physicalColorProgramIdentity, output, outputLen);
}

size_t ocl_coloragent_callable_fragment_color_processor_identity(
  const ocl_coloragent_callable_fragment* fragment,
  char* output,
  size_t outputLen
) {
  return fragment == nullptr ? 0 : copyString(fragment->fragment.colorProcessorIdentity, output, outputLen);
}

size_t ocl_coloragent_callable_fragment_value_program_identity(
  const ocl_coloragent_callable_fragment* fragment,
  char* output,
  size_t outputLen
) {
  return fragment == nullptr ? 0 : copyString(fragment->fragment.valueProgramIdentity, output, outputLen);
}

size_t ocl_coloragent_callable_fragment_callable_symbol(
  const ocl_coloragent_callable_fragment* fragment,
  char* output,
  size_t outputLen
) {
  return fragment == nullptr ? 0 : copyString(fragment->fragment.callableSymbol, output, outputLen);
}

size_t ocl_coloragent_callable_fragment_source_identity(
  const ocl_coloragent_callable_fragment* fragment,
  char* output,
  size_t outputLen
) {
  return fragment == nullptr ? 0 : copyString(fragment->fragment.sourceIdentity, output, outputLen);
}

size_t ocl_coloragent_callable_fragment_source(
  const ocl_coloragent_callable_fragment* fragment,
  char* output,
  size_t outputLen
) {
  return fragment == nullptr ? 0 : copyString(fragment->fragment.source, output, outputLen);
}

size_t ocl_coloragent_callable_fragment_parameter_block_identity(
  const ocl_coloragent_callable_fragment* fragment,
  char* output,
  size_t outputLen
) {
  return fragment == nullptr ? 0 : copyString(fragment->fragment.parameterBlock.identity, output, outputLen);
}

size_t ocl_coloragent_callable_fragment_runtime_context_identity(
  const ocl_coloragent_callable_fragment* fragment,
  char* output,
  size_t outputLen
) {
  return fragment == nullptr ? 0 : copyString(fragment->fragment.runtimeContext.identity, output, outputLen);
}

size_t ocl_coloragent_callable_fragment_numeric_policy(
  const ocl_coloragent_callable_fragment* fragment,
  char* output,
  size_t outputLen
) {
  return fragment == nullptr ? 0 : copyString(fragment->fragment.numericPolicy, output, outputLen);
}

size_t ocl_coloragent_callable_fragment_conformance_policy(
  const ocl_coloragent_callable_fragment* fragment,
  char* output,
  size_t outputLen
) {
  return fragment == nullptr ? 0 : copyString(fragment->fragment.conformancePolicy, output, outputLen);
}

size_t ocl_coloragent_callable_fragment_diagnostic_map_identity(
  const ocl_coloragent_callable_fragment* fragment,
  char* output,
  size_t outputLen
) {
  return fragment == nullptr ? 0 : copyString(fragment->fragment.diagnosticMapIdentity, output, outputLen);
}

ocl_coloragent_icc_profile_status ocl_coloragent_callable_fragment_resource_info_at(
  const ocl_coloragent_callable_fragment* fragment,
  size_t index,
  ocl_coloragent_callable_fragment_resource_info* output
) {
  if(fragment == nullptr || output == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  *output = {};
  if(index >= fragment->fragment.resources.size()) {
    output->kind = OCL_COLORAGENT_COLOR_PROGRAM_RESOURCE_UNKNOWN;
    output->value_type = OCL_COLORAGENT_COLOR_PROCESSOR_RESOURCE_VALUE_UNKNOWN;
    return OCL_COLORAGENT_ICC_PROFILE_OK;
  }
  const ocl::coloragent::CallableColorFragmentResourceDescriptor& resource =
    fragment->fragment.resources[index];
  output->logical_index = resource.logicalIndex;
  output->kind = colorProgramResourceKindToC(resource.kind);
  output->value_type = colorProcessorResourceValueTypeToC(resource.valueType);
  output->byte_length = resource.byteLength;
  output->element_count = resource.elementCount;
  output->element_byte_stride = resource.elementByteStride;
  return OCL_COLORAGENT_ICC_PROFILE_OK;
}

size_t ocl_coloragent_callable_fragment_resource_identity_at(
  const ocl_coloragent_callable_fragment* fragment,
  size_t index,
  char* output,
  size_t outputLen
) {
  if(fragment == nullptr || index >= fragment->fragment.resources.size()) {
    return 0;
  }
  return copyString(fragment->fragment.resources[index].identity, output, outputLen);
}

size_t ocl_coloragent_callable_fragment_resource_local_name_at(
  const ocl_coloragent_callable_fragment* fragment,
  size_t index,
  char* output,
  size_t outputLen
) {
  if(fragment == nullptr || index >= fragment->fragment.resources.size()) {
    return 0;
  }
  return copyString(fragment->fragment.resources[index].localName, output, outputLen);
}

size_t ocl_coloragent_callable_fragment_resource_payload_at(
  const ocl_coloragent_callable_fragment* fragment,
  size_t index,
  uint8_t* output,
  size_t outputLen
) {
  if(fragment == nullptr || index >= fragment->fragment.resources.size()) {
    return 0;
  }
  const std::string& identity = fragment->fragment.resources[index].identity;
  const auto found = std::find_if(
    fragment->resourcePayloads.payloads.begin(),
    fragment->resourcePayloads.payloads.end(),
    [&](const ocl::coloragent::ColorProcessorResourcePayload& payload) {
      return payload.descriptorIdentity == identity;
    }
  );
  if(found == fragment->resourcePayloads.payloads.end()) {
    return 0;
  }
  const std::vector<std::uint8_t>& bytes = found->bytes;
  if(output != nullptr && outputLen > 0) {
    const std::size_t count = std::min(outputLen, bytes.size());
    std::memcpy(output, bytes.data(), count);
  }
  return bytes.size();
}

size_t ocl_coloragent_callable_fragment_required_target_capability_at(
  const ocl_coloragent_callable_fragment* fragment,
  size_t index,
  char* output,
  size_t outputLen
) {
  if(fragment == nullptr || index >= fragment->fragment.requiredTargetCapabilities.size()) {
    return 0;
  }
  return copyString(fragment->fragment.requiredTargetCapabilities[index], output, outputLen);
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_default_execution_policy(
  ocl_coloragent_execution_policy* output
) {
  if(output == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  *output = {
    OCL_COLORAGENT_EXECUTION_EXECUTOR_SCALAR_CPU,
    OCL_COLORAGENT_EXECUTION_PARALLELISM_CALLER_OWNED,
    OCL_COLORAGENT_EXECUTION_PRECISION_STRICT,
    OCL_COLORAGENT_EXECUTION_CONFORMANCE_REFERENCE
  };
  return OCL_COLORAGENT_ICC_PROFILE_OK;
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_prepare_execution_report(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_execution_policy policy,
  ocl_coloragent_execution_report_info* output
) {
  if(transform == nullptr || output == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  if(!knownExecutionPolicy(policy)) {
    *output = {};
    output->status = OCL_COLORAGENT_EXECUTION_STATUS_INVALID_POLICY;
    return OCL_COLORAGENT_ICC_PROFILE_OK;
  }

  *output = {
    transform->plan.transformProgram
      ? (scalarReferencePolicySupported(policy)
        ? OCL_COLORAGENT_EXECUTION_STATUS_OK
        : OCL_COLORAGENT_EXECUTION_STATUS_UNSUPPORTED)
      : OCL_COLORAGENT_EXECUTION_STATUS_UNAVAILABLE,
    resolvedExecutorForReport(policy),
    policy.parallelism,
    policy.precision,
    policy.conformance,
    policy.conformance != OCL_COLORAGENT_EXECUTION_CONFORMANCE_IMPLEMENTATION_DEFINED &&
      transform->plan.transformProgram &&
      scalarReferencePolicySupported(policy)
        ? 1u
        : 0u
  };
  return OCL_COLORAGENT_ICC_PROFILE_OK;
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_execute(
  const ocl_coloragent_transform* transform,
  const ocl_coloragent_buffer_view* source,
  ocl_coloragent_buffer_view* destination,
  ocl_coloragent_execution_policy policy,
  ocl_coloragent_execution_report_info* report
) {
  return executeDescriptor(transform, source, destination, policy, report);
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_flags(
  const ocl_coloragent_transform* transform,
  uint32_t* sourceProfileRecognized,
  uint32_t* transformRequired,
  uint32_t* transformAvailable
) {
  if(
    transform == nullptr ||
    sourceProfileRecognized == nullptr ||
    transformRequired == nullptr ||
    transformAvailable == nullptr
  ) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  *sourceProfileRecognized = transform->plan.sourceProfileRecognized ? 1u : 0u;
  *transformRequired = transform->plan.transformRequired ? 1u : 0u;
  *transformAvailable = transform->plan.transformAvailable ? 1u : 0u;
  return OCL_COLORAGENT_ICC_PROFILE_OK;
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgb_u32(
  const ocl_coloragent_transform* transform,
  uint32_t red,
  uint32_t green,
  uint32_t blue,
  ocl_coloragent_rgb_f64* output
) {
  if(transform == nullptr || output == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  try {
    const std::array<double, 3> transformed =
      ocl::coloragent::transformDecodedRgb(transform->plan, transform->source, red, green, blue);
    *output = { transformed[0], transformed[1], transformed[2] };
    return OCL_COLORAGENT_ICC_PROFILE_OK;
  } catch(...) {
    return OCL_COLORAGENT_ICC_PROFILE_WRITER_FAILURE;
  }
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgb_u8_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u8_buffer_view source,
  ocl_coloragent_rgb_f64_buffer_view output
) {
  return transformRgbU8Buffer(transform, source, output, 3);
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgba_u8_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u8_buffer_view source,
  ocl_coloragent_rgb_f64_buffer_view output
) {
  return transformRgbU8Buffer(transform, source, output, 4);
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_gray_u8_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u8_buffer_view source,
  ocl_coloragent_rgb_f64_buffer_view output
) {
  return transformGrayU8Buffer(transform, source, output);
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgb_u16le_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u16le_buffer_view source,
  ocl_coloragent_rgb_f64_buffer_view output
) {
  return transformRgbU16LeBuffer(transform, source, output, 3);
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgba_u16le_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u16le_buffer_view source,
  ocl_coloragent_rgb_f64_buffer_view output
) {
  return transformRgbU16LeBuffer(transform, source, output, 4);
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_gray_u16le_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u16le_buffer_view source,
  ocl_coloragent_rgb_f64_buffer_view output
) {
  return transformGrayU16LeBuffer(transform, source, output);
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgb_f32_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f32_buffer_view source,
  ocl_coloragent_rgb_f64_buffer_view output
) {
  return transformRgbFloatBuffer(transform, source, output, 3, ocl::coloragent::SampleStorage::f32);
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgba_f32_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f32_buffer_view source,
  ocl_coloragent_rgb_f64_buffer_view output
) {
  return transformRgbFloatBuffer(transform, source, output, 4, ocl::coloragent::SampleStorage::f32);
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_gray_f32_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f32_buffer_view source,
  ocl_coloragent_rgb_f64_buffer_view output
) {
  return transformGrayFloatBuffer(transform, source, output, ocl::coloragent::SampleStorage::f32);
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgb_f64_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f64_buffer_view source,
  ocl_coloragent_rgb_f64_buffer_view output
) {
  return transformRgbFloatBuffer(transform, source, output, 3, ocl::coloragent::SampleStorage::f64);
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgba_f64_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f64_buffer_view source,
  ocl_coloragent_rgb_f64_buffer_view output
) {
  return transformRgbFloatBuffer(transform, source, output, 4, ocl::coloragent::SampleStorage::f64);
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_gray_f64_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f64_buffer_view source,
  ocl_coloragent_rgb_f64_buffer_view output
) {
  return transformGrayFloatBuffer(transform, source, output, ocl::coloragent::SampleStorage::f64);
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgb_u8_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u8_image_view source,
  ocl_coloragent_rgb_f64_image_view output
) {
  return transformRgbU8Image(transform, source, output, 3);
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgba_u8_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u8_image_view source,
  ocl_coloragent_rgb_f64_image_view output
) {
  return transformRgbU8Image(transform, source, output, 4);
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_gray_u8_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u8_image_view source,
  ocl_coloragent_rgb_f64_image_view output
) {
  return transformGrayU8Image(transform, source, output);
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgb_u16le_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u16le_image_view source,
  ocl_coloragent_rgb_f64_image_view output
) {
  return transformRgbU16LeImage(transform, source, output, 3);
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgba_u16le_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u16le_image_view source,
  ocl_coloragent_rgb_f64_image_view output
) {
  return transformRgbU16LeImage(transform, source, output, 4);
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_gray_u16le_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u16le_image_view source,
  ocl_coloragent_rgb_f64_image_view output
) {
  return transformGrayU16LeImage(transform, source, output);
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgb_f32_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f32_image_view source,
  ocl_coloragent_rgb_f64_image_view output
) {
  return transformRgbFloatImage<ocl_coloragent_f32_image_view, ocl_coloragent_f32_buffer_view>(
    transform,
    source,
    output,
    3,
    ocl::coloragent::SampleStorage::f32
  );
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgba_f32_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f32_image_view source,
  ocl_coloragent_rgb_f64_image_view output
) {
  return transformRgbFloatImage<ocl_coloragent_f32_image_view, ocl_coloragent_f32_buffer_view>(
    transform,
    source,
    output,
    4,
    ocl::coloragent::SampleStorage::f32
  );
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_gray_f32_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f32_image_view source,
  ocl_coloragent_rgb_f64_image_view output
) {
  return transformGrayFloatImage<ocl_coloragent_f32_image_view, ocl_coloragent_f32_buffer_view>(
    transform,
    source,
    output,
    ocl::coloragent::SampleStorage::f32
  );
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgb_f64_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f64_image_view source,
  ocl_coloragent_rgb_f64_image_view output
) {
  return transformRgbFloatImage<ocl_coloragent_f64_image_view, ocl_coloragent_f64_buffer_view>(
    transform,
    source,
    output,
    3,
    ocl::coloragent::SampleStorage::f64
  );
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgba_f64_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f64_image_view source,
  ocl_coloragent_rgb_f64_image_view output
) {
  return transformRgbFloatImage<ocl_coloragent_f64_image_view, ocl_coloragent_f64_buffer_view>(
    transform,
    source,
    output,
    4,
    ocl::coloragent::SampleStorage::f64
  );
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_gray_f64_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f64_image_view source,
  ocl_coloragent_rgb_f64_image_view output
) {
  return transformGrayFloatImage<ocl_coloragent_f64_image_view, ocl_coloragent_f64_buffer_view>(
    transform,
    source,
    output,
    ocl::coloragent::SampleStorage::f64
  );
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgb_u8_to_rgba_u8_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u8_buffer_view source,
  ocl_coloragent_rgba_u8_buffer_view output
) {
  return transformU8ToRgbaU8Buffer(transform, source, output, 3);
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgba_u8_to_rgba_u8_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u8_buffer_view source,
  ocl_coloragent_rgba_u8_buffer_view output
) {
  return transformU8ToRgbaU8Buffer(transform, source, output, 4);
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_gray_u8_to_rgba_u8_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u8_buffer_view source,
  ocl_coloragent_rgba_u8_buffer_view output
) {
  return transformU8ToRgbaU8Buffer(transform, source, output, 1);
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgb_u16le_to_rgba_u8_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u16le_buffer_view source,
  ocl_coloragent_rgba_u8_buffer_view output
) {
  return transformU16LeToRgbaU8Buffer(transform, source, output, 3);
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgba_u16le_to_rgba_u8_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u16le_buffer_view source,
  ocl_coloragent_rgba_u8_buffer_view output
) {
  return transformU16LeToRgbaU8Buffer(transform, source, output, 4);
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_gray_u16le_to_rgba_u8_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u16le_buffer_view source,
  ocl_coloragent_rgba_u8_buffer_view output
) {
  return transformU16LeToRgbaU8Buffer(transform, source, output, 1);
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgb_f32_to_rgba_u8_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f32_buffer_view source,
  ocl_coloragent_rgba_u8_buffer_view output
) {
  return transformFloatToRgbaU8Buffer(transform, source, output, 3, ocl::coloragent::SampleStorage::f32);
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgba_f32_to_rgba_u8_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f32_buffer_view source,
  ocl_coloragent_rgba_u8_buffer_view output
) {
  return transformFloatToRgbaU8Buffer(transform, source, output, 4, ocl::coloragent::SampleStorage::f32);
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_gray_f32_to_rgba_u8_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f32_buffer_view source,
  ocl_coloragent_rgba_u8_buffer_view output
) {
  return transformFloatToRgbaU8Buffer(transform, source, output, 1, ocl::coloragent::SampleStorage::f32);
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgb_f64_to_rgba_u8_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f64_buffer_view source,
  ocl_coloragent_rgba_u8_buffer_view output
) {
  return transformFloatToRgbaU8Buffer(transform, source, output, 3, ocl::coloragent::SampleStorage::f64);
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgba_f64_to_rgba_u8_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f64_buffer_view source,
  ocl_coloragent_rgba_u8_buffer_view output
) {
  return transformFloatToRgbaU8Buffer(transform, source, output, 4, ocl::coloragent::SampleStorage::f64);
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_gray_f64_to_rgba_u8_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f64_buffer_view source,
  ocl_coloragent_rgba_u8_buffer_view output
) {
  return transformFloatToRgbaU8Buffer(transform, source, output, 1, ocl::coloragent::SampleStorage::f64);
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgb_u8_to_rgba_u8_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u8_image_view source,
  ocl_coloragent_rgba_u8_image_view output
) {
  return transformU8ToRgbaU8Image(transform, source, output, 3);
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgba_u8_to_rgba_u8_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u8_image_view source,
  ocl_coloragent_rgba_u8_image_view output
) {
  return transformU8ToRgbaU8Image(transform, source, output, 4);
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_gray_u8_to_rgba_u8_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u8_image_view source,
  ocl_coloragent_rgba_u8_image_view output
) {
  return transformU8ToRgbaU8Image(transform, source, output, 1);
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgb_u16le_to_rgba_u8_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u16le_image_view source,
  ocl_coloragent_rgba_u8_image_view output
) {
  return transformU16LeToRgbaU8Image(transform, source, output, 3);
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgba_u16le_to_rgba_u8_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u16le_image_view source,
  ocl_coloragent_rgba_u8_image_view output
) {
  return transformU16LeToRgbaU8Image(transform, source, output, 4);
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_gray_u16le_to_rgba_u8_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u16le_image_view source,
  ocl_coloragent_rgba_u8_image_view output
) {
  return transformU16LeToRgbaU8Image(transform, source, output, 1);
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgb_f32_to_rgba_u8_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f32_image_view source,
  ocl_coloragent_rgba_u8_image_view output
) {
  return transformFloatToRgbaU8Image<ocl_coloragent_f32_image_view, ocl_coloragent_f32_buffer_view>(
    transform,
    source,
    output,
    3,
    ocl::coloragent::SampleStorage::f32
  );
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgba_f32_to_rgba_u8_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f32_image_view source,
  ocl_coloragent_rgba_u8_image_view output
) {
  return transformFloatToRgbaU8Image<ocl_coloragent_f32_image_view, ocl_coloragent_f32_buffer_view>(
    transform,
    source,
    output,
    4,
    ocl::coloragent::SampleStorage::f32
  );
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_gray_f32_to_rgba_u8_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f32_image_view source,
  ocl_coloragent_rgba_u8_image_view output
) {
  return transformFloatToRgbaU8Image<ocl_coloragent_f32_image_view, ocl_coloragent_f32_buffer_view>(
    transform,
    source,
    output,
    1,
    ocl::coloragent::SampleStorage::f32
  );
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgb_f64_to_rgba_u8_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f64_image_view source,
  ocl_coloragent_rgba_u8_image_view output
) {
  return transformFloatToRgbaU8Image<ocl_coloragent_f64_image_view, ocl_coloragent_f64_buffer_view>(
    transform,
    source,
    output,
    3,
    ocl::coloragent::SampleStorage::f64
  );
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgba_f64_to_rgba_u8_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f64_image_view source,
  ocl_coloragent_rgba_u8_image_view output
) {
  return transformFloatToRgbaU8Image<ocl_coloragent_f64_image_view, ocl_coloragent_f64_buffer_view>(
    transform,
    source,
    output,
    4,
    ocl::coloragent::SampleStorage::f64
  );
}

ocl_coloragent_icc_profile_status ocl_coloragent_transform_gray_f64_to_rgba_u8_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f64_image_view source,
  ocl_coloragent_rgba_u8_image_view output
) {
  return transformFloatToRgbaU8Image<ocl_coloragent_f64_image_view, ocl_coloragent_f64_buffer_view>(
    transform,
    source,
    output,
    1,
    ocl::coloragent::SampleStorage::f64
  );
}

ocl_coloragent_icc_profile_status ocl_coloragent_linear_rgb_f64_to_display_srgb_rgba_u8_buffer(
  const char* sourceProfile,
  ocl_coloragent_const_rgb_f64_buffer_view source,
  ocl_coloragent_u8_buffer_view alpha,
  ocl_coloragent_rgba_u8_buffer_view output
) {
  return linearRgbF64ToDisplaySrgbRgbaU8Buffer(sourceProfile, source, alpha, output);
}

ocl_coloragent_icc_profile_status ocl_coloragent_linear_gray_f64_to_display_srgb_rgba_u8_buffer(
  const char* sourceProfile,
  ocl_coloragent_const_f64_buffer_view source,
  ocl_coloragent_u8_buffer_view alpha,
  ocl_coloragent_rgba_u8_buffer_view output
) {
  return linearGrayF64ToDisplaySrgbRgbaU8Buffer(sourceProfile, source, alpha, output);
}

ocl_coloragent_icc_profile_status ocl_coloragent_linear_rgb_f64_to_display_srgb_rgba_u8_image(
  const char* sourceProfile,
  ocl_coloragent_const_rgb_f64_image_view source,
  ocl_coloragent_u8_image_view alpha,
  ocl_coloragent_rgba_u8_image_view output
) {
  return linearRgbF64ToDisplaySrgbRgbaU8Image(sourceProfile, source, alpha, output);
}

ocl_coloragent_icc_profile_status ocl_coloragent_linear_gray_f64_to_display_srgb_rgba_u8_image(
  const char* sourceProfile,
  ocl_coloragent_const_f64_image_view source,
  ocl_coloragent_u8_image_view alpha,
  ocl_coloragent_rgba_u8_image_view output
) {
  return linearGrayF64ToDisplaySrgbRgbaU8Image(sourceProfile, source, alpha, output);
}

ocl_coloragent_icc_profile_status ocl_coloragent_default_icc_sampling_policy(
  ocl_coloragent_icc_sampling_policy* output
) {
  if(output == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  *output = toC(ocl::coloragent::defaultIccSamplingPolicy());
  return OCL_COLORAGENT_ICC_PROFILE_OK;
}

ocl_coloragent_icc_profile_status ocl_coloragent_default_icc_comparison_sampling_policy(
  ocl_coloragent_icc_sampling_policy* output
) {
  if(output == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  *output = toC(ocl::coloragent::defaultIccComparisonSamplingPolicy());
  return OCL_COLORAGENT_ICC_PROFILE_OK;
}

ocl_coloragent_icc_profile_status ocl_coloragent_validate_icc_identity(
  const uint8_t* profileBytes,
  size_t profileLen,
  char* identity,
  size_t identityLen,
  size_t* identityWritten
) {
  if(profileBytes == nullptr || profileLen == 0) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  const ocl::coloragent::ProfileValidationResult validated =
    ocl::coloragent::validateAndNormalizeProfile(std::span<const std::uint8_t>(profileBytes, profileLen));
  if(!validated.valid()) {
    return OCL_COLORAGENT_ICC_PROFILE_WRITER_FAILURE;
  }
  if(identityWritten != nullptr) {
    *identityWritten = validated.identity.size();
  }
  if(identity != nullptr && identityLen <= validated.identity.size()) {
    return OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL;
  }
  copyString(validated.identity, identity, identityLen);
  return OCL_COLORAGENT_ICC_PROFILE_OK;
}

ocl_coloragent_icc_profile_status ocl_coloragent_write_matrix_trc_rgb_profile_icc_artifact(
  const ocl_coloragent_matrix_trc_rgb_profile* source,
  uint8_t* output,
  size_t outputLen,
  size_t* written,
  char* identity,
  size_t identityLen,
  size_t* identityWritten
) {
  if(source == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  ocl::coloragent::IccProfileArtifact artifact;
  const ocl::coloragent::IccProfileStatus status =
    ocl::coloragent::writeMatrixTrcRgbProfileIccArtifact(fromC(*source), artifact);
  if(!status.ok()) {
    return toC(status);
  }
  return copyArtifact(artifact, output, outputLen, written, identity, identityLen, identityWritten);
}

ocl_coloragent_icc_profile_status ocl_coloragent_write_sampled_rgb_d50_xyz_profile_icc_artifact(
  const ocl_coloragent_matrix_trc_rgb_profile* source,
  ocl_coloragent_icc_sampling_policy samplingPolicy,
  ocl_coloragent_d50_xyz_transform_sampler sampler,
  void* userdata,
  uint8_t* output,
  size_t outputLen,
  size_t* written,
  char* identity,
  size_t identityLen,
  size_t* identityWritten
) {
  if(source == nullptr || sampler == nullptr) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  SamplerBridge bridge{ sampler, userdata };
  ocl::coloragent::IccProfileArtifact artifact;
  const ocl::coloragent::IccProfileStatus status =
    ocl::coloragent::writeSampledRgbD50XyzProfileIccArtifact(
      fromC(*source),
      fromC(samplingPolicy),
      sampleFromC,
      &bridge,
      artifact
    );
  if(!status.ok()) {
    return toC(status);
  }
  return copyArtifact(artifact, output, outputLen, written, identity, identityLen, identityWritten);
}

ocl_coloragent_icc_profile_status ocl_coloragent_evaluate_rgb_to_d50_xyz_icc(
  const uint8_t* profileBytes,
  size_t profileLen,
  const ocl_coloragent_rgb_f64* input,
  ocl_coloragent_d50_xyz* output,
  size_t count
) {
  if(profileBytes == nullptr || profileLen == 0 || (count > 0 && (input == nullptr || output == nullptr))) {
    return OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER;
  }
  std::vector<ocl::coloragent::RgbF64> cppInput;
  cppInput.reserve(count);
  for(std::size_t index = 0; index < count; ++index) {
    cppInput.push_back({ input[index].r, input[index].g, input[index].b });
  }
  std::vector<ocl::coloragent::D50LinearXyz> cppOutput(count);
  const ocl::coloragent::IccProfileStatus status =
    ocl::coloragent::evaluateRgbToD50XyzIcc(
      std::span<const std::uint8_t>(profileBytes, profileLen),
      std::span<const ocl::coloragent::RgbF64>(cppInput),
      std::span<ocl::coloragent::D50LinearXyz>(cppOutput)
    );
  if(!status.ok()) {
    return toC(status);
  }
  for(std::size_t index = 0; index < count; ++index) {
    output[index] = { cppOutput[index].x, cppOutput[index].y, cppOutput[index].z };
  }
  return OCL_COLORAGENT_ICC_PROFILE_OK;
}

} // extern "C"
