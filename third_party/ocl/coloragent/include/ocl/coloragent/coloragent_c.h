#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ocl_coloragent ocl_coloragent;
typedef struct ocl_coloragent_profile ocl_coloragent_profile;
typedef struct ocl_coloragent_prepared_presentation_destination
  ocl_coloragent_prepared_presentation_destination;
typedef struct ocl_coloragent_transform ocl_coloragent_transform;
typedef struct ocl_coloragent_callable_fragment ocl_coloragent_callable_fragment;

#define OCL_COLORAGENT_PREPARED_PRESENTATION_DESTINATION_MAX_ICC_BYTES 16777216u

typedef enum ocl_coloragent_icc_profile_status {
  OCL_COLORAGENT_ICC_PROFILE_OK = 0,
  OCL_COLORAGENT_ICC_PROFILE_NULL_POINTER = 1,
  OCL_COLORAGENT_ICC_PROFILE_MISSING_SAMPLING_POLICY = 2,
  OCL_COLORAGENT_ICC_PROFILE_UNSUPPORTED_TRANSFER_CURVE = 3,
  OCL_COLORAGENT_ICC_PROFILE_OUTPUT_BUFFER_TOO_SMALL = 4,
  OCL_COLORAGENT_ICC_PROFILE_WRITER_FAILURE = 5,
  OCL_COLORAGENT_ICC_PROFILE_SAMPLING_POLICY_OUT_OF_RANGE = 6,
  OCL_COLORAGENT_ICC_PROFILE_INVALID_SAMPLE = 7
} ocl_coloragent_icc_profile_status;

typedef enum ocl_coloragent_callable_generation_status {
  OCL_COLORAGENT_CALLABLE_GENERATION_OK = 0,
  OCL_COLORAGENT_CALLABLE_GENERATION_NULL_POINTER = 1,
  OCL_COLORAGENT_CALLABLE_GENERATION_UNSUPPORTED_TRANSFORM_TOPOLOGY = 2,
  OCL_COLORAGENT_CALLABLE_GENERATION_INVALID_PROGRAM = 3,
  OCL_COLORAGENT_CALLABLE_GENERATION_UNSUPPORTED_TARGET = 4,
  OCL_COLORAGENT_CALLABLE_GENERATION_SOURCE_GENERATION_FAILURE = 5,
  OCL_COLORAGENT_CALLABLE_GENERATION_COMPILATION_FAILURE = 6
} ocl_coloragent_callable_generation_status;

typedef enum ocl_coloragent_profile_transfer_curve_kind {
  OCL_COLORAGENT_PROFILE_TRANSFER_IDENTITY = 0,
  OCL_COLORAGENT_PROFILE_TRANSFER_GAMMA = 1,
  OCL_COLORAGENT_PROFILE_TRANSFER_SAMPLED_CURVE = 2,
  OCL_COLORAGENT_PROFILE_TRANSFER_PARAMETRIC_0 = 10,
  OCL_COLORAGENT_PROFILE_TRANSFER_PARAMETRIC_1 = 11,
  OCL_COLORAGENT_PROFILE_TRANSFER_PARAMETRIC_2 = 12,
  OCL_COLORAGENT_PROFILE_TRANSFER_PARAMETRIC_3 = 13,
  OCL_COLORAGENT_PROFILE_TRANSFER_PARAMETRIC_4 = 14
} ocl_coloragent_profile_transfer_curve_kind;

typedef enum ocl_coloragent_icc_sampling_policy_kind {
  OCL_COLORAGENT_ICC_SAMPLING_POLICY_NONE = 0,
  OCL_COLORAGENT_ICC_SAMPLING_POLICY_DEFERRED = 1,
  OCL_COLORAGENT_ICC_SAMPLING_POLICY_REGULAR_RGB_GRID = 2
} ocl_coloragent_icc_sampling_policy_kind;

typedef enum ocl_coloragent_icc_carrier_range_policy {
  OCL_COLORAGENT_ICC_CARRIER_BOUNDED_D50_XYZ_CLIP = 0,
  OCL_COLORAGENT_ICC_CARRIER_BOUNDED_D50_XYZ_REJECT_OUT_OF_RANGE = 1
} ocl_coloragent_icc_carrier_range_policy;

typedef enum ocl_coloragent_profile_gamut_coordinate_space {
  OCL_COLORAGENT_PROFILE_GAMUT_XYZ = 0,
  OCL_COLORAGENT_PROFILE_GAMUT_XYY = 1,
  OCL_COLORAGENT_PROFILE_GAMUT_LAB = 2,
  OCL_COLORAGENT_PROFILE_GAMUT_LUV = 3,
  OCL_COLORAGENT_PROFILE_GAMUT_YUV = 4
} ocl_coloragent_profile_gamut_coordinate_space;

typedef enum ocl_coloragent_sample_storage {
  OCL_COLORAGENT_SAMPLE_STORAGE_U8 = 0,
  OCL_COLORAGENT_SAMPLE_STORAGE_U16LE = 1,
  OCL_COLORAGENT_SAMPLE_STORAGE_F32 = 2,
  OCL_COLORAGENT_SAMPLE_STORAGE_F64 = 3
} ocl_coloragent_sample_storage;

typedef enum ocl_coloragent_transfer_encoding {
  OCL_COLORAGENT_TRANSFER_ENCODING_UNSPECIFIED = 0,
  OCL_COLORAGENT_TRANSFER_ENCODING_LINEAR = 1,
  OCL_COLORAGENT_TRANSFER_ENCODING_PROFILE_ENCODED = 2
} ocl_coloragent_transfer_encoding;

typedef enum ocl_coloragent_channel_layout {
  OCL_COLORAGENT_CHANNEL_LAYOUT_UNSPECIFIED = 0,
  OCL_COLORAGENT_CHANNEL_LAYOUT_GRAY = 1,
  OCL_COLORAGENT_CHANNEL_LAYOUT_RGB = 2,
  OCL_COLORAGENT_CHANNEL_LAYOUT_RGBA = 3,
  OCL_COLORAGENT_CHANNEL_LAYOUT_CMYK = 4,
  OCL_COLORAGENT_CHANNEL_LAYOUT_XYZ = 5,
  OCL_COLORAGENT_CHANNEL_LAYOUT_LAB = 6
} ocl_coloragent_channel_layout;

typedef enum ocl_coloragent_descriptor_sample_storage {
  OCL_COLORAGENT_DESCRIPTOR_SAMPLE_STORAGE_UNSPECIFIED = 0,
  OCL_COLORAGENT_DESCRIPTOR_SAMPLE_STORAGE_U8 = 1,
  OCL_COLORAGENT_DESCRIPTOR_SAMPLE_STORAGE_U16LE = 2,
  OCL_COLORAGENT_DESCRIPTOR_SAMPLE_STORAGE_F32 = 3,
  OCL_COLORAGENT_DESCRIPTOR_SAMPLE_STORAGE_F64 = 4
} ocl_coloragent_descriptor_sample_storage;

typedef enum ocl_coloragent_rendering_intent {
  OCL_COLORAGENT_RENDERING_INTENT_PERCEPTUAL = 0,
  OCL_COLORAGENT_RENDERING_INTENT_RELATIVE_COLORIMETRIC = 1,
  OCL_COLORAGENT_RENDERING_INTENT_SATURATION = 2,
  OCL_COLORAGENT_RENDERING_INTENT_ABSOLUTE_COLORIMETRIC = 3
} ocl_coloragent_rendering_intent;

typedef enum ocl_coloragent_execution_executor {
  OCL_COLORAGENT_EXECUTION_EXECUTOR_AUTOMATIC = 0,
  OCL_COLORAGENT_EXECUTION_EXECUTOR_SCALAR_CPU = 1,
  OCL_COLORAGENT_EXECUTION_EXECUTOR_CPU = 2,
  OCL_COLORAGENT_EXECUTION_EXECUTOR_GPU = 3
} ocl_coloragent_execution_executor;

typedef enum ocl_coloragent_execution_parallelism {
  OCL_COLORAGENT_EXECUTION_PARALLELISM_CALLER_OWNED = 0,
  OCL_COLORAGENT_EXECUTION_PARALLELISM_COLORAGENT_OWNED = 1
} ocl_coloragent_execution_parallelism;

typedef enum ocl_coloragent_execution_precision {
  OCL_COLORAGENT_EXECUTION_PRECISION_STRICT = 0,
  OCL_COLORAGENT_EXECUTION_PRECISION_BALANCED = 1,
  OCL_COLORAGENT_EXECUTION_PRECISION_FAST = 2
} ocl_coloragent_execution_precision;

typedef enum ocl_coloragent_execution_conformance {
  OCL_COLORAGENT_EXECUTION_CONFORMANCE_REFERENCE = 0,
  OCL_COLORAGENT_EXECUTION_CONFORMANCE_BOUNDED = 1,
  OCL_COLORAGENT_EXECUTION_CONFORMANCE_IMPLEMENTATION_DEFINED = 2
} ocl_coloragent_execution_conformance;

typedef enum ocl_coloragent_execution_status {
  OCL_COLORAGENT_EXECUTION_STATUS_OK = 0,
  OCL_COLORAGENT_EXECUTION_STATUS_UNSUPPORTED = 1,
  OCL_COLORAGENT_EXECUTION_STATUS_INVALID_POLICY = 2,
  OCL_COLORAGENT_EXECUTION_STATUS_INVALID_BUFFER = 3,
  OCL_COLORAGENT_EXECUTION_STATUS_UNAVAILABLE = 4,
  OCL_COLORAGENT_EXECUTION_STATUS_UNSUPPORTED_TRANSFORM_TOPOLOGY = 32,
  OCL_COLORAGENT_EXECUTION_STATUS_INVALID_PROGRAM = 33,
  OCL_COLORAGENT_EXECUTION_STATUS_UNSUPPORTED_TARGET = 34,
  OCL_COLORAGENT_EXECUTION_STATUS_SOURCE_GENERATION_FAILURE = 35,
  OCL_COLORAGENT_EXECUTION_STATUS_COMPILATION_FAILURE = 36
} ocl_coloragent_execution_status;

typedef enum ocl_coloragent_transform_program_operation_kind {
  OCL_COLORAGENT_TRANSFORM_PROGRAM_OPERATION_INPUT_TRANSFER_CURVES = 0,
  OCL_COLORAGENT_TRANSFORM_PROGRAM_OPERATION_GRAY_TO_RGB_NEUTRAL = 1,
  OCL_COLORAGENT_TRANSFORM_PROGRAM_OPERATION_SOURCE_TO_PCS_D50_MATRIX = 2,
  OCL_COLORAGENT_TRANSFORM_PROGRAM_OPERATION_PCS_D50_TO_DESTINATION_MATRIX = 3,
  OCL_COLORAGENT_TRANSFORM_PROGRAM_OPERATION_OUTPUT_ENCODING = 4,
  OCL_COLORAGENT_TRANSFORM_PROGRAM_OPERATION_LUT_CLUT = 5,
  OCL_COLORAGENT_TRANSFORM_PROGRAM_OPERATION_DESTINATION_TO_DISPLAY_SRGB_MATRIX = 6,
  OCL_COLORAGENT_TRANSFORM_PROGRAM_OPERATION_PCS_D50_XYZ_TO_LAB = 7,
  OCL_COLORAGENT_TRANSFORM_PROGRAM_OPERATION_UNKNOWN = 0xffffffffu
} ocl_coloragent_transform_program_operation_kind;

typedef enum ocl_coloragent_transform_program_stage_role {
  OCL_COLORAGENT_TRANSFORM_PROGRAM_STAGE_ROLE_UNSPECIFIED = 0,
  OCL_COLORAGENT_TRANSFORM_PROGRAM_STAGE_ROLE_SOURCE_TRANSFER_CURVES = 1,
  OCL_COLORAGENT_TRANSFORM_PROGRAM_STAGE_ROLE_GRAY_TO_RGB_NEUTRAL = 2,
  OCL_COLORAGENT_TRANSFORM_PROGRAM_STAGE_ROLE_SOURCE_TO_PCS_D50_MATRIX = 3,
  OCL_COLORAGENT_TRANSFORM_PROGRAM_STAGE_ROLE_PCS_D50_TO_DESTINATION_MATRIX = 4,
  OCL_COLORAGENT_TRANSFORM_PROGRAM_STAGE_ROLE_PCS_D50_XYZ_TO_LAB = 5,
  OCL_COLORAGENT_TRANSFORM_PROGRAM_STAGE_ROLE_DESTINATION_TO_DISPLAY_SRGB_MATRIX = 6,
  OCL_COLORAGENT_TRANSFORM_PROGRAM_STAGE_ROLE_OUTPUT_ENCODING = 7,
  OCL_COLORAGENT_TRANSFORM_PROGRAM_STAGE_ROLE_ICC_ATOB_INPUT_CURVES = 20,
  OCL_COLORAGENT_TRANSFORM_PROGRAM_STAGE_ROLE_ICC_ATOB_CLUT = 21,
  OCL_COLORAGENT_TRANSFORM_PROGRAM_STAGE_ROLE_ICC_ATOB_MIDDLE_CURVES = 22,
  OCL_COLORAGENT_TRANSFORM_PROGRAM_STAGE_ROLE_ICC_ATOB_MATRIX = 23,
  OCL_COLORAGENT_TRANSFORM_PROGRAM_STAGE_ROLE_ICC_ATOB_OUTPUT_CURVES = 24,
  OCL_COLORAGENT_TRANSFORM_PROGRAM_STAGE_ROLE_ICC_BTOA_INPUT_CURVES = 30,
  OCL_COLORAGENT_TRANSFORM_PROGRAM_STAGE_ROLE_ICC_BTOA_CLUT = 31,
  OCL_COLORAGENT_TRANSFORM_PROGRAM_STAGE_ROLE_ICC_BTOA_OUTPUT_CURVES = 32,
  OCL_COLORAGENT_TRANSFORM_PROGRAM_STAGE_ROLE_UNKNOWN = 0xffffffffu
} ocl_coloragent_transform_program_stage_role;

typedef struct ocl_coloragent_prepared_presentation_destination_binding_view {
  const char* role;
  const char* provenance;
  const char* binding_identity;
  const char* material_identity;
  const uint8_t* material_bytes;
  size_t material_len;
  const char* color_space_identity;
  const uint8_t* color_space_cbor;
  size_t color_space_cbor_len;
} ocl_coloragent_prepared_presentation_destination_binding_view;

typedef struct ocl_coloragent_prepared_presentation_destination_view {
  const char* destination_observation_id;
  const char* destination_identity;
  const char* output_representation;
  const char* output_range;
  uint32_t rendering_intent;
  uint32_t black_point_compensation;
  ocl_coloragent_prepared_presentation_destination_binding_view layer_content;
  ocl_coloragent_prepared_presentation_destination_binding_view physical_display;
} ocl_coloragent_prepared_presentation_destination_view;

typedef enum ocl_coloragent_transform_program_transfer_function {
  OCL_COLORAGENT_TRANSFORM_PROGRAM_TRANSFER_FUNCTION_LINEAR = 0,
  OCL_COLORAGENT_TRANSFORM_PROGRAM_TRANSFER_FUNCTION_SRGB_IEC61966_2_1 = 1,
  OCL_COLORAGENT_TRANSFORM_PROGRAM_TRANSFER_FUNCTION_UNKNOWN = 0xffffffffu
} ocl_coloragent_transform_program_transfer_function;

typedef enum ocl_coloragent_transform_program_kind {
  OCL_COLORAGENT_TRANSFORM_PROGRAM_MATRIX_SHAPER_GRAY = 0,
  OCL_COLORAGENT_TRANSFORM_PROGRAM_MATRIX_SHAPER_RGB = 1,
  OCL_COLORAGENT_TRANSFORM_PROGRAM_LUT_RGB = 2,
  OCL_COLORAGENT_TRANSFORM_PROGRAM_LUT_PCS_TO_DEVICE = 3,
  OCL_COLORAGENT_TRANSFORM_PROGRAM_UNKNOWN = 0xffffffffu
} ocl_coloragent_transform_program_kind;

typedef enum ocl_coloragent_color_program_domain {
  OCL_COLORAGENT_COLOR_PROGRAM_DOMAIN_D50_LINEAR_XYZ = 1,
  OCL_COLORAGENT_COLOR_PROGRAM_DOMAIN_REC2020_LINEAR_RGB = 2,
  OCL_COLORAGENT_COLOR_PROGRAM_DOMAIN_RESOLVED_LINEAR_RGB = 3,
  OCL_COLORAGENT_COLOR_PROGRAM_DOMAIN_RESOLVED_ENCODED_RGB = 4,
  OCL_COLORAGENT_COLOR_PROGRAM_DOMAIN_PROFILE_NORMALIZED_TRIPLET = 5,
  OCL_COLORAGENT_COLOR_PROGRAM_DOMAIN_PROFILE_PCS_TRIPLET = 6,
  OCL_COLORAGENT_COLOR_PROGRAM_DOMAIN_UNKNOWN = 0xffffffffu
} ocl_coloragent_color_program_domain;

typedef enum ocl_coloragent_color_program_value_kind {
  OCL_COLORAGENT_COLOR_PROGRAM_VALUE_COLOR_TRIPLET = 1,
  OCL_COLORAGENT_COLOR_PROGRAM_VALUE_NUMERIC_TRIPLET = 2,
  OCL_COLORAGENT_COLOR_PROGRAM_VALUE_MASK_TRIPLET = 3,
  OCL_COLORAGENT_COLOR_PROGRAM_VALUE_RANK_TRIPLET = 4,
  OCL_COLORAGENT_COLOR_PROGRAM_VALUE_UNKNOWN = 0xffffffffu
} ocl_coloragent_color_program_value_kind;

typedef enum ocl_coloragent_color_program_resource_kind {
  OCL_COLORAGENT_COLOR_PROGRAM_RESOURCE_F32_BUFFER = 1,
  OCL_COLORAGENT_COLOR_PROGRAM_RESOURCE_UNKNOWN = 0xffffffffu
} ocl_coloragent_color_program_resource_kind;

typedef enum ocl_coloragent_color_processor_resource_value_type {
  OCL_COLORAGENT_COLOR_PROCESSOR_RESOURCE_VALUE_RAW_BYTES = 0,
  OCL_COLORAGENT_COLOR_PROCESSOR_RESOURCE_VALUE_F32 = 1,
  OCL_COLORAGENT_COLOR_PROCESSOR_RESOURCE_VALUE_U32 = 2,
  OCL_COLORAGENT_COLOR_PROCESSOR_RESOURCE_VALUE_UNKNOWN = 0xffffffffu
} ocl_coloragent_color_processor_resource_value_type;

typedef enum ocl_coloragent_callable_fragment_target_kind {
  OCL_COLORAGENT_CALLABLE_FRAGMENT_TARGET_METAL = 1,
  OCL_COLORAGENT_CALLABLE_FRAGMENT_TARGET_UNKNOWN = 0xffffffffu
} ocl_coloragent_callable_fragment_target_kind;

typedef enum ocl_coloragent_buffer_resource_kind {
  OCL_COLORAGENT_BUFFER_RESOURCE_CPU_POINTER = 0,
  OCL_COLORAGENT_BUFFER_RESOURCE_SHARED_ALLOCATION = 1,
  OCL_COLORAGENT_BUFFER_RESOURCE_EXTERNAL_RESOURCE = 2
} ocl_coloragent_buffer_resource_kind;

typedef enum ocl_coloragent_buffer_synchronization_owner {
  OCL_COLORAGENT_BUFFER_SYNCHRONIZATION_CALLER = 0,
  OCL_COLORAGENT_BUFFER_SYNCHRONIZATION_COLORAGENT = 1,
  OCL_COLORAGENT_BUFFER_SYNCHRONIZATION_EXTERNAL = 2
} ocl_coloragent_buffer_synchronization_owner;

typedef enum ocl_coloragent_buffer_lifetime_owner {
  OCL_COLORAGENT_BUFFER_LIFETIME_CALLER = 0,
  OCL_COLORAGENT_BUFFER_LIFETIME_COLORAGENT = 1,
  OCL_COLORAGENT_BUFFER_LIFETIME_EXTERNAL = 2
} ocl_coloragent_buffer_lifetime_owner;

typedef struct ocl_coloragent_profile_transfer_curve {
  uint32_t kind;
  uint32_t param_count;
  float params[8];
  float sampled_table[128];
} ocl_coloragent_profile_transfer_curve;

typedef struct ocl_coloragent_matrix_trc_rgb_profile {
  float rgb_to_d50_xyz[3][4];
  ocl_coloragent_profile_transfer_curve transfer[3];
} ocl_coloragent_matrix_trc_rgb_profile;

typedef struct ocl_coloragent_profile_inspection {
  uint32_t version_raw;
  uint16_t created_year;
  uint16_t created_month;
  uint16_t created_day;
  uint16_t created_hour;
  uint16_t created_minute;
  uint16_t created_second;
  uint32_t is_rgb;
  uint32_t is_gray;
  uint32_t has_matrix_rgb;
  uint32_t has_shared_rgb_trc;
  uint32_t has_chromatic_adaptation;
  size_t tag_count;
} ocl_coloragent_profile_inspection;

typedef struct ocl_coloragent_profile_recognition {
  uint32_t recognized;
  uint32_t exact_manifest_match;
  uint32_t structural_match;
} ocl_coloragent_profile_recognition;

typedef struct ocl_coloragent_xy_chromaticity {
  uint32_t present;
  double x;
  double y;
} ocl_coloragent_xy_chromaticity;

typedef struct ocl_coloragent_profile_chromaticities {
  ocl_coloragent_xy_chromaticity red;
  ocl_coloragent_xy_chromaticity green;
  ocl_coloragent_xy_chromaticity blue;
  ocl_coloragent_xy_chromaticity white;
} ocl_coloragent_profile_chromaticities;

typedef struct ocl_coloragent_icc_sampling_policy {
  uint32_t kind;
  uint32_t grid_points_per_channel;
  uint32_t shaper_samples;
  uint32_t carrier_range_policy;
} ocl_coloragent_icc_sampling_policy;

typedef struct ocl_coloragent_rgb_f64 {
  double r;
  double g;
  double b;
} ocl_coloragent_rgb_f64;

typedef struct ocl_coloragent_d50_xyz {
  double x;
  double y;
  double z;
} ocl_coloragent_d50_xyz;

typedef struct ocl_coloragent_profile_gamut_options {
  uint32_t coordinate_space;
  uint32_t grid_points_per_axis;
} ocl_coloragent_profile_gamut_options;

typedef struct ocl_coloragent_profile_gamut_vertex {
  double x;
  double y;
  double z;
  double source_r;
  double source_g;
  double source_b;
  double display_r;
  double display_g;
  double display_b;
} ocl_coloragent_profile_gamut_vertex;

typedef struct ocl_coloragent_profile_gamut_triangle {
  uint32_t a;
  uint32_t b;
  uint32_t c;
} ocl_coloragent_profile_gamut_triangle;

typedef struct ocl_coloragent_profile_gamut_line_segment {
  uint32_t a;
  uint32_t b;
} ocl_coloragent_profile_gamut_line_segment;

typedef struct ocl_coloragent_profile_gamut_bounds {
  ocl_coloragent_profile_gamut_vertex minimum;
  ocl_coloragent_profile_gamut_vertex maximum;
} ocl_coloragent_profile_gamut_bounds;

typedef struct ocl_coloragent_profile_gamut_mesh_info {
  uint32_t coordinate_space;
  uint32_t grid_points_per_axis;
  ocl_coloragent_profile_gamut_bounds bounds;
  size_t vertex_count;
  size_t triangle_count;
  size_t outline_segment_count;
} ocl_coloragent_profile_gamut_mesh_info;

typedef struct ocl_coloragent_color_frame_format {
  uint32_t width;
  uint32_t height;
  uint16_t bit_depth;
  uint32_t sample_storage;
  const char* const* bands;
  size_t band_count;
} ocl_coloragent_color_frame_format;

typedef struct ocl_coloragent_u8_buffer_view {
  const uint8_t* data;
  size_t len;
  size_t stride;
  uint32_t pixel_count;
} ocl_coloragent_u8_buffer_view;

typedef struct ocl_coloragent_u16le_buffer_view {
  const uint8_t* data;
  size_t len;
  size_t stride;
  uint32_t pixel_count;
} ocl_coloragent_u16le_buffer_view;

typedef struct ocl_coloragent_f32_buffer_view {
  const float* data;
  size_t len;
  size_t stride;
  uint32_t pixel_count;
} ocl_coloragent_f32_buffer_view;

typedef struct ocl_coloragent_f64_buffer_view {
  const double* data;
  size_t len;
  size_t stride;
  uint32_t pixel_count;
} ocl_coloragent_f64_buffer_view;

typedef struct ocl_coloragent_rgb_f64_buffer_view {
  double* data;
  size_t len;
  size_t stride;
  uint32_t pixel_count;
} ocl_coloragent_rgb_f64_buffer_view;

typedef struct ocl_coloragent_const_f64_buffer_view {
  const double* data;
  size_t len;
  size_t stride;
  uint32_t pixel_count;
} ocl_coloragent_const_f64_buffer_view;

typedef struct ocl_coloragent_const_rgb_f64_buffer_view {
  const double* data;
  size_t len;
  size_t stride;
  uint32_t pixel_count;
} ocl_coloragent_const_rgb_f64_buffer_view;

typedef struct ocl_coloragent_rgba_u8_buffer_view {
  uint8_t* data;
  size_t len;
  size_t stride;
  uint32_t pixel_count;
} ocl_coloragent_rgba_u8_buffer_view;

typedef struct ocl_coloragent_u8_image_view {
  const uint8_t* data;
  size_t len;
  size_t pixel_stride;
  size_t row_stride;
  uint32_t width;
  uint32_t height;
} ocl_coloragent_u8_image_view;

typedef struct ocl_coloragent_u16le_image_view {
  const uint8_t* data;
  size_t len;
  size_t pixel_stride;
  size_t row_stride;
  uint32_t width;
  uint32_t height;
} ocl_coloragent_u16le_image_view;

typedef struct ocl_coloragent_f32_image_view {
  const float* data;
  size_t len;
  size_t pixel_stride;
  size_t row_stride;
  uint32_t width;
  uint32_t height;
} ocl_coloragent_f32_image_view;

typedef struct ocl_coloragent_f64_image_view {
  const double* data;
  size_t len;
  size_t pixel_stride;
  size_t row_stride;
  uint32_t width;
  uint32_t height;
} ocl_coloragent_f64_image_view;

typedef struct ocl_coloragent_rgb_f64_image_view {
  double* data;
  size_t len;
  size_t pixel_stride;
  size_t row_stride;
  uint32_t width;
  uint32_t height;
} ocl_coloragent_rgb_f64_image_view;

typedef struct ocl_coloragent_const_f64_image_view {
  const double* data;
  size_t len;
  size_t pixel_stride;
  size_t row_stride;
  uint32_t width;
  uint32_t height;
} ocl_coloragent_const_f64_image_view;

typedef struct ocl_coloragent_const_rgb_f64_image_view {
  const double* data;
  size_t len;
  size_t pixel_stride;
  size_t row_stride;
  uint32_t width;
  uint32_t height;
} ocl_coloragent_const_rgb_f64_image_view;

typedef struct ocl_coloragent_rgba_u8_image_view {
  uint8_t* data;
  size_t len;
  size_t pixel_stride;
  size_t row_stride;
  uint32_t width;
  uint32_t height;
} ocl_coloragent_rgba_u8_image_view;

typedef struct ocl_coloragent_transform_compile_options {
  uint32_t rendering_intent;
  uint32_t black_point_compensation;
  const char* destination_profile;
  uint32_t destination_transfer_encoding;
  uint32_t destination_channel_layout;
  uint32_t destination_sample_storage;
} ocl_coloragent_transform_compile_options;

typedef struct ocl_coloragent_transform_program_tone_curve {
  uint32_t kind;
  double gamma;
  uint32_t function_type;
  size_t parameter_count;
  double parameters[7];
  size_t table_entry_count;
} ocl_coloragent_transform_program_tone_curve;

typedef struct ocl_coloragent_transform_program_matrix3 {
  double values[9];
} ocl_coloragent_transform_program_matrix3;

typedef struct ocl_coloragent_transform_program_info {
  uint32_t kind;
  uint32_t destination_transfer_encoding;
  uint32_t destination_channel_layout;
  uint32_t destination_sample_storage;
  uint32_t rendering_intent;
  uint32_t black_point_compensation;
  size_t operation_count;
} ocl_coloragent_transform_program_info;

typedef struct ocl_coloragent_transform_program_operation_info {
  uint32_t kind;
  uint32_t stage_role;
  uint32_t input_channel_layout;
  uint32_t output_channel_layout;
  uint32_t input_channel_count;
  uint32_t output_channel_count;
  uint32_t transfer_encoding;
  uint32_t transfer_function;
  ocl_coloragent_transform_program_tone_curve curves[4];
  ocl_coloragent_transform_program_matrix3 matrix;
  double matrix_offsets[3];
} ocl_coloragent_transform_program_operation_info;

typedef struct ocl_coloragent_callable_fragment_info {
  uint32_t target;
  uint32_t input_domain;
  uint32_t output_domain;
  uint32_t input_value_kind;
  uint32_t output_value_kind;
  size_t value_program_operation_count;
  size_t parameter_count;
  size_t parameter_byte_length;
  size_t parameter_alignment;
  size_t runtime_context_byte_length;
  size_t runtime_context_alignment;
  size_t resource_count;
  size_t required_target_capability_count;
} ocl_coloragent_callable_fragment_info;

typedef struct ocl_coloragent_callable_fragment_resource_info {
  uint32_t logical_index;
  uint32_t kind;
  uint32_t value_type;
  size_t byte_length;
  size_t element_count;
  size_t element_byte_stride;
} ocl_coloragent_callable_fragment_resource_info;

typedef struct ocl_coloragent_pixel_format {
  uint32_t width;
  uint32_t height;
  uint16_t bit_depth;
  uint32_t sample_storage;
  uint32_t channel_layout;
  uint32_t planar;
} ocl_coloragent_pixel_format;

typedef struct ocl_coloragent_buffer_region {
  uint32_t x;
  uint32_t y;
  uint32_t width;
  uint32_t height;
} ocl_coloragent_buffer_region;

typedef struct ocl_coloragent_buffer_plane_view {
  void* data;
  uintptr_t external_handle;
  size_t byte_offset;
  size_t byte_length;
  size_t pixel_stride;
  size_t row_stride;
} ocl_coloragent_buffer_plane_view;

typedef struct ocl_coloragent_buffer_view {
  void* data;
  uintptr_t external_handle;
  size_t byte_length;
  size_t pixel_stride;
  size_t row_stride;
  uint32_t width;
  uint32_t height;
  ocl_coloragent_pixel_format format;
  uint32_t resource_kind;
  uint32_t synchronization_owner;
  uint32_t lifetime_owner;
  ocl_coloragent_buffer_region region;
  const ocl_coloragent_buffer_plane_view* planes;
  size_t plane_count;
  uint32_t in_place_eligible;
} ocl_coloragent_buffer_view;

typedef struct ocl_coloragent_execution_policy {
  uint32_t executor;
  uint32_t parallelism;
  uint32_t precision;
  uint32_t conformance;
} ocl_coloragent_execution_policy;

typedef struct ocl_coloragent_execution_report_info {
  uint32_t status;
  uint32_t executor;
  uint32_t parallelism;
  uint32_t precision;
  uint32_t conformance;
  uint32_t durable_rendering_eligible;
} ocl_coloragent_execution_report_info;

typedef struct ocl_coloragent_execution_report {
  char* executor;
  char* conformance;
  char* transform_program_identity;
} ocl_coloragent_execution_report;

typedef uint32_t (*ocl_coloragent_d50_xyz_transform_sampler)(
  ocl_coloragent_d50_xyz input,
  ocl_coloragent_d50_xyz* output,
  void* userdata
);

const char* ocl_coloragent_contract_version(void);

const char* ocl_coloragent_implementation_version(void);

const char* ocl_coloragent_icc_profile_status_message(uint32_t status);

const char* ocl_coloragent_callable_generation_status_message(uint32_t status);

ocl_coloragent_icc_profile_status ocl_coloragent_new(ocl_coloragent** output);

void ocl_coloragent_free(ocl_coloragent* agent);

ocl_coloragent_icc_profile_status ocl_coloragent_profile_validate(
  ocl_coloragent* agent,
  const uint8_t* profile_bytes,
  size_t profile_len,
  ocl_coloragent_profile** output
);

void ocl_coloragent_profile_free(ocl_coloragent_profile* profile);

size_t ocl_coloragent_profile_identity(
  const ocl_coloragent_profile* profile,
  char* output,
  size_t output_len
);

size_t ocl_coloragent_profile_byte_len(const ocl_coloragent_profile* profile);

ocl_coloragent_icc_profile_status ocl_coloragent_profile_copy_bytes(
  const ocl_coloragent_profile* profile,
  uint8_t* output,
  size_t output_len
);

ocl_coloragent_icc_profile_status ocl_coloragent_prepare_presentation_destination_from_icc(
  ocl_coloragent* agent,
  const char* destination_observation_id,
  const uint8_t* profile_bytes,
  size_t profile_len,
  const char* layer_content_role,
  const char* layer_content_provenance,
  const char* physical_display_role,
  const char* physical_display_provenance,
  const char* output_representation,
  const char* output_range,
  uint32_t rendering_intent,
  uint32_t black_point_compensation,
  ocl_coloragent_prepared_presentation_destination** output
);

void ocl_coloragent_prepared_presentation_destination_free(
  ocl_coloragent_prepared_presentation_destination* destination
);

ocl_coloragent_icc_profile_status ocl_coloragent_prepared_presentation_destination_borrow_view(
  const ocl_coloragent_prepared_presentation_destination* destination,
  ocl_coloragent_prepared_presentation_destination_view* output
);

ocl_coloragent_icc_profile_status ocl_coloragent_profile_inspect(
  const ocl_coloragent_profile* profile,
  ocl_coloragent_profile_inspection* output
);

size_t ocl_coloragent_profile_class(
  const ocl_coloragent_profile* profile,
  char* output,
  size_t output_len
);

size_t ocl_coloragent_profile_preferred_cmm(
  const ocl_coloragent_profile* profile,
  char* output,
  size_t output_len
);

size_t ocl_coloragent_profile_color_space(
  const ocl_coloragent_profile* profile,
  char* output,
  size_t output_len
);

size_t ocl_coloragent_profile_pcs(
  const ocl_coloragent_profile* profile,
  char* output,
  size_t output_len
);

size_t ocl_coloragent_profile_manufacturer(
  const ocl_coloragent_profile* profile,
  char* output,
  size_t output_len
);

size_t ocl_coloragent_profile_model(
  const ocl_coloragent_profile* profile,
  char* output,
  size_t output_len
);

size_t ocl_coloragent_profile_creator(
  const ocl_coloragent_profile* profile,
  char* output,
  size_t output_len
);

size_t ocl_coloragent_profile_description(
  const ocl_coloragent_profile* profile,
  char* output,
  size_t output_len
);

size_t ocl_coloragent_profile_copyright(
  const ocl_coloragent_profile* profile,
  char* output,
  size_t output_len
);

size_t ocl_coloragent_profile_display_name(
  const ocl_coloragent_profile* profile,
  char* output,
  size_t output_len
);

size_t ocl_coloragent_profile_class_label(
  const ocl_coloragent_profile* profile,
  char* output,
  size_t output_len
);

size_t ocl_coloragent_profile_color_space_label(
  const ocl_coloragent_profile* profile,
  char* output,
  size_t output_len
);

size_t ocl_coloragent_profile_pcs_label(
  const ocl_coloragent_profile* profile,
  char* output,
  size_t output_len
);

size_t ocl_coloragent_profile_white_point_label(
  const ocl_coloragent_profile* profile,
  char* output,
  size_t output_len
);

size_t ocl_coloragent_profile_transfer_summary(
  const ocl_coloragent_profile* profile,
  char* output,
  size_t output_len
);

ocl_coloragent_icc_profile_status ocl_coloragent_profile_get_chromaticities(
  const ocl_coloragent_profile* profile,
  ocl_coloragent_profile_chromaticities* output
);

ocl_coloragent_icc_profile_status ocl_coloragent_profile_recognition_flags(
  const ocl_coloragent_profile* profile,
  ocl_coloragent_profile_recognition* output
);

size_t ocl_coloragent_profile_recognized_token(
  const ocl_coloragent_profile* profile,
  char* output,
  size_t output_len
);

ocl_coloragent_icc_profile_status ocl_coloragent_profile_build_gamut_mesh(
  const ocl_coloragent_profile* profile,
  ocl_coloragent_profile_gamut_options options,
  ocl_coloragent_profile_gamut_mesh_info* info,
  ocl_coloragent_profile_gamut_vertex* vertices,
  size_t vertices_len,
  ocl_coloragent_profile_gamut_triangle* triangles,
  size_t triangles_len,
  ocl_coloragent_profile_gamut_line_segment* outline_segments,
  size_t outline_segments_len
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_compile_with_options(
  ocl_coloragent* agent,
  const ocl_coloragent_color_frame_format* source,
  const ocl_coloragent_profile* source_profile,
  ocl_coloragent_transform_compile_options options,
  ocl_coloragent_transform** output
);

void ocl_coloragent_transform_free(ocl_coloragent_transform* transform);

size_t ocl_coloragent_transform_profile(
  const ocl_coloragent_transform* transform,
  char* output,
  size_t output_len
);

size_t ocl_coloragent_transform_reason(
  const ocl_coloragent_transform* transform,
  char* output,
  size_t output_len
);

size_t ocl_coloragent_transform_identity_input(
  const ocl_coloragent_transform* transform,
  char* output,
  size_t output_len
);

size_t ocl_coloragent_transform_program_identity(
  const ocl_coloragent_transform* transform,
  char* output,
  size_t output_len
);

size_t ocl_coloragent_transform_program_serialized(
  const ocl_coloragent_transform* transform,
  char* output,
  size_t output_len
);

size_t ocl_coloragent_transform_program_operation_count(
  const ocl_coloragent_transform* transform
);

uint32_t ocl_coloragent_transform_program_operation_kind_at(
  const ocl_coloragent_transform* transform,
  size_t index
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_program_describe(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_transform_program_info* output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_program_operation_info_at(
  const ocl_coloragent_transform* transform,
  size_t index,
  ocl_coloragent_transform_program_operation_info* output
);

ocl_coloragent_callable_generation_status ocl_coloragent_transform_generate_metal_callable_fragment(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_execution_policy policy,
  ocl_coloragent_callable_fragment** output
);

void ocl_coloragent_callable_fragment_free(ocl_coloragent_callable_fragment* fragment);

ocl_coloragent_icc_profile_status ocl_coloragent_callable_fragment_describe(
  const ocl_coloragent_callable_fragment* fragment,
  ocl_coloragent_callable_fragment_info* output
);

size_t ocl_coloragent_callable_fragment_identity(
  const ocl_coloragent_callable_fragment* fragment,
  char* output,
  size_t output_len
);

size_t ocl_coloragent_callable_fragment_target_contract_identity(
  const ocl_coloragent_callable_fragment* fragment,
  char* output,
  size_t output_len
);

size_t ocl_coloragent_callable_fragment_base_color_program_identity(
  const ocl_coloragent_callable_fragment* fragment,
  char* output,
  size_t output_len
);

size_t ocl_coloragent_callable_fragment_physical_color_program_identity(
  const ocl_coloragent_callable_fragment* fragment,
  char* output,
  size_t output_len
);

size_t ocl_coloragent_callable_fragment_color_processor_identity(
  const ocl_coloragent_callable_fragment* fragment,
  char* output,
  size_t output_len
);

size_t ocl_coloragent_callable_fragment_value_program_identity(
  const ocl_coloragent_callable_fragment* fragment,
  char* output,
  size_t output_len
);

size_t ocl_coloragent_callable_fragment_callable_symbol(
  const ocl_coloragent_callable_fragment* fragment,
  char* output,
  size_t output_len
);

size_t ocl_coloragent_callable_fragment_source_identity(
  const ocl_coloragent_callable_fragment* fragment,
  char* output,
  size_t output_len
);

size_t ocl_coloragent_callable_fragment_source(
  const ocl_coloragent_callable_fragment* fragment,
  char* output,
  size_t output_len
);

size_t ocl_coloragent_callable_fragment_parameter_block_identity(
  const ocl_coloragent_callable_fragment* fragment,
  char* output,
  size_t output_len
);

size_t ocl_coloragent_callable_fragment_runtime_context_identity(
  const ocl_coloragent_callable_fragment* fragment,
  char* output,
  size_t output_len
);

size_t ocl_coloragent_callable_fragment_numeric_policy(
  const ocl_coloragent_callable_fragment* fragment,
  char* output,
  size_t output_len
);

size_t ocl_coloragent_callable_fragment_conformance_policy(
  const ocl_coloragent_callable_fragment* fragment,
  char* output,
  size_t output_len
);

size_t ocl_coloragent_callable_fragment_diagnostic_map_identity(
  const ocl_coloragent_callable_fragment* fragment,
  char* output,
  size_t output_len
);

ocl_coloragent_icc_profile_status ocl_coloragent_callable_fragment_resource_info_at(
  const ocl_coloragent_callable_fragment* fragment,
  size_t index,
  ocl_coloragent_callable_fragment_resource_info* output
);

size_t ocl_coloragent_callable_fragment_resource_identity_at(
  const ocl_coloragent_callable_fragment* fragment,
  size_t index,
  char* output,
  size_t output_len
);

size_t ocl_coloragent_callable_fragment_resource_local_name_at(
  const ocl_coloragent_callable_fragment* fragment,
  size_t index,
  char* output,
  size_t output_len
);

size_t ocl_coloragent_callable_fragment_resource_payload_at(
  const ocl_coloragent_callable_fragment* fragment,
  size_t index,
  uint8_t* output,
  size_t output_len
);

size_t ocl_coloragent_callable_fragment_required_target_capability_at(
  const ocl_coloragent_callable_fragment* fragment,
  size_t index,
  char* output,
  size_t output_len
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_default_execution_policy(
  ocl_coloragent_execution_policy* output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_prepare_execution_report(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_execution_policy policy,
  ocl_coloragent_execution_report_info* output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_execute(
  const ocl_coloragent_transform* transform,
  const ocl_coloragent_buffer_view* source,
  ocl_coloragent_buffer_view* destination,
  ocl_coloragent_execution_policy policy,
  ocl_coloragent_execution_report_info* report
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_flags(
  const ocl_coloragent_transform* transform,
  uint32_t* source_profile_recognized,
  uint32_t* transform_required,
  uint32_t* transform_available
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgb_u32(
  const ocl_coloragent_transform* transform,
  uint32_t red,
  uint32_t green,
  uint32_t blue,
  ocl_coloragent_rgb_f64* output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgb_u8_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u8_buffer_view source,
  ocl_coloragent_rgb_f64_buffer_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgba_u8_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u8_buffer_view source,
  ocl_coloragent_rgb_f64_buffer_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_gray_u8_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u8_buffer_view source,
  ocl_coloragent_rgb_f64_buffer_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgb_u16le_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u16le_buffer_view source,
  ocl_coloragent_rgb_f64_buffer_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgba_u16le_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u16le_buffer_view source,
  ocl_coloragent_rgb_f64_buffer_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_gray_u16le_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u16le_buffer_view source,
  ocl_coloragent_rgb_f64_buffer_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgb_f32_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f32_buffer_view source,
  ocl_coloragent_rgb_f64_buffer_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgba_f32_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f32_buffer_view source,
  ocl_coloragent_rgb_f64_buffer_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_gray_f32_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f32_buffer_view source,
  ocl_coloragent_rgb_f64_buffer_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgb_f64_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f64_buffer_view source,
  ocl_coloragent_rgb_f64_buffer_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgba_f64_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f64_buffer_view source,
  ocl_coloragent_rgb_f64_buffer_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_gray_f64_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f64_buffer_view source,
  ocl_coloragent_rgb_f64_buffer_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgb_u8_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u8_image_view source,
  ocl_coloragent_rgb_f64_image_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgba_u8_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u8_image_view source,
  ocl_coloragent_rgb_f64_image_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_gray_u8_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u8_image_view source,
  ocl_coloragent_rgb_f64_image_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgb_u16le_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u16le_image_view source,
  ocl_coloragent_rgb_f64_image_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgba_u16le_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u16le_image_view source,
  ocl_coloragent_rgb_f64_image_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_gray_u16le_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u16le_image_view source,
  ocl_coloragent_rgb_f64_image_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgb_f32_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f32_image_view source,
  ocl_coloragent_rgb_f64_image_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgba_f32_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f32_image_view source,
  ocl_coloragent_rgb_f64_image_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_gray_f32_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f32_image_view source,
  ocl_coloragent_rgb_f64_image_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgb_f64_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f64_image_view source,
  ocl_coloragent_rgb_f64_image_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgba_f64_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f64_image_view source,
  ocl_coloragent_rgb_f64_image_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_gray_f64_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f64_image_view source,
  ocl_coloragent_rgb_f64_image_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgb_u8_to_rgba_u8_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u8_buffer_view source,
  ocl_coloragent_rgba_u8_buffer_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgba_u8_to_rgba_u8_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u8_buffer_view source,
  ocl_coloragent_rgba_u8_buffer_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_gray_u8_to_rgba_u8_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u8_buffer_view source,
  ocl_coloragent_rgba_u8_buffer_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgb_u16le_to_rgba_u8_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u16le_buffer_view source,
  ocl_coloragent_rgba_u8_buffer_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgba_u16le_to_rgba_u8_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u16le_buffer_view source,
  ocl_coloragent_rgba_u8_buffer_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_gray_u16le_to_rgba_u8_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u16le_buffer_view source,
  ocl_coloragent_rgba_u8_buffer_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgb_f32_to_rgba_u8_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f32_buffer_view source,
  ocl_coloragent_rgba_u8_buffer_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgba_f32_to_rgba_u8_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f32_buffer_view source,
  ocl_coloragent_rgba_u8_buffer_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_gray_f32_to_rgba_u8_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f32_buffer_view source,
  ocl_coloragent_rgba_u8_buffer_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgb_f64_to_rgba_u8_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f64_buffer_view source,
  ocl_coloragent_rgba_u8_buffer_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgba_f64_to_rgba_u8_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f64_buffer_view source,
  ocl_coloragent_rgba_u8_buffer_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_gray_f64_to_rgba_u8_buffer(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f64_buffer_view source,
  ocl_coloragent_rgba_u8_buffer_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgb_u8_to_rgba_u8_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u8_image_view source,
  ocl_coloragent_rgba_u8_image_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgba_u8_to_rgba_u8_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u8_image_view source,
  ocl_coloragent_rgba_u8_image_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_gray_u8_to_rgba_u8_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u8_image_view source,
  ocl_coloragent_rgba_u8_image_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgb_u16le_to_rgba_u8_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u16le_image_view source,
  ocl_coloragent_rgba_u8_image_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgba_u16le_to_rgba_u8_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u16le_image_view source,
  ocl_coloragent_rgba_u8_image_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_gray_u16le_to_rgba_u8_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_u16le_image_view source,
  ocl_coloragent_rgba_u8_image_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgb_f32_to_rgba_u8_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f32_image_view source,
  ocl_coloragent_rgba_u8_image_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgba_f32_to_rgba_u8_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f32_image_view source,
  ocl_coloragent_rgba_u8_image_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_gray_f32_to_rgba_u8_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f32_image_view source,
  ocl_coloragent_rgba_u8_image_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgb_f64_to_rgba_u8_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f64_image_view source,
  ocl_coloragent_rgba_u8_image_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_rgba_f64_to_rgba_u8_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f64_image_view source,
  ocl_coloragent_rgba_u8_image_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_transform_gray_f64_to_rgba_u8_image(
  const ocl_coloragent_transform* transform,
  ocl_coloragent_f64_image_view source,
  ocl_coloragent_rgba_u8_image_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_linear_rgb_f64_to_display_srgb_rgba_u8_buffer(
  const char* source_profile,
  ocl_coloragent_const_rgb_f64_buffer_view source,
  ocl_coloragent_u8_buffer_view alpha,
  ocl_coloragent_rgba_u8_buffer_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_linear_gray_f64_to_display_srgb_rgba_u8_buffer(
  const char* source_profile,
  ocl_coloragent_const_f64_buffer_view source,
  ocl_coloragent_u8_buffer_view alpha,
  ocl_coloragent_rgba_u8_buffer_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_linear_rgb_f64_to_display_srgb_rgba_u8_image(
  const char* source_profile,
  ocl_coloragent_const_rgb_f64_image_view source,
  ocl_coloragent_u8_image_view alpha,
  ocl_coloragent_rgba_u8_image_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_linear_gray_f64_to_display_srgb_rgba_u8_image(
  const char* source_profile,
  ocl_coloragent_const_f64_image_view source,
  ocl_coloragent_u8_image_view alpha,
  ocl_coloragent_rgba_u8_image_view output
);

ocl_coloragent_icc_profile_status ocl_coloragent_default_icc_sampling_policy(
  ocl_coloragent_icc_sampling_policy* output
);

ocl_coloragent_icc_profile_status ocl_coloragent_default_icc_comparison_sampling_policy(
  ocl_coloragent_icc_sampling_policy* output
);

ocl_coloragent_icc_profile_status ocl_coloragent_validate_icc_identity(
  const uint8_t* profile_bytes,
  size_t profile_len,
  char* identity,
  size_t identity_len,
  size_t* identity_written
);

ocl_coloragent_icc_profile_status ocl_coloragent_write_matrix_trc_rgb_profile_icc_artifact(
  const ocl_coloragent_matrix_trc_rgb_profile* source,
  uint8_t* output,
  size_t output_len,
  size_t* written,
  char* identity,
  size_t identity_len,
  size_t* identity_written
);

ocl_coloragent_icc_profile_status ocl_coloragent_write_sampled_rgb_d50_xyz_profile_icc_artifact(
  const ocl_coloragent_matrix_trc_rgb_profile* source,
  ocl_coloragent_icc_sampling_policy sampling_policy,
  ocl_coloragent_d50_xyz_transform_sampler sampler,
  void* userdata,
  uint8_t* output,
  size_t output_len,
  size_t* written,
  char* identity,
  size_t identity_len,
  size_t* identity_written
);

ocl_coloragent_icc_profile_status ocl_coloragent_evaluate_rgb_to_d50_xyz_icc(
  const uint8_t* profile_bytes,
  size_t profile_len,
  const ocl_coloragent_rgb_f64* input,
  ocl_coloragent_d50_xyz* output,
  size_t count
);

#ifdef __cplusplus
}
#endif
