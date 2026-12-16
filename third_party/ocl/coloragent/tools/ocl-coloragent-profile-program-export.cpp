#include "ocl/coloragent/coloragent.hpp"

#include "ocl/digest/digest.hpp"
#include "ocl/resource/resource_frame.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct Args {
  std::filesystem::path profilePath;
  std::filesystem::path generatedProfileOutputPath;
  std::filesystem::path outputPath;
  std::filesystem::path samplesOutputPath;
  bool generatedTableProfile = false;
};

void usage(std::ostream& out) {
  out << "usage: ocl-coloragent-profile-program-export "
         "(--profile PATH | --generated-table-profile) --output PATH --samples-output PATH "
         "[--generated-profile-output PATH]\n";
}

[[nodiscard]] bool hasPrefix(std::string_view value, std::string_view prefix) {
  return value.substr(0, prefix.size()) == prefix;
}

[[nodiscard]] std::vector<std::uint8_t> bytesOfText(std::string_view text) {
  return {
    reinterpret_cast<const std::uint8_t*>(text.data()),
    reinterpret_cast<const std::uint8_t*>(text.data() + text.size())
  };
}

[[nodiscard]] Args parseArgs(std::span<char*> rawArgs) {
  Args args;
  for(std::size_t index = 1; index < rawArgs.size(); ++index) {
    const std::string_view arg(rawArgs[index]);
    if(arg == "--help" || arg == "-h") {
      usage(std::cout);
      std::exit(EXIT_SUCCESS);
    }
    if(arg == "--generated-table-profile") {
      args.generatedTableProfile = true;
      continue;
    }
    if(hasPrefix(arg, "--profile=")) {
      args.profilePath = std::filesystem::path(std::string(arg.substr(10)));
      continue;
    }
    if(arg == "--profile" && index + 1 < rawArgs.size()) {
      args.profilePath = rawArgs[++index];
      continue;
    }
    if(hasPrefix(arg, "--generated-profile-output=")) {
      args.generatedProfileOutputPath = std::filesystem::path(std::string(arg.substr(27)));
      continue;
    }
    if(arg == "--generated-profile-output" && index + 1 < rawArgs.size()) {
      args.generatedProfileOutputPath = rawArgs[++index];
      continue;
    }
    if(hasPrefix(arg, "--output=")) {
      args.outputPath = std::filesystem::path(std::string(arg.substr(9)));
      continue;
    }
    if(arg == "--output" && index + 1 < rawArgs.size()) {
      args.outputPath = rawArgs[++index];
      continue;
    }
    if(hasPrefix(arg, "--samples-output=")) {
      args.samplesOutputPath = std::filesystem::path(std::string(arg.substr(17)));
      continue;
    }
    if(arg == "--samples-output" && index + 1 < rawArgs.size()) {
      args.samplesOutputPath = rawArgs[++index];
      continue;
    }
    throw std::invalid_argument("unknown argument: " + std::string(arg));
  }
  if(args.generatedTableProfile == !args.profilePath.empty()) {
    throw std::invalid_argument("provide exactly one of --profile or --generated-table-profile");
  }
  if(args.outputPath.empty()) {
    throw std::invalid_argument("--output is required");
  }
  if(args.samplesOutputPath.empty()) {
    throw std::invalid_argument("--samples-output is required");
  }
  return args;
}

[[nodiscard]] std::vector<std::uint8_t> readBytes(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  if(!file) {
    throw std::runtime_error("failed to open " + path.string());
  }
  return {
    std::istreambuf_iterator<char>(file),
    std::istreambuf_iterator<char>()
  };
}

void writeBytes(const std::filesystem::path& path, std::span<const std::uint8_t> bytes) {
  if(const auto parent = path.parent_path(); !parent.empty()) {
    std::filesystem::create_directories(parent);
  }
  std::ofstream file(path, std::ios::binary);
  if(!file) {
    throw std::runtime_error("failed to open " + path.string());
  }
  file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  if(!file) {
    throw std::runtime_error("failed to write " + path.string());
  }
}

[[nodiscard]] ocl::coloragent::ProfileTransferCurve smokeTransferCurve() {
  ocl::coloragent::ProfileTransferCurve curve;
  curve.kind = ocl::coloragent::ProfileTransferCurveKind::sampledCurve;
  for(std::size_t index = 0; index < curve.sampledTable.size(); ++index) {
    const double x = static_cast<double>(index) /
      static_cast<double>(curve.sampledTable.size() - 1);
    const double shaped = x * x * (3.0 - 2.0 * x);
    curve.sampledTable[index] = static_cast<float>(shaped);
  }
  return curve;
}

[[nodiscard]] ocl::coloragent::MatrixTrcRgbProfile smokeMatrixTrcProfile() {
  ocl::coloragent::MatrixTrcRgbProfile profile;
  profile.rgbToD50Xyz = {{
    {{ 0x00006fa2 / 65536.0f, 0x00006299 / 65536.0f, 0x000024a0 / 65536.0f, 0.0f }},
    {{ 0x000038f5 / 65536.0f, 0x0000b785 / 65536.0f, 0x00000f84 / 65536.0f, 0.0f }},
    {{ 0x00000390 / 65536.0f, 0x000018da / 65536.0f, 0x0000b6cf / 65536.0f, 0.0f }}
  }};
  const auto curve = smokeTransferCurve();
  profile.transfer = {{ curve, curve, curve }};
  return profile;
}

[[nodiscard]] double s15Fixed16ToDouble(std::int32_t value) {
  return static_cast<double>(value) / 65536.0;
}

[[nodiscard]] bool supportedToneCurve(const ocl::coloragent::ToneCurveInfo& curve) {
  if(curve.kind == ocl::coloragent::ToneCurveKind::identity ||
     curve.kind == ocl::coloragent::ToneCurveKind::gamma ||
     curve.kind == ocl::coloragent::ToneCurveKind::table) {
    return true;
  }
  if(curve.kind != ocl::coloragent::ToneCurveKind::parametric) {
    return false;
  }
  return curve.functionType <= 4;
}

[[nodiscard]] std::vector<std::uint8_t> profileBytes(const Args& args) {
  if(!args.generatedTableProfile) {
    return readBytes(args.profilePath);
  }
  ocl::coloragent::IccProfileArtifact artifact;
  const auto status = ocl::coloragent::writeMatrixTrcRgbProfileIccArtifact(
    smokeMatrixTrcProfile(),
    artifact
  );
  if(!status.ok()) {
    throw std::runtime_error(
      std::string("generated table profile failed: ") +
      ocl::coloragent::iccProfileStatusMessage(status.code)
    );
  }
  if(!args.generatedProfileOutputPath.empty()) {
    writeBytes(args.generatedProfileOutputPath, artifact.normalizedBytes);
  }
  return artifact.normalizedBytes;
}

[[nodiscard]] ocl::coloragent::ColorProgram colorProgramFromInspection(
  const ocl::coloragent::ProfileInspection& inspection
) {
  if(!inspection.isRgb || !inspection.hasMatrixRgb ||
     !inspection.redColorant || !inspection.greenColorant || !inspection.blueColorant ||
     !inspection.redToneCurve || !inspection.greenToneCurve || !inspection.blueToneCurve) {
    throw std::runtime_error("profile is not an RGB matrix/TRC profile");
  }
  if(!supportedToneCurve(*inspection.redToneCurve) ||
     !supportedToneCurve(*inspection.greenToneCurve) ||
     !supportedToneCurve(*inspection.blueToneCurve)) {
    throw std::runtime_error("profile uses a tone curve the ColorProgram smoke cannot lower");
  }

  ocl::coloragent::ColorProgram program;
  program.label = "coloragent-profile-matrix-trc-smoke";
  program.inputDomain = ocl::coloragent::ColorProgramDomain::resolvedEncodedRgb;
  program.outputDomain = ocl::coloragent::ColorProgramDomain::d50LinearXyz;

  ocl::coloragent::ColorProgramOperation decode;
  decode.kind = ocl::coloragent::ColorProgramOperationKind::transferDecodeTriplet;
  decode.label = "profile.trc.decode";
  decode.semanticPhase = "profile-transfer-decode";
  decode.inputDomain = ocl::coloragent::ColorProgramDomain::resolvedEncodedRgb;
  decode.outputDomain = ocl::coloragent::ColorProgramDomain::resolvedLinearRgb;
  decode.transferCurves = {
    *inspection.redToneCurve,
    *inspection.greenToneCurve,
    *inspection.blueToneCurve
  };
  program.operations.push_back(decode);

  ocl::coloragent::ColorProgramOperation matrix;
  matrix.kind = ocl::coloragent::ColorProgramOperationKind::matrix3x3;
  matrix.label = "profile.rgb-to-d50-xyz";
  matrix.semanticPhase = "profile-matrix";
  matrix.inputDomain = ocl::coloragent::ColorProgramDomain::resolvedLinearRgb;
  matrix.outputDomain = ocl::coloragent::ColorProgramDomain::d50LinearXyz;
  matrix.matrix.values = {
    s15Fixed16ToDouble(inspection.redColorant->x),
    s15Fixed16ToDouble(inspection.greenColorant->x),
    s15Fixed16ToDouble(inspection.blueColorant->x),
    s15Fixed16ToDouble(inspection.redColorant->y),
    s15Fixed16ToDouble(inspection.greenColorant->y),
    s15Fixed16ToDouble(inspection.blueColorant->y),
    s15Fixed16ToDouble(inspection.redColorant->z),
    s15Fixed16ToDouble(inspection.greenColorant->z),
    s15Fixed16ToDouble(inspection.blueColorant->z)
  };
  program.operations.push_back(matrix);

  const auto status = ocl::coloragent::finalizeColorProgram(program);
  if(!status.ok()) {
    throw std::runtime_error("ColorProgram finalization failed: " + status.reason);
  }
  return program;
}

[[nodiscard]] ocl::resource::MessagePackValue floatValue(double value) {
  ocl::resource::MessagePackValue out = ocl::resource::MessagePackValue::makeNil();
  out.type = ocl::resource::MessagePackValueType::floating;
  out.floating = value;
  return out;
}

[[nodiscard]] ocl::resource::MessagePackValue tripletValue(const ocl::coloragent::D50LinearXyz& value) {
  return ocl::resource::MessagePackValue::makeArray({
    floatValue(value.x),
    floatValue(value.y),
    floatValue(value.z)
  });
}

[[nodiscard]] std::vector<ocl::coloragent::D50LinearXyz> syntheticEncodedSamples() {
  return {
    { 0.0, 0.0, 0.0 },
    { 1.0, 1.0, 1.0 },
    { 0.5, 0.5, 0.5 },
    { 0.25, 0.5, 0.75 },
    { 0.75, 0.25, 0.5 },
    { 0.01, 0.5, 0.99 },
    { 1.0, 0.0, 0.0 },
    { 0.0, 1.0, 0.0 },
    { 0.0, 0.0, 1.0 },
    { 0.125, 0.875, 0.375 },
    { 0.875, 0.375, 0.125 }
  };
}

[[nodiscard]] std::vector<std::uint8_t> encodeSamplePairs(
  const ocl::coloragent::ColorProcessor& processor,
  const ocl::coloragent::ParameterSnapshot& snapshot,
  const ocl::coloragent::ColorProcessorGpuExecutable& executable,
  std::string_view resourcePlanIdentity,
  std::string_view physicalProgramIdentity,
  std::string_view profileIdentity,
  std::string_view executableSourceIdentity,
  std::span<const ocl::coloragent::D50LinearXyz> samples
) {
  std::vector<ocl::resource::MessagePackValue> encodedSamples;
  encodedSamples.reserve(samples.size());
  for(const auto& sample : samples) {
    const auto result = ocl::coloragent::executeColorProcessorD50LinearXyz(
      processor,
      snapshot,
      sample
    );
    if(!result.ok()) {
      throw std::runtime_error("ColorProcessor sample execution failed: " + result.reason);
    }
    encodedSamples.push_back(ocl::resource::MessagePackValue::makeMap({
      { "source_triplet", tripletValue(sample) },
      { "expected_triplet", tripletValue(result.value) }
    }));
  }

  const auto envelope = ocl::resource::MessagePackValue::makeMap({
    { "schema", ocl::resource::MessagePackValue::makeString("opencolorlab.coloragent.sample-pairs.v1") },
    { "gpu_executable_identity", ocl::resource::MessagePackValue::makeString(executable.identity) },
    { "gpu_binding_state_identity", ocl::resource::MessagePackValue::makeString(executable.bindingStateIdentity) },
    { "gpu_execution_backend", ocl::resource::MessagePackValue::makeString(executable.executionBackend) },
    { "resource_plan_identity", ocl::resource::MessagePackValue::makeString(std::string(resourcePlanIdentity)) },
    { "physical_program_identity", ocl::resource::MessagePackValue::makeString(std::string(physicalProgramIdentity)) },
    { "parameter_snapshot_identity", ocl::resource::MessagePackValue::makeString(snapshot.identity) },
    { "executable_source_identity", ocl::resource::MessagePackValue::makeString(std::string(executableSourceIdentity)) },
    { "authored_linked_program_identity", ocl::resource::MessagePackValue::makeString("") },
    { "normalized_phos_executable_identity", ocl::resource::MessagePackValue::makeString("") },
    { "working_context_identity", ocl::resource::MessagePackValue::makeString("") },
    { "context_snapshot_identity", ocl::resource::MessagePackValue::makeString(std::string(profileIdentity)) },
    { "source_domain", ocl::resource::MessagePackValue::makeString("resolved_encoded_rgb") },
    { "expected_domain", ocl::resource::MessagePackValue::makeString("d50_linear_xyz") },
    { "source_fixture", ocl::resource::MessagePackValue::makeString("generated-table-matrix-trc-icc") },
    { "source_identity", ocl::resource::MessagePackValue::makeString(std::string(profileIdentity)) },
    { "sample_policy", ocl::resource::MessagePackValue::makeString("synthetic-encoded-rgb-table-smoke") },
    { "samples", ocl::resource::MessagePackValue::makeArray(std::move(encodedSamples)) }
  });
  return ocl::resource::encodeMessagePack(envelope);
}

} // namespace

int main(int argc, char** argv) {
  try {
    const Args args = parseArgs(std::span<char*>(argv, static_cast<std::size_t>(argc)));
    const std::vector<std::uint8_t> icc = profileBytes(args);
    const ocl::coloragent::ProfileInspection inspection = ocl::coloragent::inspectProfile(icc);
    if(inspection.identity.empty()) {
      throw std::runtime_error("profile inspection did not produce an ICC identity");
    }
    ocl::coloragent::ColorProgram program = colorProgramFromInspection(inspection);

    ocl::coloragent::ExecutionPolicy policy;
    policy.precision = ocl::coloragent::ExecutionPrecision::fast;
    policy.conformance = ocl::coloragent::ExecutionConformance::bounded;
    ocl::coloragent::ColorProcessor processor;
    const auto compileStatus = ocl::coloragent::compileScalarColorProcessor(
      program,
      processor,
      policy
    );
    if(!compileStatus.ok()) {
      throw std::runtime_error("ColorProcessor compilation failed: " + compileStatus.reason);
    }
    const ocl::coloragent::ParameterBlock block =
      ocl::coloragent::defaultParameterBlock(processor.physicalProgram);
    const auto snapshot = ocl::coloragent::captureParameterSnapshot(
      processor.physicalProgram,
      block
    );
    const std::string executableSourceInput =
      "coloragent-profile-matrix-trc-smoke-source-v0:profile=" + inspection.identity +
      ":program=" + program.identity;
    const std::string executableSourceIdentity =
      ocl::digest::blake3PrefixedBase58b12("cxs", bytesOfText(executableSourceInput));

    ocl::coloragent::ColorProcessorResourceExportMetadata metadata;
    metadata.executableSourceIdentity = executableSourceIdentity;
    metadata.contextSnapshotIdentity = inspection.identity;

    ocl::coloragent::ColorProcessorGpuExecutable executable;
    const auto executableStatus = ocl::coloragent::compileColorProcessorGpuExecutable(
      processor,
      snapshot,
      executable,
      metadata
    );
    if(!executableStatus.ok()) {
      throw std::runtime_error("GPU executable compilation failed: " + executableStatus.reason);
    }

    std::vector<std::uint8_t> resourceExport;
    const auto exportStatus = ocl::coloragent::encodeColorProcessorGpuExecutableMessagePack(
      processor,
      snapshot,
      resourceExport,
      metadata
    );
    if(!exportStatus.ok()) {
      throw std::runtime_error("resource export failed: " + exportStatus.reason);
    }
    writeBytes(args.outputPath, resourceExport);

    ocl::coloragent::ColorProcessorResourcePlan plan;
    const auto planStatus = ocl::coloragent::describeColorProcessorResources(processor, plan);
    if(!planStatus.ok()) {
      throw std::runtime_error("resource plan failed: " + planStatus.reason);
    }
    const auto samples = syntheticEncodedSamples();
    writeBytes(
      args.samplesOutputPath,
      encodeSamplePairs(
        processor,
        snapshot,
        executable,
        plan.identity,
        plan.physicalProgramIdentity,
        inspection.identity,
        executableSourceIdentity,
        samples
      )
    );

    std::cout << "wrote: " << args.outputPath << "\n";
    std::cout << "samples: " << args.samplesOutputPath << "\n";
    if(!args.generatedProfileOutputPath.empty()) {
      std::cout << "generated_profile: " << args.generatedProfileOutputPath << "\n";
    }
    std::cout << "profile_identity: " << inspection.identity << "\n";
    std::cout << "executable_source_identity: " << executableSourceIdentity << "\n";
    std::cout << "color_program_identity: " << program.identity << "\n";
    std::cout << "physical_program_identity: " << processor.physicalProgram.identity << "\n";
    std::cout << "resource_plan_identity: " << plan.identity << "\n";
    std::cout << "gpu_executable_identity: " << executable.identity << "\n";
    std::cout << "gpu_binding_state_identity: " << executable.bindingStateIdentity << "\n";
    std::cout << "gpu_execution_backend: " << executable.executionBackend << "\n";
    std::cout << "parameter_snapshot_identity: " << snapshot.identity << "\n";
    std::cout << "sample_count: " << samples.size() << "\n";
    std::cout << "bytes: " << resourceExport.size() << "\n";
  } catch(const std::exception& error) {
    std::cerr << "ocl-coloragent-profile-program-export: " << error.what() << "\n";
    usage(std::cerr);
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
