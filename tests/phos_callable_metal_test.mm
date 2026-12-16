#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ocl/phos/phos.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Float4 {
  float x;
  float y;
  float z;
  float w;
};

void expect(bool condition, const std::string& message) {
  if(!condition) {
    throw std::runtime_error(message);
  }
}

void expectClose(double actual, double expected, double tolerance, const std::string& message) {
  if(std::abs(actual - expected) > tolerance) {
    throw std::runtime_error(message + ": actual=" + std::to_string(actual) +
      " expected=" + std::to_string(expected));
  }
}

std::string escaped(NSString* value) {
  return value == nil ? std::string() : std::string([value UTF8String]);
}

std::string errorMessage(NSError* error) {
  return error == nil ? std::string() : escaped([error localizedDescription]);
}

std::string commandBufferErrorMessage(id<MTLCommandBuffer> commandBuffer) {
  NSError* error = [commandBuffer error];
  return error == nil ? std::string() : errorMessage(error);
}

std::vector<ocl::phos::ColorProgramLoweringOptions::ContextNumber> zeroPictxContext() {
  return {
    { "source_context", "feature_weight_0", 0.0 },
    { "source_context", "feature_weight_1", 0.0 },
    { "source_context", "feature_weight_2", 0.0 },
    { "source_context", "feature_weight_3", 0.0 },
    { "source_context", "feature_weight_4", 0.0 },
    { "source_context", "feature_weight_5", 0.0 },
    { "source_context", "feature_weight_6", 0.0 },
    { "source_context", "feature_weight_7", 0.0 },
    { "source_context", "stat_saturation90", 0.0 },
    { "source_context", "stat_chroma90", 0.0 },
    { "source_context", "stat_chroma_mean", 0.0 }
  };
}

std::string diagnosticsText(const std::vector<ocl::phos::Diagnostic>& diagnostics) {
  std::string output;
  for(const auto& diagnostic : diagnostics) {
    output += diagnostic.code + ": " + diagnostic.message + "\n";
  }
  return output;
}

std::uint32_t findParameterIndex(
  const ocl::coloragent::ColorProgram& program,
  const std::string& name
) {
  const auto found = std::find_if(program.parameters.begin(), program.parameters.end(), [&](const auto& parameter) {
    return parameter.name == name;
  });
  expect(found != program.parameters.end(), "expected parameter '" + name + "'");
  return static_cast<std::uint32_t>(std::distance(program.parameters.begin(), found));
}

struct PhosCallableFixture {
  ocl::phos::PhosColorComputation computation;
  ocl::coloragent::CallableTargetArtifact artifact;
};

PhosCallableFixture makeFixture(
  std::string_view instanceName,
  const std::string& moduleFilename,
  const std::string& parameterName,
  double parameterValue
) {
  const auto modulePath = std::filesystem::path(OCL_PHOS_MODULE_DIR) / "pictx" / moduleFilename;
  const auto compiled = ocl::phos::compileFile(modulePath);
  expect(compiled.ok(), diagnosticsText(compiled.diagnostics));
  auto linked = ocl::phos::linkProgram(
    {
      {
        std::string(instanceName),
        compiled.module,
        "apply_rgb",
        ocl::coloragent::ColorProgramDomain::resolvedLinearRgb,
        zeroPictxContext()
      }
    },
    { "phc-metal-" + std::string(instanceName) }
  );
  expect(linked.ok(), diagnosticsText(linked.diagnostics));
  auto computation = ocl::phos::lowerLinkedProgramToColorComputation(linked.program);
  expect(computation.ok(), diagnosticsText(computation.diagnostics));
  const std::uint32_t parameterIndex =
    findParameterIndex(computation.computation.program, parameterName);
  computation.computation.parameters.values[parameterIndex] = parameterValue;
  auto artifact = ocl::phos::compileColorComputationCallableArtifact(
    computation.computation,
    ocl::coloragent::defaultMetalCallableColorFragmentTargetContract()
  );
  std::string artifactDiagnostics;
  for(const auto& diagnostic : artifact.diagnostics) {
    artifactDiagnostics += diagnostic + "\n";
  }
  expect(artifact.ok(), artifactDiagnostics + artifact.fragmentGeneration.reason);
  return { computation.computation, artifact.artifact };
}

std::vector<std::uint8_t> parameterBytesFor(const PhosCallableFixture& fixture) {
  const auto& block = fixture.artifact.fragment.parameterBlock;
  expect(block.byteOffsets.size() == block.parameterCount,
    "callable parameter descriptor should expose offsets");
  std::vector<std::uint8_t> bytes(block.byteLength, 0);
  for(std::size_t index = 0; index < block.parameterCount; ++index) {
    expect(block.byteOffsets[index] + sizeof(float) <= bytes.size(),
      "callable parameter offset should fit descriptor byte length");
    const float value = static_cast<float>(fixture.computation.parameters.values[index]);
    std::memcpy(bytes.data() + block.byteOffsets[index], &value, sizeof(float));
  }
  return bytes;
}

std::string kernelSourceFor(const ocl::coloragent::CallableColorFragment& fragment) {
  std::string source = fragment.source;
  source += "\n\nkernel void ocl_phos_callable_conformance_kernel(\n";
  source += "    const device float4* input [[buffer(0)]],\n";
  source += "    device float4* output [[buffer(1)]],\n";
  source += "    constant ColorAgentFragmentParameters& parameters [[buffer(2)]],\n";
  source += "    constant ColorAgentFragmentContext& context [[buffer(3)]],\n";
  source += "    uint id [[thread_position_in_grid]]) {\n";
  source += "  const float3 result = ";
  source += fragment.callableSymbol;
  source += "(input[id].xyz, parameters, context);\n";
  source += "  output[id] = float4(result, 1.0f);\n";
  source += "}\n";
  return source;
}

std::vector<Float4> runMetalCallable(
  const PhosCallableFixture& fixture,
  const std::vector<Float4>& inputs
) {
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    expect(device != nil, "Phos callable Metal test requires a system Metal device");
    NSError* error = nil;
    const std::string sourceText = kernelSourceFor(fixture.artifact.fragment);
    NSString* source = [NSString stringWithUTF8String:sourceText.c_str()];
    id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:&error];
    expect(library != nil, "caller-owned Metal library should compile Phos callable: " + errorMessage(error));
    id<MTLFunction> function = [library newFunctionWithName:@"ocl_phos_callable_conformance_kernel"];
    expect(function != nil, "caller-owned Phos Metal kernel should be found");
    id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:function error:&error];
    expect(pipeline != nil, "caller-owned Phos Metal pipeline should compile: " + errorMessage(error));

    const std::size_t ioBytes = inputs.size() * sizeof(Float4);
    id<MTLBuffer> inputBuffer = [device newBufferWithBytes:inputs.data()
                                                    length:ioBytes
                                                   options:MTLResourceStorageModeShared];
    id<MTLBuffer> outputBuffer = [device newBufferWithLength:ioBytes
                                                     options:MTLResourceStorageModeShared];
    const std::vector<std::uint8_t> parameterBytes = parameterBytesFor(fixture);
    std::vector<std::uint8_t> contextBytes(fixture.artifact.fragment.runtimeContext.byteLength, 0);
    id<MTLBuffer> parameterBuffer = [device newBufferWithBytes:parameterBytes.data()
                                                        length:parameterBytes.size()
                                                       options:MTLResourceStorageModeShared];
    id<MTLBuffer> contextBuffer = [device newBufferWithBytes:contextBytes.data()
                                                      length:contextBytes.size()
                                                     options:MTLResourceStorageModeShared];
    expect(inputBuffer != nil && outputBuffer != nil && parameterBuffer != nil && contextBuffer != nil,
      "caller-owned Phos Metal buffers should allocate");

    id<MTLCommandQueue> queue = [device newCommandQueue];
    expect(queue != nil, "caller-owned Phos Metal command queue should allocate");
    id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
    expect(commandBuffer != nil, "caller-owned Phos Metal command buffer should allocate");
    id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
    expect(encoder != nil, "caller-owned Phos Metal encoder should allocate");
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:inputBuffer offset:0 atIndex:0];
    [encoder setBuffer:outputBuffer offset:0 atIndex:1];
    [encoder setBuffer:parameterBuffer offset:0 atIndex:2];
    [encoder setBuffer:contextBuffer offset:0 atIndex:3];
    const NSUInteger threadsPerGroup = std::min<NSUInteger>(
      static_cast<NSUInteger>(inputs.size()),
      [pipeline maxTotalThreadsPerThreadgroup]
    );
    [encoder dispatchThreads:MTLSizeMake(inputs.size(), 1, 1)
       threadsPerThreadgroup:MTLSizeMake(threadsPerGroup, 1, 1)];
    [encoder endEncoding];
    [commandBuffer commit];
    [commandBuffer waitUntilCompleted];
    expect([commandBuffer status] == MTLCommandBufferStatusCompleted,
      "caller-owned Phos Metal command buffer should complete: " + commandBufferErrorMessage(commandBuffer));

    std::vector<Float4> output(inputs.size());
    std::memcpy(output.data(), [outputBuffer contents], ioBytes);

    [queue release];
    [contextBuffer release];
    [parameterBuffer release];
    [outputBuffer release];
    [inputBuffer release];
    [pipeline release];
    [function release];
    [library release];
    return output;
  }
}

void assertMetalMatchesScalar(const PhosCallableFixture& fixture) {
  const std::vector<Float4> inputs{
    { 0.10f, 0.20f, 0.30f, 1.0f },
    { 0.25f, 0.50f, 0.75f, 1.0f },
    { 0.60f, 0.30f, 0.20f, 1.0f },
    { 1.00f, 0.25f, 0.75f, 1.0f }
  };
  const std::vector<Float4> output = runMetalCallable(fixture, inputs);
  const auto snapshot = ocl::coloragent::captureParameterSnapshot(
    fixture.computation.program,
    fixture.computation.parameters
  );
  for(std::size_t index = 0; index < inputs.size(); ++index) {
    const auto reference = ocl::coloragent::executeColorProgramD50LinearXyz(
      fixture.computation.program,
      snapshot,
      { inputs[index].x, inputs[index].y, inputs[index].z }
    );
    expect(reference.ok(), reference.reason);
    expectClose(output[index].x, reference.value.x, 0.0008, "Phos Metal red should match scalar");
    expectClose(output[index].y, reference.value.y, 0.0008, "Phos Metal green should match scalar");
    expectClose(output[index].z, reference.value.z, 0.0008, "Phos Metal blue should match scalar");
  }
}

void saturationAndExposureExecuteAsCallableFragments() {
  const PhosCallableFixture neutralSaturation = makeFixture(
    "saturation_neutral_fixture",
    "saturation@v1.phos",
    "phos.instance.saturation_neutral_fixture.parameter.amount",
    0.0
  );
  const PhosCallableFixture negativeSaturation = makeFixture(
    "saturation_negative_fixture",
    "saturation@v1.phos",
    "phos.instance.saturation_negative_fixture.parameter.amount",
    -65.0
  );
  const PhosCallableFixture positiveSaturation = makeFixture(
    "saturation_positive_fixture",
    "saturation@v1.phos",
    "phos.instance.saturation_positive_fixture.parameter.amount",
    65.0
  );
  const PhosCallableFixture exposure = makeFixture(
    "exposure_fixture",
    "exposure@v1.phos",
    "phos.instance.exposure_fixture.parameter.exposure_ev",
    1.25
  );
  expect(positiveSaturation.artifact.fragment.sourceIdentity !=
      exposure.artifact.fragment.sourceIdentity,
    "unrelated Phos computations should have distinct callable source identities");
  assertMetalMatchesScalar(neutralSaturation);
  assertMetalMatchesScalar(negativeSaturation);
  assertMetalMatchesScalar(positiveSaturation);
  assertMetalMatchesScalar(exposure);
}

} // namespace

int main() {
  @autoreleasepool {
    try {
      saturationAndExposureExecuteAsCallableFragments();
      return 0;
    } catch(const std::exception& error) {
      NSLog(@"Phos callable Metal conformance failed: %s", error.what());
      return 1;
    }
  }
}
