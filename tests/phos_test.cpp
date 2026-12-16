#include "ocl/phos/phos.hpp"
#include "ocl/resource/resource_frame.hpp"

#include <algorithm>
#include <array>
#include <filesystem>
#include <iostream>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const std::string& message) {
  if(!condition) {
    throw std::runtime_error(message);
  }
}

std::string diagnosticsText(const ocl::phos::CompileResult& result) {
  std::string output;
  for(const auto& diagnostic : result.diagnostics) {
    output += diagnostic.code + ": " + diagnostic.message + "\n";
  }
  return output;
}

std::string prismDiagnosticsText(const ocl::phos::PrismCompileResult& result) {
  std::string output;
  for(const auto& diagnostic : result.diagnostics) {
    output += diagnostic.code + ": " + diagnostic.message + "\n";
  }
  return output;
}

std::string diagnosticsOnlyText(const std::vector<ocl::phos::Diagnostic>& diagnostics) {
  std::string output;
  for(const auto& diagnostic : diagnostics) {
    output += diagnostic.code + ": " + diagnostic.message + "\n";
  }
  return output;
}

ocl::phos::CompileResult compileSnippet(const std::string& body) {
  return ocl::phos::compileModule("snippet.phos", body);
}

bool hasDiagnostic(const ocl::phos::CompileResult& result, const std::string& code) {
  return std::any_of(result.diagnostics.begin(), result.diagnostics.end(), [&](const auto& diagnostic) {
    return diagnostic.code == code;
  });
}

bool hasDiagnostic(const ocl::phos::PrismCompileResult& result, const std::string& code) {
  return std::any_of(result.diagnostics.begin(), result.diagnostics.end(), [&](const auto& diagnostic) {
    return diagnostic.code == code;
  });
}

const ocl::phos::FunctionDecl& findFunction(const ocl::phos::Module& module, const std::string& name) {
  const auto found = std::find_if(module.functions.begin(), module.functions.end(), [&](const auto& fn) {
    return fn.name == name;
  });
  require(found != module.functions.end(), "missing function " + name);
  return *found;
}

bool hasDependency(
  const ocl::phos::FunctionDecl& function,
  ocl::phos::DependencyKind kind,
  const std::string& name
) {
  return std::any_of(function.dependencies.begin(), function.dependencies.end(), [&](const auto& dependency) {
    return dependency.kind == kind && dependency.name == name;
  });
}

void closeWithin(double actual, double expected, double tolerance, const std::string& message) {
  if(std::abs(actual - expected) > tolerance) {
    throw std::runtime_error(message + ": expected " + std::to_string(expected) +
      ", got " + std::to_string(actual));
  }
}

ocl::coloragent::ColorProgramExecutionResult executeLowered(
  const ocl::phos::ColorProgramLoweringResult& lowering,
  ocl::coloragent::D50LinearXyz input
) {
  auto snapshot = ocl::coloragent::captureParameterSnapshot(lowering.program, lowering.parameters);
  return ocl::coloragent::executeColorProgramD50LinearXyz(lowering.program, snapshot, input);
}

std::uint32_t findParameterIndex(const ocl::coloragent::ColorProgram& program, const std::string& name) {
  for(std::uint32_t index = 0; index < program.parameters.size(); ++index) {
    if(program.parameters[index].name == name) {
      return index;
    }
  }
  throw std::runtime_error("missing ColorProgram parameter " + name);
}

double greenAxisGray(double red, double green, double blue) {
  const auto clamp01 = [](double value) {
    return std::clamp(value, 0.0, 1.0);
  };
  const double clampedRed = clamp01(red);
  const double clampedGreen = clamp01(green);
  (void)blue;
  const double redTerm = std::pow(clampedRed, 1.4);
  const double greenTerm = std::pow(clampedGreen, 1.4);
  return std::pow(clamp01((redTerm + 2.0 * greenTerm) / 3.0), 1.0 / 1.4);
}

void setParameter(
  ocl::phos::ColorProgramLoweringResult& lowering,
  const std::string& name,
  double value
) {
  const std::uint32_t index = findParameterIndex(lowering.program, "phos.parameter." + name);
  lowering.parameters.values[index] = value;
}

ocl::phos::ColorProgramLoweringOptions zeroSaturationContextOptions() {
  ocl::phos::ColorProgramLoweringOptions options;
  options.contextNumbers = {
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
  return options;
}

ocl::phos::ColorProgramLoweringOptions zeroExposureContextOptions() {
  ocl::phos::ColorProgramLoweringOptions options;
  options.contextNumbers = {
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
  return options;
}

std::string diagnosticsText(const ocl::phos::ColorProgramLoweringResult& result) {
  std::string output;
  for(const auto& diagnostic : result.diagnostics) {
    output += diagnostic.code + ": " + diagnostic.message + "\n";
  }
  return output;
}

std::string phosColorComputationDiagnosticsText(const ocl::phos::PhosColorComputationResult& result) {
  std::string output;
  for(const auto& diagnostic : result.diagnostics) {
    output += diagnostic.code + ": " + diagnostic.message + "\n";
  }
  return output;
}

std::string callableTargetArtifactDiagnosticsText(
  const ocl::coloragent::CallableTargetArtifactGenerationResult& result
) {
  std::string output;
  for(const auto& diagnostic : result.diagnostics) {
    output += diagnostic + "\n";
  }
  if(!result.fragmentGeneration.ok()) {
    output += result.fragmentGeneration.reason + "\n";
  }
  return output;
}

bool hasDiagnostic(const ocl::phos::ColorProgramLoweringResult& result, const std::string& code) {
  return std::any_of(result.diagnostics.begin(), result.diagnostics.end(), [&](const auto& diagnostic) {
    return diagnostic.code == code;
  });
}

bool hasDiagnostic(const ocl::phos::MethodContractResult& result, const std::string& code) {
  return std::any_of(result.diagnostics.begin(), result.diagnostics.end(), [&](const auto& diagnostic) {
    return diagnostic.code == code;
  });
}

void testSaturationModuleCompiles() {
  const auto modulePath = std::filesystem::path(OCL_PHOS_MODULE_DIR) / "pictx" / "saturation@v1.phos";
  const auto result = ocl::phos::compileFile(modulePath);
  require(result.ok(), diagnosticsText(result));
  require(result.module.name == "ocl.pictx.saturation", "unexpected module name");
  require(result.module.version == 1, "unexpected module version");
  require(result.module.identity.rfind("phm-", 0) == 0, "missing Phos module identity prefix");
  require(!result.module.canonical.empty(), "missing canonical module form");
  require(!result.module.expressions.empty(), "missing typed expression graph");
  require(result.module.parameters.size() == 1, "saturation module should expose one live parameter");
  require(result.module.parameters[0].defaultExpression.has_value(), "parameter default missing expression node");
  require(result.module.contexts.size() == 1, "saturation module should expose one context resource");
  require(!result.module.functions.empty(), "saturation module should declare functions");
  const auto& apply = findFunction(result.module, "apply_rgb");
  require(apply.canonical, "apply_rgb should be the canonical entry function");
  require(apply.returnType.spelling == "rgb", "apply_rgb should return rgb");
  require(apply.returnExpression.has_value(), "apply missing typed return expression");
  require(*apply.returnExpression < result.module.expressions.size(), "apply return expression out of range");
  require(result.module.expressions[*apply.returnExpression].type.spelling == "rgb",
    "apply_rgb return expression should be typed rgb");
  require(std::any_of(result.module.functions.begin(), result.module.functions.end(), [](const auto& fn) {
    return !fn.bindings.empty();
  }), "expected typed let bindings in saturation module");
  const auto& amount01 = findFunction(result.module, "amount01");
  require(hasDependency(amount01, ocl::phos::DependencyKind::parameter, "amount"),
    "amount01 should record lexical dependency on amount parameter");
  require(hasDependency(apply, ocl::phos::DependencyKind::context, "source_context"),
    "apply should record lexical dependency on source_context resource");
}

void testLevelsModuleCompiles() {
  const auto modulePath = std::filesystem::path(OCL_PHOS_MODULE_DIR) / "pictx" / "levels@v1.phos";
  const auto result = ocl::phos::compileFile(modulePath);
  require(result.ok(), diagnosticsText(result));
  require(result.module.name == "ocl.pictx.levels", "unexpected levels module name");
  require(result.module.version == 1, "unexpected levels module version");
  require(result.module.identity.rfind("phm-", 0) == 0, "missing levels Phos module identity prefix");
  require(result.module.parameters.size() == 20, "levels module should expose effective channel parameters");
  const auto& apply = findFunction(result.module, "apply_rgb");
  require(apply.canonical, "levels apply_rgb should be canonical");
  require(apply.returnType.spelling == "rgb", "levels apply_rgb should return rgb");
  const auto& masterExponent = findFunction(result.module, "master_exponent_rgb");
  require(hasDependency(masterExponent, ocl::phos::DependencyKind::parameter, "master_exponent"),
    "levels helper should record lexical dependency on master exponent");
  const auto contract = ocl::phos::inspectMethodContract(result.module);
  require(contract.ok(), "levels contract should validate");
  require(contract.contract.inputRange == "bounded", "levels should require bounded input");
  require(contract.contract.outputRange == "bounded", "levels should declare bounded output");
  require(contract.contract.outputRangeBoundedProven, "levels bounded output should be proven");
}

void testExposureModuleCompilesAndLowers() {
  const auto modulePath = std::filesystem::path(OCL_PHOS_MODULE_DIR) / "pictx" / "exposure@v1.phos";
  const auto result = ocl::phos::compileFile(modulePath);
  require(result.ok(), diagnosticsText(result));
  require(result.module.name == "ocl.pictx.exposure", "unexpected exposure module name");
  require(result.module.version == 1, "unexpected exposure module version");
  require(result.module.parameters.size() == 1, "exposure module should expose one live parameter");
  require(result.module.contexts.size() == 1, "exposure module should expose one context resource");
  const auto& apply = findFunction(result.module, "apply_rgb");
  require(apply.canonical, "exposure apply_rgb should be canonical");
  require(apply.returnType.spelling == "rgb", "exposure apply_rgb should return rgb");
  require(hasDependency(apply, ocl::phos::DependencyKind::parameter, "exposure_ev"),
    "exposure apply should record dependency on exposure parameter");
  require(hasDependency(apply, ocl::phos::DependencyKind::context, "source_context"),
    "exposure apply should record dependency on source context");
  const auto contract = ocl::phos::inspectMethodContract(result.module);
  require(contract.ok(), "exposure contract should validate");
  require(contract.contract.inputTransfer == "linear", "exposure should require linear input");
  require(contract.contract.inputRange == "extended", "exposure should require extended input");
  require(contract.contract.outputRange == "extended", "exposure should declare extended output");

  auto lowering = ocl::phos::lowerToColorProgram(result.module, zeroExposureContextOptions());
  require(lowering.ok(), diagnosticsText(lowering));
  bool hasExp = false;
  for(const auto& operation : lowering.program.operations) {
    hasExp = hasExp ||
      operation.kind == ocl::coloragent::ColorProgramOperationKind::componentExpTriplet;
  }
  require(hasExp, "exposure lowering should use generic exp operation");

  auto identity = lowering;
  setParameter(identity, "exposure_ev", 0.0);
  const auto identityResult = executeLowered(identity, { 0.2, 0.3, 0.4 });
  require(identityResult.ok(), identityResult.reason);
  closeWithin(identityResult.value.x, 0.2, 0.000000000001, "identity exposure x");
  closeWithin(identityResult.value.y, 0.3, 0.000000000001, "identity exposure y");
  closeWithin(identityResult.value.z, 0.4, 0.000000000001, "identity exposure z");

  auto positive = lowering;
  setParameter(positive, "exposure_ev", 1.0);
  const auto positiveResult = executeLowered(positive, { 0.2, 0.3, 0.4 });
  require(positiveResult.ok(), positiveResult.reason);
  require(positiveResult.value.x > 0.2, "positive exposure should lift red");
  require(positiveResult.value.y > 0.3, "positive exposure should lift green");
  require(positiveResult.value.z > 0.4, "positive exposure should lift blue");

  auto negative = lowering;
  setParameter(negative, "exposure_ev", -1.0);
  const auto negativeResult = executeLowered(negative, { 0.2, 0.3, 0.4 });
  require(negativeResult.ok(), negativeResult.reason);
  require(negativeResult.value.x >= 0.0, "negative exposure should clamp red at zero");
  require(negativeResult.value.y >= 0.0, "negative exposure should clamp green at zero");
  require(negativeResult.value.z >= 0.0, "negative exposure should clamp blue at zero");
  require(negativeResult.value.x < 0.2, "negative exposure should lower red");
  require(negativeResult.value.y < 0.3, "negative exposure should lower green");
  require(negativeResult.value.z < 0.4, "negative exposure should lower blue");
}

void testWhitespaceAndCommentsDoNotChangeIdentity() {
  const std::string compact =
    "module test.identity @ 1\n"
    "fn apply(x: number) -> number { return x + 1 }\n";
  const std::string spaced =
    "// comment\n"
    "module   test . identity @ 1\n\n"
    "fn apply( x : number ) -> number { // another comment\n"
    "  return  x  +  1\n"
    "}\n";
  const auto first = compileSnippet(compact);
  const auto second = compileSnippet(spaced);
  require(first.ok(), diagnosticsText(first));
  require(second.ok(), diagnosticsText(second));
  require(first.module.identity == second.module.identity, "semantic identity changed for whitespace/comments");
}

void testExecutableChangeChangesIdentity() {
  const auto first = compileSnippet(
    "module test.identity @ 1\n"
    "fn apply(x: number) -> number { return x + 1 }\n"
  );
  const auto second = compileSnippet(
    "module test.identity @ 1\n"
    "fn apply(x: number) -> number { return x + 2 }\n"
  );
  require(first.ok(), diagnosticsText(first));
  require(second.ok(), diagnosticsText(second));
  require(first.module.identity != second.module.identity, "semantic identity did not change for executable change");
}

void testParsesQualifiedRequirements() {
  const auto result = compileSnippet(
    "module test.requirements @ 1\n"
    "fn apply(color: rgb) -> rgb { return color }\n"
    "canonical fn apply_rgb(color: rgb) -> rgb\n"
    "requires {\n"
    "  input.transfer: linear\n"
    "  input.range: extended\n"
    "  output.transfer: linear\n"
    "  output.range: extended\n"
    "} { return color }\n"
  );
  require(result.ok(), diagnosticsText(result));
  const auto& applyRgb = findFunction(result.module, "apply_rgb");
  require(applyRgb.requirements.size() == 4, "expected four qualified method requirements");
  require(applyRgb.requirements[0].name == "input.transfer", "input transfer requirement lost qualifier");
  require(applyRgb.requirements[1].name == "input.range", "input range requirement lost qualifier");
  require(applyRgb.requirements[2].name == "output.transfer", "output transfer requirement lost qualifier");
  require(applyRgb.requirements[3].name == "output.range", "output range requirement lost qualifier");
}

void testMethodContractsAreScopedToEntryFunction() {
  const auto result = compileSnippet(
    "module test.method_contracts @ 1\n"
    "canonical fn apply_rgb(color: rgb) -> rgb\n"
    "requires {\n"
    "  input.transfer: linear\n"
    "  input.range: extended\n"
    "  output.transfer: linear\n"
    "  output.range: extended\n"
    "} { return color }\n"
    "fn preview_rgb(color: rgb) -> rgb\n"
    "requires {\n"
    "  input.transfer: encoded\n"
    "  input.range: bounded\n"
    "  output.transfer: encoded\n"
    "  output.range: bounded\n"
    "} { return color }\n"
  );
  require(result.ok(), diagnosticsText(result));
  const auto applyContract = ocl::phos::inspectMethodContract(result.module, "apply_rgb");
  require(applyContract.ok(), "apply_rgb contract should validate");
  require(applyContract.contract.inputTransfer == "linear", "apply_rgb should keep its own transfer");
  require(applyContract.contract.inputRange == "extended", "apply_rgb should keep its own range");
  const auto previewContract = ocl::phos::inspectMethodContract(result.module, "preview_rgb");
  require(previewContract.ok(), "preview_rgb contract should validate");
  require(previewContract.contract.inputTransfer == "encoded", "preview_rgb should keep its own transfer");
  require(previewContract.contract.inputRange == "bounded", "preview_rgb should keep its own range");
  require(previewContract.contract.outputRangeBoundedProven, "preview_rgb bounded output should use bounded input");
}

void testDescribesTypedMethodArtifact() {
  const auto result = compileSnippet(
    "module test.typed_method @ 1\n"
    "parameter gain: number { default: 1 range: 0..4 }\n"
    "canonical fn apply_rgb(color: rgb) -> rgb\n"
    "requires {\n"
    "  input.transfer: linear\n"
    "  input.range: extended\n"
    "  output.transfer: linear\n"
    "  output.range: extended\n"
    "} { return color * rgb(gain, gain, gain) }\n"
  );
  require(result.ok(), diagnosticsText(result));
  const auto method = ocl::phos::describeTypedMethod(result.module, "apply_rgb");
  require(method.ok(), diagnosticsText({ {}, method.diagnostics }));
  require(method.method.schema == "opencolorlab.phos.typed-method.v0", "typed method schema mismatch");
  require(method.method.methodIdentity.rfind("pht-", 0) == 0, "typed method identity missing");
  require(method.method.typedExpressionIdentity.rfind("pte-", 0) == 0, "typed expression identity missing");
  require(method.method.identityInput.find("deterministic-cbor:opencolorlab.phos.typed-method-identity.v0") == 0,
    "typed method diagnostic identity input should describe its CBOR schema");
  require(method.method.moduleIdentity == result.module.identity, "typed method module identity mismatch");
  require(method.method.sourceIdentity == result.module.sourceIdentity, "typed method source identity mismatch");
  require(method.method.methodName == "apply_rgb", "typed method name mismatch");
  require(method.method.inputType.spelling == "rgb", "typed method input type mismatch");
  require(method.method.outputType.spelling == "rgb", "typed method output type mismatch");
  require(method.method.contract.inputTransfer == "linear", "typed method contract missing");
  require(method.method.parameters.size() == 1, "typed method parameter schema missing");
  require(method.method.parameters[0].name == "gain", "typed method parameter name mismatch");
}

void testSecondDomainMethodContractInspectionAndLinking() {
  const auto result = compileSnippet(
    "module test.second_domain @ 1\n"
    "canonical fn apply_rgb(color: rgb) -> rgb\n"
    "requires {\n"
    "  input.transfer: linear\n"
    "  input.range: extended\n"
    "  output.transfer: linear\n"
    "  output.range: extended\n"
    "} { return color }\n"
    "fn apply_xyz(color: xyz) -> xyz\n"
    "requires {\n"
    "  input.transfer: linear\n"
    "  input.range: extended\n"
    "  output.transfer: linear\n"
    "  output.range: extended\n"
    "} { return color }\n"
  );
  require(result.ok(), diagnosticsText(result));

  const auto xyzContract = ocl::phos::inspectMethodContract(result.module, "apply_xyz");
  require(xyzContract.ok(), "apply_xyz contract should validate");
  require(xyzContract.contract.inputModel == "xyz", "apply_xyz input model should come from signature");
  require(xyzContract.contract.outputModel == "xyz", "apply_xyz output model should come from signature");
  require(xyzContract.contract.inputTransfer == "linear", "apply_xyz input transfer lost");
  require(xyzContract.contract.outputRange == "extended", "apply_xyz output range lost");

  const auto linked = ocl::phos::linkProgram(
    {
      {
        "xyz_probe",
        result.module,
        "apply_xyz",
        ocl::coloragent::ColorProgramDomain::d50LinearXyz,
        {}
      }
    },
    { "working-context-test" }
  );
  require(linked.ok(), diagnosticsText({ {}, linked.diagnostics }));
}

void testMethodModelRequirementMustMatchSignature() {
  const auto result = compileSnippet(
    "module test.model_mismatch @ 1\n"
    "canonical fn apply_xyz(color: xyz) -> xyz\n"
    "requires {\n"
    "  input.model: rgb\n"
    "  input.transfer: linear\n"
    "  input.range: extended\n"
    "  output.transfer: linear\n"
    "  output.range: extended\n"
    "} { return color }\n"
  );
  require(result.ok(), diagnosticsText(result));
  const auto contract = ocl::phos::inspectMethodContract(result.module, "apply_xyz");
  require(!contract.ok(), "explicit model mismatch should fail contract inspection");
  require(hasDiagnostic(contract, "phos.contract.model"), "model mismatch diagnostic missing");
}

void testBoundedOutputProofPropagatesThroughFunctionCall() {
  const auto result = compileSnippet(
    "module test.call_bounded @ 1\n"
    "fn identity(value: rgb) -> rgb { return value }\n"
    "canonical fn apply_rgb(color: rgb) -> rgb\n"
    "requires {\n"
    "  input.transfer: linear\n"
    "  input.range: bounded\n"
    "  output.transfer: linear\n"
    "  output.range: bounded\n"
    "} { return identity(color) }\n"
  );
  require(result.ok(), diagnosticsText(result));
  const auto contract = ocl::phos::inspectMethodContract(result.module);
  require(contract.ok(), "bounded output should propagate through identity call");
  require(contract.contract.outputRangeBoundedProven, "helper-call bounded output was not proven");
}

void testRejectsUnprovenBoundedOutputContract() {
  const auto result = compileSnippet(
    "module test.unbounded @ 1\n"
    "canonical fn apply_rgb(color: rgb) -> rgb\n"
    "requires {\n"
    "  input.transfer: linear\n"
    "  input.range: extended\n"
    "  output.transfer: linear\n"
    "  output.range: bounded\n"
    "} { return color * 2 }\n"
  );
  require(result.ok(), diagnosticsText(result));
  const auto contract = ocl::phos::inspectMethodContract(result.module);
  require(!contract.ok(), "unproven bounded output should fail contract inspection");
  require(hasDiagnostic(contract, "phos.contract.output-range"), "bounded output diagnostic missing");
}

void testRejectsUndeclaredValues() {
  const auto result = compileSnippet(
    "module test.bad @ 1\n"
    "fn apply(x: number) -> number { return x + missing }\n"
  );
  require(!result.ok(), "undeclared value should fail");
  require(hasDiagnostic(result, "phos.type.undeclared"), diagnosticsText(result));
}

void testRejectsTypeConfusion() {
  const auto result = compileSnippet(
    "module test.bad @ 1\n"
    "fn apply(x: number) -> rgb { return x > 0 }\n"
  );
  require(!result.ok(), "type confusion should fail");
  require(hasDiagnostic(result, "phos.type.return"), diagnosticsText(result));
}

void testRejectsRecursion() {
  const auto result = compileSnippet(
    "module test.bad @ 1\n"
    "fn apply(x: number) -> number { return apply(x) }\n"
  );
  require(!result.ok(), "recursion should fail");
  require(hasDiagnostic(result, "phos.type.recursion"), diagnosticsText(result));
}

void testRejectsUnsupportedConstructs() {
  const auto result = compileSnippet(
    "module test.bad @ 1\n"
    "fn apply(x: number) -> number { while x > 0 { return x } return x }\n"
  );
  require(!result.ok(), "unsupported construct should fail");
  require(hasDiagnostic(result, "phos.parse.unsupported"), diagnosticsText(result));
}

void testRejectsExplicitPrecisionInV0() {
  const auto f32Result = compileSnippet(
    "module test.bad @ 1\n"
    "fn apply(x: f32) -> f32 { return x }\n"
  );
  require(!f32Result.ok(), "explicit f32 should fail in Phos v0 source");
  require(hasDiagnostic(f32Result, "phos.type.explicit-precision"), diagnosticsText(f32Result));

  const auto f64Result = compileSnippet(
    "module test.bad @ 1\n"
    "fn apply(x: f64) -> f64 { return x }\n"
  );
  require(!f64Result.ok(), "explicit f64 should fail in Phos v0 source");
  require(hasDiagnostic(f64Result, "phos.type.explicit-precision"), diagnosticsText(f64Result));
}

void testTypedOverloadsUsedBySaturation() {
  const auto result = compileSnippet(
    "module test.overloads @ 1\n"
    "fn apply(color: rgb, other: rgb, weights: vec3, mask: mask3) -> rgb {\n"
    "  let reduced_high = max(color)\n"
    "  let reduced_low = min(color)\n"
    "  let component_high = max(color, other)\n"
    "  let component_low = min(color, other)\n"
    "  let clamped_scalar = clamp(reduced_high - reduced_low, 0, 1)\n"
    "  let clamped_rgb = clamp(component_high + component_low, 0, 1)\n"
    "  let ranked = component_rank(color)\n"
    "  let ranked_mask = ranked >= vec3(1, 1, 1)\n"
    "  let selected = select(mask, weights, vec3(1, 1, 1))\n"
    "  let projection = dot(color, weights)\n"
    "  let smoothed = smoothstep(0, 1, clamped_scalar)\n"
    "  let powered = pow(clamped_rgb, 1.5)\n"
    "  let distance = length(selected)\n"
    "  return powered + rgb(smoothed + distance + projection, smoothed, smoothed) + select(ranked_mask, rgb(0, 0, 0), color)\n"
    "}\n"
  );
  require(result.ok(), diagnosticsText(result));
  const auto& apply = findFunction(result.module, "apply");
  require(apply.returnExpression.has_value(), "overload test missing return expression");
  require(result.module.expressions[*apply.returnExpression].type.spelling == "rgb",
    "overload return should remain rgb");
}

void testRejectsAmbiguousOverloads() {
  const auto result = compileSnippet(
    "module test.bad @ 1\n"
    "fn apply(color: rgb, weights: vec3) -> rgb { return max(color, weights) }\n"
  );
  require(!result.ok(), "ambiguous/incompatible overload should fail");
  require(hasDiagnostic(result, "phos.type.call"), diagnosticsText(result));
}

void testLowersDotProduct() {
  const auto compiled = compileSnippet(
    "module test.dot_lower @ 1\n"
    "canonical fn apply_rgb(color: rgb) -> rgb {\n"
    "  let luma = dot(color, vec3(0.25, 0.5, 0.25))\n"
    "  return rgb(luma, luma, luma)\n"
    "}\n"
  );
  require(compiled.ok(), diagnosticsText(compiled));
  auto lowering = ocl::phos::lowerToColorProgram(compiled.module);
  require(lowering.ok(), diagnosticsText(lowering));
  bool hasMultiply = false;
  bool hasHorizontalSum = false;
  for(const auto& operation : lowering.program.operations) {
    hasMultiply = hasMultiply ||
      operation.kind == ocl::coloragent::ColorProgramOperationKind::componentMultiplyTriplet;
    hasHorizontalSum = hasHorizontalSum ||
      operation.kind == ocl::coloragent::ColorProgramOperationKind::horizontalSumTriplet;
  }
  require(hasMultiply, "dot lowering should multiply components");
  require(hasHorizontalSum, "dot lowering should reduce through horizontal sum");

  const auto result = executeLowered(lowering, { 0.2, 0.6, 0.4 });
  require(result.ok(), result.reason);
  closeWithin(result.value.x, 0.45, 0.000000000001, "dot red");
  closeWithin(result.value.y, 0.45, 0.000000000001, "dot green");
  closeWithin(result.value.z, 0.45, 0.000000000001, "dot blue");
}

void testLowersExp() {
  const auto compiled = compileSnippet(
    "module test.exp_lower @ 1\n"
    "canonical fn apply_rgb(color: rgb) -> rgb { return exp(color) }\n"
  );
  require(compiled.ok(), diagnosticsText(compiled));
  auto lowering = ocl::phos::lowerToColorProgram(compiled.module);
  require(lowering.ok(), diagnosticsText(lowering));
  bool hasExp = false;
  for(const auto& operation : lowering.program.operations) {
    hasExp = hasExp ||
      operation.kind == ocl::coloragent::ColorProgramOperationKind::componentExpTriplet;
  }
  require(hasExp, "exp lowering should produce component exp operation");

  const auto result = executeLowered(lowering, { 0.0, 1.0, 2.0 });
  require(result.ok(), result.reason);
  closeWithin(result.value.x, 1.0, 0.000000000001, "exp red");
  closeWithin(result.value.y, std::exp(1.0), 0.000000000001, "exp green");
  closeWithin(result.value.z, std::exp(2.0), 0.000000000001, "exp blue");
}

void testLowersParameterBackedPowExponent() {
  const auto compiled = compileSnippet(
    "module test.lower @ 1\n"
    "parameter exponent: number { default: 2 }\n"
    "canonical fn apply_rgb(color: rgb) -> rgb { return pow(clamp(color, 0, 1), exponent) }\n"
  );
  require(compiled.ok(), diagnosticsText(compiled));
  auto lowering = ocl::phos::lowerToColorProgram(compiled.module);
  require(lowering.ok(), diagnosticsText({ {}, lowering.diagnostics }));
  const std::uint32_t exponentIndex = findParameterIndex(lowering.program, "phos.parameter.exponent");
  lowering.parameters.values[exponentIndex] = 3.0;
  const auto snapshot = ocl::coloragent::captureParameterSnapshot(lowering.program, lowering.parameters);
  const auto result = ocl::coloragent::executeColorProgramD50LinearXyz(
    lowering.program,
    snapshot,
    { 0.2, 0.5, 0.8 }
  );
  require(result.ok(), result.reason);
  closeWithin(result.value.x, 0.008, 0.000000000001, "parameter pow red");
  closeWithin(result.value.y, 0.125, 0.000000000001, "parameter pow green");
  closeWithin(result.value.z, 0.512, 0.000000000001, "parameter pow blue");
}

void testContextBindingValidation() {
  const auto compiled = compileSnippet(
    "module test.context @ 1\n"
    "struct stats { value: number }\n"
    "context source_context: stats\n"
    "canonical fn apply_rgb(color: rgb) -> rgb { return color + rgb(source_context.value, 0, 0) }\n"
  );
  require(compiled.ok(), diagnosticsText(compiled));

  auto missing = ocl::phos::lowerToColorProgram(compiled.module);
  require(!missing.ok(), "missing context binding should fail");
  require(hasDiagnostic(missing, "phos.lower.context-binding"), diagnosticsText(missing));

  auto duplicate = ocl::phos::lowerToColorProgram(
    compiled.module,
    { "apply_rgb", ocl::coloragent::ColorProgramDomain::resolvedLinearRgb,
      {
        { "source_context", "value", 1.0 },
        { "source_context", "value", 2.0 }
      } }
  );
  require(!duplicate.ok(), "duplicate context binding should fail");
  require(hasDiagnostic(duplicate, "phos.lower.context-binding"), diagnosticsText(duplicate));

  auto undeclared = ocl::phos::lowerToColorProgram(
    compiled.module,
    { "apply_rgb", ocl::coloragent::ColorProgramDomain::resolvedLinearRgb,
      { { "source_context", "extra", 1.0 } } }
  );
  require(!undeclared.ok(), "undeclared context field binding should fail");
  require(hasDiagnostic(undeclared, "phos.lower.context-binding"), diagnosticsText(undeclared));

  auto nonFinite = ocl::phos::lowerToColorProgram(
    compiled.module,
    { "apply_rgb", ocl::coloragent::ColorProgramDomain::resolvedLinearRgb,
      { { "source_context", "value", std::numeric_limits<double>::infinity() } } }
  );
  require(!nonFinite.ok(), "non-finite context binding should fail");
  require(hasDiagnostic(nonFinite, "phos.lower.context-binding"), diagnosticsText(nonFinite));
}

void testLowersComparisonPredicates() {
  struct Case {
    std::string op;
    ocl::coloragent::ColorProgramComparisonPredicate predicate;
    std::array<double, 3> expected;
  };
  for(const Case& test : {
    Case{ ">", ocl::coloragent::ColorProgramComparisonPredicate::greaterThan, { 0.0, 0.0, 1.0 } },
    Case{ ">=", ocl::coloragent::ColorProgramComparisonPredicate::greaterEqual, { 0.0, 1.0, 1.0 } },
    Case{ "<", ocl::coloragent::ColorProgramComparisonPredicate::lessThan, { 1.0, 0.0, 0.0 } },
    Case{ "<=", ocl::coloragent::ColorProgramComparisonPredicate::lessEqual, { 1.0, 1.0, 0.0 } }
  }) {
    const auto compiled = compileSnippet(
      "module test.compare @ 1\n"
      "canonical fn apply_rgb(color: rgb) -> rgb {\n"
      "  let mask = color " + test.op + " rgb(0.5, 0.5, 0.5)\n"
      "  return select(mask, rgb(1, 1, 1), rgb(0, 0, 0))\n"
      "}\n"
    );
    require(compiled.ok(), diagnosticsText(compiled));
    const auto lowering = ocl::phos::lowerToColorProgram(compiled.module);
    require(lowering.ok(), diagnosticsText(lowering));
    const auto found = std::find_if(
      lowering.program.operations.begin(),
      lowering.program.operations.end(),
      [](const auto& operation) {
        return operation.kind == ocl::coloragent::ColorProgramOperationKind::componentGreaterEqualTriplet;
      }
    );
    require(found != lowering.program.operations.end(), "comparison lowering should produce compare operation");
    require(found->componentGreaterEqual.predicate == test.predicate, "comparison predicate should be preserved");

    const auto result = executeLowered(lowering, { std::nextafter(0.5, 0.0), 0.5, std::nextafter(0.5, 1.0) });
    require(result.ok(), result.reason);
    closeWithin(result.value.x, test.expected[0], 0.0, "comparison " + test.op + " below threshold");
    closeWithin(result.value.y, test.expected[1], 0.0, "comparison " + test.op + " equal threshold");
    closeWithin(result.value.z, test.expected[2], 0.0, "comparison " + test.op + " above threshold");
  }
}

void testLowersRgbArithmeticToColorProgram() {
  const auto compiled = compileSnippet(
    "module test.lower @ 1\n"
    "canonical fn apply_rgb(color: rgb) -> rgb { return color * rgb(2, 2, 2) + rgb(0.1, 0.2, 0.3) }\n"
  );
  require(compiled.ok(), diagnosticsText(compiled));
  const auto lowering = ocl::phos::lowerToColorProgram(compiled.module);
  require(lowering.ok(), diagnosticsText({ {}, lowering.diagnostics }));
  require(!lowering.program.operations.empty(), "lowered program should contain operations");
  require(lowering.program.identity.rfind("cpg-", 0) == 0, "lowered ColorProgram missing identity");
  const auto result = executeLowered(lowering, { 0.2, 0.3, 0.4 });
  require(result.ok(), result.reason);
  closeWithin(result.value.x, 0.5, 0.000001, "lowered red channel");
  closeWithin(result.value.y, 0.8, 0.000001, "lowered green channel");
  closeWithin(result.value.z, 1.1, 0.000001, "lowered blue channel");
}

void testLowersXyzMethodToD50ColorProgram() {
  const auto compiled = compileSnippet(
    "module test.xyz_lower @ 1\n"
    "canonical fn apply_xyz(color: xyz) -> xyz\n"
    "requires {\n"
    "  input.transfer: linear\n"
    "  input.range: extended\n"
    "  output.transfer: linear\n"
    "  output.range: extended\n"
    "} {\n"
    "  return xyz(color.x + 0.01, color.y * 2, color.z - 0.03)\n"
    "}\n"
  );
  require(compiled.ok(), diagnosticsText(compiled));
  const auto lowering = ocl::phos::lowerToColorProgram(
    compiled.module,
    { "apply_xyz", ocl::coloragent::ColorProgramDomain::d50LinearXyz, {} }
  );
  require(lowering.ok(), diagnosticsText(lowering));
  require(lowering.program.inputDomain == ocl::coloragent::ColorProgramDomain::d50LinearXyz,
    "XYZ lowering should use D50 XYZ input domain");
  require(lowering.program.outputDomain == ocl::coloragent::ColorProgramDomain::d50LinearXyz,
    "XYZ lowering should use D50 XYZ output domain");

  const auto result = executeLowered(lowering, { 0.2, 0.3, 0.4 });
  require(result.ok(), result.reason);
  closeWithin(result.value.x, 0.21, 0.000000000001, "XYZ lowered x");
  closeWithin(result.value.y, 0.6, 0.000000000001, "XYZ lowered y");
  closeWithin(result.value.z, 0.37, 0.000000000001, "XYZ lowered z");
}

void testRejectsXyzLoweringOutsideD50Domain() {
  const auto compiled = compileSnippet(
    "module test.xyz_lower @ 1\n"
    "canonical fn apply_xyz(color: xyz) -> xyz { return color }\n"
  );
  require(compiled.ok(), diagnosticsText(compiled));
  const auto lowering = ocl::phos::lowerToColorProgram(
    compiled.module,
    { "apply_xyz", ocl::coloragent::ColorProgramDomain::resolvedLinearRgb, {} }
  );
  require(!lowering.ok(), "XYZ lowering should reject non-D50 domains");
  require(hasDiagnostic(lowering, "phos.lower.domain"), diagnosticsText(lowering));
}

void testLowersReductionAndConstructorCoercion() {
  const auto compiled = compileSnippet(
    "module test.lower @ 1\n"
    "canonical fn apply_rgb(color: rgb) -> rgb {\n"
    "  let high = max(color)\n"
    "  return rgb(high, high, high)\n"
    "}\n"
  );
  require(compiled.ok(), diagnosticsText(compiled));
  const auto lowering = ocl::phos::lowerToColorProgram(compiled.module);
  require(lowering.ok(), diagnosticsText({ {}, lowering.diagnostics }));
  const auto result = executeLowered(lowering, { 0.2, 0.7, 0.4 });
  require(result.ok(), result.reason);
  closeWithin(result.value.x, 0.7, 0.000001, "lowered reduction x");
  closeWithin(result.value.y, 0.7, 0.000001, "lowered reduction y");
  closeWithin(result.value.z, 0.7, 0.000001, "lowered reduction z");
}

void testLoweringReusesConstants() {
  const auto compiled = compileSnippet(
    "module test.constants @ 1\n"
    "canonical fn apply_rgb(color: rgb) -> rgb {\n"
    "  let white_a = rgb(1, 1, 1)\n"
    "  let white_b = rgb(1, 1, 1)\n"
    "  let black_a = rgb(0, 0, 0)\n"
    "  let black_b = rgb(0, 0, 0)\n"
    "  return color + white_a + white_b + black_a + black_b\n"
    "}\n"
  );
  require(compiled.ok(), diagnosticsText(compiled));
  const auto lowering = ocl::phos::lowerToColorProgram(compiled.module);
  require(lowering.ok(), diagnosticsText(lowering));

  std::size_t constructorConstants = 0;
  for(const auto& operation : lowering.program.operations) {
    if(operation.kind == ocl::coloragent::ColorProgramOperationKind::componentAffineTriplet &&
       operation.label.rfind("phos.constructor", 0) == 0) {
      ++constructorConstants;
    }
  }
  require(constructorConstants == 2, "identical constructor constants should be lowered once per value/type");

  const auto result = executeLowered(lowering, { 0.2, 0.3, 0.4 });
  require(result.ok(), result.reason);
  closeWithin(result.value.x, 2.2, 0.000000000001, "constant reuse red");
  closeWithin(result.value.y, 2.3, 0.000000000001, "constant reuse green");
  closeWithin(result.value.z, 2.4, 0.000000000001, "constant reuse blue");
}

void testLoweringReusesCommonExpressions() {
  const std::string source =
    "module test.common @ 1\n"
    "canonical fn apply_rgb(color: rgb) -> rgb {\n"
    "  return rgb(color.r + 1, color.r + 1, color.r + 1)\n"
    "}\n";
  const auto compiled = compileSnippet(source);
  require(compiled.ok(), diagnosticsText(compiled));
  require(compiled.module.sourceName == "snippet.phos", "module should preserve source name");
  require(compiled.module.sourceIdentity.rfind("phs-", 0) == 0, "module should carry source identity");
  const auto lowering = ocl::phos::lowerToColorProgram(compiled.module);
  require(lowering.ok(), diagnosticsText(lowering));

  std::size_t redSwizzles = 0;
  std::size_t additions = 0;
  for(const auto& operation : lowering.program.operations) {
    if(operation.kind == ocl::coloragent::ColorProgramOperationKind::componentSwizzleTriplet &&
       operation.componentSwizzle.components == std::array<std::uint32_t, 3>{ 0, 0, 0 }) {
      ++redSwizzles;
    }
    if(operation.kind == ocl::coloragent::ColorProgramOperationKind::componentAddTriplet) {
      ++additions;
    }
  }
  require(redSwizzles == 1, "identical swizzles should be lowered once");
  require(additions == 1, "identical arithmetic expressions should be lowered once");

  std::size_t repeatedMappings = 0;
  std::optional<ocl::coloragent::ColorProgramTripletValueRef> repeatedValue;
  std::vector<std::size_t> repeatedSourceStarts;
  for(const auto& entry : lowering.debugMap) {
    if(entry.expressionCanonical != "(color.r+1)") {
      continue;
    }
    ++repeatedMappings;
    require(entry.sourceByteStart < entry.sourceByteEnd,
      "CSE debug map should preserve a non-empty source span");
    require(entry.instanceName.empty(), "single-module debug map should not invent an instance name");
    require(entry.moduleIdentity == compiled.module.identity, "debug map should bind module identity");
    require(entry.sourceName == compiled.module.sourceName, "debug map should bind source name");
    require(entry.sourceIdentity == compiled.module.sourceIdentity, "debug map should bind source identity");
    require(source.substr(entry.sourceByteStart, entry.sourceByteEnd - entry.sourceByteStart) == "color.r + 1",
      "CSE debug map source span should name the authored expression");
    repeatedSourceStarts.push_back(entry.sourceByteStart);
    if(!repeatedValue) {
      repeatedValue = entry.value;
      continue;
    }
    require(entry.value.location == repeatedValue->location && entry.value.index == repeatedValue->index,
      "CSE debug map should preserve many source expressions to one value node");
  }
  require(repeatedMappings == 3, "debug map should retain every repeated source expression");
  std::sort(repeatedSourceStarts.begin(), repeatedSourceStarts.end());
  repeatedSourceStarts.erase(
    std::unique(repeatedSourceStarts.begin(), repeatedSourceStarts.end()),
    repeatedSourceStarts.end()
  );
  require(repeatedSourceStarts.size() == 3,
    "CSE debug map should distinguish repeated source locations");

  const auto result = executeLowered(lowering, { 0.2, 0.3, 0.4 });
  require(result.ok(), result.reason);
  closeWithin(result.value.x, 1.2, 0.000000000001, "common expression red");
  closeWithin(result.value.y, 1.2, 0.000000000001, "common expression green");
  closeWithin(result.value.z, 1.2, 0.000000000001, "common expression blue");
}

void testLoweringUsesConstructPrimitiveForMixedComponents() {
  const auto compiled = compileSnippet(
    "module test.construct @ 1\n"
    "canonical fn apply_rgb(color: rgb) -> rgb {\n"
    "  return rgb(color.r, color.g, color.b)\n"
    "}\n"
  );
  require(compiled.ok(), diagnosticsText(compiled));
  const auto lowering = ocl::phos::lowerToColorProgram(compiled.module);
  require(lowering.ok(), diagnosticsText(lowering));

  std::size_t constructs = 0;
  std::size_t selects = 0;
  for(const auto& operation : lowering.program.operations) {
    if(operation.kind == ocl::coloragent::ColorProgramOperationKind::componentConstructTriplet) {
      ++constructs;
    }
    if(operation.kind == ocl::coloragent::ColorProgramOperationKind::componentSelectValueTriplet) {
      ++selects;
    }
  }
  require(constructs == 1, "mixed component constructor should lower to one construct operation");
  require(selects == 0, "mixed component constructor should not lower through value selects");

  const auto result = executeLowered(lowering, { 0.2, 0.3, 0.4 });
  require(result.ok(), result.reason);
  closeWithin(result.value.x, 0.2, 0.000000000001, "construct red");
  closeWithin(result.value.y, 0.3, 0.000000000001, "construct green");
  closeWithin(result.value.z, 0.4, 0.000000000001, "construct blue");
}

void testLowersClampPowerSmoothstepAndRank() {
  const auto compiled = compileSnippet(
    "module test.lower @ 1\n"
    "canonical fn apply_rgb(color: rgb) -> rgb {\n"
    "  let high = max(color)\n"
    "  let gate = smoothstep(0.2, 0.8, high)\n"
    "  let ranked = component_rank(color)\n"
    "  let ranked_mask = ranked >= vec3(1, 1, 1)\n"
    "  let lifted = clamp(pow(abs(color), 2), 0, 1)\n"
    "  return lifted + select(ranked_mask, rgb(0, 0, 0), rgb(gate, gate, gate))\n"
    "}\n"
  );
  require(compiled.ok(), diagnosticsText(compiled));
  const auto lowering = ocl::phos::lowerToColorProgram(compiled.module);
  require(lowering.ok(), diagnosticsText({ {}, lowering.diagnostics }));
  const auto result = executeLowered(lowering, { 0.2, 0.7, 0.4 });
  require(result.ok(), result.reason);
  closeWithin(result.value.x, 0.965925926, 0.000001, "lowered rank/select x");
  closeWithin(result.value.y, 0.49, 0.000001, "lowered rank/select y");
  closeWithin(result.value.z, 0.16, 0.000001, "lowered rank/select z");
}

double applyEffectiveLevelsChannel(
  double value,
  double inputOffset,
  double inputDivisor,
  double exponent,
  double outputScale,
  double outputOffset
) {
  const double normalized = (value + inputOffset) / inputDivisor;
  const double corrected = std::pow(std::clamp(normalized, 0.0, 1.0), exponent);
  return std::clamp(outputOffset + corrected * outputScale, 0.0, 1.0);
}

void testLevelsLowersEffectiveTriplets() {
  const auto modulePath = std::filesystem::path(OCL_PHOS_MODULE_DIR) / "pictx" / "levels@v1.phos";
  const auto compiled = ocl::phos::compileFile(modulePath);
  require(compiled.ok(), diagnosticsText(compiled));
  auto lowering = ocl::phos::lowerToColorProgram(
    compiled.module,
    { "apply_rgb", ocl::coloragent::ColorProgramDomain::resolvedEncodedRgb, {} }
  );
  require(lowering.ok(), diagnosticsText({ {}, lowering.diagnostics }));

  setParameter(lowering, "channel_input_offset_r", -0.02);
  setParameter(lowering, "channel_input_offset_g", -0.03);
  setParameter(lowering, "channel_input_offset_b", -0.01);
  setParameter(lowering, "channel_input_divisor_r", 0.90);
  setParameter(lowering, "channel_input_divisor_g", 0.91);
  setParameter(lowering, "channel_input_divisor_b", 0.89);
  setParameter(lowering, "channel_exponent_r", 1.0 / std::pow(2.0, 0.85));
  setParameter(lowering, "channel_exponent_g", 1.0 / std::pow(2.0, -0.65));
  setParameter(lowering, "channel_exponent_b", 1.0 / std::pow(2.0, 0.70));
  setParameter(lowering, "channel_output_scale_r", 1.0);
  setParameter(lowering, "channel_output_scale_g", 1.0);
  setParameter(lowering, "channel_output_scale_b", 1.0);
  setParameter(lowering, "channel_output_offset_r", 0.0);
  setParameter(lowering, "channel_output_offset_g", 0.0);
  setParameter(lowering, "channel_output_offset_b", 0.0);
  setParameter(lowering, "master_input_offset", -0.05);
  setParameter(lowering, "master_input_divisor", 0.83);
  setParameter(lowering, "master_exponent", 1.0 / std::pow(2.0, -0.70));
  setParameter(lowering, "master_output_scale", 0.94);
  setParameter(lowering, "master_output_offset", 0.02);

  const auto snapshot = ocl::coloragent::captureParameterSnapshot(lowering.program, lowering.parameters);
  const auto result = ocl::coloragent::executeColorProgramD50LinearXyz(
    lowering.program,
    snapshot,
    { 0.2, 0.7, 0.4 }
  );
  require(result.ok(), result.reason);

  const double redChannel = applyEffectiveLevelsChannel(
    0.2, -0.02, 0.90, 1.0 / std::pow(2.0, 0.85), 1.0, 0.0);
  const double greenChannel = applyEffectiveLevelsChannel(
    0.7, -0.03, 0.91, 1.0 / std::pow(2.0, -0.65), 1.0, 0.0);
  const double blueChannel = applyEffectiveLevelsChannel(
    0.4, -0.01, 0.89, 1.0 / std::pow(2.0, 0.70), 1.0, 0.0);
  closeWithin(result.value.x, applyEffectiveLevelsChannel(
    redChannel, -0.05, 0.83, 1.0 / std::pow(2.0, -0.70), 0.94, 0.02), 0.000000000001, "levels red");
  closeWithin(result.value.y, applyEffectiveLevelsChannel(
    greenChannel, -0.05, 0.83, 1.0 / std::pow(2.0, -0.70), 0.94, 0.02), 0.000000000001, "levels green");
  closeWithin(result.value.z, applyEffectiveLevelsChannel(
    blueChannel, -0.05, 0.83, 1.0 / std::pow(2.0, -0.70), 0.94, 0.02), 0.000000000001, "levels blue");
}

void testSaturationLowersPositivePathWithoutIntrinsic() {
  const auto modulePath = std::filesystem::path(OCL_PHOS_MODULE_DIR) / "pictx" / "saturation@v1.phos";
  const auto compiled = ocl::phos::compileFile(modulePath);
  require(compiled.ok(), diagnosticsText(compiled));
  auto lowering = ocl::phos::lowerToColorProgram(compiled.module, zeroSaturationContextOptions());
  require(lowering.ok(), diagnosticsText({ {}, lowering.diagnostics }));
  require(!lowering.program.operations.empty(), "saturation lowering should contain generic ColorProgram operations");

  const std::uint32_t amountIndex = findParameterIndex(lowering.program, "phos.parameter.amount");
  lowering.parameters.values[amountIndex] = 80.0;
  const auto snapshot = ocl::coloragent::captureParameterSnapshot(lowering.program, lowering.parameters);
  const auto result = ocl::coloragent::executeColorProgramD50LinearXyz(
    lowering.program,
    snapshot,
    { 0.2, 0.7, 0.4 }
  );
  require(result.ok(), result.reason);

  const double factor = 1.0 + (1.4500000476837158 - 1.0) * std::pow(0.8, 1.5);
  const double center = greenAxisGray(0.2, 0.7, 0.4);
  closeWithin(result.value.x, center + (0.2 - center) * factor, 0.000001, "positive saturation red");
  closeWithin(result.value.y, center + (0.7 - center) * factor, 0.000001, "positive saturation green");
  closeWithin(result.value.z, center + (0.4 - center) * factor, 0.000001, "positive saturation blue");
}

void testLinksSemanticProgramAndLowersWithInstanceQualifiedParameters() {
  const auto scale = compileSnippet(
    "module test.scale @ 1\n"
    "parameter amount: number { default: 2 }\n"
    "canonical fn apply_rgb(color: rgb) -> rgb { return color * rgb(amount, amount, amount) }\n"
  );
  const auto lift = compileSnippet(
    "module test.lift @ 1\n"
    "parameter offset: number { default: 0.1 }\n"
    "canonical fn apply_rgb(color: rgb) -> rgb { return color + rgb(offset, offset, offset) }\n"
  );
  require(scale.ok(), diagnosticsText(scale));
  require(lift.ok(), diagnosticsText(lift));

  auto linked = ocl::phos::linkProgram(
    {
      { "scale_a", scale.module },
      { "lift_b", lift.module }
    },
    { "working-context-test" }
  );
  require(linked.ok(), "linked program should validate");
  require(linked.program.identity.rfind("phl-", 0) == 0, "linked program missing identity");
  require(linked.program.workingContextIdentity == "working-context-test", "linked working context missing");
  require(linked.program.stages.size() == 2, "linked program should expose two semantic stages");
  require(linked.program.stages[0].methodIdentity.rfind("pht-", 0) == 0, "first stage method identity missing");
  require(linked.program.stages[1].methodIdentity.rfind("pht-", 0) == 0, "second stage method identity missing");
  require(linked.program.stages[0].methodIdentity != linked.program.stages[1].methodIdentity,
    "distinct linked methods should keep distinct method identities");
  require(linked.program.identityInput.find(linked.program.stages[0].methodIdentity) != std::string::npos,
    "linked identity should include first method identity");
  require(linked.program.identityInput.find(linked.program.stages[1].methodIdentity) != std::string::npos,
    "linked identity should include second method identity");
  require(linked.program.stages[0].moduleIdentity == scale.module.identity, "first stage module identity mismatch");
  require(linked.program.stages[1].moduleIdentity == lift.module.identity, "second stage module identity mismatch");

  auto lowering = ocl::phos::lowerToColorProgram(linked.program);
  require(lowering.ok(), diagnosticsText(lowering));
  require(lowering.program.identity.rfind("cpg-", 0) == 0, "linked lowering missing ColorProgram identity");
  const auto scaleAmount = findParameterIndex(
    lowering.program,
    "phos.instance.scale_a.parameter.amount"
  );
  const auto liftOffset = findParameterIndex(
    lowering.program,
    "phos.instance.lift_b.parameter.offset"
  );
  require(
    lowering.program.parameters[scaleAmount].bindingKind ==
      ocl::coloragent::ColorProgramParameterBindingKind::runtime,
    "linked Phos runtime parameter should be tagged as runtime"
  );
  require(
    lowering.program.parameters[liftOffset].bindingKind ==
      ocl::coloragent::ColorProgramParameterBindingKind::runtime,
    "linked Phos runtime parameter should keep runtime binding after instance qualification"
  );
  lowering.parameters.values[scaleAmount] = 3.0;
  lowering.parameters.values[liftOffset] = 0.25;
  const auto result = executeLowered(lowering, { 0.2, 0.3, 0.4 });
  require(result.ok(), result.reason);
  closeWithin(result.value.x, 0.85, 0.000000000001, "linked program red");
  closeWithin(result.value.y, 1.15, 0.000000000001, "linked program green");
  closeWithin(result.value.z, 1.45, 0.000000000001, "linked program blue");
}

void testLowerLinkedProgramToGenericColorComputation() {
  const auto scale = compileSnippet(
    "module test.generic_scale @ 1\n"
    "parameter amount: number { default: 2 }\n"
    "canonical fn apply_rgb(color: rgb) -> rgb { return color * rgb(amount, amount, amount) }\n"
  );
  const auto lift = compileSnippet(
    "module test.generic_lift @ 1\n"
    "parameter offset: number { default: 0.1 }\n"
    "canonical fn apply_rgb(color: rgb) -> rgb { return color + rgb(offset, offset, offset) }\n"
  );
  require(scale.ok(), diagnosticsText(scale));
  require(lift.ok(), diagnosticsText(lift));

  auto linked = ocl::phos::linkProgram(
    {
      { "first", scale.module },
      { "second", lift.module }
    },
    { "phc-test-generic-colour-computation" }
  );
  require(linked.ok(), diagnosticsText({ {}, linked.diagnostics }));
  const auto computation = ocl::phos::lowerLinkedProgramToColorComputation(linked.program);
  require(computation.ok(), phosColorComputationDiagnosticsText(computation));
  require(computation.computation.schema == "opencolorlab.phos.color-computation.v0",
    "generic Phos computation schema mismatch");
  require(computation.computation.identity.rfind("phc-", 0) == 0,
    "generic Phos computation identity prefix mismatch");
  require(computation.computation.linkedProgramIdentity == linked.program.identity,
    "generic computation should retain linked program identity");
  require(computation.computation.normalizedExecutableProgramIdentity.rfind("phe-", 0) == 0,
    "generic computation should retain normalized executable identity");
  require(computation.computation.workingContextIdentity == "phc-test-generic-colour-computation",
    "generic computation should retain working context identity");
  require(computation.computation.stages.size() == 2,
    "generic computation should expose method stages");
  require(computation.computation.stages[0].methodIdentity == linked.program.stages[0].methodIdentity,
    "generic computation should retain first method identity");
  require(computation.computation.stages[1].methodIdentity == linked.program.stages[1].methodIdentity,
    "generic computation should retain second method identity");
  require(computation.computation.moduleIdentities.size() == 2 &&
      computation.computation.moduleIdentities[0] == scale.module.identity &&
      computation.computation.moduleIdentities[1] == lift.module.identity,
    "generic computation should retain exact Phos module identities");
  auto lowered = ocl::phos::ColorProgramLoweringResult{
    computation.computation.program,
    computation.computation.parameters,
    computation.computation.debugMap,
    {}
  };
  const auto result = executeLowered(lowered, { 0.2, 0.3, 0.4 });
  require(result.ok(), result.reason);
  closeWithin(result.value.x, 0.5, 0.000000000001, "generic computation red");
  closeWithin(result.value.y, 0.7, 0.000000000001, "generic computation green");
  closeWithin(result.value.z, 0.9, 0.000000000001, "generic computation blue");
}

void testPictxPhosFixturesUseSameGenericColorComputationEntry() {
  struct Fixture {
    std::string instanceName;
    std::filesystem::path modulePath;
    std::vector<ocl::phos::ColorProgramLoweringOptions::ContextNumber> context;
    std::string expectedModuleName;
    std::string expectedParameterName;
  };

  const auto moduleRoot = std::filesystem::path(OCL_PHOS_MODULE_DIR) / "pictx";
  const std::array<Fixture, 2> fixtures{ {
    {
      "saturation_fixture",
      moduleRoot / "saturation@v1.phos",
      zeroSaturationContextOptions().contextNumbers,
      "ocl.pictx.saturation",
      "phos.instance.saturation_fixture.parameter.amount"
    },
    {
      "exposure_fixture",
      moduleRoot / "exposure@v1.phos",
      zeroExposureContextOptions().contextNumbers,
      "ocl.pictx.exposure",
      "phos.instance.exposure_fixture.parameter.exposure_ev"
    }
  } };

  std::vector<ocl::coloragent::CallableTargetArtifact> artifacts;
  for(const auto& fixture : fixtures) {
    const auto compiled = ocl::phos::compileFile(fixture.modulePath);
    require(compiled.ok(), diagnosticsText(compiled));
    require(compiled.module.name == fixture.expectedModuleName,
      "fixture module name mismatch");
    auto linked = ocl::phos::linkProgram(
      {
        {
          fixture.instanceName,
          compiled.module,
          "apply_rgb",
          ocl::coloragent::ColorProgramDomain::resolvedLinearRgb,
          fixture.context
        }
      },
      { "phc-test-" + fixture.instanceName }
    );
    require(linked.ok(), diagnosticsText({ {}, linked.diagnostics }));
    const auto computation = ocl::phos::lowerLinkedProgramToColorComputation(linked.program);
    require(computation.ok(), phosColorComputationDiagnosticsText(computation));
    require(computation.computation.stages.size() == 1,
      "single-fixture computation should expose one method stage");
    require(computation.computation.stages.front().moduleIdentity == compiled.module.identity,
      "single-fixture computation should retain exact module identity");
    require(findParameterIndex(computation.computation.program, fixture.expectedParameterName) <
        computation.computation.program.parameters.size(),
      "single-fixture computation should expose instance-qualified runtime parameter");

    auto lowered = ocl::phos::ColorProgramLoweringResult{
      computation.computation.program,
      computation.computation.parameters,
      computation.computation.debugMap,
      {}
    };
    const auto scalarResult = executeLowered(lowered, { 0.2, 0.3, 0.4 });
    require(scalarResult.ok(), scalarResult.reason);

    const auto target = ocl::coloragent::defaultMetalCallableColorFragmentTargetContract();
    const auto artifact = ocl::phos::compileColorComputationCallableArtifact(
      computation.computation,
      target
    );
    require(artifact.ok(), callableTargetArtifactDiagnosticsText(artifact));
    require(artifact.artifact.identity.rfind("cfa-", 0) == 0,
      "single-fixture target artifact should have a ColorAgent artifact identity");
    require(artifact.artifact.sourceComputationIdentity == computation.computation.identity,
      "target artifact should retain computation identity");
    require(artifact.artifact.targetContractIdentity == artifact.artifact.fragment.targetContractIdentity,
      "target artifact should retain callable target contract identity");
    require(!artifact.artifact.fragment.baseColorProgramIdentity.empty() &&
        !artifact.artifact.fragment.physicalColorProgramIdentity.empty(),
      "callable fragment should report finalized authored and physical ColorProgram identities");
    require(artifact.artifact.fragment.source.find("thread_position_in_grid") == std::string::npos &&
        artifact.artifact.fragment.source.find("[[buffer(") == std::string::npos,
      "callable fragment should not own PRISM/Metal binding or dispatch policy");
    require(artifact.artifact.fragment.parameterBlock.names.size() ==
        computation.computation.program.parameters.size(),
      "callable parameter descriptor should match ColorProgram parameter count");
    require(artifact.artifact.fragment.parameterBlock.byteOffsets.size() ==
        artifact.artifact.fragment.parameterBlock.names.size(),
      "callable parameter descriptor should expose one byte offset per parameter");
    for(std::size_t index = 0; index < computation.computation.program.parameters.size(); ++index) {
      require(artifact.artifact.fragment.parameterBlock.names[index] ==
          computation.computation.program.parameters[index].name,
        "callable parameter names should retain ColorProgram order");
      require(artifact.artifact.fragment.parameterBlock.byteOffsets[index] == index * sizeof(float),
        "callable parameter byte offsets should be deterministic");
    }

    auto changedParameters = computation.computation;
    for(double& value : changedParameters.parameters.values) {
      value += 0.125;
    }
    const auto repeatedArtifact = ocl::phos::compileColorComputationCallableArtifact(
      changedParameters,
      target
    );
    require(repeatedArtifact.ok(), callableTargetArtifactDiagnosticsText(repeatedArtifact));
    require(repeatedArtifact.artifact.fragment.sourceIdentity ==
        artifact.artifact.fragment.sourceIdentity,
      "runtime parameter value changes must not regenerate target source");
    require(repeatedArtifact.artifact.fragment.parameterBlock.identity ==
        artifact.artifact.fragment.parameterBlock.identity,
      "runtime parameter value changes must not change parameter layout identity");

    auto alternateTarget = target;
    alternateTarget.compilationOptionsIdentity = "cco-test-alternate-v0";
    const auto alternateArtifact = ocl::phos::compileColorComputationCallableArtifact(
      computation.computation,
      alternateTarget
    );
    require(alternateArtifact.ok(), callableTargetArtifactDiagnosticsText(alternateArtifact));
    require(alternateArtifact.artifact.fragment.targetContractIdentity !=
        artifact.artifact.fragment.targetContractIdentity,
      "target contract changes should change target contract identity");
    require(alternateArtifact.artifact.fragment.sourceIdentity !=
        artifact.artifact.fragment.sourceIdentity,
      "target contract changes should regenerate target source identity");
    artifacts.push_back(artifact.artifact);
  }
  require(artifacts.size() == 2, "two unrelated fixtures should produce target artifacts");
  require(artifacts[0].fragment.sourceIdentity != artifacts[1].fragment.sourceIdentity,
    "different Phos topology should generate a distinct target source identity");
}

void testRejectsDuplicateLinkedInstances() {
  const auto module = compileSnippet(
    "module test.identity @ 1\n"
    "canonical fn apply_rgb(color: rgb) -> rgb { return color }\n"
  );
  require(module.ok(), diagnosticsText(module));
  const auto linked = ocl::phos::linkProgram({
    { "same", module.module },
    { "same", module.module }
  }, { "working-context-test" });
  require(!linked.ok(), "duplicate linked instances should fail");
  require(std::any_of(linked.diagnostics.begin(), linked.diagnostics.end(), [](const auto& diagnostic) {
    return diagnostic.code == "phos.link.instance";
  }), "duplicate linked instance diagnostic missing");
}

void testLinkedProgramSeparatesContextSnapshotFromTopologyIdentity() {
  const auto module = compileSnippet(
    "module test.contextlink @ 1\n"
    "struct stats { value: number }\n"
    "context source_context: stats\n"
    "canonical fn apply_rgb(color: rgb) -> rgb { return color + rgb(source_context.value, 0, 0) }\n"
  );
  require(module.ok(), diagnosticsText(module));

  auto missing = ocl::phos::linkProgram({ { "ctx", module.module } }, { "working-context-test" });
  require(!missing.ok(), "missing linked context binding should fail");
  require(std::any_of(missing.diagnostics.begin(), missing.diagnostics.end(), [](const auto& diagnostic) {
    return diagnostic.code == "phos.link.context-binding";
  }), "missing linked context diagnostic absent");

  auto first = ocl::phos::linkProgram({
    { "ctx", module.module, "apply_rgb", ocl::coloragent::ColorProgramDomain::resolvedLinearRgb,
      { { "source_context", "value", 1.0 } } }
  }, { "working-context-test" });
  auto second = ocl::phos::linkProgram({
    { "ctx", module.module, "apply_rgb", ocl::coloragent::ColorProgramDomain::resolvedLinearRgb,
      { { "source_context", "value", 2.0 } } }
  }, { "working-context-test" });
  require(first.ok(), "first linked context program should validate");
  require(second.ok(), "second linked context program should validate");
  require(first.program.identity == second.program.identity, "linked identity should exclude context values");
  require(first.program.contextSnapshotIdentity.rfind("phx-", 0) == 0, "first context snapshot identity missing");
  require(second.program.contextSnapshotIdentity.rfind("phx-", 0) == 0, "second context snapshot identity missing");
  require(
    first.program.contextSnapshotIdentity != second.program.contextSnapshotIdentity,
    "context snapshot identity should include context values"
  );
  auto firstLowering = ocl::phos::lowerToColorProgram(first.program);
  auto secondLowering = ocl::phos::lowerToColorProgram(second.program);
  require(firstLowering.ok(), diagnosticsText(firstLowering));
  require(secondLowering.ok(), diagnosticsText(secondLowering));
  const auto contextValue = findParameterIndex(
    firstLowering.program,
    "phos.instance.ctx.context.source_context.value.offset.r"
  );
  require(
    firstLowering.program.parameters[contextValue].bindingKind ==
      ocl::coloragent::ColorProgramParameterBindingKind::context,
    "linked Phos context field should be tagged as context-bound"
  );
  require(
    firstLowering.program.identity == secondLowering.program.identity,
    "lowered ColorProgram identity should exclude context snapshot"
  );
  auto mismatchedSnapshot = ocl::phos::linkProgram({
    { "ctx", module.module, "apply_rgb", ocl::coloragent::ColorProgramDomain::resolvedLinearRgb,
      { { "source_context", "value", 1.0 } } }
  }, { "working-context-test", second.program.contextSnapshotIdentity });
  require(!mismatchedSnapshot.ok(), "mismatched linked context snapshot identity should fail");
  require(std::any_of(mismatchedSnapshot.diagnostics.begin(), mismatchedSnapshot.diagnostics.end(), [](const auto& diagnostic) {
    return diagnostic.code == "phos.link.context-snapshot-identity";
  }), "mismatched linked context snapshot diagnostic absent");
}

void testLinkedProgramRequiresWorkingContext() {
  const auto module = compileSnippet(
    "module test.working @ 1\n"
    "canonical fn apply_rgb(color: rgb) -> rgb { return color }\n"
  );
  require(module.ok(), diagnosticsText(module));
  const auto linked = ocl::phos::linkProgram({ { "identity", module.module } });
  require(!linked.ok(), "linked program should require working context");
  require(std::any_of(linked.diagnostics.begin(), linked.diagnostics.end(), [](const auto& diagnostic) {
    return diagnostic.code == "phos.link.working-context";
  }), "working context diagnostic missing");
}

void testLinksAndLowersXyzProgram() {
  const auto module = compileSnippet(
    "module test.link_xyz @ 1\n"
    "canonical fn apply_xyz(color: xyz) -> xyz { return xyz(color.x, color.y + 0.1, color.z) }\n"
  );
  require(module.ok(), diagnosticsText(module));
  const auto linked = ocl::phos::linkProgram(
    {
      {
        "xyz_identity",
        module.module,
        "apply_xyz",
        ocl::coloragent::ColorProgramDomain::d50LinearXyz,
        {}
      }
    },
    { "working-context-test" }
  );
  require(linked.ok(), diagnosticsText({ {}, linked.diagnostics }));
  require(linked.program.stages[0].inputType.spelling == "xyz", "linked stage should preserve XYZ input type");
  require(linked.program.stages[0].outputType.spelling == "xyz", "linked stage should preserve XYZ output type");

  const auto executable = ocl::phos::normalizeExecutableProgram(linked.program);
  require(executable.ok(), diagnosticsText({ {}, executable.diagnostics }));
  require(executable.program.stages[0].domain == ocl::coloragent::ColorProgramDomain::d50LinearXyz,
    "normalized XYZ stage should preserve D50 XYZ domain");

  const auto lowering = ocl::phos::lowerToColorProgram(linked.program);
  require(lowering.ok(), diagnosticsText(lowering));
  const auto result = executeLowered(lowering, { 0.2, 0.3, 0.4 });
  require(result.ok(), result.reason);
  closeWithin(result.value.x, 0.2, 0.000000000001, "linked XYZ x");
  closeWithin(result.value.y, 0.4, 0.000000000001, "linked XYZ y");
  closeWithin(result.value.z, 0.4, 0.000000000001, "linked XYZ z");
}

void testRejectsMixedRgbXyzLinkedLoweringWithoutTransitions() {
  const auto rgbModule = compileSnippet(
    "module test.link_rgb @ 1\n"
    "canonical fn apply_rgb(color: rgb) -> rgb { return color }\n"
  );
  require(rgbModule.ok(), diagnosticsText(rgbModule));
  const auto xyzModule = compileSnippet(
    "module test.link_xyz @ 1\n"
    "canonical fn apply_xyz(color: xyz) -> xyz { return color }\n"
  );
  require(xyzModule.ok(), diagnosticsText(xyzModule));

  const auto linked = ocl::phos::linkProgram(
    {
      {
        "rgb_stage",
        rgbModule.module,
        "apply_rgb",
        ocl::coloragent::ColorProgramDomain::resolvedLinearRgb,
        {}
      },
      {
        "xyz_stage",
        xyzModule.module,
        "apply_xyz",
        ocl::coloragent::ColorProgramDomain::d50LinearXyz,
        {}
      }
    },
    { "working-context-test" }
  );
  require(linked.ok(), diagnosticsText({ {}, linked.diagnostics }));
  const auto lowering = ocl::phos::lowerToColorProgram(linked.program);
  require(!lowering.ok(), "plain linked lowerer should reject mixed RGB/XYZ domains without planner transitions");
  require(hasDiagnostic(lowering, "phos.lower.linked-domain"), diagnosticsText(lowering));
}

void testNormalizesExecutableProgramScaffold() {
  const auto module = compileSnippet(
    "module test.executable @ 1\n"
    "canonical fn apply_rgb(color: rgb) -> rgb { return color }\n"
  );
  require(module.ok(), diagnosticsText(module));
  const auto linked = ocl::phos::linkProgram({ { "identity", module.module } }, { "working-context-test" });
  require(linked.ok(), diagnosticsText({ {}, linked.diagnostics }));
  const auto executable = ocl::phos::normalizeExecutableProgram(linked.program);
  require(executable.ok(), diagnosticsText({ {}, executable.diagnostics }));
  require(executable.program.identity.rfind("phe-", 0) == 0, "executable program identity missing");
  require(executable.program.linkedProgramIdentity == linked.program.identity, "executable linked identity mismatch");
  require(executable.program.workingContextIdentity == "working-context-test", "executable working context mismatch");
  require(executable.program.stages.size() == 1, "executable program should preserve stages");
  require(executable.program.stages[0].methodIdentity == linked.program.stages[0].methodIdentity,
    "executable program should preserve method identity");
}

void testPrismGaussianBlurContractCompiles() {
  const auto modulePath =
    std::filesystem::path(OCL_PHOS_MODULE_DIR).parent_path() / "prism" / "gaussian_blur@v0.phos";
  const auto result = ocl::phos::compilePrismFile(modulePath);
  require(result.ok(), prismDiagnosticsText(result));
  require(result.module.name == "ocl.prism.gaussian_blur", "unexpected PRISM module name");
  require(result.module.version == 0, "unexpected PRISM module version");
  require(result.module.instrumentName == "gaussianBlur", "unexpected PRISM instrument");
  require(result.module.identity.rfind("ppm-", 0) == 0, "missing PRISM module identity prefix");
  require(result.module.sourceIdentity.rfind("phs-", 0) == 0, "missing PRISM source identity prefix");
  require(result.module.constants.size() == 2, "gaussian blur should expose two topology constants");
  require(result.module.parameters.size() == 1, "gaussian blur should expose one live parameter");
  require(result.module.parameters[0].name == "sigma", "gaussian blur parameter should be sigma");
  require(result.module.parameters[0].type.spelling == "f32", "sigma should be f32");
  require(result.module.parameters[0].canonicalDefault == "12", "sigma default mismatch");
  require(result.module.parameters[0].canonicalMin == "0.1", "sigma minimum mismatch");
  require(result.module.parameters[0].canonicalMax == "64", "sigma maximum mismatch");
  require(result.module.ports.size() == 2, "gaussian blur should expose input and output ports");
  require(result.module.ports[0].name == "input", "first port should be input");
  require(result.module.ports[0].type.spelling == "image<rgb<f32>>", "input port type mismatch");
  require(result.module.ports[0].transfer == "linear", "input transfer mismatch");
  require(result.module.ports[0].range == "extended", "input range mismatch");
  require(result.module.temporaries.size() == 1, "gaussian blur should allocate one temporary image");
  require(result.module.temporaries[0].name == "hblurred", "temporary name mismatch");
  require(result.module.passes.size() == 2, "gaussian blur should lower to two passes");
  require(result.module.passes[0].name == "horizontal", "first pass should be horizontal");
  require(result.module.passes[0].kind == "separable_stencil", "horizontal pass kind mismatch");
  require(result.module.passes[0].axis == "x", "horizontal pass axis mismatch");
  require(result.module.passes[0].input == "input", "horizontal input mismatch");
  require(result.module.passes[0].output == "hblurred", "horizontal output mismatch");
  require(result.module.passes[0].stencilFunction == "gaussian_1d", "horizontal stencil mismatch");
  require(result.module.passes[0].radius == "max_radius", "horizontal radius should be topology constant");
  require(result.module.passes[0].border == "clamp_to_edge", "horizontal border mismatch");
  require(result.module.passes[0].readExtent == "x[-max_radius..max_radius],y[0..0]",
    "horizontal read extent mismatch");
  require(result.module.passes[0].threadgroup == "line_tile_x", "horizontal threadgroup mismatch");
  require(result.module.passes[0].localCache == "input+halo_x(max_radius)", "horizontal local cache mismatch");
  require(result.module.passes[1].name == "vertical", "second pass should be vertical");
  require(result.module.passes[1].axis == "y", "vertical pass axis mismatch");
  require(result.module.passes[1].input == "hblurred", "vertical input mismatch");
  require(result.module.passes[1].output == "output", "vertical output mismatch");
  require(result.module.passes[1].stencilFunction == "gaussian_1d", "vertical stencil mismatch");
  require(result.module.passes[1].readExtent == "x[0..0],y[-max_radius..max_radius]",
    "vertical read extent mismatch");
  require(result.module.passes[1].threadgroup == "line_tile_y", "vertical threadgroup mismatch");
  require(result.module.passes[1].localCache == "hblurred+halo_y(max_radius)", "vertical local cache mismatch");
  require(result.module.stencils.size() == 1, "gaussian blur should expose one stencil");
  require(result.module.stencils[0].name == "gaussian_1d", "stencil name mismatch");
  require(result.module.stencils[0].sourceParameter == "source", "stencil source parameter mismatch");
  require(result.module.stencils[0].sourceType.spelling == "image<rgb<f32>>", "stencil source type mismatch");
  require(result.module.stencils[0].coordParameter == "coord", "stencil coord parameter mismatch");
  require(result.module.stencils[0].coordType.spelling == "pixel_coord", "stencil coord type mismatch");
  require(result.module.stencils[0].axisParameter == "axis", "stencil axis parameter mismatch");
  require(result.module.stencils[0].axisType.spelling == "axis2", "stencil axis type mismatch");
  require(result.module.stencils[0].returnType.spelling == "rgb<f32>", "stencil return type mismatch");
  require(result.module.stencils[0].offsetVariable == "offset", "stencil offset variable mismatch");
  require(result.module.stencils[0].radiusConstant == "max_radius", "stencil radius mismatch");
  require(result.module.stencils[0].weightFunction == "gaussian_weight", "stencil weight function mismatch");
  require(result.module.stencils[0].weightParameter == "sigma", "stencil weight parameter mismatch");
  require(result.module.stencils[0].readsSource, "stencil should read source");
  require(result.module.stencils[0].normalizes, "stencil should normalize weights");
  require(result.module.helperFunctions.size() == 1, "gaussian blur should expose one helper function");
  require(result.module.helperFunctions[0].name == "gaussian_weight", "helper function name mismatch");
  require(result.module.helperFunctions[0].kind == "gaussian_exp_squared", "helper function kind mismatch");
  require(result.module.helperFunctions[0].offsetParameter == "offset", "helper offset parameter mismatch");
  require(result.module.helperFunctions[0].offsetType.spelling == "i32", "helper offset type mismatch");
  require(result.module.helperFunctions[0].sigmaParameter == "sigma_value", "helper sigma parameter mismatch");
  require(result.module.helperFunctions[0].sigmaType.spelling == "f32", "helper sigma type mismatch");
  require(result.module.helperFunctions[0].returnType.spelling == "f32", "helper return type mismatch");
  require(result.module.helperFunctions[0].epsilonConstant == "epsilon", "helper epsilon constant name mismatch");
  require(result.module.entries.size() == 2, "gaussian blur should expose one entry per pass");
  require(result.module.entries[0].name == "horizontal", "horizontal entry mismatch");
  require(result.module.entries[0].stencilFunction == "gaussian_1d", "horizontal entry stencil mismatch");
  require(result.module.entries[0].inputResource == "input", "horizontal entry input mismatch");
  require(result.module.entries[0].axisSymbol == "axis_x", "horizontal entry axis mismatch");
  require(result.module.entries[1].name == "vertical", "vertical entry mismatch");
  require(result.module.entries[1].stencilFunction == "gaussian_1d", "vertical entry stencil mismatch");
  require(result.module.entries[1].inputResource == "hblurred", "vertical entry input mismatch");
  require(result.module.entries[1].axisSymbol == "axis_y", "vertical entry axis mismatch");

  const auto spatial = ocl::phos::lowerPrismToSpatialProgram(result.module);
  require(spatial.ok(), diagnosticsOnlyText(spatial.diagnostics));
  require(spatial.program.identity.rfind("psp-", 0) == 0, "spatial program identity missing");
  require(spatial.program.identityInput.find("deterministic-cbor:opencolorlab.phos.prism-spatial-program.v0") == 0,
    "spatial program identity should report deterministic CBOR preimage");
  require(spatial.program.parameterSnapshotIdentity.rfind("pps-", 0) == 0,
    "PRISM parameter snapshot identity missing");
  require(spatial.program.moduleIdentity == result.module.identity, "spatial program module identity mismatch");
  require(spatial.program.sourceIdentity == result.module.sourceIdentity, "spatial program source identity mismatch");
  require(spatial.program.moduleName == "ocl.prism.gaussian_blur", "spatial program module name mismatch");
  require(spatial.program.instrumentName == "gaussianBlur", "spatial program instrument mismatch");
  require(spatial.program.resources.size() == 3, "spatial program should expose input, output and temporary resources");
  require(spatial.program.resources[0].kind == ocl::phos::PrismProgramResourceKind::input,
    "first spatial resource should be input");
  require(spatial.program.resources[1].kind == ocl::phos::PrismProgramResourceKind::output,
    "second spatial resource should be output");
  require(spatial.program.resources[2].kind == ocl::phos::PrismProgramResourceKind::temporary,
    "third spatial resource should be temporary");
  require(spatial.program.topologyConstants.size() == 2, "spatial program constants mismatch");
  require(spatial.program.parameters.size() == 1, "spatial program parameter layout mismatch");
  require(spatial.program.parameters[0].name == "sigma", "spatial program parameter mismatch");
  require(spatial.program.stencils.size() == 1, "spatial program stencil count mismatch");
  require(spatial.program.stencils[0].name == "gaussian_1d", "spatial program stencil mismatch");
  require(spatial.program.stencils[0].radiusConstant == "max_radius", "spatial program stencil radius mismatch");
  require(spatial.program.stencils[0].normalizes, "spatial program stencil normalizer mismatch");
  require(spatial.program.stencils[0].weightParameter == "sigma", "spatial program stencil parameter mismatch");
  require(spatial.program.helperFunctions.size() == 1, "spatial program helper count mismatch");
  require(spatial.program.helperFunctions[0].name == "gaussian_weight", "spatial helper name mismatch");
  require(spatial.program.helperFunctions[0].epsilonConstant == "0.000001", "spatial helper epsilon value mismatch");
  require(spatial.program.passes.size() == 2, "spatial program pass count mismatch");
  require(spatial.program.passes[0].index == 0, "horizontal pass index mismatch");
  require(spatial.program.passes[0].entry == "horizontal", "horizontal pass entry mismatch");
  require(spatial.program.passes[0].inputResource == "input", "horizontal pass input resource mismatch");
  require(spatial.program.passes[0].outputResource == "hblurred", "horizontal pass output resource mismatch");
  require(spatial.program.passes[0].stencilFunction == "gaussian_1d", "horizontal pass stencil mismatch");
  require(spatial.program.passes[0].radiusConstant == "max_radius", "horizontal pass radius mismatch");
  require(spatial.program.passes[1].index == 1, "vertical pass index mismatch");
  require(spatial.program.passes[1].entry == "vertical", "vertical pass entry mismatch");
  require(spatial.program.passes[1].inputResource == "hblurred", "vertical pass input resource mismatch");
  require(spatial.program.passes[1].outputResource == "output", "vertical pass output resource mismatch");
  require(spatial.program.passes[1].stencilFunction == "gaussian_1d", "vertical pass stencil mismatch");

  const auto executable = ocl::phos::preparePrismSpatialExecutablePlan(spatial.program);
  require(executable.ok(), diagnosticsOnlyText(executable.diagnostics));
  require(executable.plan.identity.rfind("psx-", 0) == 0, "spatial executable plan identity missing");
  require(
    executable.plan.identityInput.find("deterministic-cbor:opencolorlab.phos.prism-spatial-executable-plan.v0") == 0,
    "spatial executable identity should report deterministic CBOR preimage"
  );
  require(executable.plan.spatialProgramIdentity == spatial.program.identity, "executable spatial identity mismatch");
  require(
    executable.plan.parameterSnapshotIdentity == spatial.program.parameterSnapshotIdentity,
    "executable parameter snapshot mismatch"
  );
  require(executable.plan.parameters.size() == 1, "executable parameter layout count mismatch");
  require(executable.plan.parameters[0].name == "sigma", "executable parameter layout mismatch");
  require(executable.plan.resources.size() == 3, "executable resource slot count mismatch");
  require(executable.plan.resources[0].slot == 0, "input resource slot mismatch");
  require(executable.plan.resources[0].name == "input", "input resource name mismatch");
  require(executable.plan.resources[1].slot == 1, "output resource slot mismatch");
  require(executable.plan.resources[1].name == "output", "output resource name mismatch");
  require(executable.plan.resources[2].slot == 2, "temporary resource slot mismatch");
  require(executable.plan.resources[2].name == "hblurred", "temporary resource name mismatch");
  require(executable.plan.stencils.size() == 1, "executable stencil count mismatch");
  require(executable.plan.stencils[0].name == "gaussian_1d", "executable stencil mismatch");
  require(executable.plan.stencils[0].weightFunction == "gaussian_weight", "executable stencil weight mismatch");
  require(executable.plan.stencils[0].readsSource, "executable stencil source-read mismatch");
  require(executable.plan.helperFunctions.size() == 1, "executable helper count mismatch");
  require(executable.plan.helperFunctions[0].kind == "gaussian_exp_squared", "executable helper kind mismatch");
  require(executable.plan.helperFunctions[0].epsilonConstant == "0.000001", "executable helper epsilon mismatch");
  require(executable.plan.passBindings.size() == 2, "executable pass binding count mismatch");
  require(executable.plan.passBindings[0].passIndex == 0, "horizontal binding pass index mismatch");
  require(executable.plan.passBindings[0].stencilFunction == "gaussian_1d", "horizontal binding stencil mismatch");
  require(executable.plan.passBindings[0].helperFunction == "gaussian_weight", "horizontal binding helper mismatch");
  require(executable.plan.passBindings[0].weightParameter == "sigma", "horizontal binding parameter mismatch");
  require(executable.plan.passBindings[0].weightParameterSlot == 0, "horizontal binding parameter slot mismatch");
  require(executable.plan.passBindings[0].inputSlot == 0, "horizontal binding input slot mismatch");
  require(executable.plan.passBindings[0].outputSlot == 2, "horizontal binding output slot mismatch");
  require(executable.plan.passBindings[0].radius == 64, "horizontal binding radius mismatch");
  require(executable.plan.passBindings[1].passIndex == 1, "vertical binding pass index mismatch");
  require(executable.plan.passBindings[1].inputSlot == 2, "vertical binding input slot mismatch");
  require(executable.plan.passBindings[1].outputSlot == 1, "vertical binding output slot mismatch");
  require(executable.plan.passes.size() == 2, "executable pass count mismatch");
  require(executable.plan.passes[0].inputSlot == 0, "horizontal input slot mismatch");
  require(executable.plan.passes[0].outputSlot == 2, "horizontal output slot mismatch");
  require(executable.plan.passes[0].stencilFunction == "gaussian_1d", "horizontal executable stencil mismatch");
  require(executable.plan.passes[0].radius == 64, "horizontal radius mismatch");
  require(executable.plan.passes[0].haloLeft == 64, "horizontal left halo mismatch");
  require(executable.plan.passes[0].haloRight == 64, "horizontal right halo mismatch");
  require(executable.plan.passes[0].haloTop == 0, "horizontal top halo mismatch");
  require(executable.plan.passes[0].haloBottom == 0, "horizontal bottom halo mismatch");
  require(executable.plan.passes[1].inputSlot == 2, "vertical input slot mismatch");
  require(executable.plan.passes[1].outputSlot == 1, "vertical output slot mismatch");
  require(executable.plan.passes[1].stencilFunction == "gaussian_1d", "vertical executable stencil mismatch");
  require(executable.plan.passes[1].radius == 64, "vertical radius mismatch");
  require(executable.plan.passes[1].haloLeft == 0, "vertical left halo mismatch");
  require(executable.plan.passes[1].haloRight == 0, "vertical right halo mismatch");
  require(executable.plan.passes[1].haloTop == 64, "vertical top halo mismatch");
  require(executable.plan.passes[1].haloBottom == 64, "vertical bottom halo mismatch");

  auto badScheduleProgram = spatial.program;
  badScheduleProgram.passes[0].threadgroup = "line_tile_y";
  const auto badSchedule = ocl::phos::preparePrismSpatialExecutablePlan(badScheduleProgram);
  require(!badSchedule.ok(), "invalid PRISM executable schedule should be rejected");
  require(
    std::any_of(
      badSchedule.diagnostics.begin(),
      badSchedule.diagnostics.end(),
      [](const auto& diagnostic) { return diagnostic.code == "phos.prism.executable.threadgroup"; }
    ),
    diagnosticsOnlyText(badSchedule.diagnostics)
  );

  const auto metal = ocl::phos::generatePrismSpatialMetalSource(executable.plan);
  require(metal.ok(), diagnosticsOnlyText(metal.diagnostics));
  require(metal.program.identity.rfind("pmg-", 0) == 0, "PRISM Metal program identity missing");
  require(metal.program.sourceIdentity.rfind("pms-", 0) == 0, "PRISM Metal source identity missing");
  require(metal.program.executablePlanIdentity == executable.plan.identity, "PRISM Metal executable plan mismatch");
  require(metal.program.targetContractIdentity.rfind("pmt-", 0) == 0, "PRISM Metal target contract identity missing");
  require(metal.program.functions.size() == 2, "PRISM Metal should emit one kernel per pass");
  require(
    metal.program.functions[0].functionName == "phos_prism_horizontal_pass_0",
    "PRISM Metal horizontal function name mismatch"
  );
  require(
    metal.program.functions[1].functionName == "phos_prism_vertical_pass_1",
    "PRISM Metal vertical function name mismatch"
  );
  require(
    metal.program.source.find("kernel void phos_prism_horizontal_pass_0") != std::string::npos,
    "PRISM Metal source missing horizontal kernel"
  );
  require(
    metal.program.source.find("kernel void phos_prism_vertical_pass_1") != std::string::npos,
    "PRISM Metal source missing vertical kernel"
  );
  require(
    metal.program.source.find("static float prism_helper_gaussian_weight") != std::string::npos,
    "PRISM Metal source should emit parsed helper function"
  );
  require(
    metal.program.source.find("float prism_weight_parameter = parameters[0];") != std::string::npos,
    "PRISM Metal source should bind stencil weight parameter from slot 0"
  );
  require(
    metal.program.source.find("prism_helper_gaussian_weight(offset, prism_weight_parameter)") != std::string::npos,
    "PRISM Metal source should call parsed helper function"
  );
  require(
    metal.program.usesThreadgroupLocalCache,
    "PRISM Metal source should report threadgroup local cache use"
  );
  require(
    metal.program.source.find("threadgroup float4 prism_cache") != std::string::npos,
    "PRISM Metal horizontal source should allocate threadgroup cache"
  );
  require(
    metal.program.source.find("constexpr uint prism_tile_width = 16;") != std::string::npos,
    "PRISM Metal horizontal source should record planned tile width"
  );
  require(
    metal.program.source.find("constexpr uint prism_tile_height = 8;") != std::string::npos,
    "PRISM Metal horizontal source should record planned tile height"
  );
  require(
    metal.program.source.find("prism_cache[tid.y * prism_cache_width + cache_x] = resource0") != std::string::npos,
    "PRISM Metal horizontal source should fill cache from input resource slot"
  );
  require(
    metal.program.source.find("weighted += sample.xyz * weight;") != std::string::npos,
    "PRISM Metal source should accumulate sampled values"
  );
  require(
    metal.program.source.find("constexpr uint prism_cache_height = prism_tile_height + prism_radius * 2;") !=
      std::string::npos,
    "PRISM Metal vertical source should include vertical halo cache height"
  );
  require(
    metal.program.source.find("for (uint cache_y = tid.y; cache_y < prism_cache_height; cache_y += prism_tile_height)") !=
      std::string::npos,
    "PRISM Metal vertical source should fill cache rows cooperatively"
  );
  require(
    metal.program.source.find("prism_cache[cache_y * prism_cache_width + tid.x] = resource2") !=
      std::string::npos,
    "PRISM Metal vertical source should fill cache from temporary resource slot"
  );
  require(
    metal.program.source.find("threadgroup_barrier(mem_flags::mem_threadgroup)") != std::string::npos,
    "PRISM Metal source should synchronize cache before sampling"
  );
  require(
    metal.program.source.find("if (gid.x >= rect_width || gid.y >= rect_height)") != std::string::npos,
    "PRISM Metal source should guard dispatch-rect writes after cache loading"
  );
  require(
    metal.program.source.find("uint pixel_x = rect_x + gid.x") != std::string::npos,
    "PRISM Metal source should offset pixel coordinates by the dispatch rect"
  );
  require(
    metal.program.source.find("float4 sample = prism_cache") != std::string::npos,
    "PRISM Metal source should read from threadgroup cache"
  );
  auto tighterTarget = ocl::phos::defaultPrismSpatialMetalTargetContract();
  tighterTarget.maxThreadgroupLocalMemoryBytes = 16384;
  tighterTarget = ocl::phos::identifyPrismSpatialMetalTargetContract(std::move(tighterTarget));
  const auto tighterMetal = ocl::phos::generatePrismSpatialMetalSource(executable.plan, tighterTarget);
  require(tighterMetal.ok(), diagnosticsOnlyText(tighterMetal.diagnostics));
  require(tighterMetal.program.targetContractIdentity == tighterTarget.identity, "PRISM tighter target identity mismatch");
  require(tighterMetal.program.identity != metal.program.identity, "PRISM target contract should affect generated program identity");
  require(
    tighterMetal.program.source.find("constexpr uint prism_tile_height = 4;") != std::string::npos,
    "PRISM tighter target should retile horizontal cache"
  );
  require(
    tighterMetal.program.source.find("constexpr uint prism_tile_width = 4;") != std::string::npos,
    "PRISM tighter target should retile vertical cache"
  );
  require(tighterMetal.program.functions[0].threadgroupHeight == 4, "PRISM tighter target function height mismatch");
  require(
    tighterMetal.program.functions[0].threadgroupLocalMemoryBytes == 9216,
    "PRISM tighter target local memory mismatch"
  );
  require(tighterMetal.program.functions[1].threadgroupWidth == 4, "PRISM tighter target vertical width mismatch");
  require(
    tighterMetal.program.functions[1].threadgroupLocalMemoryBytes == 9216,
    "PRISM tighter target vertical local memory mismatch"
  );
  auto impossibleTarget = ocl::phos::defaultPrismSpatialMetalTargetContract();
  impossibleTarget.maxThreadgroupLocalMemoryBytes = 0;
  impossibleTarget = ocl::phos::identifyPrismSpatialMetalTargetContract(std::move(impossibleTarget));
  const auto impossibleMetal = ocl::phos::generatePrismSpatialMetalSource(executable.plan, impossibleTarget);
  require(!impossibleMetal.ok(), "PRISM Metal generation should reject zero local-memory target");
  require(
    std::any_of(
      impossibleMetal.diagnostics.begin(),
      impossibleMetal.diagnostics.end(),
      [](const auto& diagnostic) { return diagnostic.code == "phos.prism.metal.threadgroup-local-memory"; }
    ),
    diagnosticsOnlyText(impossibleMetal.diagnostics)
  );
  require(
    metal.program.source.find("resource2[pixel_index]") != std::string::npos,
    "PRISM Metal source should write horizontal temporary slot"
  );
  require(
    metal.program.source.find("resource1[pixel_index]") != std::string::npos,
    "PRISM Metal source should write vertical output slot"
  );

  const auto package = ocl::phos::packagePrismSpatialMetalSource(executable.plan, metal.program);
  require(package.identity.rfind("pmp-", 0) == 0, "PRISM Metal package identity missing");
  require(package.executablePlanIdentity == executable.plan.identity, "PRISM Metal package executable mismatch");
  require(package.targetContractIdentity == metal.program.targetContractIdentity, "PRISM Metal package target contract mismatch");
  require(package.generatedProgramIdentity == metal.program.identity, "PRISM Metal package generated program mismatch");
  require(package.sourceIdentity == metal.program.sourceIdentity, "PRISM Metal package source identity mismatch");
  require(package.sourceBytes.size() == metal.program.source.size(), "PRISM Metal package source byte count mismatch");
  require(package.resources.size() == 3, "PRISM Metal package resource records mismatch");
  require(package.resources[0].slot == 0, "PRISM package input slot mismatch");
  require(package.resources[0].kind == ocl::phos::PrismProgramResourceKind::input, "PRISM package input kind mismatch");
  require(package.resources[0].name == "input", "PRISM package input resource name mismatch");
  require(package.resources[1].slot == 1, "PRISM package output slot mismatch");
  require(package.resources[1].kind == ocl::phos::PrismProgramResourceKind::output, "PRISM package output kind mismatch");
  require(package.resources[1].name == "output", "PRISM package output resource name mismatch");
  require(package.resources[2].slot == 2, "PRISM package temporary slot mismatch");
  require(package.resources[2].kind == ocl::phos::PrismProgramResourceKind::temporary, "PRISM package temporary kind mismatch");
  require(package.resources[2].name == "hblurred", "PRISM package temporary resource name mismatch");
  require(package.functions.size() == 2, "PRISM Metal package function count mismatch");
  require(package.functions[0].functionName == "phos_prism_horizontal_pass_0", "PRISM package horizontal function mismatch");
  require(package.functions[0].axis == "x", "PRISM package horizontal axis mismatch");
  require(package.functions[0].stencilFunction == "gaussian_1d", "PRISM package horizontal stencil mismatch");
  require(package.functions[0].inputSlot == 0, "PRISM package horizontal input slot mismatch");
  require(package.functions[0].outputSlot == 2, "PRISM package horizontal output slot mismatch");
  require(package.functions[0].radius == 64, "PRISM package horizontal radius mismatch");
  require(package.functions[0].threadgroupWidth == 16, "PRISM package horizontal threadgroup width mismatch");
  require(package.functions[0].threadgroupHeight == 8, "PRISM package horizontal threadgroup height mismatch");
  require(package.functions[0].threadgroupLocalMemoryBytes == 18432, "PRISM package horizontal local memory mismatch");
  require(package.functions[0].usesThreadgroupLocalCache, "PRISM package horizontal local cache flag mismatch");
  require(package.functions[1].functionName == "phos_prism_vertical_pass_1", "PRISM package vertical function mismatch");
  require(package.functions[1].axis == "y", "PRISM package vertical axis mismatch");
  require(package.functions[1].stencilFunction == "gaussian_1d", "PRISM package vertical stencil mismatch");
  require(package.functions[1].inputSlot == 2, "PRISM package vertical input slot mismatch");
  require(package.functions[1].outputSlot == 1, "PRISM package vertical output slot mismatch");
  require(package.functions[1].radius == 64, "PRISM package vertical radius mismatch");
  require(package.functions[1].threadgroupWidth == 8, "PRISM package vertical threadgroup width mismatch");
  require(package.functions[1].threadgroupHeight == 16, "PRISM package vertical threadgroup height mismatch");
  require(package.functions[1].threadgroupLocalMemoryBytes == 18432, "PRISM package vertical local memory mismatch");
  require(package.functions[1].usesThreadgroupLocalCache, "PRISM package vertical local cache flag mismatch");
  require(package.resourceBufferCount == 3, "PRISM Metal package resource count mismatch");
  require(package.parameterBufferIndex == 3, "PRISM Metal package parameter buffer index mismatch");
  require(package.uniformsBufferIndex == 4, "PRISM Metal package uniforms buffer index mismatch");
  require(package.targetMaxThreadgroupLocalMemoryBytes == 32768, "PRISM Metal package target local memory mismatch");
  require(package.usesThreadgroupLocalCache, "PRISM Metal package should report threadgroup local cache use");
  const auto packageBytes = ocl::phos::encodePrismSpatialMetalPackageCbor(package);
  const auto decodedPackage = ocl::resource::decodeDeterministicCbor(packageBytes);
  const auto* sourceBytes = decodedPackage.field("source_bytes");
  require(
    sourceBytes && sourceBytes->type == ocl::resource::MessagePackValueType::binary,
    "PRISM Metal package source must be encoded as CBOR byte string"
  );
  const auto* decodedIdentity = decodedPackage.field("identity");
  require(
    decodedIdentity && decodedIdentity->type == ocl::resource::MessagePackValueType::string &&
      decodedIdentity->string == package.identity,
    "PRISM Metal package identity should round-trip through CBOR"
  );
}

void testPrismRejectsBadPassReferences() {
  const auto result = ocl::phos::compilePrismModule(
    "bad_prism.phos",
    "module test.bad_prism @ 0\n"
    "instrument gaussianBlur\n"
    "const max_radius: i32 = 8\n"
    "parameter sigma: f32 { default: 2 range: 0.1..8 }\n"
    "port input: image<rgb<f32>> { transfer: linear range: extended }\n"
    "port output: image<rgb<f32>> { transfer: linear range: extended }\n"
    "pass horizontal: separable_stencil {\n"
    "  axis: x\n"
    "  input: missing\n"
    "  output: output\n"
    "  stencil: missing_stencil\n"
    "  radius: max_radius\n"
    "  border: clamp_to_edge\n"
    "  read_extent: x[-max_radius..max_radius], y[0..0]\n"
    "  threadgroup: line_tile_x\n"
    "  local_cache: input + halo_x(max_radius)\n"
    "}\n"
    "entry vertical { return input.read(pixel) }\n"
  );
  require(!result.ok(), "bad PRISM source should fail validation");
  require(hasDiagnostic(result, "phos.prism.pass.input"), prismDiagnosticsText(result));
  require(hasDiagnostic(result, "phos.prism.pass.stencil"), prismDiagnosticsText(result));
  require(hasDiagnostic(result, "phos.prism.entry"), prismDiagnosticsText(result));
}

void testPrismGaussianContractIsNotNameGated() {
  const auto result = ocl::phos::compilePrismModule(
    "custom_gaussian.phos",
    "module test.custom_gaussian @ 0\n"
    "instrument gaussianBlur\n"
    "const max_radius: i32 = 8\n"
    "const epsilon: f32 = 0.000001\n"
    "parameter sigma: f32 { default: 2 range: 0.1..8 }\n"
    "port input: image<rgb<f32>> { transfer: linear range: extended }\n"
    "port output: image<rgb<f32>> { transfer: linear range: extended }\n"
    "pass horizontal: separable_stencil {\n"
    "  axis: x\n"
    "  input: input\n"
    "  output: output\n"
    "  stencil: custom_gaussian\n"
    "  radius: max_radius\n"
    "  border: clamp_to_edge\n"
    "  read_extent: x[-max_radius..max_radius], y[0..0]\n"
    "  threadgroup: line_tile_x\n"
    "  local_cache: input + halo_x(max_radius)\n"
    "}\n"
    "fn custom_weight(offset: i32, sigma_value: f32) -> f32 {\n"
    "  let x = f32(offset)\n"
    "  let s = max(sigma_value, epsilon)\n"
    "  return exp(0 - (x * x) / (2 * s * s))\n"
    "}\n"
    "stencil fn custom_gaussian(source: image<rgb<f32>>, coord: pixel_coord, axis: axis2) -> rgb<f32> {\n"
    "  let weighted = sum offset in -max_radius..max_radius {\n"
    "    source.read(coord + axis * offset) * custom_weight(offset, sigma)\n"
    "  }\n"
    "  let normalizer = sum offset in -max_radius..max_radius {\n"
    "    custom_weight(offset, sigma)\n"
    "  }\n"
    "  return weighted / normalizer\n"
    "}\n"
    "entry horizontal { return custom_gaussian(input, pixel, axis_x) }\n"
  );
  require(result.ok(), prismDiagnosticsText(result));
  const auto spatial = ocl::phos::lowerPrismToSpatialProgram(result.module);
  require(spatial.ok(), diagnosticsOnlyText(spatial.diagnostics));
  const auto executable = ocl::phos::preparePrismSpatialExecutablePlan(spatial.program);
  require(executable.ok(), diagnosticsOnlyText(executable.diagnostics));
  const auto metal = ocl::phos::generatePrismSpatialMetalSource(executable.plan);
  require(metal.ok(), diagnosticsOnlyText(metal.diagnostics));
  require(
    metal.program.source.find("static float prism_helper_custom_weight") != std::string::npos,
    "custom Gaussian helper name should be generated from contract"
  );
  require(
    metal.program.source.find("prism_helper_custom_weight(offset, prism_weight_parameter)") != std::string::npos,
    "custom Gaussian stencil should call generated helper"
  );
}

void testPrismBoxBlurContractCompiles() {
  const auto modulePath =
    std::filesystem::path(OCL_PHOS_MODULE_DIR).parent_path() / "prism" / "box_blur@v0.phos";
  const auto result = ocl::phos::compilePrismFile(modulePath);
  require(result.ok(), prismDiagnosticsText(result));
  require(result.module.name == "ocl.prism.box_blur", "unexpected box blur module name");
  require(result.module.instrumentName == "boxBlur", "unexpected box blur instrument");
  require(result.module.parameters.empty(), "box blur should not require a live weight parameter");
  require(result.module.stencils.size() == 1, "box blur should expose one stencil");
  require(result.module.stencils[0].name == "box_1d", "box stencil name mismatch");
  require(result.module.stencils[0].weightFunction == "box_weight", "box stencil helper mismatch");
  require(result.module.stencils[0].weightParameter.empty(), "box stencil should not bind a weight parameter");
  require(result.module.helperFunctions.size() == 1, "box blur should expose one helper");
  require(result.module.helperFunctions[0].name == "box_weight", "box helper name mismatch");
  require(result.module.helperFunctions[0].kind == "constant_one", "box helper kind mismatch");
  require(result.module.helperFunctions[0].offsetType.spelling == "i32", "box helper offset type mismatch");
  require(result.module.helperFunctions[0].returnType.spelling == "f32", "box helper return type mismatch");

  const auto spatial = ocl::phos::lowerPrismToSpatialProgram(result.module);
  require(spatial.ok(), diagnosticsOnlyText(spatial.diagnostics));
  const auto executable = ocl::phos::preparePrismSpatialExecutablePlan(spatial.program);
  require(executable.ok(), diagnosticsOnlyText(executable.diagnostics));
  require(executable.plan.passBindings.size() == 2, "box executable binding count mismatch");
  require(!executable.plan.passBindings[0].hasWeightParameter, "box binding should not use a weight parameter");
  require(executable.plan.passBindings[0].helperFunction == "box_weight", "box binding helper mismatch");
  const auto metal = ocl::phos::generatePrismSpatialMetalSource(executable.plan);
  require(metal.ok(), diagnosticsOnlyText(metal.diagnostics));
  require(
    metal.program.source.find("static float prism_helper_box_weight") != std::string::npos,
    "box Metal source should emit constant helper"
  );
  require(
    metal.program.source.find("return 1.0f;") != std::string::npos,
    "box Metal source should emit constant weight"
  );
  require(
    metal.program.source.find("float prism_weight_parameter = parameters") == std::string::npos,
    "box Metal source should not load a weight parameter"
  );
  require(
    metal.program.source.find("prism_helper_box_weight(offset)") != std::string::npos,
    "box Metal source should call one-argument helper"
  );
}

void testPrismRejectsEntryMismatch() {
  const auto result = ocl::phos::compilePrismModule(
    "bad_entry.phos",
    "module test.bad_entry @ 0\n"
    "instrument gaussianBlur\n"
    "const max_radius: i32 = 8\n"
    "const epsilon: f32 = 0.000001\n"
    "parameter sigma: f32 { default: 2 range: 0.1..8 }\n"
    "port input: image<rgb<f32>> { transfer: linear range: extended }\n"
    "port output: image<rgb<f32>> { transfer: linear range: extended }\n"
    "pass horizontal: separable_stencil {\n"
    "  axis: x\n"
    "  input: input\n"
    "  output: output\n"
    "  stencil: gaussian_1d\n"
    "  radius: max_radius\n"
    "  border: clamp_to_edge\n"
    "  read_extent: x[-max_radius..max_radius], y[0..0]\n"
    "  threadgroup: line_tile_x\n"
    "  local_cache: input + halo_x(max_radius)\n"
    "}\n"
    "fn gaussian_weight(offset: i32, sigma_value: f32) -> f32 {\n"
    "  let x = f32(offset)\n"
    "  let s = max(sigma_value, epsilon)\n"
    "  return exp(0 - (x * x) / (2 * s * s))\n"
    "}\n"
    "stencil fn gaussian_1d(source: image<rgb<f32>>, coord: pixel_coord, axis: axis2) -> rgb<f32> {\n"
    "  let weighted = sum offset in -max_radius..max_radius {\n"
    "    source.read(coord + axis * offset) * gaussian_weight(offset, sigma)\n"
    "  }\n"
    "  let normalizer = sum offset in -max_radius..max_radius {\n"
    "    gaussian_weight(offset, sigma)\n"
    "  }\n"
    "  return weighted / normalizer\n"
    "}\n"
    "entry horizontal { return gaussian_1d(input, pixel, axis_y) }\n"
  );
  require(!result.ok(), "PRISM entry axis mismatch should fail validation");
  require(hasDiagnostic(result, "phos.prism.entry.axis"), prismDiagnosticsText(result));
}

void testPrismRejectsUnsupportedStencilBody() {
  const auto result = ocl::phos::compilePrismModule(
    "bad_stencil.phos",
    "module test.bad_stencil @ 0\n"
    "instrument gaussianBlur\n"
    "const max_radius: i32 = 8\n"
    "parameter sigma: f32 { default: 2 range: 0.1..8 }\n"
    "port input: image<rgb<f32>> { transfer: linear range: extended }\n"
    "port output: image<rgb<f32>> { transfer: linear range: extended }\n"
    "pass horizontal: separable_stencil {\n"
    "  axis: x\n"
    "  input: input\n"
    "  output: output\n"
    "  stencil: gaussian_1d\n"
    "  radius: max_radius\n"
    "  border: clamp_to_edge\n"
    "  read_extent: x[-max_radius..max_radius], y[0..0]\n"
    "  threadgroup: line_tile_x\n"
    "  local_cache: input + halo_x(max_radius)\n"
    "}\n"
    "stencil fn gaussian_1d(source: image<rgb<f32>>, coord: pixel_coord, axis: axis2) -> rgb<f32> {\n"
    "  return source.read(coord)\n"
    "}\n"
    "entry horizontal { return gaussian_1d(input, pixel, axis_x) }\n"
  );
  require(!result.ok(), "unsupported PRISM stencil body should fail validation");
  require(hasDiagnostic(result, "phos.prism.stencil.sum"), prismDiagnosticsText(result));
  require(hasDiagnostic(result, "phos.prism.stencil.normalizer"), prismDiagnosticsText(result));
}

void testPrismRejectsUnsupportedHelperBody() {
  const auto result = ocl::phos::compilePrismModule(
    "bad_helper.phos",
    "module test.bad_helper @ 0\n"
    "instrument gaussianBlur\n"
    "const max_radius: i32 = 8\n"
    "const epsilon: f32 = 0.000001\n"
    "parameter sigma: f32 { default: 2 range: 0.1..8 }\n"
    "port input: image<rgb<f32>> { transfer: linear range: extended }\n"
    "port output: image<rgb<f32>> { transfer: linear range: extended }\n"
    "pass horizontal: separable_stencil {\n"
    "  axis: x\n"
    "  input: input\n"
    "  output: output\n"
    "  stencil: gaussian_1d\n"
    "  radius: max_radius\n"
    "  border: clamp_to_edge\n"
    "  read_extent: x[-max_radius..max_radius], y[0..0]\n"
    "  threadgroup: line_tile_x\n"
    "  local_cache: input + halo_x(max_radius)\n"
    "}\n"
    "fn bad_weight(offset: i32, sigma_value: f32) -> f32 { return f32(offset) }\n"
    "stencil fn gaussian_1d(source: image<rgb<f32>>, coord: pixel_coord, axis: axis2) -> rgb<f32> {\n"
    "  let weighted = sum offset in -max_radius..max_radius {\n"
    "    source.read(coord + axis * offset) * bad_weight(offset, sigma)\n"
    "  }\n"
    "  let normalizer = sum offset in -max_radius..max_radius {\n"
    "    bad_weight(offset, sigma)\n"
    "  }\n"
    "  return weighted / normalizer\n"
    "}\n"
    "entry horizontal { return gaussian_1d(input, pixel, axis_x) }\n"
  );
  require(!result.ok(), "unsupported PRISM helper body should fail validation");
  require(hasDiagnostic(result, "phos.prism.helper.body"), prismDiagnosticsText(result));
}

} // namespace

int main() {
  try {
    testSaturationModuleCompiles();
    testLevelsModuleCompiles();
    testExposureModuleCompilesAndLowers();
    testWhitespaceAndCommentsDoNotChangeIdentity();
    testExecutableChangeChangesIdentity();
    testParsesQualifiedRequirements();
    testMethodContractsAreScopedToEntryFunction();
    testDescribesTypedMethodArtifact();
    testSecondDomainMethodContractInspectionAndLinking();
    testMethodModelRequirementMustMatchSignature();
    testBoundedOutputProofPropagatesThroughFunctionCall();
    testRejectsUnprovenBoundedOutputContract();
    testRejectsUndeclaredValues();
    testRejectsTypeConfusion();
    testRejectsRecursion();
    testRejectsUnsupportedConstructs();
    testRejectsExplicitPrecisionInV0();
    testTypedOverloadsUsedBySaturation();
    testRejectsAmbiguousOverloads();
    testLowersDotProduct();
    testLowersExp();
    testLowersParameterBackedPowExponent();
    testContextBindingValidation();
    testLowersComparisonPredicates();
    testLowersRgbArithmeticToColorProgram();
    testLowersXyzMethodToD50ColorProgram();
    testRejectsXyzLoweringOutsideD50Domain();
    testLowersReductionAndConstructorCoercion();
    testLoweringReusesConstants();
    testLoweringReusesCommonExpressions();
    testLoweringUsesConstructPrimitiveForMixedComponents();
    testLowersClampPowerSmoothstepAndRank();
    testLevelsLowersEffectiveTriplets();
    testSaturationLowersPositivePathWithoutIntrinsic();
    testLinksSemanticProgramAndLowersWithInstanceQualifiedParameters();
    testLowerLinkedProgramToGenericColorComputation();
    testPictxPhosFixturesUseSameGenericColorComputationEntry();
    testRejectsDuplicateLinkedInstances();
    testLinkedProgramSeparatesContextSnapshotFromTopologyIdentity();
    testLinkedProgramRequiresWorkingContext();
    testLinksAndLowersXyzProgram();
    testRejectsMixedRgbXyzLinkedLoweringWithoutTransitions();
    testNormalizesExecutableProgramScaffold();
    testPrismGaussianBlurContractCompiles();
    testPrismRejectsBadPassReferences();
    testPrismGaussianContractIsNotNameGated();
    testPrismBoxBlurContractCompiles();
    testPrismRejectsEntryMismatch();
    testPrismRejectsUnsupportedStencilBody();
    testPrismRejectsUnsupportedHelperBody();
  } catch(const std::exception& error) {
    std::cerr << "ocl_phos_test failed: " << error.what() << "\n";
    return 1;
  }
  std::cout << "ocl_phos_test ok\n";
  return 0;
}
