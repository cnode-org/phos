#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "ocl/coloragent/coloragent.hpp"

namespace ocl::phos {

enum class DiagnosticSeverity {
  error = 1,
  warning = 2
};

struct Diagnostic {
  DiagnosticSeverity severity = DiagnosticSeverity::error;
  std::string code;
  std::string message;
  std::size_t byteOffset = 0;
};

struct ValueType {
  std::string spelling;
};

enum class ExpressionKind {
  literal,
  value,
  field,
  call,
  unary,
  binary,
  conditional
};

struct Expression {
  ExpressionKind kind = ExpressionKind::literal;
  ValueType type;
  std::string canonical;
  std::string name;
  std::size_t sourceByteStart = 0;
  std::size_t sourceByteEnd = 0;
  std::vector<std::size_t> children;
};

struct Binding {
  std::string name;
  ValueType type;
  std::size_t expression = 0;
};

enum class DependencyKind {
  constant,
  parameter,
  context
};

struct Dependency {
  DependencyKind kind = DependencyKind::constant;
  std::string name;
  ValueType type;
};

struct Field {
  std::string name;
  ValueType type;
};

struct StructDecl {
  std::string name;
  std::vector<Field> fields;
};

struct ConstantDecl {
  std::string name;
  ValueType type;
  std::string canonicalExpression;
  std::size_t expression = 0;
};

struct ParameterDecl {
  std::string name;
  ValueType type;
  std::string canonicalDefault;
  std::optional<std::string> canonicalMin;
  std::optional<std::string> canonicalMax;
  std::optional<std::size_t> defaultExpression;
  std::optional<std::size_t> minExpression;
  std::optional<std::size_t> maxExpression;
};

struct ContextDecl {
  std::string name;
  ValueType type;
};

struct FunctionParam {
  std::string name;
  ValueType type;
};

struct RequirementDecl {
  std::string name;
  std::vector<std::string> values;
};

struct FunctionDecl {
  bool canonical = false;
  std::string name;
  std::vector<FunctionParam> parameters;
  ValueType returnType;
  std::vector<RequirementDecl> requirements;
  std::vector<std::string> locals;
  std::vector<Binding> bindings;
  std::vector<Dependency> dependencies;
  std::optional<std::size_t> returnExpression;
  std::string canonicalBody;
};

struct Module {
  std::string sourceName;
  std::string sourceIdentity;
  std::string name;
  std::uint32_t version = 0;
  std::string identity;
  std::string canonical;
  std::vector<RequirementDecl> requirements;
  std::vector<StructDecl> structs;
  std::vector<ConstantDecl> constants;
  std::vector<ParameterDecl> parameters;
  std::vector<ContextDecl> contexts;
  std::vector<FunctionDecl> functions;
  std::vector<Expression> expressions;
};

struct CompileResult {
  Module module;
  std::vector<Diagnostic> diagnostics;

  [[nodiscard]] bool ok() const;
};

[[nodiscard]] CompileResult compileModule(std::string_view sourceName, std::string_view source);
[[nodiscard]] CompileResult compileFile(const std::filesystem::path& path);

struct PrismConstantDecl {
  std::string name;
  ValueType type;
  std::string canonicalValue;
};

struct PrismPortDecl {
  std::string name;
  ValueType type;
  std::string transfer;
  std::string range;
};

struct PrismTemporaryDecl {
  std::string name;
  ValueType type;
  std::string lifetime;
};

struct PrismPassDecl {
  std::string name;
  std::string kind;
  std::string axis;
  std::string input;
  std::string output;
  std::string stencilFunction;
  std::string radius;
  std::string border;
  std::string readExtent;
  std::string threadgroup;
  std::string localCache;
};

struct PrismStencilDecl {
  std::string name;
  std::string sourceParameter;
  ValueType sourceType;
  std::string coordParameter;
  ValueType coordType;
  std::string axisParameter;
  ValueType axisType;
  ValueType returnType;
  std::string offsetVariable;
  std::string radiusConstant;
  std::string weightFunction;
  std::string weightParameter;
  bool readsSource = false;
  bool normalizes = false;
};

struct PrismHelperFunctionDecl {
  std::string name;
  std::string kind;
  std::string offsetParameter;
  ValueType offsetType;
  std::string sigmaParameter;
  ValueType sigmaType;
  ValueType returnType;
  std::string epsilonConstant;
};

struct PrismEntryDecl {
  std::string name;
  std::string stencilFunction;
  std::string inputResource;
  std::string axisSymbol;
};

struct PrismModule {
  std::string sourceName;
  std::string sourceIdentity;
  std::string name;
  std::uint32_t version = 0;
  std::string identity;
  std::string canonical;
  std::string instrumentName;
  std::vector<PrismConstantDecl> constants;
  std::vector<ParameterDecl> parameters;
  std::vector<PrismPortDecl> ports;
  std::vector<PrismTemporaryDecl> temporaries;
  std::vector<PrismPassDecl> passes;
  std::vector<PrismStencilDecl> stencils;
  std::vector<PrismHelperFunctionDecl> helperFunctions;
  std::vector<PrismEntryDecl> entries;
};

struct PrismCompileResult {
  PrismModule module;
  std::vector<Diagnostic> diagnostics;

  [[nodiscard]] bool ok() const;
};

[[nodiscard]] PrismCompileResult compilePrismModule(std::string_view sourceName, std::string_view source);
[[nodiscard]] PrismCompileResult compilePrismFile(const std::filesystem::path& path);

enum class PrismProgramResourceKind {
  input,
  output,
  temporary
};

struct PrismProgramResource {
  PrismProgramResourceKind kind = PrismProgramResourceKind::input;
  std::string name;
  ValueType type;
  std::string transfer;
  std::string range;
  std::string lifetime;
};

struct PrismProgramParameter {
  std::string name;
  ValueType type;
  std::string canonicalDefault;
  std::optional<std::string> canonicalMin;
  std::optional<std::string> canonicalMax;
};

struct PrismProgramPass {
  std::uint32_t index = 0;
  std::string name;
  std::string kind;
  std::string entry;
  std::string axis;
  std::string inputResource;
  std::string outputResource;
  std::string stencilFunction;
  std::string radiusConstant;
  std::string border;
  std::string readExtent;
  std::string threadgroup;
  std::string localCache;
};

struct PrismProgramStencil {
  std::string name;
  std::string sourceParameter;
  ValueType sourceType;
  std::string coordParameter;
  ValueType coordType;
  std::string axisParameter;
  ValueType axisType;
  ValueType returnType;
  std::string offsetVariable;
  std::string radiusConstant;
  std::string weightFunction;
  std::string weightParameter;
  bool readsSource = false;
  bool normalizes = false;
};

struct PrismProgramHelperFunction {
  std::string name;
  std::string kind;
  std::string offsetParameter;
  ValueType offsetType;
  std::string sigmaParameter;
  ValueType sigmaType;
  ValueType returnType;
  std::string epsilonConstant;
};

struct PrismSpatialProgram {
  std::string identity;
  std::string identityInput;
  std::string moduleIdentity;
  std::string sourceIdentity;
  std::string moduleName;
  std::uint32_t moduleVersion = 0;
  std::string instrumentName;
  std::string parameterSnapshotIdentity;
  std::vector<PrismConstantDecl> topologyConstants;
  std::vector<PrismProgramParameter> parameters;
  std::vector<PrismProgramResource> resources;
  std::vector<PrismProgramStencil> stencils;
  std::vector<PrismProgramHelperFunction> helperFunctions;
  std::vector<PrismProgramPass> passes;
};

struct PrismSpatialProgramResult {
  PrismSpatialProgram program;
  std::vector<Diagnostic> diagnostics;

  [[nodiscard]] bool ok() const;
};

[[nodiscard]] PrismSpatialProgramResult lowerPrismToSpatialProgram(const PrismModule& module);

struct PrismSpatialResourceSlot {
  std::uint32_t slot = 0;
  PrismProgramResourceKind kind = PrismProgramResourceKind::input;
  std::string name;
  ValueType type;
  std::string transfer;
  std::string range;
  std::string lifetime;
};

struct PrismSpatialPassSchedule {
  std::uint32_t index = 0;
  std::string name;
  std::string kind;
  std::string entry;
  std::uint32_t inputSlot = 0;
  std::uint32_t outputSlot = 0;
  std::string axis;
  std::string stencilFunction;
  std::string radiusConstant;
  std::int32_t radius = 0;
  std::int32_t haloLeft = 0;
  std::int32_t haloRight = 0;
  std::int32_t haloTop = 0;
  std::int32_t haloBottom = 0;
  std::string border;
  std::string threadgroup;
  std::string localCache;
};

struct PrismSpatialPassBinding {
  std::uint32_t passIndex = 0;
  std::string stencilFunction;
  std::string helperFunction;
  std::string weightParameter;
  bool hasWeightParameter = false;
  std::uint32_t weightParameterSlot = 0;
  std::uint32_t inputSlot = 0;
  std::uint32_t outputSlot = 0;
  std::string radiusConstant;
  std::int32_t radius = 0;
};

struct PrismSpatialExecutablePlan {
  std::string identity;
  std::string identityInput;
  std::string spatialProgramIdentity;
  std::string parameterSnapshotIdentity;
  std::vector<PrismProgramParameter> parameters;
  std::vector<PrismSpatialResourceSlot> resources;
  std::vector<PrismProgramStencil> stencils;
  std::vector<PrismProgramHelperFunction> helperFunctions;
  std::vector<PrismSpatialPassBinding> passBindings;
  std::vector<PrismSpatialPassSchedule> passes;
};

struct PrismSpatialExecutablePlanResult {
  PrismSpatialExecutablePlan plan;
  std::vector<Diagnostic> diagnostics;

  [[nodiscard]] bool ok() const;
};

[[nodiscard]] PrismSpatialExecutablePlanResult preparePrismSpatialExecutablePlan(
  const PrismSpatialProgram& program
);

struct PrismSpatialMetalTargetContract {
  std::string schema = "opencolorlab.phos.prism-metal-target-contract.v0";
  std::string identity;
  std::string identityInput;
  std::string backend = "metal.prism-spatial.generated.v0";
  std::uint32_t maxThreadgroupLocalMemoryBytes = 32768;
  std::uint32_t defaultThreadgroupWidth = 16;
  std::uint32_t defaultThreadgroupHeight = 16;
  std::uint32_t pixelStorageBytes = 16;
};

struct PrismSpatialMetalFunction {
  std::uint32_t passIndex = 0;
  std::string passName;
  std::string axis;
  std::string functionName;
  std::string stencilFunction;
  std::uint32_t inputSlot = 0;
  std::uint32_t outputSlot = 0;
  std::int32_t radius = 0;
  std::uint32_t threadgroupWidth = 1;
  std::uint32_t threadgroupHeight = 1;
  std::uint32_t threadgroupLocalMemoryBytes = 0;
  bool usesThreadgroupLocalCache = false;
};

struct PrismSpatialMetalSource {
  std::string backend = "metal.prism-spatial.generated.v0";
  std::string identity;
  std::string identityInput;
  std::string sourceIdentity;
  std::string executablePlanIdentity;
  std::string targetContractIdentity;
  std::string source;
  std::vector<PrismSpatialMetalFunction> functions;
  std::size_t sourceByteLength = 0;
  std::uint32_t targetMaxThreadgroupLocalMemoryBytes = 32768;
  bool usesThreadgroupLocalCache = false;
};

struct PrismSpatialMetalPackage {
  std::string schema = "opencolorlab.phos.prism-metal-package.v0";
  std::string identity;
  std::string identityInput;
  std::string backend = "metal.prism-spatial.generated.v0";
  std::string executablePlanIdentity;
  std::string targetContractIdentity;
  std::string generatedProgramIdentity;
  std::string sourceIdentity;
  std::vector<std::uint8_t> sourceBytes;
  std::vector<PrismSpatialResourceSlot> resources;
  std::vector<PrismSpatialMetalFunction> functions;
  std::uint32_t resourceBufferCount = 0;
  std::uint32_t parameterBufferIndex = 0;
  std::uint32_t uniformsBufferIndex = 0;
  std::uint32_t targetMaxThreadgroupLocalMemoryBytes = 32768;
  bool usesThreadgroupLocalCache = false;
};

struct PrismSpatialMetalSourceResult {
  PrismSpatialMetalSource program;
  std::vector<Diagnostic> diagnostics;

[[nodiscard]] bool ok() const;
};

[[nodiscard]] PrismSpatialMetalTargetContract identifyPrismSpatialMetalTargetContract(
  PrismSpatialMetalTargetContract target
);

[[nodiscard]] PrismSpatialMetalTargetContract defaultPrismSpatialMetalTargetContract();

[[nodiscard]] PrismSpatialMetalSourceResult generatePrismSpatialMetalSource(
  const PrismSpatialExecutablePlan& plan
);

[[nodiscard]] PrismSpatialMetalSourceResult generatePrismSpatialMetalSource(
  const PrismSpatialExecutablePlan& plan,
  const PrismSpatialMetalTargetContract& target
);

[[nodiscard]] PrismSpatialMetalPackage packagePrismSpatialMetalSource(
  const PrismSpatialExecutablePlan& plan,
  const PrismSpatialMetalSource& source
);

[[nodiscard]] std::vector<std::uint8_t> encodePrismSpatialMetalPackageCbor(
  const PrismSpatialMetalPackage& package
);

struct MethodContract {
  std::string inputModel;
  std::string inputTransfer;
  std::string inputRange;
  std::string outputModel;
  std::string outputTransfer;
  std::string outputRange;
  bool outputRangeBoundedProven = false;
};

struct MethodContractResult {
  MethodContract contract;
  std::vector<Diagnostic> diagnostics;

  [[nodiscard]] bool ok() const;
};

[[nodiscard]] MethodContractResult inspectMethodContract(
  const Module& module,
  std::string_view entryFunction = "apply_rgb"
);

struct TypedMethodArtifact {
  std::string schema = "opencolorlab.phos.typed-method.v0";
  std::string methodIdentity;
  std::string identityInput;
  std::string moduleIdentity;
  std::string sourceIdentity;
  std::string moduleName;
  std::uint32_t moduleVersion = 0;
  std::string methodName;
  ValueType inputType;
  ValueType outputType;
  MethodContract contract;
  std::vector<ParameterDecl> parameters;
  std::vector<ContextDecl> contexts;
  std::vector<Dependency> dependencies;
  std::string typedExpressionIdentity;
};

struct TypedMethodResult {
  TypedMethodArtifact method;
  std::vector<Diagnostic> diagnostics;

  [[nodiscard]] bool ok() const;
};

[[nodiscard]] TypedMethodResult describeTypedMethod(
  const Module& module,
  std::string_view entryFunction = "apply_rgb"
);

struct ColorProgramLoweringOptions {
  struct ContextNumber {
    std::string context;
    std::string field;
    double value = 0.0;
  };

  std::string entryFunction = "apply_rgb";
  coloragent::ColorProgramDomain domain = coloragent::ColorProgramDomain::resolvedLinearRgb;
  std::vector<ContextNumber> contextNumbers;
};

struct LinkedProgramInvocation {
  std::string instanceName;
  Module module;
  std::string entryFunction = "apply_rgb";
  coloragent::ColorProgramDomain domain = coloragent::ColorProgramDomain::resolvedLinearRgb;
  std::vector<ColorProgramLoweringOptions::ContextNumber> contextNumbers;
};

struct LinkedProgramStage {
  std::string instanceName;
  std::string moduleName;
  std::uint32_t moduleVersion = 0;
  std::string methodIdentity;
  std::string moduleIdentity;
  std::string entryFunction;
  ValueType inputType;
  ValueType outputType;
  std::vector<Dependency> dependencies;
};

struct LinkedProgram {
  std::string identity;
  std::string identityInput;
  std::string workingContextIdentity;
  std::string contextSnapshotIdentity;
  std::vector<LinkedProgramInvocation> invocations;
  std::vector<LinkedProgramStage> stages;
};

struct LinkedProgramOptions {
  std::string workingContextIdentity;
  std::string contextSnapshotIdentity;
};

struct LinkedProgramResult {
  LinkedProgram program;
  std::vector<Diagnostic> diagnostics;

  [[nodiscard]] bool ok() const;
};

struct ColorProgramLoweringDebugMapEntry {
  std::string instanceName;
  std::string moduleIdentity;
  std::string sourceName;
  std::string sourceIdentity;
  std::size_t expressionIndex = 0;
  std::string expressionCanonical;
  ValueType expressionType;
  std::size_t sourceByteStart = 0;
  std::size_t sourceByteEnd = 0;
  coloragent::ColorProgramTripletValueRef value;
  coloragent::ColorProgramValueKind valueKind = coloragent::ColorProgramValueKind::colorTriplet;
};

struct ColorProgramLoweringResult {
  coloragent::ColorProgram program;
  coloragent::ParameterBlock parameters;
  std::vector<ColorProgramLoweringDebugMapEntry> debugMap;
  std::vector<Diagnostic> diagnostics;

  [[nodiscard]] bool ok() const;
};

struct PhosColorComputationStage {
  std::string instanceName;
  std::string methodIdentity;
  std::string moduleIdentity;
  std::string entryFunction;
  coloragent::ColorProgramDomain domain = coloragent::ColorProgramDomain::resolvedLinearRgb;
};

struct PhosColorComputation {
  std::string schema = "opencolorlab.phos.color-computation.v0";
  std::string identity;
  std::string linkedProgramIdentity;
  std::string normalizedExecutableProgramIdentity;
  std::string workingContextIdentity;
  std::string contextSnapshotIdentity;
  coloragent::ColorProgram program;
  coloragent::ParameterBlock parameters;
  std::vector<PhosColorComputationStage> stages;
  std::vector<std::string> moduleIdentities;
  std::vector<ColorProgramLoweringDebugMapEntry> debugMap;
};

struct PhosColorComputationResult {
  PhosColorComputation computation;
  std::vector<Diagnostic> diagnostics;

  [[nodiscard]] bool ok() const;
};

struct ExecutableProgramStage {
  std::string instanceName;
  std::string methodIdentity;
  std::string moduleIdentity;
  std::string entryFunction;
  coloragent::ColorProgramDomain domain = coloragent::ColorProgramDomain::resolvedLinearRgb;
};

struct ExecutableProgram {
  std::string identity;
  std::string identityInput;
  std::string linkedProgramIdentity;
  std::string workingContextIdentity;
  std::string contextSnapshotIdentity;
  std::vector<ExecutableProgramStage> stages;
};

struct ExecutableProgramResult {
  ExecutableProgram program;
  std::vector<Diagnostic> diagnostics;

  [[nodiscard]] bool ok() const;
};

[[nodiscard]] ColorProgramLoweringResult lowerToColorProgram(
  const Module& module,
  const ColorProgramLoweringOptions& options = {}
);

[[nodiscard]] LinkedProgramResult linkProgram(
  std::vector<LinkedProgramInvocation> invocations,
  const LinkedProgramOptions& options = {}
);

[[nodiscard]] ColorProgramLoweringResult lowerToColorProgram(
  const LinkedProgram& program
);

[[nodiscard]] PhosColorComputationResult lowerLinkedProgramToColorComputation(
  const LinkedProgram& program
);

[[nodiscard]] coloragent::CallableTargetArtifactGenerationResult compileColorComputationCallableArtifact(
  const PhosColorComputation& computation,
  const coloragent::CallableColorFragmentTargetContract& target
);

[[nodiscard]] ExecutableProgramResult normalizeExecutableProgram(
  const LinkedProgram& program
);

} // namespace ocl::phos
