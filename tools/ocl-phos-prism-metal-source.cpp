#include "ocl/phos/phos.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct Args {
  std::filesystem::path modulePath;
  std::filesystem::path outputPath;
  std::filesystem::path packageCborPath;
  std::optional<std::uint32_t> targetMaxThreadgroupLocalMemoryBytes;
  std::optional<std::uint32_t> targetThreadgroupWidth;
  std::optional<std::uint32_t> targetThreadgroupHeight;
  std::optional<std::uint32_t> targetPixelStorageBytes;
};

void usage(std::ostream& out) {
  out << "usage: ocl-phos-prism-metal-source --module PATH --out PATH [--package-cbor PATH]\n"
      << "       [--target-max-threadgroup-local-memory-bytes N]\n"
      << "       [--target-threadgroup-width N] [--target-threadgroup-height N]\n"
      << "       [--target-pixel-storage-bytes N]\n";
}

bool hasPrefix(std::string_view value, std::string_view prefix) {
  return value.substr(0, prefix.size()) == prefix;
}

std::uint32_t parseU32(std::string_view value, std::string_view name) {
  if(value.empty()) {
    throw std::runtime_error(std::string(name) + " requires a value");
  }
  std::uint64_t out = 0;
  for(const char c : value) {
    if(c < '0' || c > '9') {
      throw std::runtime_error(std::string(name) + " requires an unsigned integer");
    }
    out = out * 10 + static_cast<std::uint64_t>(c - '0');
    if(out > std::numeric_limits<std::uint32_t>::max()) {
      throw std::runtime_error(std::string(name) + " exceeds uint32 range");
    }
  }
  return static_cast<std::uint32_t>(out);
}

std::string_view nextValue(
  const std::vector<std::string_view>& args,
  std::size_t& index,
  std::string_view name
) {
  if(index + 1 >= args.size()) {
    throw std::runtime_error(std::string(name) + " requires a value");
  }
  return args[++index];
}

Args parseArgs(int argc, char** argv) {
  Args args;
  const std::vector<std::string_view> rawArgs(argv + 1, argv + argc);
  for(std::size_t index = 0; index < rawArgs.size(); ++index) {
    const auto arg = rawArgs[index];
    if(arg == "--help" || arg == "-h") {
      usage(std::cout);
      std::exit(0);
    }
    if(hasPrefix(arg, "--module=")) {
      args.modulePath = std::string(arg.substr(9));
      continue;
    }
    if(arg == "--module") {
      args.modulePath = std::string(nextValue(rawArgs, index, arg));
      continue;
    }
    if(hasPrefix(arg, "--out=")) {
      args.outputPath = std::string(arg.substr(6));
      continue;
    }
    if(arg == "--out") {
      args.outputPath = std::string(nextValue(rawArgs, index, arg));
      continue;
    }
    if(hasPrefix(arg, "--package-cbor=")) {
      args.packageCborPath = std::string(arg.substr(15));
      continue;
    }
    if(arg == "--package-cbor") {
      args.packageCborPath = std::string(nextValue(rawArgs, index, arg));
      continue;
    }
    if(hasPrefix(arg, "--target-max-threadgroup-local-memory-bytes=")) {
      args.targetMaxThreadgroupLocalMemoryBytes = parseU32(arg.substr(44), "--target-max-threadgroup-local-memory-bytes");
      continue;
    }
    if(arg == "--target-max-threadgroup-local-memory-bytes") {
      args.targetMaxThreadgroupLocalMemoryBytes =
        parseU32(nextValue(rawArgs, index, arg), arg);
      continue;
    }
    if(hasPrefix(arg, "--target-threadgroup-width=")) {
      args.targetThreadgroupWidth = parseU32(arg.substr(27), "--target-threadgroup-width");
      continue;
    }
    if(arg == "--target-threadgroup-width") {
      args.targetThreadgroupWidth = parseU32(nextValue(rawArgs, index, arg), arg);
      continue;
    }
    if(hasPrefix(arg, "--target-threadgroup-height=")) {
      args.targetThreadgroupHeight = parseU32(arg.substr(28), "--target-threadgroup-height");
      continue;
    }
    if(arg == "--target-threadgroup-height") {
      args.targetThreadgroupHeight = parseU32(nextValue(rawArgs, index, arg), arg);
      continue;
    }
    if(hasPrefix(arg, "--target-pixel-storage-bytes=")) {
      args.targetPixelStorageBytes = parseU32(arg.substr(29), "--target-pixel-storage-bytes");
      continue;
    }
    if(arg == "--target-pixel-storage-bytes") {
      args.targetPixelStorageBytes = parseU32(nextValue(rawArgs, index, arg), arg);
      continue;
    }
    throw std::runtime_error("unknown argument '" + std::string(arg) + "'");
  }
  if(args.modulePath.empty()) {
    throw std::runtime_error("--module is required");
  }
  if(args.outputPath.empty()) {
    throw std::runtime_error("--out is required");
  }
  return args;
}

std::string diagnosticsText(const std::vector<ocl::phos::Diagnostic>& diagnostics) {
  std::string output;
  for(const auto& diagnostic : diagnostics) {
    output += diagnostic.code + ": " + diagnostic.message + "\n";
  }
  return output;
}

void requireOk(bool ok, const std::vector<ocl::phos::Diagnostic>& diagnostics) {
  if(!ok) {
    throw std::runtime_error(diagnosticsText(diagnostics));
  }
}

} // namespace

int main(int argc, char** argv) {
  try {
    const auto args = parseArgs(argc, argv);
    const auto compiled = ocl::phos::compilePrismFile(args.modulePath);
    requireOk(compiled.ok(), compiled.diagnostics);

    const auto spatial = ocl::phos::lowerPrismToSpatialProgram(compiled.module);
    requireOk(spatial.ok(), spatial.diagnostics);

    const auto executable = ocl::phos::preparePrismSpatialExecutablePlan(spatial.program);
    requireOk(executable.ok(), executable.diagnostics);

    auto target = ocl::phos::defaultPrismSpatialMetalTargetContract();
    if(args.targetMaxThreadgroupLocalMemoryBytes) {
      target.maxThreadgroupLocalMemoryBytes = *args.targetMaxThreadgroupLocalMemoryBytes;
    }
    if(args.targetThreadgroupWidth) {
      target.defaultThreadgroupWidth = *args.targetThreadgroupWidth;
    }
    if(args.targetThreadgroupHeight) {
      target.defaultThreadgroupHeight = *args.targetThreadgroupHeight;
    }
    if(args.targetPixelStorageBytes) {
      target.pixelStorageBytes = *args.targetPixelStorageBytes;
    }
    target = ocl::phos::identifyPrismSpatialMetalTargetContract(std::move(target));

    const auto metal = ocl::phos::generatePrismSpatialMetalSource(executable.plan, target);
    requireOk(metal.ok(), metal.diagnostics);
    const auto package = ocl::phos::packagePrismSpatialMetalSource(executable.plan, metal.program);

    if(args.outputPath.has_parent_path()) {
      std::filesystem::create_directories(args.outputPath.parent_path());
    }
    std::ofstream out(args.outputPath, std::ios::binary);
    if(!out) {
      throw std::runtime_error("failed to open output file '" + args.outputPath.string() + "'");
    }
    out.write(metal.program.source.data(), static_cast<std::streamsize>(metal.program.source.size()));
    if(!out) {
      throw std::runtime_error("failed to write output file '" + args.outputPath.string() + "'");
    }
    if(!args.packageCborPath.empty()) {
      if(args.packageCborPath.has_parent_path()) {
        std::filesystem::create_directories(args.packageCborPath.parent_path());
      }
      const auto bytes = ocl::phos::encodePrismSpatialMetalPackageCbor(package);
      std::ofstream packageOut(args.packageCborPath, std::ios::binary);
      if(!packageOut) {
        throw std::runtime_error("failed to open package file '" + args.packageCborPath.string() + "'");
      }
      packageOut.write(
        reinterpret_cast<const char*>(bytes.data()),
        static_cast<std::streamsize>(bytes.size())
      );
      if(!packageOut) {
        throw std::runtime_error("failed to write package file '" + args.packageCborPath.string() + "'");
      }
    }

    std::cout << "module_identity: " << compiled.module.identity << "\n";
    std::cout << "spatial_program_identity: " << spatial.program.identity << "\n";
    std::cout << "spatial_executable_plan_identity: " << executable.plan.identity << "\n";
    std::cout << "target_contract_identity: " << metal.program.targetContractIdentity << "\n";
    std::cout << "target_max_threadgroup_local_memory_bytes: "
              << target.maxThreadgroupLocalMemoryBytes << "\n";
    std::cout << "target_default_threadgroup: "
              << target.defaultThreadgroupWidth << "x" << target.defaultThreadgroupHeight << "\n";
    std::cout << "target_pixel_storage_bytes: " << target.pixelStorageBytes << "\n";
    std::cout << "metal_program_identity: " << metal.program.identity << "\n";
    std::cout << "metal_package_identity: " << package.identity << "\n";
    std::cout << "metal_source_identity: " << metal.program.sourceIdentity << "\n";
    std::cout << "source_byte_length: " << metal.program.sourceByteLength << "\n";
    for(const auto& resource : package.resources) {
      std::cout << "resource: slot=" << resource.slot
                << " kind=" << static_cast<unsigned int>(resource.kind)
                << " name=" << resource.name
                << " type=" << resource.type.spelling
                << " transfer=" << resource.transfer
                << " range=" << resource.range
                << " lifetime=" << resource.lifetime
                << "\n";
    }
    for(const auto& function : package.functions) {
      std::cout << "function: " << function.functionName
                << " pass=" << function.passName
                << " axis=" << function.axis
                << " stencil=" << function.stencilFunction
                << " input_slot=" << function.inputSlot
                << " output_slot=" << function.outputSlot
                << " radius=" << function.radius
                << " threadgroup=" << function.threadgroupWidth << "x" << function.threadgroupHeight
                << " local_memory_bytes=" << function.threadgroupLocalMemoryBytes
                << " local_cache=" << (function.usesThreadgroupLocalCache ? "true" : "false")
                << "\n";
    }
    return 0;
  } catch(const std::exception& error) {
    std::cerr << "ocl-phos-prism-metal-source: " << error.what() << "\n";
    return 1;
  }
}
