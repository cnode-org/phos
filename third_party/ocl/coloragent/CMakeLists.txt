cmake_minimum_required(VERSION 3.20)

project(ocl_coloragent VERSION 0.1.0 LANGUAGES CXX)

if(NOT TARGET ocl_digest)
  add_subdirectory(../digest ${CMAKE_CURRENT_BINARY_DIR}/digest)
endif()

if(NOT TARGET ocl_resource)
  add_subdirectory(../resource ${CMAKE_CURRENT_BINARY_DIR}/resource)
endif()

add_library(ocl_coloragent STATIC
  src/coloragent.cpp
  src/coloragent_c.cpp
  src/color_program.cpp
  src/icc_lut.cpp
  src/transform.cpp
  src/transform_compiler.cpp
  src/transform_program.cpp
)

target_include_directories(ocl_coloragent
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_compile_features(ocl_coloragent PUBLIC cxx_std_20)
target_link_libraries(ocl_coloragent PRIVATE ocl_digest ocl_resource)
target_compile_definitions(ocl_coloragent
  PRIVATE
    OCL_COLORAGENT_PROFILE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/profiles"
)

if(MSVC)
  target_compile_options(ocl_coloragent PRIVATE /W4)
else()
  target_compile_options(ocl_coloragent PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(ocl_coloragent_cli
  tools/ocl-coloragent.cpp
)
set_target_properties(ocl_coloragent_cli PROPERTIES OUTPUT_NAME ocl-coloragent)
target_link_libraries(ocl_coloragent_cli PRIVATE ocl_coloragent)
target_compile_features(ocl_coloragent_cli PRIVATE cxx_std_20)

add_executable(ocl_coloragent_profile_program_export
  tools/ocl-coloragent-profile-program-export.cpp
)
set_target_properties(ocl_coloragent_profile_program_export PROPERTIES
  OUTPUT_NAME ocl-coloragent-profile-program-export
)
target_link_libraries(ocl_coloragent_profile_program_export PRIVATE ocl_coloragent ocl_digest ocl_resource)
target_compile_features(ocl_coloragent_profile_program_export PRIVATE cxx_std_20)

option(OCL_COLORAGENT_BUILD_TESTS "Build OCL ColorAgent tests" ON)

if(OCL_COLORAGENT_BUILD_TESTS)
  enable_testing()
  add_executable(ocl_coloragent_test
    tests/coloragent_icc_test.cpp
  )
  target_link_libraries(ocl_coloragent_test PRIVATE ocl_coloragent ocl_digest ocl_resource)
  target_compile_definitions(ocl_coloragent_test
    PRIVATE
      OCL_COLORAGENT_PROFILE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/profiles"
  )
  set(OCL_COLORAGENT_TEST_CASES
    colorProgramBoundaryExcludesAuthoredToolVocabulary validatesConformantBytes repairsTrailingBytes
    rejectsMalformedBytes rejectsInvalidTagExtent rejectsInvalidHeaderFacts rejectsInvalidTagTableShape
    rejectsFuzzedValidationEdges rejectsMissingRequiredTags rejectsMissingCopyrightTag rejectsInvalidCopyrightTag
    unsupportedProfilesMustPassCommonRequiredTags characterizesValidatedIccIndependentlyOfRecognitionAndExecution
    validatesIcc2ProfilesAsUnsupportedProfileModel parsesHeaderAndTextTags inspectsRgbMatrixAndSharedToneCurves
    verifiesDistributedProfileManifest generatedProfilesMatchDistributedPayloads rejectsDistributedProfileManifestDrift
    manifestFilenameDoesNotDriveRecognition loadsExternalProfileFixtureManifest rejectsExternalProfileFixtureManifestDrift
    recognizesNamedProfiles recognitionUsesXyTolerance recognitionRequiresChromaticAdaptationSemantics
    recognizesLegacyMatrixProfilesWithoutChad recognizesNormalRommProfile recognizesAcesCgProfile recognizesAdobeCmykProfile
    transformsDefaultDecodedSamplesThroughExplicitTarget executesTetrahedralLutInterpolation
    directA2BEvaluatorHonorsClutInterpolation parsesRgbA2BAsGenericPipeline parsesPcsToCmykB2AAsGenericPipeline
    compilesSourceIccMatrixTransform lowersMatrixTrcTransformToColorProgramTargetSourcePath
    lowersSampledTrcTransformProgramToSymbolicColorProgramResources lowersMatrixTrcIccToMetalCallableColorFragment
    lowersRgbLutIccTransformProgramToColorProgram lowersRgbLutIccToMetalCallableColorFragment
    transformProgramReferenceFixtureMatchesRuntime executesBoundedCmykDestinationProfile
    writesGeneratedMatrixTrcProfileArtifacts evaluatesLegacyA2BLutProfiles evaluatesMabA2BStageCombinations
    writesGeneratedSampledProfileArtifacts writesGeneratedSampledColorProgramProfileArtifacts buildsProfileGamutMeshes
    exposesGeneratedProfileCAbi reportsColorAgentCAbiVersions exposesPreparedPresentationDestinationCAbi
    exposesOpaqueTransformCAbi rejectsUnsupportedTransformContracts
    executesGenericColorProgramPrimitives scalarColorProgramUsesF64Parameters executesGenericComparisonPredicates
    executesGenericMaskAndSelectionPrimitives executesColorProgramScalarProof transferTableCurvesMaterializePhysicalResources
    clut3dColorProgramExecutesAndExportsSymbolicResource colorProgramParameterBindingKindsDefineValueSemantics
    describesGeneratedCpuCompileTargetAndSourceArtifact colorAgentRuntimeLoadsCborAndExecutesScalarF32
    colorSpaceCborRoundTripsOwnerVariants plansExactUnnamedIccMaterialWithoutNameDependentDestination
    plansBackendManagedLayerContentRealization validatesDestinationCandidateConformanceFixture
    colourExecutionPlanningRejectsMissingDestination colourExecutionPlanningRejectsArbitraryNclxWithoutMaterial
    colourExecutionPlanningRejectsMissingPhysicalDisplayAndUnsupportedRepresentation readsColourSamplePcsAndProofCmyk
    preparedColourSampleReadoutReusesStableMaterialForManyReads convertsD50XyzToLabWithReferenceValues
    colourSampleReadoutRejectsMissingOrUnsupportedProfiles
  )
  foreach(OCL_COLORAGENT_TEST_CASE IN LISTS OCL_COLORAGENT_TEST_CASES)
    add_test(
      NAME "ocl_coloragent.${OCL_COLORAGENT_TEST_CASE}"
      COMMAND ocl_coloragent_test --case "${OCL_COLORAGENT_TEST_CASE}"
    )
    set_tests_properties("ocl_coloragent.${OCL_COLORAGENT_TEST_CASE}" PROPERTIES LABELS "coloragent")
  endforeach()

  if(APPLE)
    enable_language(OBJCXX)
    find_library(OCL_COLORAGENT_METAL_FRAMEWORK Metal REQUIRED)
    find_library(OCL_COLORAGENT_FOUNDATION_FRAMEWORK Foundation REQUIRED)
    add_executable(ocl_coloragent_callable_metal_test
      tests/coloragent_callable_metal_test.mm
    )
    target_link_libraries(
      ocl_coloragent_callable_metal_test
      PRIVATE
        ocl_coloragent
        ocl_digest
        ocl_resource
        ${OCL_COLORAGENT_METAL_FRAMEWORK}
        ${OCL_COLORAGENT_FOUNDATION_FRAMEWORK}
    )
    target_compile_features(ocl_coloragent_callable_metal_test PRIVATE cxx_std_20)
    target_compile_definitions(ocl_coloragent_callable_metal_test
      PRIVATE
        OCL_COLORAGENT_PROFILE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/profiles"
    )
    add_test(NAME ocl_coloragent_callable_metal_test COMMAND ocl_coloragent_callable_metal_test)
  endif()
endif()
