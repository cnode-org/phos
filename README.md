# Phos

Phos is a bounded, typed source language for authored photographic computation.

It is designed to express method mathematics and declared computational
requirements without becoming a shader language, an ICC syntax, a RIG document,
or a physical GPU instruction tape.

## What Phos provides

The current v0 implementation includes:

- a lexer and parser for typed Phos modules;
- semantic module identity and canonical source normalization;
- typed functions, expressions, parameters, contexts and requirements;
- static overload resolution and structured source-span diagnostics;
- bounded, pure, non-recursive function validation;
- a generic colour-computation lowering path;
- linked method instances with qualified parameter identities;
- experimental spatial/instrument module validation;
- bootstrap PRISM spatial planning and Metal source generation.

The language distinguishes semantic values such as `rgb`, `xyz`, `vec3`,
`mask3` and `rank3`. Physical precision, scratch registers, backend
resources and dispatch topology belong to later lowering or runtime layers.

## Semantic boundary

```text
Phos source
  -> typed Phos module
  -> semantic program
  -> selected target adapter
  -> target artifact
```

A Phos module is not a ColorProgram, an InstrumentProgram, a GPU executable or
a rendered image. PICTx and other producer contracts own authored meaning;
ColorAgent owns characterized colour-program semantics; PRISM owns whole-scene
resolution and physical execution planning.

The current implementation is intentionally transitional: the frontend,
generic lowering, ColorAgent lowering and bootstrap PRISM/Metal lowering still
share one native translation unit. The repository makes those target
boundaries explicit so they can be separated without changing Phos source
semantics.

## Build

Requirements:

- CMake 3.20 or newer;
- a C++20 compiler;
- Apple Metal frameworks for the optional callable-Metal test on macOS.

```sh
cmake -S . -B build
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

The current bootstrap build includes small OCL support libraries under
`third_party/ocl` for digest, resource framing and ColorAgent target
lowering. They are implementation dependencies, not part of the Phos language
surface. The intended future package boundary is a standalone Phos frontend
with separately versioned target adapters.

## Example

```phos
module example.exposure @ 1

parameter exposure_ev: number {
  default: 0
  range: -10..10
}

canonical fn apply_rgb(color: rgb) -> rgb
requires {
  input.transfer: linear
  input.range: extended
  output.transfer: linear
  output.range: extended
} {
  return color
}
```

The repository also contains authored aPICT examples under
`modules/apict/pictx` and experimental spatial modules under
`modules/prism`.

## Repository layout

```text
include/ocl/phos/phos.hpp       public C++ API
src/phos.cpp                    parser, typed IR and target lowering
tests/                          language and lowering conformance tests
tools/                          bootstrap PRISM/Metal source generator
modules/                        example Phos modules
docs/                           language and compiler design
third_party/ocl/                temporary native target dependencies
```

Read:

- [Phos language design](docs/phos-language.md)
- [Phos compiler boundary](docs/compiler.md)
- [PRISM instrument notes](docs/prism-instruments.md)

## Status

Phos v0 is an active compiler prototype. The colour-local typed language and
generic lowering path are exercised by conformance tests. Spatial/instrument
syntax and Metal generation remain bootstrap target work.
