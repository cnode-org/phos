# Proposition: Phos

Status: architectural proposition and syntax sketch, not an accepted contract or implementation plan.

Updated: 2026-09-06

## Purpose

Phos is a small typed language for defining portable photographic computation,
with aPICT colour methods as its first and strongest use case.

It is intended to make authored method mathematics:

- readable;
- exactly versioned;
- independently testable;
- user-definable where product policy permits;
- portable across semantic consumers and target backends;
- separable from UI, storage and physical GPU topology.

Phos is not an editor, revision format, shader assembly language, RIG document,
PRISM pass graph or ICC container description.

The normative compiler boundary is
[`phos/compiler.md`](compiler.md).
This proposition is the architectural/syntax rationale around that evolving
contract.

## Architectural Position

The current OCL architecture distinguishes semantic resolution from target
preparation.

For PICTx colour:

```text
PICTx authored state
    -> exact Phos aPICT methods
    -> ResolvedPICTxCompilation
    -> backend-neutral ColorAgent colour computation
    -> InstrumentProgram when embedded in RIG
    -> PRISM Compiler(target/device)
    -> ColorAgent/Phos target artifact
    -> whole-program Executable
    -> Runtime / Realization
```

For a standalone PICTx derivative such as a revision-effective ICC, the same
PICTx/Phos semantic meaning may be lowered through ColorAgent's ICC machinery
without requiring RIG/PRISM.

For spatial/instrument computation:

```text
authored producer payload in RIG
    -> producer semantic resolver
    -> typed Phos method(s) where used
    -> backend-neutral resolved computation
    -> InstrumentProgram
    -> PRISM Compiler(target/device)
    -> producer target artifact where required
    -> whole-program Executable
```

The key rule is:

> Phos method boundaries and producer boundaries are semantic ownership
> boundaries. They do not prescribe PRISM kernel, dispatch or materialization
> topology.

## Ownership

| Concern | Owner |
| --- | --- |
| aPICT catalogue, authored order and parameter meaning | PICTx |
| Exact method mathematics | Versioned Phos module |
| Typed language, parsing, type/effect checking and source identity | Phos |
| Characterized colour-operation semantics and ICC realization | ColorAgent |
| Authored spatial graph/geometry/placement | RIG |
| `.rig -> InstrumentProgram` semantic resolution | PRISM Resolver + owning producer resolvers |
| Whole-program target planning, fusion, materialization and physical binding allocation | PRISM Compiler |
| Resident execution, Realizations and publication | PRISM Runtime |
| Physical GPU resources, pipelines, hazards and Submissions | `ocl_gpu` |
| UI/tool/Draft state | Studio |

Phos does not acquire another owner's semantics merely because it expresses the
method mathematics.

## Semantic Resolution Before Target Artifacts

A producer may use Phos at two different stages which must not be confused.

### Semantic stage

Authored state plus exact Phos method identity resolves into backend-neutral
computation meaning and requirements.

For a colour method this may include:

```text
input/output characterized domain
method identity
ordered operations
parameter descriptors
context/resource dependencies
numerical/conformance contract
```

For spatial methods it may additionally include:

```text
typed inputs/outputs
coordinate mapping
locality / halo
ordering
whole-input requirements
sampling / boundary behavior
purity / determinism
specialization declarations
```

This meaning may enter `InstrumentProgram`.

### Target stage

Later, PRISM Compiler may ask the producer implementation/Phos target for a
target-specific artifact compatible with the already-resolved meaning.

Examples include:

```text
MSL callable/source artifact
SPIR-V/Vulkan artifact
CPU/JIT artifact
ColorAgent callable package
```

A target artifact may declare symbolic resources and binding interfaces. It does
not assign final Metal texture slots, Vulkan descriptor bindings, dispatch
geometry or materialization points. Those belong to whole-program PRISM
compilation and the GPU substrate.

Therefore:

```text
Phos typed module
!= resolved producer computation
!= InstrumentProgram
!= producer target artifact
!= PRISM Executable
!= gpu::ComputePipeline
```

## PICTx Domain Planning

An aPICT declares the colour domain in which its authored method is defined. It
does not independently select a concrete RGB working space merely because its
method accepts `rgb`.

Phos should support exact semantic colour types such as:

```text
rgb
xyz
lab
cmyk
```

with their actual characterization supplied by the owning PICTx/ColorAgent
contract.

The PICTx resolver/compiler can form maximal compatible operating regions over
its ordered aPICT stack:

```text
PICTx XYZ input
    -> XYZ region
    -> selected characterized RGB region
    -> Lab region
    -> terminal XYZ region
```

If no active method requires RGB, no RGB region is necessary. If no method
requires Lab, no Lab conversion is necessary.

A method should request properties it semantically needs rather than bake in an
incidental working basis:

```phos
requires {
    transfer: linear
    range: extended
    properties: [luma]
}

let y = dot(color, working.luma)
```

Possible resolved properties include:

```text
working.luma
working.white
working.rgb_to_xyz
working.xyz_to_rgb
working.range
```

Only facts with precise portable meanings should become language-visible.

## Canonical And Alternate Methods

A module may expose a canonical method and explicitly certified alternate
realizations. They are not interchangeable merely because they share a friendly
name.

Conceptually:

```phos
canonical fn apply_lab(color: lab) -> lab
realization of apply_lab fn apply_rgb(color: rgb) -> rgb
```

An alternate realization requires declared conformance against the canonical
method across the relevant characterized domains, numeric range and edge cases.
A visibly different method is a distinct method/version, not an optimization.

## Characterized CMYK

Phos may express a CMYK method, but `cmyk` always denotes an exact characterized
device/separation domain rather than an abstract universal working CMYK space.

Colourimetric equality alone is insufficient to establish equivalence of CMYK
methods because different K generation/separation may map to similar PCS colour.
Any canonical/alternate CMYK conformance needs both colourimetric and
separation-aware constraints.

This is another reason colour characterization belongs in explicit I/O/domain
contracts rather than a Photoshop-style document colour mode.

## Proposed Source Shape

Syntax remains exploratory. The semantic shape matters more than punctuation.

```phos
module huascita.channel_balance @ 1

requires {
    transfer: linear
    range: extended
}

parameter red: number {
    default: 0
    range: -1..1
}

parameter blue: number {
    default: 0
    range: -1..1
}

canonical fn apply_rgb(color: rgb) -> rgb {
    return color + rgb(red, 0, blue)
}
```

A compact syntax may later be admitted without changing the typed semantic
model.

## Types

The authored value system should remain small and explicit.

Candidate types include:

```text
bool
i32
number

vec2
vec3
vec4

rgb
xyz
lab
cmyk

fixed-size arrays
fixed-layout structs
```

Colour-bearing types and ordinary numeric vectors are distinct. `rgb` is not
merely `vec3` with a nicer spelling.

Spatial Phos work may require additional typed semantic resources such as image,
coverage, scalar/vector/depth fields or geometry handles. Those semantic types
must remain distinct from physical `gpu::Texture`/`gpu::Buffer` representation.
The exact vocabulary should be frozen only as actual instrument work requires
it.

The language should not initially expose pointers, manual allocation, mutable
global state, unbounded arrays, dynamic object shapes, arbitrary ambient texture
access, I/O, clocks, randomness or platform APIs.

## Constants, Parameters And Context

Phos distinguishes:

```text
constant
    part of exact method meaning/identity

parameter
    authored or runtime-bindable input with declared type/semantics

context/resource dependency
    resolved external or image-derived input with an explicit typed contract
```

For example:

```phos
const positive_ceiling: number = 1.45

parameter amount: number {
    default: 0
    range: -100..100
}

export struct ChromaStatistics {
    saturation90: number
    chroma90: number
    chroma_mean: number
}

context source_statistics: ChromaStatistics
```

A context declaration is not permission for hidden runtime callbacks. Every
resource/service dependency that can affect execution must be declared during
semantic resolution so InstrumentProgram/PRISM Compiler can reason about dependency,
purity, locality and validity.

Changing a compatible live parameter should update a Realization's coherent
binding snapshot without reparsing source or rebuilding unchanged pipelines.
Changing constants, types, resource layout, method selection or true
specialization may require new resolved/prepared work.

## Pure Colour Methods

Colour-local Phos functions are pure and expression-oriented.

```phos
fn chroma(color: rgb) -> number {
    return max(color) - min(color)
}

fn chroma_ratio(color: rgb) -> number {
    let high = max(color)

    return if high > epsilon {
        chroma(color) / high
    } else {
        0
    }
}
```

A conditional semantically evaluates only its selected branch. This matters for
guarded division, logs, roots and other partial functions.

Physical compilers may branch, predicate or select differently only when the
result and prohibited-intermediate behavior remain within the declared numeric
contract.

Functions should initially be pure, non-recursive, statically typed, bounded at
compile time, independently testable and inlineable.

## Spatial / Stateful Methods

Phos is not limited forever to colour-local aPICTs.

A spatial method may declare requirements such as:

```text
pointwise
neighbourhood + halo
whole-input
coordinate mapping
ordered/sequential evaluation
reduction
iterative/global solve
```

These are computational requirements, not GPU pass declarations.

For an ordered stroke operation, semantic meaning might be:

```text
source/resources
+ normalized deterministic InputStroke
+ operation parameters
+ defined initial state
    -> ordered computation
```

An implementation may checkpoint state for efficiency. Checkpoints remain
runtime/cache state, not authored method semantics.

## RIG / PRISM Integration

RIG owns authored graph placement, canvas/source/crop spatial semantics,
cel/plate boundaries and masks.

A producer resolver may use exact Phos methods to create a backend-neutral
resolved computation for `InstrumentProgram`.

PRISM Resolver terminates authored-model knowledge. PRISM Compiler then performs
whole-program output closure, fusion, materialization, target-artifact selection,
physical resource planning and binding allocation.

A Phos module must therefore never assume:

```text
one authored method = one kernel
one cel = one pass
one temporary image declaration = permanent materialization
one producer resource = one fixed backend slot
```

Current `phos/prism` pass-shaped bootstrap modules are implementation evidence,
not final architecture.

## GPU And Accepted Appearance

Live GPU realization is normally the appearance used to refine the photograph,
so it is the accepted appearance authority.

That does not mean ColorAgent or Phos owns the whole GPU executable. In a RIG,
the accepted GPU result is produced through PRISM Compiler/Runtime and may fuse
several producer computations into one physical region/kernel.

Producer target code and PRISM physical topology may change as long as the
resolved semantic result remains within the accepted numerical/appearance
contract.

CPU/reference and ICC paths are conformance/portable-realization mechanisms;
they are not automatically visually authoritative merely because they are CPU or
sealed formats.

## ICC Realization

PICTx may require a revision-effective ICC derivative independent of RIG.
ColorAgent owns ICC characterization/profile mechanics and the representability
or sampling machinery required to reproduce the resolved PICTx colour transform.

An ICC is derivative realization material, not Phos or PICTx authored state.

The compiler may choose matrix/TRC, structured ICC elements or sampled LUTs only
under the owning PICTx/ColorAgent conformance contract. A sampled LUT never
becomes the semantic source merely because it is convenient or necessary for an
ICC carrier.

## User Modules And Safety

User-defined Phos is untrusted input.

Validation should enforce bounded programme size/depth, no recursion or
unbounded iteration, bounded resources, finite constants/parameters, checked
indices/types/versions, explicit partial-function behavior, deterministic
execution, no ambient access and compilation/resource ceilings.

An invalid or unsupported module fails explicitly. It is never silently
substituted, partially executed or interpreted under a different version.

Signing, registry policy and UI trust presentation are separate from language
semantics.

## Repository Direction

The durable ownership direction is:

```text
cpp/phos
    typed language / methods / target lowering

cpp/pictx
    authored photographic colour semantics + semantic resolution

cpp/coloragent
    characterized colour computation + ICC + callable target artifacts

cpp/rig
    authored 2D graph/spatial semantics

cpp/prism
    Resolver / InstrumentProgram / Compiler / Runtime / Publication

cpp/gpu
    physical compute substrate
```

Exact source-tree files and target interfaces may evolve. The dependency and
semantic/physical boundaries are the point.

## Open Questions

- Canonical textual versus binary module encoding.
- Publisher/module identity syntax.
- Which colour/resource types are language-native versus standard-library types.
- The first complete working-characterization property set.
- GPU numeric/reproducibility rules per target family.
- Table and curve syntax.
- Bounded compile-time iteration.
- Imports, dependency identity and standard-library versioning.
- Inversion declarations.
- Whether derivative analysis is needed for optimization/ICC fitting.
- Exact spatial resource/port type vocabulary.
- Exact declarations for ordered/whole-input/iterative computation.
- User-module distribution and trust policy.

## Proposed Definition

> Phos is a safe typed language for defining portable photographic computation.
> PICTx and other producer contracts own authored meaning; Phos expresses exact
> method mathematics and declared requirements; ColorAgent owns characterized
> colour/ICC semantics; RIG owns authored spatial graph structure; and PRISM
> resolves and compiles the complete scene into target-specific resident
> execution without making method boundaries into permanent GPU topology.
