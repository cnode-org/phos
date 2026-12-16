---
date: 2026-08-31
status: draft
implementation: partial
amended: 2026-09-06
---

# Phos Compiler

Phos is the shared typed authoring language and compiler used by OCL producers.
It is not synonymous with ColorAgent and it is not restricted to colour-local
programs.

Producer-owned authored semantics select Phos methods. Phos parses, types and
lowers those methods into the representation/artifact requested by the owning
consumer. RIG and PRISM do not acquire the semantic meaning of a Phos-authored
method merely because that method participates in a RIG.

PRISM is the enclosing whole-scene compiler/runtime for resolved RIG computation.
It does not replace producer ownership or make a producer's current pass
implementation into permanent RIG/PRISM topology.

## Compiler Boundary

The generic Phos compilation layers are:

```text
producer-owned method definition
  -> producer semantic resolution
  -> typed Phos compilation request
  -> typed Phos module/program
  -> selected target family
  -> target artifact / resolved computation contribution
```

Phos owns:

- source parsing, module loading and normalized source identity;
- module-class, declaration, type and effect validation;
- typed functions, expressions, parameters, contexts, ports and resources;
- source-to-typed-IR compilation;
- target-capability validation;
- expression lowering into a selected target representation/artifact;
- diagnostic mappings from target operations to typed expressions and source
  spans.

Phos does not own:

- PICTx stack meaning, aPICT parameter meaning or revision policy;
- RIG graph storage, cel order, masks, compositing or authored spatial geometry;
- whole-RIG dependency closure, fusion, materialization or physical dispatch
  topology;
- PRISM Runtime scheduling, residency, Realization or publication;
- ColorProgram operation semantics, validation or execution;
- ColorAgent backend/runtime ownership;
- application UI or storage.

## Module Classes

A Phos module declares a class whose effects determine its eligible consumers and
targets.

### aPICT

An aPICT method is colour-local. Once its declared producer context has been
resolved, one output colour depends only upon one input colour, declared
parameters, immutable runtime context values and declared colour resources.

An aPICT method may target ColorAgent's characterized colour-computation model.
The colour-local target rejects coordinate access, neighbourhood reads, masks,
image resources, spatial passes/threadgroup declarations and other spatial
effects not admitted by the target contract.

PICTx owns authored aPICT order and parameter semantics. ColorAgent owns the
meaning and realization contract of the resolved characterized colour
computation. Phos owns the typed method definition/lowering between them.

### Spatial / instrument methods

Spatial photographic methods may declare typed inputs/outputs, coordinates,
neighbourhood access, halos, boundary behaviour, ordered evaluation requirements,
resources and specialization/dynamic parameters.

The semantic owner of an instrument/method defines what those declarations mean.
RIG owns an admitted invocation's authored placement and boundary semantics.
PRISM Resolver incorporates the resolved computation and requirements into
backend-neutral `InstrumentProgram`.

A spatial method's declarations are computational requirements, not a permanent
GPU pass graph. Under ADR 0040:

```text
one authored/resolved method
    -> zero, one or several physical kernels

one physical kernel
    -> work from one or several authored/resolved computations
```

Current Phos spatial modules may contain experimental `pass`, temporary-image,
stencil or threadgroup vocabulary used by the bootstrap compiler. Those forms are
implementation/research evidence. They must not become the final `InstrumentProgram` or
PRISM physical topology merely because the first Metal proof consumes them.

Additional module classes require an explicit owning/target contract; they do not
silently inherit aPICT or spatial behavior.

## Typed Phos Artifact

The frontend produces an immutable typed artifact containing at least:

```text
module class and exact module identity
entry methods and signatures
typed functions and expression graph
constants
runtime parameter declarations
runtime context declarations
typed ports and resources
domain/effect requirements
source-span diagnostic map
required target capabilities
```

Whitespace, comments and source paths are diagnostic. Executable types,
constants, expression order, entry methods and declared effects participate in
semantic identity as defined by the owning compilation contract.

The typed artifact is not a ColorProgram, InstrumentProgram, GPU pass graph, generated
shader source or runtime Executable.

## Producer Resolution Requests

A producer supplies authored meaning before target lowering.

### PICTx request

A resolved PICTx compilation request may state:

```text
PICTx document/version identity
ordered aPICT instance identities
exact Phos module and method identities
authored parameter bindings
producer-resolution context
selected method/domain contracts
source and terminal colour constraints
numeric/conformance policy
diagnostic provenance
```

PICTx owns that request. Phos validates/compiles the selected methods; PICTx does
not lower Phos expressions.

The resolved characterized colour computation supplied to RIG/PRISM remains
backend-neutral. Target-specific callable/code artifacts are requested later by
the enclosing PRISM Compiler for its selected target/device.

### RIG / spatial producer resolution

A RIG producer resolver may use Phos to resolve one producer-owned authored
payload into backend-neutral computation meaning and declared requirements such
as:

```text
producer/method semantic identity
typed inputs and outputs
parameters and producer-resolution context
resource/service dependencies
extent / coordinate behavior
locality / neighbourhood / halo
ordering / whole-input requirements
sampling / boundary behavior
dynamic and specialization descriptors
purity / determinism
observable semantic outputs
```

This contribution enters `InstrumentProgram` through PRISM Resolver.

It deliberately does **not** include:

```text
viewport / output scale / ROI
final target/device artifact
GPU resource slots
threadgroup/dispatch geometry
physical cache/materialization points
final pass decomposition
```

Output/ROI facts belong to external `OutputContract`; target artifacts and
physical planning belong to PRISM Compiler; residency/execution belongs to PRISM
Runtime.

## ColorAgent Target

A Phos ColorAgent target consumes typed colour-local methods plus the resolved
PICTx semantic request and produces ColorAgent-owned characterized computation or
an appropriate target artifact according to the stage at which it is invoked.

At semantic resolution:

```text
ResolvedPICTxCompilation
+ typed Phos aPICT methods
    -> backend-neutral characterized colour computation
```

At target preparation, the enclosing PRISM Compiler may ask the ColorAgent/Phos
producer implementation for a target-specific callable artifact compatible with
that already-resolved meaning.

Phos uses ColorAgent's public construction/embedding contracts. ColorAgent owns
the meaning of every emitted colour operation/artifact, but never receives or
parses Phos source as a substitute for those contracts.

PICTx owns method order and photographic domain-selection policy. Phos checks
method requirements and emits selected conversions explicitly. ColorAgent
validates and realizes those characterized conversions; it does not choose the
photographic working space.

If the selected Phos program requires an effect or primitive unavailable in the
requested target capability set, compilation fails with a structured
unsupported-target diagnostic.

## Spatial Target / Producer Artifact

For a spatial/instrument method, Phos may provide producer-owned target lowering
when PRISM Compiler requests it for a selected backend/device.

Conceptually:

```text
InstrumentProgram resolved computation
+ target/device capabilities
+ compiler-selected specialization
    -> producer implementation / Phos target
    -> symbolic target artifact + declared resources/bindings
    -> PRISM whole-program linkage
```

The target artifact may expose symbolic functions/resources and specialization
requirements. It does not assign final backend binding indices or own
whole-program fusion/materialization.

PRISM Compiler links target artifacts from several resolved computations, assigns
physical binding layout and derives the final opaque `Executable`.

A producer target artifact is therefore neither `InstrumentProgram` nor the final
`Executable`.

## Target Interfaces

The logical interfaces remain intentionally abstract while the bootstrap catches
up. They are closer to:

```cpp
TypedPhosModule compilePhosSource(...);

ResolvedColorComputation resolvePhosColor(...);
ProducerTargetArtifact compilePhosColorTarget(...);

ResolvedSpatialComputation resolvePhosSpatialMethod(...);
ProducerTargetArtifact compilePhosSpatialTarget(...);
```

Concrete C++ names may differ. The durable rules are:

- semantic resolution precedes target-specific PRISM compilation;
- backend-neutral InstrumentProgram does not contain target artifacts;
- producer target artifacts do not own final GPU binding layout or dispatch
  topology;
- Phos does not decide RIG compositing/session/runtime semantics.

## Compilation And Binding

Runtime-adjustable parameters occupy declared typed binding interfaces.
Changing compatible dynamic values does not reparse Phos source or rebuild
unchanged target pipelines merely because a slider changed.

A producer may distinguish dynamic values from specialization/structural facts.
PRISM Compiler decides how those declared requirements participate in a
whole-program `Executable`; PRISM Runtime supplies one coherent live
`BindingSnapshot` per Realization.

Producer-resolution changes may select different methods, constants, domains,
resources or semantic topology and therefore produce a different resolved
computation/InstrumentProgram as required.

## Dependency Direction

Conceptually:

```text
PICTx authored semantics
    -> Phos typed methods
    -> ColorAgent characterized computation / target artifact

RIG authored semantics
    -> producer resolver(s)
    -> InstrumentProgram
    -> PRISM Compiler
         -> producer target lowering (Phos/ColorAgent/etc.)
         -> whole-program Executable
    -> PRISM Runtime
```

ColorAgent must not depend on RIG or Studio. The Phos frontend must not depend on
one target backend. InstrumentProgram must not depend on target-specific Phos/ColorAgent
artifacts. PRISM Compiler may depend on producer implementation interfaces to
obtain target artifacts for already-resolved computations.
