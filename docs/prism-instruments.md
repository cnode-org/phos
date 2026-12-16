# Phos PRISM Instruments

This directory contains spatial/render Phos instrument work intended to
contribute producer-owned computation semantics and computational requirements to
RIG/PRISM.

PRISM is the **Parametric Rendering Instrument Supervisor Module**. RIG owns the
authored invocation and graph position of admitted instrument/producer content;
the owning instrument contract defines its computation; PRISM Resolver turns
that meaning into backend-neutral `InstrumentProgram`; PRISM Compiler then decides
whole-program fusion, materialization and physical kernel/dispatch topology.

An instrument may declare semantic requirements such as:

```text
inputs / outputs
coordinate mapping
neighbourhood / halo
boundary policy
ordering
specialization / dynamic parameters
required intermediate observability where genuinely semantic
```

Those requirements do not imply that authored cel/instrument topology maps
structurally to GPU passes. Under ADR 0040, one instrument may disappear into
surrounding fused work, map to one kernel, or require several physical stages;
one physical kernel may contain work from several authored objects/producers.

Individual `.phos` files in this directory define instrument computation, not
cels, plates, Session state, GPU resource slots or publication semantics.

The current bootstrap modules and compiler predate the final PRISM Compiler/
Executable architecture. They are useful implementation evidence and algorithmic
reference, but their current declarative pass/package shape is **not** the
foundational `InstrumentProgram` or physical execution vocabulary.

Blur remains a useful neighbourhood proof because it exposes halo, boundary,
separable algorithm structure and temporary/recomputation trade-offs.

Current draft modules include:

- `gaussian_blur@v0.phos`, declared as `instrument gaussianBlur`; its current
  bootstrap representation uses a separable two-stage implementation with
  topology-level `max_radius`, live `sigma`, clamp-to-edge boundary handling and
  axis-specific neighbourhood requirements.
- `box_blur@v0.phos`, declared as `instrument boxBlur`; it exercises the same
  current separable-stencil implementation family with constant-one weights.

The current compiler path validates that experimental instrument description and
can emit a bootstrap Metal package. Future integration must lower admitted
instrument semantics through:

```text
RIGDocument
  -> Resolver
  -> InstrumentProgram
  -> PRISM Compiler
  -> opaque Executable
  -> Runtime / Realization
```

without promoting the bootstrap pass graph or Metal package shape into durable
RIG/PRISM architecture.
