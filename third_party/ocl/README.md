# Bootstrap native dependencies

The current Phos implementation consumes OCL Digest, Resource and ColorAgent
contracts for identity, deterministic artifact encoding and characterized
colour-program lowering.

These sources are included temporarily so this repository can build and test
as an independent checkout. They are copied from the OpenColorLab laboratory
repository and are not part of the Phos language surface. The intended
long-term arrangement is to consume separately versioned dependency
repositories or packages once those boundaries are published.
