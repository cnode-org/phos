# OCL Resource

Native helpers for OCL resource frames.

`ocl_resource` owns the generic OCL byte wrapper:

```text
COLOR[version:u8][header_len:u32le][header_msgpack][payload_bytes]
```

It also owns the shared deterministic-CBOR value encoder/decoder specified by
[`docs/specifications/modules/resource/deterministic-cbor.md`](../../docs/specifications/modules/resource/deterministic-cbor.md).
Consumers such as ColorAgent, Phos and conformance tooling own their artifact
schemas; they do not fork the encoding profile.

It provides:

- immutable ref-counted byte providers with bounded reads and optional contiguous views;
- OCL magic/version/header-length prefix parsing;
- MessagePack header encode/decode for the supported OCL header subset;
- deterministic CBOR encode/decode for the supported OCL artifact value subset;
- base header validation;
- payload offset/length views;
- JSON rendering for diagnostics.

It does not know image codecs, transcoding, Pinlib placement,
SQLite, Focusd policy, or material lifecycles.

`OCLDataProviderCreateWithBytes` copies its input. Retain and release are
thread-safe; borrowed contiguous bytes remain immutable and valid only while
the caller holds a provider reference.

Build and test:

```sh
cmake -S cpp/resource -B build/cpp-resource
cmake --build build/cpp-resource
ctest --test-dir build/cpp-resource --output-on-failure
```
