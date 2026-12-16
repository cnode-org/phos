# OCL Digest

`ocl_digest` owns OCL fixed-width product digest formatting.

It provides streaming BLAKE3 hashing plus product encodings:

```text
base58b8  = base58(first 8 digest bytes)  = 64 bits
base58b12 = base58(first 12 digest bytes) = 96 bits
xxx-*     = 3-character product prefix plus base58b12
```

Prefixes are exactly three lowercase ASCII letters or digits. Product domains
can assign meanings such as `byt-*` for source-byte identity and `img-*` for
canonical pixel image identity without adding named digest helpers.

Callers feed bytes as streams. The source of those bytes can be a file, object
store value, LMDB value, network stream, or canonical pixel identity stream.

The vendored BLAKE3 C implementation under `vendor/blake3` comes from the
official BLAKE3 package. It is dual-licensed CC0-1.0 or Apache-2.0 and is built
in portable mode here; SIMD dispatch can be added later without changing the
OCL digest contract.
