# OCL ColorAgent

`ocl_coloragent` owns portable ICC validation, exact normalized-profile identity,
named profile registry, and ColorAgent profile machinery. It does not depend on
source containers, Colordisk, Pinlib, library rows, or platform profile
discovery.

Current scope:

- bounded structural ICC validation;
- deterministic trailing-byte repair when the declared ICC extent is unique;
- `icc-*` identity over normalized bytes only;
- bounded header/tag parsing and basic inspection of text, XYZ, and tone-curve
  tags;
- explicit distributed-profile manifest loading and verification;
- external-profile fixture manifest loading for non-distributed recognition
  provenance;
- named recognition for the current built-in RGB matrix/TRC profiles;
- generated matrix/TRC and sampled ICC profile writing;
- opaque agent/profile/transform handles;
- transform construction and current RGB/RGBA/gray buffer/image execution.

The public transform ABI is being reset around explicit source and destination
profiles, explicit pixel descriptors, and general ColorAgent status reporting.
Colordisk owns source-container evidence and missing-profile assumptions before
it calls ColorAgent.
