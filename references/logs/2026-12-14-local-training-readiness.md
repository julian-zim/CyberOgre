# 2026-12-14 — Local training readiness

## Local paths and Signal parser

- Made the pipeline use `CYBEROGRE_HOME` when set, then `$DATA/CyberOgre`, then the original `src/` paths. Added ignore rules for generated artifacts in the repository fallback and documented how to reuse existing local weights.
- Implemented the Signal JSON Lines parser and reused message records across overlapping dataset windows. Added a check for insufficient samples before writing training and validation files.
- Verified syntax, whitespace, and dataset output from a synthetic export with out-of-order messages, a session gap, multiline text, and skipped events. Also checked malformed and ambiguous inputs.
- Read the local obfuscated export to verify the parser. Its sender labels vary across messages, so a usable export with consistent labels is needed for real training. Used synthetic text for pipeline verification.
