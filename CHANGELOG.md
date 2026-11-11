# Changelog

This file follows Keep a Changelog 1.1.0, and versions follow Semantic Versioning 2.0.0.

## 0.1.0 - 2026-11-11

### Added

- The kernels as paris-parquet ships them with kernel ABI 4: the arena, Snappy, LZ4, Zstandard and Brotli codecs,
  Parquet page decoding, predicates, grouped aggregation and the key sketch, join Bloom filters, and ORDER BY ranking.
- `tools/build/build.mjs`, which builds `dist/paris-kernels.wasm` and checks that two builds are byte equal.
- `tools/build/brotli-data.mjs`, which regenerates the Brotli dictionary and tables from the text of RFC 7932.
- A workflow that builds the module with clang and wasm-ld and checks the build is reproducible.
