# Changelog

This file follows Keep a Changelog 1.1.0, and versions follow Semantic Versioning 2.0.0.

## Unreleased

### Added

- `tools/release/Dockerfile`, a toolchain image of LLVM 23.1.4 and Node.js 24.22.3 for linux/amd64 pinned by
  sha256, and `tools/release/build.sh`, which builds a release module in it from a read-only checkout.
- `--out <folder>` for `tools/build/build.mjs`, and `paris-kernels.wasm.sha256` beside every module it writes.

### Changed

- `tools/build/build.mjs --check` writes the module after the two builds compare equal.
- The workflow builds with the release image.

## 0.1.0 - 2026-11-11

### Added

- The kernels as paris-parquet ships them with kernel ABI 4: the arena, Snappy, LZ4, Zstandard and Brotli codecs,
  Parquet page decoding, predicates, grouped aggregation and the key sketch, join Bloom filters, and ORDER BY ranking.
- `tools/build/build.mjs`, which builds `dist/paris-kernels.wasm` and checks that two builds are byte equal.
- `tools/build/brotli-data.mjs`, which regenerates the Brotli dictionary and tables from the text of RFC 7932.
- A workflow that builds the module with clang and wasm-ld and checks the build is reproducible.
