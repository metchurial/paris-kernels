# syntax=docker/dockerfile:1.27.1@sha256:4edf897a3ffa55b89f906fc8cc78afdb3f1834cc9c7083565e611a8a7d5fe99e
# check=skip=FromPlatformFlagConstDisallowed
# SPDX-License-Identifier: Apache-2.0
# The toolchain that builds release modules: LLVM 23.1.4 from the LLVM project's release on GitHub, and Node.js
# 24.22.3 on Debian 13, for linux/amd64 on every host.

FROM --platform=$BUILDPLATFORM node:24.22.3-trixie-slim@sha256:af02d57b57719b9657a45199a79264a9437940cd55b3c7b3fc99615654f124a0 AS fetch
ADD --checksum=sha256:efdd1dbd089b99bfcfcde7b8eb1236163f2e88df5a981cca4f783ec9cb5e0378 \
  https://github.com/llvm/llvm-project/releases/download/llvmorg-23.1.4/LLVM-23.1.4-Linux-X64.tar.zst /llvm.tar.zst
RUN mkdir /opt/llvm \
  && node -e 'const z = require("node:zlib"); process.stdin.pipe(z.createZstdDecompress({ params: { [z.constants.ZSTD_d_windowLogMax]: 31 } })).pipe(process.stdout)' < /llvm.tar.zst \
  | tar -x -C /opt/llvm --strip-components=1 --wildcards \
    'LLVM-23.1.4-Linux-X64/bin/clang' 'LLVM-23.1.4-Linux-X64/bin/clang++' 'LLVM-23.1.4-Linux-X64/bin/clang-23' \
    'LLVM-23.1.4-Linux-X64/bin/lld' 'LLVM-23.1.4-Linux-X64/bin/wasm-ld' \
    'LLVM-23.1.4-Linux-X64/lib/clang/23/include/*'

# The release module is built on linux/amd64 on every host, so that a Mac and the workflow run the same binaries.
FROM --platform=linux/amd64 node:24.22.3-trixie-slim@sha256:af02d57b57719b9657a45199a79264a9437940cd55b3c7b3fc99615654f124a0
COPY --from=fetch /opt/llvm /opt/llvm
ENV PARIS_CLANG=/opt/llvm/bin/clang++ \
  PARIS_WASM_LD=/opt/llvm/bin/wasm-ld \
  LC_ALL=C \
  TZ=UTC
RUN /opt/llvm/bin/clang++ --version && /opt/llvm/bin/wasm-ld --version
