// SPDX-License-Identifier: Apache-2.0
/// \file
/// What every kernel returns, and how a kernel function is exported.
///
/// A kernel never traps on bad input or on memory it cannot get: it returns one of these and JS decides what
/// happens next (slice further, take its own path, or refuse with the numbers). The values are part of the ABI;
/// paris-parquet's `src/page/infrastructure/kernels/loader.js` mirrors them as STATUS.
#pragma once

#include <stdint.h>

namespace paris {

/// What a kernel reports. Every kernel that can fail returns one of these as an `int32_t`.
enum Status : int32_t {
  /// the kernel did what was asked
  kOk = 0,
  /// the arena cannot hold what was asked for
  kNoMemory = 1,
  /// the input contradicts itself: a run reaches past the end of the bytes, a header does not fit 31 bits
  kCorrupt = 2,
  /// an argument no valid input could produce, such as a bit width above 32
  kBadArgument = 3,
  /// the kernel cannot do this exactly as JS would (text JS reads differently from its bytes): JS does it instead
  kDecline = 4,
};

}  // namespace paris

/// The ABI version JS checks before using an instance; bump it when a signature or status meaning changes.
#define PARIS_KERNEL_ABI 4

/// Exports the function it precedes from the WebAssembly module under `name`, with C linkage.
#define PARIS_EXPORT(name) extern "C" __attribute__((export_name(name), visibility("default")))
