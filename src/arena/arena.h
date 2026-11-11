// SPDX-License-Identifier: Apache-2.0
/// \file
/// The bump arena every kernel allocates from (P7, decision 4).
///
/// The module's linear memory holds the stack, then static data, then the arena from __heap_base up. JS sets the
/// arena's ceiling once per instance from the memory budget (arena_init); the arena grows linear memory on demand
/// up to that ceiling and never past it. Linear memory never shrinks, so giving memory back means JS drops the
/// instance. Nothing is freed one by one: JS resets the arena, or releases to a mark, between batches.
#pragma once

#include <stdint.h>

namespace paris::arena {

/// A pointer into linear memory, or 0 when the arena cannot hold n more bytes at that alignment. Never traps.
uint32_t alloc(uint32_t n, uint32_t align);

/// The arena's top, and giving back everything allocated since: a kernel's scratch tables live between the two.
uint32_t mark();

/// Gives back everything allocated since `mark` was taken. A mark outside what is allocated is ignored.
void release(uint32_t mark);

/// Typed room for n objects of T, or nullptr. The arena never hands out address 0, so null means "no room".
template <typename T>
inline T* alloc_array(uint32_t n) {
  const uint64_t bytes = static_cast<uint64_t>(n) * sizeof(T);
  if (bytes > 0xffffffffull) return nullptr;
  return reinterpret_cast<T*>(static_cast<uintptr_t>(alloc(static_cast<uint32_t>(bytes), alignof(T) < 16 ? 16 : alignof(T))));
}

/// Gives back, when it goes out of scope, everything allocated while it lived: a kernel's scratch, on every return
/// path.
class Scope {
 public:
  Scope() : mark_(mark()) {}
  ~Scope() { release(mark_); }
  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;

 private:
  uint32_t mark_;
};

}  // namespace paris::arena
