// SPDX-License-Identifier: Apache-2.0
#include "arena.h"

#include "../status/status.h"

// wasm-ld places this symbol at the first byte past the stack and static data.
extern "C" unsigned char __heap_base;

namespace {

constexpr uint64_t kPage = 65536;
// The module declares a 1 GiB maximum (`tools/build/build.mjs`); a ceiling above it could never be reached.
constexpr uint64_t kHardLimit = 1ull << 30;

uint32_t g_base = 0;
uint32_t g_top = 0;
uint32_t g_limit = 0;

uint64_t memory_bytes() { return static_cast<uint64_t>(__builtin_wasm_memory_size(0)) * kPage; }

// Grows linear memory to cover `end`; false when the engine refuses (memory.grow answers -1). It grows by at least
// what it has (up to 64 MB at a time, and never past the ceiling): an engine's grow costs far more than the bytes it
// adds, and an aggregate that makes millions of groups would otherwise grow a few pages thousands of times.
bool ensure(uint64_t end, uint64_t limit) {
  const uint64_t have = memory_bytes();
  if (end <= have) return true;
  const uint64_t pages = (end - have + kPage - 1) / kPage;
  uint64_t step = have / kPage;
  if (step > 1024) step = 1024;
  uint64_t want = pages > step ? pages : step;
  const uint64_t room = limit > have ? (limit - have + kPage - 1) / kPage : 0;
  if (want > room && room >= pages) want = room;
  if (__builtin_wasm_memory_grow(0, static_cast<uint32_t>(want)) != static_cast<uint32_t>(-1)) return true;
  return want != pages && __builtin_wasm_memory_grow(0, static_cast<uint32_t>(pages)) != static_cast<uint32_t>(-1);
}

}  // namespace

namespace paris::arena {

uint32_t alloc(uint32_t n, uint32_t align) {
  if (g_base == 0 || align == 0 || (align & (align - 1)) != 0 || align > kPage) return 0;
  const uint64_t start = (static_cast<uint64_t>(g_top) + align - 1) & ~static_cast<uint64_t>(align - 1);
  const uint64_t end = start + n;
  if (end > g_limit) return 0;
  if (!ensure(end, g_limit)) return 0;
  g_top = static_cast<uint32_t>(end);
  return static_cast<uint32_t>(start);
}

uint32_t mark() { return g_top; }

void release(uint32_t mark) {
  if (mark >= g_base && mark <= g_top) g_top = mark;
}

}  // namespace paris::arena

// Sets the arena to begin past static data with room for `initial` bytes now and at most `ceiling` bytes ever.
// Called once per instance; a second call starts the arena over with the new sizes.
PARIS_EXPORT("arena_init") int32_t arena_init(uint32_t initial, uint32_t ceiling) {
  const uint64_t base = (reinterpret_cast<uintptr_t>(&__heap_base) + 15) & ~static_cast<uint64_t>(15);
  uint64_t limit = base + ceiling;
  if (limit > kHardLimit) limit = kHardLimit;
  uint64_t want = base + initial;
  if (want > limit) want = limit;
  if (!ensure(want, want)) return paris::kNoMemory;
  g_base = static_cast<uint32_t>(base);
  g_top = g_base;
  g_limit = static_cast<uint32_t>(limit);
  return paris::kOk;
}

PARIS_EXPORT("arena_alloc") uint32_t arena_alloc(uint32_t n, uint32_t align) { return paris::arena::alloc(n, align); }

PARIS_EXPORT("arena_reset") void arena_reset() { g_top = g_base; }

PARIS_EXPORT("arena_mark") uint32_t arena_mark() { return paris::arena::mark(); }

// A mark outside what is allocated now is ignored: releasing to it could hand out memory still in use.
PARIS_EXPORT("arena_release") void arena_release(uint32_t mark) { paris::arena::release(mark); }

PARIS_EXPORT("arena_used") uint32_t arena_used() { return g_top - g_base; }

PARIS_EXPORT("arena_capacity") uint32_t arena_capacity() { return g_limit - g_base; }

PARIS_EXPORT("kernel_abi") uint32_t kernel_abi() { return PARIS_KERNEL_ABI; }
