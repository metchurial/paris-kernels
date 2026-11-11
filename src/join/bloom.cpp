// SPDX-License-Identifier: Apache-2.0
// Blocked Bloom filters (bloom.h): built from one join input's surviving keys and tested against another's, so rows
// with no partner are dropped before any hash table exists (Predicate Transfer, CIDR 2024; LIP, PVLDB 2017).
//
// A row whose key has a NULL is never added and never passes: a NULL key matches nothing in a join. The filter has no
// false negatives, so a row it drops cannot have had a partner; the rows it lets through by mistake (about 1% at ten
// bits a key) are dropped later by the exact hash table.
#include "bloom.h"

#include <wasm_simd128.h>

#include "../aggregate/aggregate.h"
#include "../status/status.h"

namespace {

using paris::agg::Column;
using paris::agg::Feed;
using paris::join::Bloom;

template <typename T>
inline T* ptr(uint32_t at) {
  return reinterpret_cast<T*>(static_cast<uintptr_t>(at));
}

constexpr uint32_t kPiece = 2048;
constexpr uint32_t kDetailArena = 2;
constexpr uint32_t kDetailText = 3;

// Parquet's eight salts: each word of a block takes its bit from the key's low 32 bits times its own odd constant.
alignas(16) constexpr uint32_t kSalt[8] = {0x47b6137bu, 0x44974d91u, 0x8824ad5bu, 0xa2b7289du,
                                           0x705495c7u, 0x2df1424bu, 0x9efc4947u, 0x5c6bfb31u};

// The grouping's hash picks a slice by its top bits, so the filter mixes it again: a slice's keys then still spread
// over every block instead of crowding the blocks its top bits would name.
inline uint64_t remix(uint64_t h) {
  h ^= h >> 31;
  h *= 0x94d049bb133111ebull;
  h ^= h >> 29;
  return h;
}

inline uint32_t block_of(uint64_t h, uint32_t nblocks) {
  return static_cast<uint32_t>(((h >> 32) * static_cast<uint64_t>(nblocks)) >> 32);
}

// The eight bits a key sets, one per word, as two vectors. Wasm has no per-lane variable shift, so the bit positions
// come from a vector multiply and the bits are made one word at a time.
inline void mask_of(uint64_t h, v128_t* lo, v128_t* hi) {
  const v128_t key = wasm_i32x4_splat(static_cast<int32_t>(static_cast<uint32_t>(h)));
  const v128_t at_lo = wasm_u32x4_shr(wasm_i32x4_mul(key, wasm_v128_load(kSalt)), 27);
  const v128_t at_hi = wasm_u32x4_shr(wasm_i32x4_mul(key, wasm_v128_load(kSalt + 4)), 27);
  *lo = wasm_i32x4_make(1 << wasm_u32x4_extract_lane(at_lo, 0), 1 << wasm_u32x4_extract_lane(at_lo, 1),
                        1 << wasm_u32x4_extract_lane(at_lo, 2), 1 << wasm_u32x4_extract_lane(at_lo, 3));
  *hi = wasm_i32x4_make(1 << wasm_u32x4_extract_lane(at_hi, 0), 1 << wasm_u32x4_extract_lane(at_hi, 1),
                        1 << wasm_u32x4_extract_lane(at_hi, 2), 1 << wasm_u32x4_extract_lane(at_hi, 3));
}

struct Piece {
  uint32_t rows[kPiece];
  uint64_t hash[kPiece];
  uint8_t has_null[kPiece];
};

// Hashes a call's rows a piece at a time and hands each piece to `each(rows, hashes, has_null, len)`.
template <typename Each>
int32_t pieces(const Bloom* b, Feed* fd, Piece* pc, Each each) {
  const Column* keys = ptr<Column>(fd->keys);
  const uint32_t* domains = ptr<uint32_t>(b->key_domains);
  const uint32_t total = fd->sel ? fd->sel_n : fd->n;
  const uint32_t* sel = fd->sel ? ptr<uint32_t>(fd->sel) : nullptr;
  for (uint32_t from = 0; from < total; from += kPiece) {
    const uint32_t len = total - from < kPiece ? total - from : kPiece;
    for (uint32_t i = 0; i < len; i++) pc->rows[i] = sel ? sel[from + i] : from + i;
    const int32_t status = paris::agg::row_hashes(keys, domains, b->nkeys, pc->rows, len, pc->hash, pc->has_null);
    if (status != paris::kOk) {
      fd->r_detail = status == paris::kDecline ? kDetailText : kDetailArena;
      return status;
    }
    each(len);
  }
  return paris::kOk;
}

}  // namespace

// The piece buffer comes from the caller's staging block (a call's scratch, JS gives it back after the call).
PARIS_EXPORT("bloom_piece_bytes") uint32_t bloom_piece_bytes() { return sizeof(Piece); }

// Adds the keys of a call's rows (those in fd->sel when given) to the filter.
PARIS_EXPORT("bloom_add") int32_t bloom_add(Bloom* b, Feed* fd, uint32_t scratch) {
  Piece* pc = ptr<Piece>(scratch);
  uint8_t* blocks = ptr<uint8_t>(b->blocks);
  uint32_t added = 0;
  const int32_t status = pieces(b, fd, pc, [&](uint32_t len) {
    for (uint32_t i = 0; i < len; i++) {
      if (pc->has_null[i]) continue;
      const uint64_t h = remix(pc->hash[i]);
      uint8_t* blk = blocks + 32u * block_of(h, b->nblocks);
      v128_t lo, hi;
      mask_of(h, &lo, &hi);
      wasm_v128_store(blk, wasm_v128_or(wasm_v128_load(blk), lo));
      wasm_v128_store(blk + 16, wasm_v128_or(wasm_v128_load(blk + 16), hi));
      added++;
    }
  });
  b->r_count = added;
  return status;
}

// Tests a call's rows (those in fd->sel when given): bit r of `bits` is set where row r's key may be in the filter.
// The bits of rows not tested stay 0.
PARIS_EXPORT("bloom_test") int32_t bloom_test(Bloom* b, Feed* fd, uint32_t scratch, uint8_t* bits) {
  Piece* pc = ptr<Piece>(scratch);
  const uint8_t* blocks = ptr<uint8_t>(b->blocks);
  __builtin_memset(bits, 0, (fd->n + 7) / 8);
  uint32_t passed = 0;
  const int32_t status = pieces(b, fd, pc, [&](uint32_t len) {
    for (uint32_t i = 0; i < len; i++) {
      if (pc->has_null[i]) continue;
      const uint64_t h = remix(pc->hash[i]);
      const uint8_t* blk = blocks + 32u * block_of(h, b->nblocks);
      v128_t lo, hi;
      mask_of(h, &lo, &hi);
      const v128_t miss = wasm_v128_or(wasm_v128_andnot(lo, wasm_v128_load(blk)), wasm_v128_andnot(hi, wasm_v128_load(blk + 16)));
      if (wasm_v128_any_true(miss)) continue;
      const uint32_t r = pc->rows[i];
      bits[r >> 3] |= static_cast<uint8_t>(1u << (r & 7));
      passed++;
    }
  });
  b->r_count = passed;
  return status;
}

// Intersects two filters of the same size: a key passes the result only where it passes both. A side that receives
// filters from several neighbours of the transfer tree tests one filter instead of each.
PARIS_EXPORT("bloom_and") int32_t bloom_and(Bloom* into, const Bloom* other) {
  if (into->nblocks != other->nblocks) return paris::kBadArgument;
  uint8_t* a = ptr<uint8_t>(into->blocks);
  const uint8_t* b = ptr<uint8_t>(other->blocks);
  for (uint32_t i = 0; i < into->nblocks * 2; i++) {
    wasm_v128_store(a + 16 * i, wasm_v128_and(wasm_v128_load(a + 16 * i), wasm_v128_load(b + 16 * i)));
  }
  return paris::kOk;
}
