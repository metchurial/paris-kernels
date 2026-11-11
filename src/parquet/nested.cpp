// SPDX-License-Identifier: Apache-2.0
// A nested column's definition and repetition levels turned into Arrow-style lists (offsets and validity per depth),
// with the leaf values moved into their slots. The JS oracle is assemble in paris-parquet's
// `src/page/infrastructure/parquet/encoding.js`: reading the batch back row by row (a null list, an empty one, or one
// holding the next depth's slots) gives what it builds.
//
// Each level entry starts a slot at the depth its repetition level names, and goes deeper while the definition level
// says the list there is present and not empty: below threshold[d] the slot at depth d is null, at threshold[d] exactly
// it is an empty list. Entries that continue a list that is not open, or levels past their maxima, are kCorrupt, and JS
// reads the chunk with the oracle.
#include "../status/status.h"
#include "page.h"

namespace {

using namespace paris::parquet;

constexpr uint32_t kDetailNesting = 13;

inline void put_bit(uint8_t* bits, uint32_t at, bool on) {
  const uint8_t mask = static_cast<uint8_t>(1u << (at & 7));
  if (on) bits[at >> 3] |= mask;
  else bits[at >> 3] &= static_cast<uint8_t>(~mask);
}

template <typename T>
inline T* at_ptr(uint32_t p) {
  return reinterpret_cast<T*>(static_cast<uintptr_t>(p));
}

int32_t assemble(NestDesc& d) {
  const uint32_t depth = d.depth;
  if (depth == 0 || depth > kMaxNesting || d.max_def > 255) return paris::kBadArgument;
  const uint8_t* defs = at_ptr<const uint8_t>(d.defs);
  const uint8_t* reps = at_ptr<const uint8_t>(d.reps);
  const uint32_t* thresholds = at_ptr<const uint32_t>(d.thresholds);
  const uint32_t* offset_at = at_ptr<const uint32_t>(d.offsets);
  const uint32_t* validity_at = at_ptr<const uint32_t>(d.validity);
  uint32_t* counts = at_ptr<uint32_t>(d.counts);
  uint32_t* state = at_ptr<uint32_t>(d.state);
  int32_t* offsets[kMaxNesting];
  uint8_t* valid[kMaxNesting + 1];
  uint32_t slots[kMaxNesting + 1], start[kMaxNesting + 1];
  for (uint32_t k = 0; k < depth; k++) {
    offsets[k] = at_ptr<int32_t>(offset_at[k]);
    if (thresholds[k] >= d.max_def || (k && thresholds[k] <= thresholds[k - 1])) return paris::kBadArgument;
  }
  for (uint32_t k = 0; k <= depth; k++) {
    valid[k] = at_ptr<uint8_t>(validity_at[k]);
    start[k] = slots[k] = (d.flags & kNestFirst) ? 0 : state[k];
  }
  // the depth of the slot the previous entry made last: a new entry may continue lists down to there and no deeper
  uint32_t reach = (d.flags & kNestFirst) ? 0 : state[depth + 1];
  // a piece's slot j at depth k is bit (j - start + start % 8) of its bitmap: the first byte carries the bits before
  auto bit = [&](uint32_t k, uint32_t j) { return j - start[k] + (start[k] & 7); };
  uint32_t defined = 0;
  for (uint32_t i = 0; i < d.n; i++) {
    const uint32_t r = reps[i], def = defs[i];
    if (r > depth || def > d.max_def || ((d.flags & kNestFirst) && i == 0 && r != 0) || r > reach) {
      d.r_detail = kDetailNesting;
      return paris::kCorrupt;
    }
    uint32_t k = r;
    for (;; k++) {
      if (k == depth) {
        const bool here = def == d.max_def;
        put_bit(valid[k], bit(k, slots[k]), here);
        slots[k]++;
        defined += here;
        break;
      }
      const uint32_t slot = slots[k]++;
      offsets[k][slot - start[k]] = static_cast<int32_t>(slots[k + 1]);
      const bool present = def >= thresholds[k];
      put_bit(valid[k], bit(k, slot), present);
      if (!present || def == thresholds[k]) break;
    }
    reach = k;
  }
  if (d.flags & kNestLast) {
    for (uint32_t k = 0; k < depth; k++) offsets[k][slots[k] - start[k]] = static_cast<int32_t>(slots[k + 1]);
  }
  for (uint32_t k = 0; k <= depth; k++) {
    counts[k] = slots[k] - start[k];
    state[k] = slots[k];
  }
  state[depth + 1] = reach;
  if (defined != d.values_count) {
    d.r_detail = kDetailNesting;
    return paris::kCorrupt;
  }
  // the leaf's values, from dense to one per slot
  const uint8_t* src = at_ptr<const uint8_t>(d.values);
  uint8_t* dst = at_ptr<uint8_t>(d.leaf_out);
  const uint8_t* leaf_valid = valid[depth];
  const uint32_t width = d.width, leaf_slots = counts[depth], shift = start[depth] & 7;
  uint32_t v = 0;
  for (uint32_t j = 0; j < leaf_slots; j++) {
    const uint32_t b = j + shift;
    const bool here = (leaf_valid[b >> 3] >> (b & 7)) & 1;
    if (width == 0) {
      put_bit(dst, b, here && ((src[v >> 3] >> (v & 7)) & 1));
    } else if (here) {
      __builtin_memcpy(dst + static_cast<uint64_t>(j) * width, src + static_cast<uint64_t>(v) * width, width);
    } else {
      __builtin_memset(dst + static_cast<uint64_t>(j) * width, 0, width);
    }
    v += here;
  }
  return paris::kOk;
}

}  // namespace

// Assembles one nested chunk as `desc` (a NestDesc in the arena) describes; results are written where it says.
PARIS_EXPORT("nested_assemble") int32_t nested_assemble(NestDesc* desc) {
  desc->r_detail = 0;
  return assemble(*desc);
}
