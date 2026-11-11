// SPDX-License-Identifier: Apache-2.0
// A Parquet data page (or dictionary page) decoded straight into a column batch (P7, decision 5): levels, then
// values of any encoding, written as the batch's fixed-width values, bits, or 16-byte views over UTF-8 bytes. The JS
// oracle is decodeValues, readPage and assemble in paris-parquet's `src/page/infrastructure/parquet/encoding.js`; for
// every page this kernel accepts (kOk) the batch reads back, row by row, as what the oracle builds.
//
// Untrusted input is the page's bytes. Every read is checked against its section's length, every write against the
// capacity JS gave, and a page that contradicts itself returns kCorrupt (JS then decodes the chunk with the oracle,
// so a damaged file reads as it does without the kernel). A byte area too small returns kNoMemory with the size needed.
#include <wasm_simd128.h>

#include "../arena/arena.h"
#include "../status/status.h"
#include "../predicates/predicates.h"
#include "page.h"
#include "rle-hybrid.h"

namespace {

using namespace paris::parquet;
using paris::Status;

// Which check failed, reported in r_detail so a test can tell a refusal it expects from another.
enum Detail : uint32_t {
  kDetailNone = 0,
  kDetailArgument = 1,
  kDetailLevels = 2,
  kDetailLevelValue = 3,
  kDetailShort = 4,
  kDetailDictionary = 5,
  kDetailDelta = 6,
  kDetailLength = 7,
  kDetailInt96 = 8,
  kDetailCount = 9,
  kDetailCapacity = 10,
  kDetailArena = 11,
  kDetailEncoding = 12,
};

uint32_t g_detail = 0;

inline int32_t fail(Status s, Detail detail) {
  g_detail = detail;
  return s;
}

inline uint32_t load_u32(const uint8_t* p) {
  uint32_t v;
  __builtin_memcpy(&v, p, 4);
  return v;
}

inline uint32_t width_of(uint32_t output) {
  switch (output) {
    case kOutI32:
    case kOutF32:
    case kOutCodes:
      return 4;
    case kOutI64:
    case kOutF64:
      return 8;
    case kOutView:
    case kOutI128:
      return 16;
    default:
      return 0;
  }
}

bool compatible(uint32_t physical, uint32_t output, uint32_t type_length) {
  switch (output) {
    case kOutI32:
      return physical == kInt32;
    case kOutI64:
      return physical == kInt64 || physical == kInt96;
    case kOutF32:
      return physical == kFloat || (physical == kFixed && type_length == 2);
    case kOutF64:
      return physical == kDouble;
    case kOutBool:
      return physical == kBoolean;
    case kOutView:
      return physical == kByteArray || physical == kFixed;
    case kOutI128:
      return physical == kByteArray || (physical == kFixed && type_length <= 16);
    case kOutCodes:
    case kOutMatch:
      return true;
    default:
      return false;
  }
}

inline uint32_t bit_width(uint32_t max) { return max == 0 ? 0 : 32 - __builtin_clz(max); }

inline void put_bit(uint8_t* bits, uint64_t at, bool on) {
  const uint8_t mask = static_cast<uint8_t>(1u << (at & 7));
  if (on) bits[at >> 3] |= mask;
  else bits[at >> 3] &= static_cast<uint8_t>(~mask);
}

// Sets bits [from, from + n) of `bits`, leaving the ones around them as they were.
void set_bits(uint8_t* bits, uint64_t from, uint64_t n) {
  uint64_t at = from;
  const uint64_t end = from + n;
  while (at < end && (at & 7)) put_bit(bits, at++, true);
  const uint64_t whole = (end - at) >> 3;
  if (whole) {
    __builtin_memset(bits + (at >> 3), 0xff, whole);
    at += whole << 3;
  }
  while (at < end) put_bit(bits, at++, true);
}

// Where byte-array values go: as views (and their long bytes into the area), as a decimal's int128, or as the
// float32 of a float16. A value that would overflow the area is counted, not written, so the caller learns how
// much it needs.
struct ByteSink {
  uint8_t* out;
  uint32_t output;
  uint8_t* area;
  uint32_t cap;
  uint32_t base;
  uint64_t used;
};

// IEEE half to float, as float16 in paris-parquet's `types.js` computes it (every half is exact in a float).
float half_to_float(uint32_t h) {
  const uint32_t sign = h >> 15, exp = (h >> 10) & 31, man = h & 1023;
  float v;
  if (exp == 0) {
    v = static_cast<float>(man) * 5.9604644775390625e-8f;  // man * 2^-24
  } else if (exp == 31) {
    v = man ? __builtin_nanf("") : __builtin_inff();
  } else {
    const uint32_t bits = ((exp - 15 + 127) << 23) | (man << 13);
    __builtin_memcpy(&v, &bits, 4);
  }
  return sign ? -v : v;
}

int32_t sink_put(ByteSink& s, uint32_t k, const uint8_t* p, uint32_t len) {
  switch (s.output) {
    case kOutView: {
      uint8_t* slot = s.out + static_cast<uint64_t>(k) * 16;
      __builtin_memset(slot, 0, 16);
      __builtin_memcpy(slot, &len, 4);
      if (len <= 12) {
        __builtin_memcpy(slot + 4, p, len);
        return paris::kOk;
      }
      __builtin_memcpy(slot + 4, p, 4);
      const uint64_t at = s.base + s.used;
      if (at + len > 0xffffffffull) return fail(paris::kNoMemory, kDetailCapacity);
      if (s.used + len <= s.cap) __builtin_memcpy(s.area + s.used, p, len);
      const uint32_t off = static_cast<uint32_t>(at);
      __builtin_memcpy(slot + 8, &off, 4);
      s.used += len;
      return paris::kOk;
    }
    case kOutI128: {
      if (len > 16) return fail(paris::kCorrupt, kDetailLength);
      // big-endian two's complement, sign-extended to 128 bits
      uint64_t hi = (len && (p[0] & 0x80)) ? ~0ull : 0, lo = hi;
      for (uint32_t i = 0; i < len; i++) {
        hi = (hi << 8) | (lo >> 56);
        lo = (lo << 8) | p[i];
      }
      uint8_t* slot = s.out + static_cast<uint64_t>(k) * 16;
      __builtin_memcpy(slot, &lo, 8);
      __builtin_memcpy(slot + 8, &hi, 8);
      return paris::kOk;
    }
    case kOutF32: {
      if (len != 2) return fail(paris::kCorrupt, kDetailLength);
      const float v = half_to_float(p[0] | (static_cast<uint32_t>(p[1]) << 8));
      __builtin_memcpy(s.out + static_cast<uint64_t>(k) * 4, &v, 4);
      return paris::kOk;
    }
    default:
      return fail(paris::kBadArgument, kDetailArgument);
  }
}

constexpr int64_t kJulianEpoch = 2440588;
constexpr uint64_t kNanosPerDay = 86400000000000ull;

// INT96 is nanoseconds of the day (8 bytes) then the Julian day (4 bytes); the batch keeps nanoseconds since the
// epoch. A time of day of a day or more, or a day too far for int64, is not one the batch can hold exactly.
int32_t int96_to_nanos(const uint8_t* p, int64_t* dst) {
  uint64_t nanos;
  __builtin_memcpy(&nanos, p, 8);
  const int64_t days = static_cast<int64_t>(load_u32(p + 8)) - kJulianEpoch;
  if (nanos >= kNanosPerDay || days > 106750 || days < -106750) return fail(paris::kCorrupt, kDetailInt96);
  *dst = days * static_cast<int64_t>(kNanosPerDay) + static_cast<int64_t>(nanos);
  return paris::kOk;
}

bool read_uvarint(const uint8_t* in, uint32_t len, uint32_t& pos, uint64_t& v) {
  v = 0;
  for (uint32_t shift = 0; shift < 64; shift += 7) {
    if (pos >= len) return false;
    const uint32_t b = in[pos++];
    if (shift == 63 && (b & 0x7e)) return false;
    v |= static_cast<uint64_t>(b & 0x7f) << shift;
    if ((b & 0x80) == 0) return true;
  }
  return false;
}

inline uint64_t unzigzag(uint64_t v) { return (v >> 1) ^ (~(v & 1) + 1); }

inline uint64_t load64_within(const uint8_t* p, uint32_t avail, uint32_t at) {
  uint64_t word = 0;
  if (at + 8 <= avail) {
    __builtin_memcpy(&word, p + at, 8);
    return word;
  }
  for (uint32_t i = 0; at + i < avail && i < 8; i++) word |= static_cast<uint64_t>(p[at + i]) << (8 * i);
  return word;
}

// w bits (w <= 64) starting `bit` bits into p[0, avail), least significant bit first.
inline uint64_t bits_at(const uint8_t* p, uint32_t avail, uint64_t bit, uint32_t w) {
  const uint32_t at = static_cast<uint32_t>(bit >> 3), s = static_cast<uint32_t>(bit & 7);
  uint64_t v = load64_within(p, avail, at) >> s;
  if (s && w > 64 - s && at + 8 < avail) v |= static_cast<uint64_t>(p[at + 8]) << (64 - s);
  return w >= 64 ? v : v & ((1ull << w) - 1);
}

// Where DELTA_BINARY_PACKED values go: int32 (wrapping, as the format says int32 arithmetic does), int64, or
// nowhere (a sequence only being stepped over, to find where the next one starts).
enum DeltaOut : uint32_t { kDeltaI32, kDeltaI64, kDeltaSkip };

// One DELTA_BINARY_PACKED sequence from in[pos, len). The first `want` values are written to dst; every value the
// header announces is stepped over, so `pos` ends where the next section starts (the oracle's r.pos). A header
// announcing fewer than `want` values is kCorrupt: the oracle would hand back undefined for the rest.
int32_t delta_binary_packed(const uint8_t* in, uint32_t len, uint32_t& pos, uint32_t want, DeltaOut out, void* dst) {
  uint64_t block_size, minis, total, first;
  if (!read_uvarint(in, len, pos, block_size) || !read_uvarint(in, len, pos, minis) ||
      !read_uvarint(in, len, pos, total) || !read_uvarint(in, len, pos, first)) {
    return fail(paris::kCorrupt, kDetailDelta);
  }
  if (block_size == 0 || minis == 0 || block_size % minis != 0 || (block_size / minis) % 8 != 0 ||
      block_size > 0xffffffffull || total > 0xffffffffull || total < want) {
    return fail(paris::kCorrupt, kDetailDelta);
  }
  const uint32_t per_mini = static_cast<uint32_t>(block_size / minis);
  int32_t* d32 = static_cast<int32_t*>(dst);
  int64_t* d64 = static_cast<int64_t*>(dst);
  uint64_t last = unzigzag(first);
  uint64_t k = 0;
  auto emit = [&](uint64_t v) {
    if (k < want) {
      if (out == kDeltaI32) d32[k] = static_cast<int32_t>(static_cast<uint32_t>(v));
      else if (out == kDeltaI64) d64[k] = static_cast<int64_t>(v);
    }
    k++;
  };
  emit(last);
  while (k < total) {
    uint64_t min_delta;
    if (!read_uvarint(in, len, pos, min_delta)) return fail(paris::kCorrupt, kDetailDelta);
    min_delta = unzigzag(min_delta);
    if (minis > len - pos) return fail(paris::kCorrupt, kDetailDelta);
    const uint8_t* widths = in + pos;
    pos += static_cast<uint32_t>(minis);
    for (uint64_t m = 0; m < minis && k < total; m++) {
      const uint32_t w = widths[m];
      if (w > 64) return fail(paris::kCorrupt, kDetailDelta);
      const uint64_t bytes = static_cast<uint64_t>(per_mini) * w / 8;
      if (bytes > len - pos) return fail(paris::kCorrupt, kDetailDelta);
      const uint8_t* body = in + pos;
      const uint32_t avail = static_cast<uint32_t>(bytes);
      pos += avail;
      const uint64_t left = total - k;
      const uint64_t here = left < per_mini ? left : per_mini;
      // values past `want` (or a sequence only stepped over) are counted, not computed: a header announcing billions
      // of values in zero-width miniblocks costs one step per miniblock, not one per value
      const uint64_t wanted = out == kDeltaSkip || k >= want ? 0 : (want - k < here ? want - k : here);
      for (uint32_t i = 0; i < wanted; i++) {
        last += min_delta + (w ? bits_at(body, avail, static_cast<uint64_t>(i) * w, w) : 0);
        emit(last);
      }
      k += here - wanted;
    }
  }
  return paris::kOk;
}

// BYTE_STREAM_SPLIT: byte j of value k is in[j * count + k]. Four- and eight-byte values are put back together
// sixteen at a time with byte shuffles.
void unsplit4_simd(const uint8_t* in, uint32_t count, uint8_t* out, uint32_t& k) {
  for (; k + 16 <= count; k += 16) {
    const v128_t s0 = wasm_v128_load(in + k), s1 = wasm_v128_load(in + count + k);
    const v128_t s2 = wasm_v128_load(in + 2 * count + k), s3 = wasm_v128_load(in + 3 * count + k);
    const v128_t a0 = wasm_i8x16_shuffle(s0, s1, 0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
    const v128_t a1 = wasm_i8x16_shuffle(s0, s1, 8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
    const v128_t b0 = wasm_i8x16_shuffle(s2, s3, 0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
    const v128_t b1 = wasm_i8x16_shuffle(s2, s3, 8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
    uint8_t* o = out + static_cast<uint64_t>(k) * 4;
    wasm_v128_store(o, wasm_i16x8_shuffle(a0, b0, 0, 8, 1, 9, 2, 10, 3, 11));
    wasm_v128_store(o + 16, wasm_i16x8_shuffle(a0, b0, 4, 12, 5, 13, 6, 14, 7, 15));
    wasm_v128_store(o + 32, wasm_i16x8_shuffle(a1, b1, 0, 8, 1, 9, 2, 10, 3, 11));
    wasm_v128_store(o + 48, wasm_i16x8_shuffle(a1, b1, 4, 12, 5, 13, 6, 14, 7, 15));
  }
}

void unsplit8_simd(const uint8_t* in, uint32_t count, uint8_t* out, uint32_t& k) {
  for (; k + 16 <= count; k += 16) {
    v128_t s[8];
    for (uint32_t j = 0; j < 8; j++) s[j] = wasm_v128_load(in + static_cast<uint64_t>(j) * count + k);
    // bytes 0/1, 2/3, 4/5, 6/7 paired, then the pairs into quads, then the quads into whole values
    v128_t p[8], q[8];
    for (uint32_t j = 0; j < 4; j++) {
      p[2 * j] = wasm_i8x16_shuffle(s[2 * j], s[2 * j + 1], 0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
      p[2 * j + 1] = wasm_i8x16_shuffle(s[2 * j], s[2 * j + 1], 8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
    }
    for (uint32_t h = 0; h < 2; h++) {
      q[4 * h + 0] = wasm_i16x8_shuffle(p[h], p[2 + h], 0, 8, 1, 9, 2, 10, 3, 11);
      q[4 * h + 1] = wasm_i16x8_shuffle(p[h], p[2 + h], 4, 12, 5, 13, 6, 14, 7, 15);
      q[4 * h + 2] = wasm_i16x8_shuffle(p[4 + h], p[6 + h], 0, 8, 1, 9, 2, 10, 3, 11);
      q[4 * h + 3] = wasm_i16x8_shuffle(p[4 + h], p[6 + h], 4, 12, 5, 13, 6, 14, 7, 15);
    }
    uint8_t* o = out + static_cast<uint64_t>(k) * 8;
    for (uint32_t h = 0; h < 2; h++) {
      for (uint32_t g = 0; g < 2; g++) {
        const v128_t lo = q[4 * h + g], hi = q[4 * h + 2 + g];
        uint8_t* at = o + (h * 8 + g * 4) * 8;
        wasm_v128_store(at, wasm_i32x4_shuffle(lo, hi, 0, 4, 1, 5));
        wasm_v128_store(at + 16, wasm_i32x4_shuffle(lo, hi, 2, 6, 3, 7));
      }
    }
  }
}

void unsplit(const uint8_t* in, uint32_t count, uint32_t width, uint8_t* out, bool scalar) {
  uint32_t k = 0;
  if (!scalar && width == 4) unsplit4_simd(in, count, out, k);
  else if (!scalar && width == 8) unsplit8_simd(in, count, out, k);
#pragma clang loop vectorize(disable)
  for (; k < count; k++) {
    for (uint32_t j = 0; j < width; j++) out[static_cast<uint64_t>(k) * width + j] = in[static_cast<uint64_t>(j) * count + k];
  }
}

struct Values {
  const PageDesc* d;
  const uint8_t* in;
  uint32_t len;
  uint32_t count;
  uint8_t* out;     // dense values (fixed width), or nothing for booleans
  uint8_t* bools;   // dense booleans, one byte each
  ByteSink sink;
  bool scalar;
};

int32_t fixed_plain(Values& v, uint32_t width) {
  const uint64_t need = static_cast<uint64_t>(v.count) * width;
  if (need > v.len) return fail(paris::kCorrupt, kDetailShort);
  __builtin_memcpy(v.out, v.in, need);
  return paris::kOk;
}

int32_t decode_plain(Values& v) {
  const PageDesc& d = *v.d;
  switch (d.physical) {
    case kBoolean: {
      if ((static_cast<uint64_t>(v.count) + 7) / 8 > v.len) return fail(paris::kCorrupt, kDetailShort);
      for (uint32_t k = 0; k < v.count; k++) v.bools[k] = (v.in[k >> 3] >> (k & 7)) & 1;
      return paris::kOk;
    }
    case kInt32:
    case kFloat:
      return fixed_plain(v, 4);
    case kInt64:
    case kDouble:
      return fixed_plain(v, 8);
    case kInt96: {
      if (static_cast<uint64_t>(v.count) * 12 > v.len) return fail(paris::kCorrupt, kDetailShort);
      int64_t* dst = reinterpret_cast<int64_t*>(v.out);
      for (uint32_t k = 0; k < v.count; k++) {
        const int32_t st = int96_to_nanos(v.in + static_cast<uint64_t>(k) * 12, dst + k);
        if (st != paris::kOk) return st;
      }
      return paris::kOk;
    }
    case kByteArray: {
      uint32_t pos = 0;
      for (uint32_t k = 0; k < v.count; k++) {
        if (v.len - pos < 4) return fail(paris::kCorrupt, kDetailShort);
        const uint32_t n = load_u32(v.in + pos);
        pos += 4;
        if (n > v.len - pos) return fail(paris::kCorrupt, kDetailShort);
        const int32_t st = sink_put(v.sink, k, v.in + pos, n);
        if (st != paris::kOk) return st;
        pos += n;
      }
      return paris::kOk;
    }
    case kFixed: {
      const uint32_t tl = d.type_length;
      if (static_cast<uint64_t>(v.count) * tl > v.len) return fail(paris::kCorrupt, kDetailShort);
      for (uint32_t k = 0; k < v.count; k++) {
        const int32_t st = sink_put(v.sink, k, v.in + static_cast<uint64_t>(k) * tl, tl);
        if (st != paris::kOk) return st;
      }
      return paris::kOk;
    }
    default:
      return fail(paris::kBadArgument, kDetailArgument);
  }
}

// RLE-encoded booleans: a 4-byte length, then width-1 runs. Values the runs do not reach are false, as in the oracle.
int32_t decode_rle_bool(Values& v) {
  if (v.d->physical != kBoolean) return fail(paris::kBadArgument, kDetailEncoding);
  if (v.len < 4) return fail(paris::kCorrupt, kDetailShort);
  const uint32_t n = load_u32(v.in);
  if (n > v.len - 4) return fail(paris::kCorrupt, kDetailShort);
  int32_t* scratch = paris::arena::alloc_array<int32_t>(v.count);
  if (!scratch) return fail(paris::kNoMemory, kDetailArena);
  __builtin_memset(scratch, 0, static_cast<uint64_t>(v.count) * 4);
  uint32_t res[2];
  const int32_t st = rle_hybrid(v.in + 4, n, 1, v.count, scratch, v.scalar, res);
  if (st != paris::kOk) return fail(static_cast<Status>(st), kDetailLevels);
  for (uint32_t k = 0; k < v.count; k++) v.bools[k] = scratch[k] == 1;
  return paris::kOk;
}

int32_t decode_dictionary(Values& v) {
  const PageDesc& d = *v.d;
  if (v.len < 1) return fail(paris::kCorrupt, kDetailShort);
  const uint32_t w = v.in[0];
  if (w > 32) return fail(paris::kCorrupt, kDetailDictionary);
  if (d.output == kOutMatch) {
    const uint8_t* q = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(d.dict));
    const int32_t st = paris::predicates::match_indices(v.in + 1, v.len - 1, w, v.count, q, d.dict_count, v.bools, v.scalar);
    return st == paris::kOk ? st : fail(static_cast<Status>(st), st == paris::kNoMemory ? kDetailArena : kDetailDictionary);
  }
  int32_t* idx = d.output == kOutCodes ? reinterpret_cast<int32_t*>(v.out) : paris::arena::alloc_array<int32_t>(v.count);
  if (!idx) return fail(paris::kNoMemory, kDetailArena);
  // indices the runs do not reach are 0, as in the oracle
  __builtin_memset(idx, 0, static_cast<uint64_t>(v.count) * 4);
  uint32_t res[2];
  const int32_t st = rle_hybrid(v.in + 1, v.len - 1, w, v.count, idx, v.scalar, res);
  if (st != paris::kOk) return fail(static_cast<Status>(st), kDetailDictionary);
  const uint32_t n = d.dict_count;
  uint32_t bad = 0;
  for (uint32_t k = 0; k < v.count; k++) bad |= static_cast<uint32_t>(idx[k]) >= n;
  if (bad) return fail(paris::kCorrupt, kDetailDictionary);
  if (d.output == kOutCodes) return paris::kOk;
  const uint32_t width = width_of(d.output);
  if (!width || !d.dict) return fail(paris::kBadArgument, kDetailArgument);
  const uint8_t* dict = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(d.dict));
  if (width == 4) {
    const uint32_t* src = reinterpret_cast<const uint32_t*>(dict);
    uint32_t* dst = reinterpret_cast<uint32_t*>(v.out);
    for (uint32_t k = 0; k < v.count; k++) dst[k] = src[idx[k]];
  } else if (width == 8) {
    const uint64_t* src = reinterpret_cast<const uint64_t*>(dict);
    uint64_t* dst = reinterpret_cast<uint64_t*>(v.out);
    for (uint32_t k = 0; k < v.count; k++) dst[k] = src[idx[k]];
  } else {
    for (uint32_t k = 0; k < v.count; k++) wasm_v128_store(v.out + static_cast<uint64_t>(k) * 16, wasm_v128_load(dict + static_cast<uint64_t>(idx[k]) * 16));
  }
  return paris::kOk;
}

int32_t decode_delta_ints(Values& v) {
  const PageDesc& d = *v.d;
  uint32_t pos = 0;
  if (d.physical == kInt32 && d.output == kOutI32) return delta_binary_packed(v.in, v.len, pos, v.count, kDeltaI32, v.out);
  if (d.physical == kInt64 && d.output == kOutI64) return delta_binary_packed(v.in, v.len, pos, v.count, kDeltaI64, v.out);
  return fail(paris::kBadArgument, kDetailEncoding);
}

int32_t decode_delta_length(Values& v) {
  if (v.d->physical != kByteArray) return fail(paris::kBadArgument, kDetailEncoding);
  int32_t* lens = paris::arena::alloc_array<int32_t>(v.count);
  if (!lens) return fail(paris::kNoMemory, kDetailArena);
  uint32_t pos = 0;
  int32_t st = delta_binary_packed(v.in, v.len, pos, v.count, kDeltaI32, lens);
  if (st != paris::kOk) return st;
  for (uint32_t k = 0; k < v.count; k++) {
    const int32_t n = lens[k];
    if (n < 0 || static_cast<uint32_t>(n) > v.len - pos) return fail(paris::kCorrupt, kDetailLength);
    st = sink_put(v.sink, k, v.in + pos, static_cast<uint32_t>(n));
    if (st != paris::kOk) return st;
    pos += static_cast<uint32_t>(n);
  }
  return paris::kOk;
}

// DELTA_BYTE_ARRAY: each value is a prefix of the one before it plus its own suffix. Values are rebuilt one after
// another in scratch, so a prefix is always read from bytes already written.
int32_t decode_delta_byte_array(Values& v) {
  const PageDesc& d = *v.d;
  if (d.physical != kByteArray && d.physical != kFixed) return fail(paris::kBadArgument, kDetailEncoding);
  int32_t* pre = paris::arena::alloc_array<int32_t>(v.count);
  int32_t* suf = paris::arena::alloc_array<int32_t>(v.count);
  if (!pre || !suf) return fail(paris::kNoMemory, kDetailArena);
  uint32_t pos = 0;
  int32_t st = delta_binary_packed(v.in, v.len, pos, v.count, kDeltaI32, pre);
  if (st != paris::kOk) return st;
  st = delta_binary_packed(v.in, v.len, pos, v.count, kDeltaI32, suf);
  if (st != paris::kOk) return st;
  uint64_t total = 0, suffixes = 0, prev = 0;
  for (uint32_t k = 0; k < v.count; k++) {
    if (pre[k] < 0 || suf[k] < 0 || static_cast<uint64_t>(pre[k]) > prev) return fail(paris::kCorrupt, kDetailLength);
    prev = static_cast<uint64_t>(pre[k]) + static_cast<uint64_t>(suf[k]);
    total += prev;
    suffixes += static_cast<uint64_t>(suf[k]);
  }
  if (suffixes > v.len - pos) return fail(paris::kCorrupt, kDetailShort);
  if (total > 0x7fffffffull) return fail(paris::kNoMemory, kDetailCapacity);
  uint8_t* scratch = paris::arena::alloc_array<uint8_t>(static_cast<uint32_t>(total) + 1);
  if (!scratch) return fail(paris::kNoMemory, kDetailArena);
  const uint8_t* last = scratch;
  uint8_t* at = scratch;
  for (uint32_t k = 0; k < v.count; k++) {
    const uint32_t pl = static_cast<uint32_t>(pre[k]), sl = static_cast<uint32_t>(suf[k]);
    __builtin_memmove(at, last, pl);
    __builtin_memcpy(at + pl, v.in + pos, sl);
    pos += sl;
    st = sink_put(v.sink, k, at, pl + sl);
    if (st != paris::kOk) return st;
    last = at;
    at += pl + sl;
  }
  return paris::kOk;
}

int32_t decode_byte_stream_split(Values& v) {
  const PageDesc& d = *v.d;
  uint32_t width;
  switch (d.physical) {
    case kFloat:
    case kInt32:
      width = 4;
      break;
    case kDouble:
    case kInt64:
      width = 8;
      break;
    case kFixed:
      width = d.type_length;
      break;
    default:
      return fail(paris::kBadArgument, kDetailEncoding);
  }
  if (width == 0) return fail(paris::kBadArgument, kDetailEncoding);
  const uint64_t need = static_cast<uint64_t>(v.count) * width;
  if (need > v.len) return fail(paris::kCorrupt, kDetailShort);
  if (d.physical != kFixed) {
    unsplit(v.in, v.count, width, v.out, v.scalar);
    return paris::kOk;
  }
  uint8_t* scratch = paris::arena::alloc_array<uint8_t>(static_cast<uint32_t>(need) + 1);
  if (!scratch) return fail(paris::kNoMemory, kDetailArena);
  unsplit(v.in, v.count, width, scratch, true);
  for (uint32_t k = 0; k < v.count; k++) {
    const int32_t st = sink_put(v.sink, k, scratch + static_cast<uint64_t>(k) * width, width);
    if (st != paris::kOk) return st;
  }
  return paris::kOk;
}

int32_t decode_values(Values& v) {
  if (v.count == 0) return paris::kOk;
  if (v.d->output == kOutMatch && v.d->encoding != kPlainDictionary && v.d->encoding != kRleDictionary) {
    return fail(paris::kBadArgument, kDetailEncoding);
  }
  switch (v.d->encoding) {
    case kPlain:
      return decode_plain(v);
    case kRle:
      return decode_rle_bool(v);
    case kPlainDictionary:
    case kRleDictionary:
      return decode_dictionary(v);
    case kDeltaBinaryPacked:
      return decode_delta_ints(v);
    case kDeltaLengthByteArray:
      return decode_delta_length(v);
    case kDeltaByteArray:
      return decode_delta_byte_array(v);
    case kByteStreamSplit:
      return decode_byte_stream_split(v);
    default:
      return fail(paris::kBadArgument, kDetailEncoding);
  }
}

// One level section into int32 scratch, zeros past what the runs reach (as the oracle's), each checked against max.
int32_t decode_levels(const uint8_t* in, uint32_t len, uint32_t max, uint32_t n, int32_t* dst, bool scalar) {
  __builtin_memset(dst, 0, static_cast<uint64_t>(n) * 4);
  uint32_t res[2];
  const int32_t st = rle_hybrid(in, len, bit_width(max), n, dst, scalar, res);
  if (st != paris::kOk) return fail(static_cast<Status>(st), kDetailLevels);
  uint32_t over = 0;
  for (uint32_t i = 0; i < n; i++) over |= static_cast<uint32_t>(dst[i]) > max;
  if (over) return fail(paris::kCorrupt, kDetailLevelValue);
  return paris::kOk;
}

// Moves the dense values to their slots, from the last backwards so nothing is overwritten before it moves; a null
// slot is zeroed. Once as many slots remain as values, the rest are already in place.
void space_out(uint8_t* out, uint32_t width, const int32_t* defs, uint32_t n, uint32_t count, int32_t max_def) {
  uint32_t k = count;
  for (uint32_t i = n; i-- > 0;) {
    if (k == i + 1) break;
    uint8_t* slot = out + static_cast<uint64_t>(i) * width;
    if (defs[i] == max_def) {
      k--;
      __builtin_memcpy(slot, out + static_cast<uint64_t>(k) * width, width);
    } else {
      __builtin_memset(slot, 0, width);
    }
  }
}

// Bits [from, from + n) of `bits` counted.
uint32_t count_bits(const uint8_t* bits, uint32_t from, uint32_t n) {
  uint32_t total = 0, at = from;
  const uint32_t end = from + n;
  while (at < end && (at & 7)) total += (bits[at >> 3] >> (at & 7)) & 1, at++;
  while (at + 8 <= end) total += static_cast<uint32_t>(__builtin_popcount(bits[at >> 3])), at += 8;
  while (at < end) total += (bits[at >> 3] >> (at & 7)) & 1, at++;
  return total;
}

// Eight bits of `bits` from bit `at` (the bitmap has a spare byte past its end).
inline uint32_t byte_at(const uint8_t* bits, uint32_t at) {
  return ((bits[at >> 3] | (static_cast<uint32_t>(bits[(at >> 3) + 1]) << 8)) >> (at & 7)) & 0xff;
}

// The dictionary indices of the selected values only (`dsel`: one bit per value of the page, set where its row was
// selected), written in order to out; returns how many. An RLE run is skipped whole, or filled as many times as it
// has selected values; a bit-packed group of eight is unpacked only when its byte of `dsel` is not zero. Indices are
// checked against dict_count where they are read.
int32_t select_indices(const uint8_t* in, uint32_t len, uint32_t width, uint32_t count, const uint8_t* dsel,
                       uint32_t dict_count, int32_t* out, uint32_t& written, bool scalar) {
  int32_t* scratch = paris::arena::alloc_array<int32_t>(64);
  if (!scratch) return fail(paris::kNoMemory, kDetailArena);
  const uint32_t value_bytes = (width + 7) >> 3;
  uint32_t pos = 0, k = 0, w = 0;
  while (k < count && pos < len) {
    uint32_t header = 0;
    for (uint32_t shift = 0;; shift += 7) {
      if (pos >= len) return fail(paris::kCorrupt, kDetailDictionary);
      const uint32_t by = in[pos++];
      if (shift == 28 && by > 7) return fail(paris::kCorrupt, kDetailDictionary);
      header |= (by & 0x7f) << shift;
      if ((by & 0x80) == 0) break;
    }
    const uint32_t left = count - k;
    if (header & 1) {
      const uint64_t values = static_cast<uint64_t>(header >> 1) * 8;
      const uint32_t take = values < left ? static_cast<uint32_t>(values) : left;
      const uint64_t need = (static_cast<uint64_t>(take) * width + 7) >> 3;
      if (pos + need > len) return fail(paris::kCorrupt, kDetailDictionary);
      const uint8_t* run = in + pos;
      const uint32_t avail = len - pos;
      // eight groups (64 values) at a time: skipped when no row of them is selected, unpacked together (SIMD) when
      // several groups are, one group at a time otherwise
      for (uint32_t g = 0; g < take; g += 64) {
        const uint32_t m = take - g < 64 ? take - g : 64;
        uint32_t busy = 0;
        for (uint32_t x = 0; x < m; x += 8) busy += byte_at(dsel, k + g + x) != 0;
        if (!busy) continue;
        if (busy >= 4) {
          paris::parquet::rle_unpack(run + ((static_cast<uint64_t>(g) * width) >> 3), avail - static_cast<uint32_t>((static_cast<uint64_t>(g) * width) >> 3), width, m, scratch, scalar);
          for (uint32_t x = 0; x < m; x++) {
            if (!((dsel[(k + g + x) >> 3] >> ((k + g + x) & 7)) & 1)) continue;
            if (static_cast<uint32_t>(scratch[x]) >= dict_count) return fail(paris::kCorrupt, kDetailDictionary);
            out[w++] = scratch[x];
          }
          continue;
        }
        for (uint32_t x = 0; x < m; x += 8) {
          uint32_t sel = byte_at(dsel, k + g + x);
          if (!sel) continue;
          if (m - x < 8) sel &= (1u << (m - x)) - 1;
          while (sel) {
            const uint32_t i = static_cast<uint32_t>(__builtin_ctz(sel));
            sel &= sel - 1;
            const uint32_t v = static_cast<uint32_t>(bits_at(run, avail, static_cast<uint64_t>(g + x + i) * width, width));
            if (v >= dict_count) return fail(paris::kCorrupt, kDetailDictionary);
            out[w++] = static_cast<int32_t>(v);
          }
        }
      }
      k += take;
      const uint64_t next = pos + static_cast<uint64_t>(header >> 1) * width;
      pos = next < len ? static_cast<uint32_t>(next) : len;
    } else {
      if (pos + value_bytes > len) return fail(paris::kCorrupt, kDetailDictionary);
      uint32_t v = 0;
      for (uint32_t i = 0; i < value_bytes; i++) v |= static_cast<uint32_t>(in[pos + i]) << (8 * i);
      pos += value_bytes;
      const uint32_t run = header >> 1;
      const uint32_t take = run < left ? run : left;
      const uint32_t c = count_bits(dsel, k, take);
      if (c && v >= dict_count) return fail(paris::kCorrupt, kDetailDictionary);
      for (uint32_t i = 0; i < c; i++) out[w++] = static_cast<int32_t>(v);
      k += take;
    }
  }
  // indices the runs do not reach are 0, as in the oracle
  const uint32_t rest = k < count ? count_bits(dsel, k, count - k) : 0;
  if (rest && dict_count == 0) return fail(paris::kCorrupt, kDetailDictionary);
  for (uint32_t i = 0; i < rest; i++) out[w++] = 0;
  written = w;
  return paris::kOk;
}

// A flat data page decoded for its selected rows only (PageDesc.select): out, validity and bit_offset count selected
// rows. Dictionary indices are read only where a row is selected (select_indices); other encodings are decoded
// whole into scratch and the selected values kept, which still saves turning the rest into JS values.
int32_t decode_selected(PageDesc& d, const int32_t* defs, uint32_t n, uint32_t count, const uint8_t* values,
                        uint32_t values_len, bool scalar) {
  const uint8_t* sel = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(d.select));
  const uint32_t so = d.select_offset;
  const int32_t max = static_cast<int32_t>(d.max_def);
  const uint32_t width = width_of(d.output);
  const bool is_bool = d.output == kOutBool;
  uint8_t* dsel = paris::arena::alloc_array<uint8_t>(((count + 7) >> 3) + 2);
  uint8_t* row_valid = paris::arena::alloc_array<uint8_t>(n + 1);
  if (!dsel || !row_valid) return fail(paris::kNoMemory, kDetailArena);
  __builtin_memset(dsel, 0, ((count + 7) >> 3) + 2);
  uint32_t m = 0, mc = 0, k = 0;
  for (uint32_t i = 0; i < n; i++) {
    const bool here = !defs || defs[i] == max;
    const bool s = (sel[(so + i) >> 3] >> ((so + i) & 7)) & 1;
    if (s) row_valid[m++] = here;
    if (here) {
      if (s) dsel[k >> 3] |= static_cast<uint8_t>(1u << (k & 7)), mc++;
      k++;
    }
  }
  const uint64_t need_out = is_bool ? (static_cast<uint64_t>(d.bit_offset) + m + 7) / 8 : static_cast<uint64_t>(m) * width;
  if (need_out > d.out_cap) return fail(paris::kBadArgument, kDetailCapacity);
  if (defs && (static_cast<uint64_t>(d.bit_offset) + m + 7) / 8 > d.validity_cap) return fail(paris::kBadArgument, kDetailCapacity);
  uint8_t* out = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(d.out));
  const uint32_t unit = is_bool ? 1 : width;
  uint8_t* dense = paris::arena::alloc_array<uint8_t>(mc * unit + 1);
  if (!dense) return fail(paris::kNoMemory, kDetailArena);
  const bool dictionary = d.encoding == kPlainDictionary || d.encoding == kRleDictionary;
  if (count > 0 && !values) return fail(paris::kBadArgument, kDetailArgument);
  if (dictionary && count > 0) {
    if (values_len < 1) return fail(paris::kCorrupt, kDetailShort);
    const uint32_t w = values[0];
    if (w > 32) return fail(paris::kCorrupt, kDetailDictionary);
    int32_t* idx = d.output == kOutCodes ? reinterpret_cast<int32_t*>(dense) : paris::arena::alloc_array<int32_t>(mc + 1);
    if (!idx) return fail(paris::kNoMemory, kDetailArena);
    uint32_t got = 0;
    const int32_t st = select_indices(values + 1, values_len - 1, w, count, dsel, d.dict_count, idx, got, scalar);
    if (st != paris::kOk) return st;
    if (got != mc) return fail(paris::kCorrupt, kDetailDictionary);
    if (d.output != kOutCodes) {
      if (!width || !d.dict) return fail(paris::kBadArgument, kDetailArgument);
      const uint8_t* dict = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(d.dict));
      for (uint32_t j = 0; j < mc; j++) __builtin_memcpy(dense + static_cast<uint64_t>(j) * width, dict + static_cast<uint64_t>(idx[j]) * width, width);
    }
    d.r_bytes = 0;
  } else if (count > 0) {
    if (d.output == kOutCodes) return fail(paris::kBadArgument, kDetailEncoding);
    Values v;
    v.d = &d;
    v.in = values;
    v.len = values_len;
    v.count = count;
    v.scalar = scalar;
    v.out = is_bool ? nullptr : paris::arena::alloc_array<uint8_t>(count * width + 1);
    v.bools = is_bool ? paris::arena::alloc_array<uint8_t>(count + 1) : nullptr;
    if ((!is_bool && !v.out) || (is_bool && !v.bools)) return fail(paris::kNoMemory, kDetailArena);
    v.sink = ByteSink{v.out, d.output, reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(d.bytes)), d.bytes_cap, d.bytes_base, 0};
    const int32_t st = decode_values(v);
    if (st != paris::kOk) return st;
    d.r_bytes = static_cast<uint32_t>(v.sink.used > 0xffffffffull ? 0xffffffffull : v.sink.used);
    if (v.sink.used > d.bytes_cap) return fail(paris::kNoMemory, kDetailCapacity);
    const uint8_t* src = is_bool ? v.bools : v.out;
    uint32_t j = 0;
    for (uint32_t x = 0; x < count; x++) {
      if (!((dsel[x >> 3] >> (x & 7)) & 1)) continue;
      __builtin_memcpy(dense + static_cast<uint64_t>(j) * unit, src + static_cast<uint64_t>(x) * unit, unit);
      j++;
    }
  }
  uint8_t* valid = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(d.validity));
  uint32_t j = 0;
  for (uint32_t r = 0; r < m; r++) {
    const bool here = row_valid[r] != 0;
    if (is_bool) {
      put_bit(out, static_cast<uint64_t>(d.bit_offset) + r, here && dense[j] != 0);
    } else if (here) {
      __builtin_memcpy(out + static_cast<uint64_t>(r) * width, dense + static_cast<uint64_t>(j) * width, width);
    } else {
      __builtin_memset(out + static_cast<uint64_t>(r) * width, 0, width);
    }
    j += here;
    if (defs) put_bit(valid, static_cast<uint64_t>(d.bit_offset) + r, here);
  }
  d.r_values = mc;
  d.r_selected = m;
  return paris::kOk;
}

int32_t page_decode_impl(PageDesc& d) {
  const bool dict_page = (d.flags & kFlagDictionaryPage) != 0;
  const bool scalar = (d.flags & kFlagScalar) != 0;
  if (!compatible(d.physical, d.output, d.type_length) || d.max_def > 255 || d.max_rep > 255) {
    return fail(paris::kBadArgument, kDetailArgument);
  }
  if (dict_page && d.output == kOutCodes) return fail(paris::kBadArgument, kDetailArgument);
  if (d.output == kOutCodes && d.encoding != kPlainDictionary && d.encoding != kRleDictionary) {
    return fail(paris::kBadArgument, kDetailEncoding);
  }
  const uint32_t n = d.num_levels;
  const uint8_t* page = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(d.page));
  const bool flat = d.max_rep == 0;
  const uint32_t width = width_of(d.output);
  // a predicate's verdicts are bits, as booleans are
  const bool is_bool = d.output == kOutBool || d.output == kOutMatch;
  if (d.output == kOutMatch && (dict_page || !d.dict)) return fail(paris::kBadArgument, kDetailArgument);
  if (d.select && (dict_page || !flat || d.output == kOutMatch)) return fail(paris::kBadArgument, kDetailArgument);

  // The definition and repetition levels.
  int32_t* defs = nullptr;
  int32_t* reps = nullptr;
  const uint8_t* values = page;
  uint32_t values_len = d.page_len;
  uint32_t count = n;
  if (!dict_page) {
    if (d.max_rep > 0) reps = paris::arena::alloc_array<int32_t>(n);
    if (d.max_def > 0) defs = paris::arena::alloc_array<int32_t>(n);
    if ((d.max_rep > 0 && !reps) || (d.max_def > 0 && !defs)) return fail(paris::kNoMemory, kDetailArena);
    if (d.flags & kFlagV2) {
      if (static_cast<uint64_t>(d.rep_len) + d.def_len > d.page_len) return fail(paris::kCorrupt, kDetailLevels);
      if (reps) {
        const int32_t st = decode_levels(page, d.rep_len, d.max_rep, n, reps, scalar);
        if (st != paris::kOk) return st;
      }
      if (defs) {
        const int32_t st = decode_levels(page + d.rep_len, d.def_len, d.max_def, n, defs, scalar);
        if (st != paris::kOk) return st;
      }
      values = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(d.values));
      values_len = d.values_len;
    } else {
      uint32_t p = 0;
      for (uint32_t which = 0; which < 2; which++) {
        int32_t* dst = which == 0 ? reps : defs;
        if (!dst) continue;
        if (d.page_len - p < 4) return fail(paris::kCorrupt, kDetailLevels);
        const uint32_t len = load_u32(page + p);
        p += 4;
        if (len > d.page_len - p) return fail(paris::kCorrupt, kDetailLevels);
        const int32_t st = decode_levels(page + p, len, which == 0 ? d.max_rep : d.max_def, n, dst, scalar);
        if (st != paris::kOk) return st;
        p += len;
      }
      values = page + p;
      values_len = d.page_len - p;
    }
    if (defs) {
      count = 0;
      const int32_t max = static_cast<int32_t>(d.max_def);
      for (uint32_t i = 0; i < n; i++) count += defs[i] == max;
    }
    if (d.flags & kFlagV2) {
      if (count != d.v2_values) return fail(paris::kCorrupt, kDetailCount);
    }
    if (d.select) return decode_selected(d, defs, n, count, values, values_len, scalar);
  }

  // The capacities JS gave must hold the slots.
  const uint32_t slots = dict_page || !flat ? count : n;
  const uint64_t need_out = is_bool ? (static_cast<uint64_t>(flat && !dict_page ? d.bit_offset : 0) + slots + 7) / 8
                                    : static_cast<uint64_t>(slots) * width;
  if (need_out > d.out_cap) return fail(paris::kBadArgument, kDetailCapacity);
  if (!dict_page && flat && defs && (static_cast<uint64_t>(d.bit_offset) + n + 7) / 8 > d.validity_cap) {
    return fail(paris::kBadArgument, kDetailCapacity);
  }

  Values v;
  v.d = &d;
  v.in = values;
  v.len = values_len;
  v.count = count;
  v.out = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(d.out));
  v.bools = nullptr;
  v.scalar = scalar;
  v.sink = ByteSink{v.out, d.output, reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(d.bytes)), d.bytes_cap, d.bytes_base, 0};
  if (is_bool) {
    v.bools = paris::arena::alloc_array<uint8_t>(count + 1);
    if (!v.bools) return fail(paris::kNoMemory, kDetailArena);
  }
  if (count > 0 && !values) return fail(paris::kBadArgument, kDetailArgument);
  int32_t st = decode_values(v);
  if (st != paris::kOk) return st;
  d.r_values = count;
  d.r_bytes = static_cast<uint32_t>(v.sink.used > 0xffffffffull ? 0xffffffffull : v.sink.used);
  if (v.sink.used > d.bytes_cap) return fail(paris::kNoMemory, kDetailCapacity);

  // The values land in their slots.
  uint8_t* out = v.out;
  if (dict_page || !flat) {
    if (is_bool) {
      for (uint32_t k = 0; k < count; k++) put_bit(out, k, v.bools[k] != 0);
    }
    if (!dict_page) {
      uint8_t* dd = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(d.defs_out));
      uint8_t* rr = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(d.reps_out));
      for (uint32_t i = 0; i < n; i++) {
        dd[i] = static_cast<uint8_t>(defs ? defs[i] : 0);
        rr[i] = static_cast<uint8_t>(reps[i]);
      }
    }
    return paris::kOk;
  }
  uint8_t* valid = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(d.validity));
  const int32_t max = static_cast<int32_t>(d.max_def);
  if (is_bool) {
    uint32_t k = 0;
    for (uint32_t i = 0; i < n; i++) {
      const bool here = !defs || defs[i] == max;
      put_bit(out, static_cast<uint64_t>(d.bit_offset) + i, here && v.bools[k] != 0);
      k += here;
    }
  } else if (count < n) {
    space_out(out, width, defs, n, count, max);
  }
  if (defs) {
    if (count == n) {
      set_bits(valid, d.bit_offset, n);
    } else {
      for (uint32_t i = 0; i < n; i++) put_bit(valid, static_cast<uint64_t>(d.bit_offset) + i, defs[i] == max);
    }
  }
  return paris::kOk;
}

}  // namespace

// Decodes one page as `desc` (a PageDesc in the arena) describes, writing its results back into it. Scratch comes
// from the arena and is given back before returning.
PARIS_EXPORT("page_decode") int32_t page_decode(PageDesc* desc) {
  paris::arena::Scope scope;
  g_detail = kDetailNone;
  desc->r_values = 0;
  desc->r_bytes = 0;
  desc->r_selected = 0;
  const int32_t st = page_decode_impl(*desc);
  desc->r_detail = g_detail;
  return st;
}
