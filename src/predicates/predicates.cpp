// SPDX-License-Identifier: Apache-2.0
// Predicates evaluated on column batches and on encoded data (P7, decision 5). A comparison becomes a bitmap, one bit
// per value, least significant bit first, and bitmaps are combined with AND, OR and AND NOT sixteen bytes at a time; a
// selection vector is built from a bitmap only when the caller wants row numbers.
//
// The oracle is paris-parquet's own per-row evaluation (compileFilter in
// `src/page/application/engine/builder/query.js`, the bound expressions of
// `src/page/application/engine/expressions/expr.js`). A value the kernel cannot decide exactly as JS would (text that
// is not valid UTF-8 or starts with a byte order mark, which TextDecoder turns into something else; case folding of
// non-ASCII text) is reported undecided, and JS evaluates that value itself.
#include <wasm_simd128.h>

#include "predicates.h"

#include "../arena/arena.h"
#include "../text/text.h"
#include "../status/status.h"
#include "../parquet/rle-hybrid.h"

namespace {

using namespace paris::predicates;
using paris::text::all_ascii;
using paris::text::cmp_codepoint;
using paris::text::same_bytes;
using paris::text::starts_with_bom;
using paris::text::valid_utf8;

// Which check failed, reported in r_detail for tests.
enum Detail : uint32_t {
  kDetailNone = 0,
  kDetailArgument = 1,
  kDetailBytes = 2,
  kDetailArena = 3,
};

// Values are converted to doubles (or int64) a block at a time, then compared: the conversions are simple loops
// the compiler vectorizes, and the comparisons are written once over doubles instead of once per stored type.
constexpr uint32_t kBlock = 256;

inline uint32_t load_u32(const uint8_t* p) {
  uint32_t v;
  __builtin_memcpy(&v, p, 4);
  return v;
}

template <typename T>
inline T* ptr(uint32_t at) {
  return reinterpret_cast<T*>(static_cast<uintptr_t>(at));
}

inline bool bit_of(const uint8_t* bits, uint32_t i) { return (bits[i >> 3] >> (i & 7)) & 1; }

// A block of stored values as the doubles JS compares (typeSpec's conversions in paris-parquet's
// `src/page/infrastructure/parquet/types.js`).
void to_doubles(uint32_t kind, uint32_t transform, double k, const uint8_t* values, uint32_t from, uint32_t n,
                double* dst) {
  switch (kind) {
    case kNumI32: {
      const int32_t* v = reinterpret_cast<const int32_t*>(values) + from;
      for (uint32_t j = 0; j < n; j++) dst[j] = static_cast<double>(v[j]);
      break;
    }
    case kNumF32: {
      const float* v = reinterpret_cast<const float*>(values) + from;
      for (uint32_t j = 0; j < n; j++) dst[j] = static_cast<double>(v[j]);
      break;
    }
    case kNumF64:
      __builtin_memcpy(dst, reinterpret_cast<const double*>(values) + from, static_cast<uint64_t>(n) * 8);
      break;
    case kNumI64: {
      const int64_t* v = reinterpret_cast<const int64_t*>(values) + from;
      if (transform == kNanos) {
        // toMillis(NANOS): a value JS reads as a number is divided by 1e6; one it reads as a BigInt (2^53 or more
        // away from zero) is divided by 1000 as an integer, then by 1e3
        constexpr int64_t kSafe = (int64_t{1} << 53);
        for (uint32_t j = 0; j < n; j++) {
          const int64_t x = v[j];
          dst[j] = x > -kSafe && x < kSafe ? static_cast<double>(x) / 1e6 : static_cast<double>(x / 1000) / 1e3;
        }
        return;
      }
      // f64.convert_i64_s rounds to nearest, ties to even, as Number(BigInt) does
      for (uint32_t j = 0; j < n; j++) dst[j] = static_cast<double>(v[j]);
      break;
    }
    default:
      break;
  }
  if (transform == kMultiply) {
    for (uint32_t j = 0; j < n; j++) dst[j] = dst[j] * k;
  } else if (transform == kDivide) {
    for (uint32_t j = 0; j < n; j++) dst[j] = dst[j] / k;
  }
}

// One double against the literals, as the engine compares: IEEE (the builder's `key(v) < a`) or, with total, SQL's
// order in which NaN equals NaN and sorts above every number.
template <bool Total>
bool test_double(uint32_t op, double x, const double* lit, uint32_t lit_count) {
  const bool nan = x != x;
  switch (op) {
    case kEq:
      return x == lit[0];
    case kNe:
      return Total ? !(x == lit[0]) : (!nan && x != lit[0]);
    case kLt:
      return x < lit[0];
    case kLe:
      return x <= lit[0];
    case kGt:
      return x > lit[0] || (Total && nan);
    case kGe:
      return x >= lit[0] || (Total && nan);
    case kBetween:
      return x >= lit[0] && x <= lit[1];
    case kIn:
      for (uint32_t i = 0; i < lit_count; i++) {
        if (x == lit[i] || (Total && nan && lit[i] != lit[i])) return true;
      }
      return false;
    case kIsNan:
      return nan;
    case kNotNan:
      return !nan;
    case kAll:
      return true;
    default:
      return false;
  }
}

// The same, two lanes at a time.
template <bool Total>
inline v128_t test_double2(uint32_t op, v128_t x, const double* lit, uint32_t lit_count) {
  const v128_t a = wasm_f64x2_splat(lit[0]);
  const v128_t nan = wasm_f64x2_ne(x, x);
  switch (op) {
    case kEq:
      return wasm_f64x2_eq(x, a);
    case kNe:
      return Total ? wasm_f64x2_ne(x, a) : wasm_v128_andnot(wasm_f64x2_ne(x, a), nan);
    case kLt:
      return wasm_f64x2_lt(x, a);
    case kLe:
      return wasm_f64x2_le(x, a);
    case kGt:
      return Total ? wasm_v128_or(wasm_f64x2_gt(x, a), nan) : wasm_f64x2_gt(x, a);
    case kGe:
      return Total ? wasm_v128_or(wasm_f64x2_ge(x, a), nan) : wasm_f64x2_ge(x, a);
    case kBetween:
      return wasm_v128_and(wasm_f64x2_ge(x, a), wasm_f64x2_le(x, wasm_f64x2_splat(lit[1])));
    case kIn: {
      v128_t m = wasm_i64x2_splat(0);
      for (uint32_t i = 0; i < lit_count; i++) {
        m = wasm_v128_or(m, wasm_f64x2_eq(x, wasm_f64x2_splat(lit[i])));
        if (Total && lit[i] != lit[i]) m = wasm_v128_or(m, nan);
      }
      return m;
    }
    case kIsNan:
      return nan;
    case kNotNan:
      return wasm_v128_not(nan);
    case kAll:
      return wasm_i64x2_splat(-1);
    default:
      return wasm_i64x2_splat(0);
  }
}

// Bits for a block of doubles; `out` is the block's first byte (blocks start on multiples of eight values).
template <bool Total>
void bits_of_doubles(uint32_t op, const double* x, uint32_t n, const double* lit, uint32_t lit_count, uint8_t* out,
                     bool scalar) {
  uint32_t j = 0;
  if (!scalar) {
    for (; j + 8 <= n; j += 8) {
      const uint32_t m = wasm_i64x2_bitmask(test_double2<Total>(op, wasm_v128_load(x + j), lit, lit_count)) |
                         wasm_i64x2_bitmask(test_double2<Total>(op, wasm_v128_load(x + j + 2), lit, lit_count)) << 2 |
                         wasm_i64x2_bitmask(test_double2<Total>(op, wasm_v128_load(x + j + 4), lit, lit_count)) << 4 |
                         wasm_i64x2_bitmask(test_double2<Total>(op, wasm_v128_load(x + j + 6), lit, lit_count)) << 6;
      out[j >> 3] = static_cast<uint8_t>(m);
    }
  }
#pragma clang loop vectorize(disable) interleave(disable)
  for (; j < n; j += 8) {
    uint32_t m = 0;
    for (uint32_t i = 0; i < 8 && j + i < n; i++) m |= static_cast<uint32_t>(test_double<Total>(op, x[j + i], lit, lit_count)) << i;
    out[j >> 3] = static_cast<uint8_t>(m);
  }
}

bool test_int(uint32_t op, int64_t x, const int64_t* lit, uint32_t lit_count) {
  switch (op) {
    case kEq:
      return x == lit[0];
    case kNe:
      return x != lit[0];
    case kLt:
      return x < lit[0];
    case kLe:
      return x <= lit[0];
    case kGt:
      return x > lit[0];
    case kGe:
      return x >= lit[0];
    case kBetween:
      return x >= lit[0] && x <= lit[1];
    case kIn:
      for (uint32_t i = 0; i < lit_count; i++) {
        if (x == lit[i]) return true;
      }
      return false;
    case kAll:
      return true;
    default:
      return false;
  }
}

inline v128_t test_int2(uint32_t op, v128_t x, const int64_t* lit, uint32_t lit_count) {
  const v128_t a = wasm_i64x2_splat(lit[0]);
  switch (op) {
    case kEq:
      return wasm_i64x2_eq(x, a);
    case kNe:
      return wasm_i64x2_ne(x, a);
    case kLt:
      return wasm_i64x2_lt(x, a);
    case kLe:
      return wasm_i64x2_le(x, a);
    case kGt:
      return wasm_i64x2_gt(x, a);
    case kGe:
      return wasm_i64x2_ge(x, a);
    case kBetween:
      return wasm_v128_and(wasm_i64x2_ge(x, a), wasm_i64x2_le(x, wasm_i64x2_splat(lit[1])));
    case kIn: {
      v128_t m = wasm_i64x2_splat(0);
      for (uint32_t i = 0; i < lit_count; i++) m = wasm_v128_or(m, wasm_i64x2_eq(x, wasm_i64x2_splat(lit[i])));
      return m;
    }
    case kAll:
      return wasm_i64x2_splat(-1);
    default:
      return wasm_i64x2_splat(0);
  }
}

void bits_of_ints(uint32_t op, const int64_t* x, uint32_t n, const int64_t* lit, uint32_t lit_count, uint8_t* out,
                  bool scalar) {
  uint32_t j = 0;
  if (!scalar) {
    for (; j + 8 <= n; j += 8) {
      const uint32_t m = wasm_i64x2_bitmask(test_int2(op, wasm_v128_load(x + j), lit, lit_count)) |
                         wasm_i64x2_bitmask(test_int2(op, wasm_v128_load(x + j + 2), lit, lit_count)) << 2 |
                         wasm_i64x2_bitmask(test_int2(op, wasm_v128_load(x + j + 4), lit, lit_count)) << 4 |
                         wasm_i64x2_bitmask(test_int2(op, wasm_v128_load(x + j + 6), lit, lit_count)) << 6;
      out[j >> 3] = static_cast<uint8_t>(m);
    }
  }
#pragma clang loop vectorize(disable) interleave(disable)
  for (; j < n; j += 8) {
    uint32_t m = 0;
    for (uint32_t i = 0; i < 8 && j + i < n; i++) m |= static_cast<uint32_t>(test_int(op, x[j + i], lit, lit_count)) << i;
    out[j >> 3] = static_cast<uint8_t>(m);
  }
}

// int128 (a decimal's unscaled value, low word first) against int128 literals.
inline int cmp128(const uint64_t* x, const uint64_t* y) {
  const int64_t xh = static_cast<int64_t>(x[1]), yh = static_cast<int64_t>(y[1]);
  if (xh != yh) return xh < yh ? -1 : 1;
  return x[0] < y[0] ? -1 : x[0] > y[0] ? 1 : 0;
}

bool test_i128(uint32_t op, const uint64_t* x, const uint64_t* lit, uint32_t lit_count) {
  switch (op) {
    case kEq:
      return cmp128(x, lit) == 0;
    case kNe:
      return cmp128(x, lit) != 0;
    case kLt:
      return cmp128(x, lit) < 0;
    case kLe:
      return cmp128(x, lit) <= 0;
    case kGt:
      return cmp128(x, lit) > 0;
    case kGe:
      return cmp128(x, lit) >= 0;
    case kBetween:
      return cmp128(x, lit) >= 0 && cmp128(x, lit + 2) <= 0;
    case kIn:
      for (uint32_t i = 0; i < lit_count; i++) {
        if (cmp128(x, lit + 2 * i) == 0) return true;
      }
      return false;
    case kAll:
      return true;
    default:
      return false;
  }
}

int32_t numbers(NumDesc& d) {
  const bool scalar = (d.flags & kFlagScalar) != 0, exact = (d.flags & kFlagExact) != 0;
  const bool total = (d.flags & kFlagTotalOrder) != 0;
  if (d.kind > kNumI128 || d.transform > kNanos || d.op > kNone) return kDetailArgument;
  if ((d.op == kBetween && d.lit_count < 2) || (d.op <= kBetween && d.op != kIn && d.lit_count < 1)) return kDetailArgument;
  const uint8_t* values = ptr<const uint8_t>(d.values);
  uint8_t* out = ptr<uint8_t>(d.out);
  const uint32_t n = d.n;
  if (d.kind == kNumI128) {
    if (!exact) return kDetailArgument;
    const uint64_t* v = reinterpret_cast<const uint64_t*>(values);
    const uint64_t* lit = ptr<const uint64_t>(d.lits);
    for (uint32_t j = 0; j < n; j += 8) {
      uint32_t m = 0;
      for (uint32_t i = 0; i < 8 && j + i < n; i++) m |= static_cast<uint32_t>(test_i128(d.op, v + 2 * (j + i), lit, d.lit_count)) << i;
      out[j >> 3] = static_cast<uint8_t>(m);
    }
    return kDetailNone;
  }
  if (exact) {
    if ((d.kind != kNumI32 && d.kind != kNumI64) || d.transform != kNoTransform || d.op >= kIsNan) return kDetailArgument;
    int64_t* block = paris::arena::alloc_array<int64_t>(kBlock);
    if (!block) return kDetailArena;
    const int64_t* lit = ptr<const int64_t>(d.lits);
    for (uint32_t from = 0; from < n; from += kBlock) {
      const uint32_t len = n - from < kBlock ? n - from : kBlock;
      if (d.kind == kNumI32) {
        const int32_t* v = reinterpret_cast<const int32_t*>(values) + from;
        for (uint32_t j = 0; j < len; j++) block[j] = v[j];
      } else {
        __builtin_memcpy(block, reinterpret_cast<const int64_t*>(values) + from, static_cast<uint64_t>(len) * 8);
      }
      bits_of_ints(d.op, block, len, lit, d.lit_count, out + (from >> 3), scalar);
    }
    return kDetailNone;
  }
  double* block = paris::arena::alloc_array<double>(kBlock);
  if (!block) return kDetailArena;
  const double* lit = ptr<const double>(d.lits);
  for (uint32_t from = 0; from < n; from += kBlock) {
    const uint32_t len = n - from < kBlock ? n - from : kBlock;
    to_doubles(d.kind, d.transform, d.k, values, from, len, block);
    if (total) bits_of_doubles<true>(d.op, block, len, lit, d.lit_count, out + (from >> 3), scalar);
    else bits_of_doubles<false>(d.op, block, len, lit, d.lit_count, out + (from >> 3), scalar);
  }
  return kDetailNone;
}

inline uint32_t utf8_len(uint32_t lead) { return lead < 0x80 ? 1 : lead < 0xe0 ? 2 : lead < 0xf0 ? 3 : 4; }


inline uint32_t lower(uint32_t c) { return c - 'A' < 26u ? c | 0x20 : c; }

// LIKE over valid UTF-8: `_` is one character, `%` any run. One backtracking point (the last `%`) is enough for
// patterns of literals and these two wildcards; it moves forward a character at a time, so `_` never starts inside
// a character.
bool like_match(const uint8_t* s, uint32_t n, const uint16_t* p, uint32_t m, bool fold) {
  uint32_t si = 0, pi = 0, star = 0xffffffffu, mark = 0;
  while (si < n) {
    if (pi < m) {
      const uint32_t t = p[pi];
      if (t == kAnyOne) {
        si += utf8_len(s[si]);
        pi++;
        continue;
      }
      if (t == kAnyRun) {
        star = pi++;
        mark = si;
        continue;
      }
      if ((fold ? lower(s[si]) : s[si]) == t) {
        si++;
        pi++;
        continue;
      }
    }
    if (star == 0xffffffffu) return false;
    pi = star + 1;
    mark += utf8_len(s[mark]);
    si = mark;
  }
  if (si > n) return false;
  while (pi < m && p[pi] == kAnyRun) pi++;
  return pi == m;
}

struct Text {
  const TextDesc* d;
  const uint32_t* lits;  // pointer, length pairs
  const uint16_t* pattern;
  bool fold, ascii_only;
};

enum Verdict : uint32_t { kFalse = 0, kTrue = 1, kUndecided = 2 };

uint32_t text_one(const Text& t, const uint8_t* s, uint32_t n) {
  const TextDesc& d = *t.d;
  const bool ascii = all_ascii(s, n);
  if (!ascii) {
    if (t.ascii_only) return kUndecided;
    // TextDecoder drops a leading byte order mark and replaces invalid bytes: such a value is not its bytes
    if (starts_with_bom(s, n) || !valid_utf8(s, n)) return kUndecided;
  }
  const uint8_t* a = ptr<const uint8_t>(t.lits[0]);
  const uint32_t na = t.lits[1];
  switch (d.op) {
    case kEq:
      return same_bytes(s, n, a, na);
    case kNe:
      return !same_bytes(s, n, a, na);
    case kLt:
      return cmp_codepoint(s, n, a, na) < 0;
    case kLe:
      return cmp_codepoint(s, n, a, na) <= 0;
    case kGt:
      return cmp_codepoint(s, n, a, na) > 0;
    case kGe:
      return cmp_codepoint(s, n, a, na) >= 0;
    case kBetween:
      return cmp_codepoint(s, n, a, na) >= 0 && cmp_codepoint(s, n, ptr<const uint8_t>(t.lits[2]), t.lits[3]) <= 0;
    case kIn:
      for (uint32_t i = 0; i < d.lit_count; i++) {
        if (same_bytes(s, n, ptr<const uint8_t>(t.lits[2 * i]), t.lits[2 * i + 1])) return kTrue;
      }
      return kFalse;
    case kLike:
      return like_match(s, n, t.pattern, d.pattern_len, t.fold);
    default:
      return kFalse;
  }
}

// Equality with a literal of at most 12 bytes is one 16-byte comparison of views (the decoder zeroes a short view's
// unused bytes); a view that differs is false, unless its bytes start with a byte order mark, which JS's string of it
// would not have (JS made sure the literal has no U+FFFD, which invalid bytes decode to).
void text_equal_short(const TextDesc& d, const uint8_t* views, const uint8_t* lit, uint32_t lit_len, bool negate,
                      uint8_t* out, uint8_t* und, uint32_t& undecided) {
  uint8_t key[16] = {0};
  __builtin_memcpy(key, &lit_len, 4);
  __builtin_memcpy(key + 4, lit, lit_len);
  const v128_t k = wasm_v128_load(key);
  const uint32_t n = d.n;
  for (uint32_t j = 0; j < n; j += 8) {
    uint32_t m = 0, u = 0;
    for (uint32_t i = 0; i < 8 && j + i < n; i++) {
      const uint8_t* v = views + static_cast<uint64_t>(j + i) * 16;
      const v128_t x = wasm_v128_load(v);
      if (wasm_i8x16_all_true(wasm_i8x16_eq(x, k))) m |= 1u << i;
      else if (v[4] == 0xef && v[5] == 0xbb && v[6] == 0xbf && load_u32(v) >= 3) u |= 1u << i;
    }
    out[j >> 3] = static_cast<uint8_t>(negate ? ~m & ~u : m);
    und[j >> 3] = static_cast<uint8_t>(u);
    undecided += __builtin_popcount(u);
  }
}

int32_t text(TextDesc& d) {
  if (d.op > kLike || (d.op >= kIsNan && d.op != kLike)) return kDetailArgument;
  if (d.op != kLike && d.op != kIn && d.lit_count < (d.op == kBetween ? 2u : 1u)) return kDetailArgument;
  Text t;
  t.d = &d;
  t.lits = ptr<const uint32_t>(d.lits);
  t.pattern = ptr<const uint16_t>(d.pattern);
  t.fold = (d.flags & kTextFold) != 0;
  t.ascii_only = (d.flags & kTextAsciiOnly) != 0;
  const uint8_t* views = ptr<const uint8_t>(d.views);
  const uint8_t* bytes = ptr<const uint8_t>(d.bytes);
  uint8_t* out = ptr<uint8_t>(d.out);
  uint8_t* und = ptr<uint8_t>(d.undecided);
  uint32_t undecided = 0;
  if ((d.op == kEq || d.op == kNe) && t.lits[1] <= 12 && !(d.flags & kTextScalar)) {
    text_equal_short(d, views, ptr<const uint8_t>(t.lits[0]), t.lits[1], d.op == kNe, out, und, undecided);
    d.r_undecided = undecided;
    return kDetailNone;
  }
  const uint32_t n = d.n;
  for (uint32_t j = 0; j < n; j += 8) {
    uint32_t m = 0, u = 0;
    for (uint32_t i = 0; i < 8 && j + i < n; i++) {
      const uint8_t* v = views + static_cast<uint64_t>(j + i) * 16;
      const uint32_t len = load_u32(v);
      const uint8_t* s;
      if (len <= 12) {
        s = v + 4;
      } else {
        const uint32_t off = load_u32(v + 8);
        if (off < d.bytes_lo || off - d.bytes_lo > d.bytes_len || len > d.bytes_len - (off - d.bytes_lo)) return kDetailBytes;
        s = bytes + (off - d.bytes_lo);
      }
      const uint32_t r = text_one(t, s, len);
      if (r == kTrue) m |= 1u << i;
      else if (r == kUndecided) u |= 1u << i;
    }
    out[j >> 3] = static_cast<uint8_t>(m);
    und[j >> 3] = static_cast<uint8_t>(u);
    undecided += __builtin_popcount(u);
  }
  d.r_undecided = undecided;
  return kDetailNone;
}

// q's bits as 32 bytes, for the swizzle lookup of byte codes (entries past q_count are 0).
inline void q_table(const uint8_t* q, uint32_t q_count, uint8_t* t) {
  __builtin_memset(t, 0, 32);
  const uint32_t whole = q_count >> 3;
  __builtin_memcpy(t, q, whole < 32 ? whole : 32);
  if ((q_count & 7) && whole < 32) t[whole] = q[whole] & static_cast<uint8_t>((1u << (q_count & 7)) - 1);
}

// Sixteen byte codes looked up in q at once: the byte holding each code's bit (two 16-byte tables, codes >> 3), then
// the bit within it (a third swizzle gives 1 << (code & 7)). Lanes are 0xff where the entry is in q.
inline v128_t lookup16(v128_t codes, v128_t lo, v128_t hi) {
  const v128_t idx = wasm_u8x16_shr(codes, 3);
  const v128_t byte = wasm_v128_or(wasm_i8x16_swizzle(lo, idx), wasm_i8x16_swizzle(hi, wasm_i8x16_sub(idx, wasm_i8x16_splat(16))));
  const v128_t bit = wasm_i8x16_swizzle(wasm_i8x16_make(1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128),
                                        wasm_v128_and(codes, wasm_i8x16_splat(7)));
  return wasm_i8x16_ne(wasm_v128_and(byte, bit), wasm_i8x16_splat(0));
}

// A dictionary of at most sixteen entries: q as one byte per entry, one swizzle per sixteen codes.
inline v128_t small_table(const uint8_t* q, uint32_t q_count) {
  uint8_t t[16] = {0};
  for (uint32_t e = 0; e < q_count && e < 16; e++) t[e] = bit_of(q, e) ? 0xff : 0;
  return wasm_v128_load(t);
}

inline uint32_t code_at(const uint8_t* codes, uint32_t width, uint32_t j) {
  return width == 1 ? codes[j] : width == 2 ? reinterpret_cast<const uint16_t*>(codes)[j] : reinterpret_cast<const uint32_t*>(codes)[j];
}

void codes_lookup(uint32_t width, const uint8_t* codes, uint32_t n, const uint8_t* q, uint32_t q_count, uint8_t* out,
                  bool scalar) {
  uint32_t j = 0;
  if (!scalar && width == 1 && q_count <= 256) {
    if (q_count <= 16) {
      const v128_t t = small_table(q, q_count);
      for (; j + 16 <= n; j += 16) {
        const uint32_t m = wasm_i8x16_bitmask(wasm_i8x16_swizzle(t, wasm_v128_load(codes + j)));
        out[j >> 3] = static_cast<uint8_t>(m);
        out[(j >> 3) + 1] = static_cast<uint8_t>(m >> 8);
      }
    } else {
      uint8_t t[32];
      q_table(q, q_count, t);
      const v128_t lo = wasm_v128_load(t), hi = wasm_v128_load(t + 16);
      for (; j + 16 <= n; j += 16) {
        const uint32_t m = wasm_i8x16_bitmask(lookup16(wasm_v128_load(codes + j), lo, hi));
        out[j >> 3] = static_cast<uint8_t>(m);
        out[(j >> 3) + 1] = static_cast<uint8_t>(m >> 8);
      }
    }
  }
#pragma clang loop vectorize(disable) interleave(disable)
  for (; j < n; j += 8) {
    uint32_t m = 0;
    for (uint32_t i = 0; i < 8 && j + i < n; i++) {
      const uint32_t c = code_at(codes, width, j + i);
      m |= static_cast<uint32_t>(c < q_count && bit_of(q, c)) << i;
    }
    out[j >> 3] = static_cast<uint8_t>(m);
  }
}

// Codes equal to one of a few entries, compared directly: a predicate true for one dictionary entry (equality) or a
// handful (a short IN list) needs no table.
void codes_in(uint32_t width, const uint8_t* codes, uint32_t n, const uint32_t* list, uint32_t k, uint8_t* out,
              bool scalar) {
  uint32_t j = 0;
  if (!scalar && width == 1) {
    for (; j + 16 <= n; j += 16) {
      const v128_t c = wasm_v128_load(codes + j);
      v128_t m = wasm_i8x16_splat(0);
      for (uint32_t i = 0; i < k; i++) {
        if (list[i] < 256) m = wasm_v128_or(m, wasm_i8x16_eq(c, wasm_i8x16_splat(static_cast<int8_t>(list[i]))));
      }
      const uint32_t b = wasm_i8x16_bitmask(m);
      out[j >> 3] = static_cast<uint8_t>(b);
      out[(j >> 3) + 1] = static_cast<uint8_t>(b >> 8);
    }
  } else if (!scalar && width == 2) {
    const uint16_t* c16 = reinterpret_cast<const uint16_t*>(codes);
    for (; j + 8 <= n; j += 8) {
      const v128_t c = wasm_v128_load(c16 + j);
      v128_t m = wasm_i16x8_splat(0);
      for (uint32_t i = 0; i < k; i++) {
        if (list[i] < 65536) m = wasm_v128_or(m, wasm_i16x8_eq(c, wasm_i16x8_splat(static_cast<int16_t>(list[i]))));
      }
      out[j >> 3] = static_cast<uint8_t>(wasm_i16x8_bitmask(m));
    }
  } else if (!scalar) {
    const uint32_t* c32 = reinterpret_cast<const uint32_t*>(codes);
    for (; j + 8 <= n; j += 8) {
      const v128_t c0 = wasm_v128_load(c32 + j), c1 = wasm_v128_load(c32 + j + 4);
      v128_t m0 = wasm_i32x4_splat(0), m1 = m0;
      for (uint32_t i = 0; i < k; i++) {
        const v128_t s = wasm_i32x4_splat(static_cast<int32_t>(list[i]));
        m0 = wasm_v128_or(m0, wasm_i32x4_eq(c0, s));
        m1 = wasm_v128_or(m1, wasm_i32x4_eq(c1, s));
      }
      out[j >> 3] = static_cast<uint8_t>(wasm_i32x4_bitmask(m0) | wasm_i32x4_bitmask(m1) << 4);
    }
  }
#pragma clang loop vectorize(disable) interleave(disable)
  for (; j < n; j += 8) {
    uint32_t m = 0;
    for (uint32_t i = 0; i < 8 && j + i < n; i++) {
      const uint32_t c = code_at(codes, width, j + i);
      bool hit = false;
      for (uint32_t x = 0; x < k; x++) hit = hit || c == list[x];
      m |= static_cast<uint32_t>(hit) << i;
    }
    out[j >> 3] = static_cast<uint8_t>(m);
  }
}

// Bytes (0 or 1, one per index) for unpacked indices, each checked against q_count.
bool lookup_bytes(const int32_t* idx, uint32_t count, const uint8_t* q, uint32_t q_count, uint32_t width, uint8_t* out,
                  bool scalar) {
  uint32_t over = 0;
  for (uint32_t k = 0; k < count; k++) over |= static_cast<uint32_t>(idx[k]) >= q_count;
  if (over) return false;
  uint32_t k = 0;
  if (!scalar && width <= 8 && q_count <= 256) {
    uint8_t t[32];
    q_table(q, q_count, t);
    const v128_t lo = wasm_v128_load(t), hi = wasm_v128_load(t + 16), one = wasm_i8x16_splat(1);
    for (; k + 16 <= count; k += 16) {
      // indices below 256 narrow to bytes without saturating
      const v128_t a = wasm_u16x8_narrow_i32x4(wasm_v128_load(idx + k), wasm_v128_load(idx + k + 4));
      const v128_t b = wasm_u16x8_narrow_i32x4(wasm_v128_load(idx + k + 8), wasm_v128_load(idx + k + 12));
      wasm_v128_store(out + k, wasm_v128_and(lookup16(wasm_u8x16_narrow_i16x8(a, b), lo, hi), one));
    }
  }
#pragma clang loop vectorize(disable) interleave(disable)
  for (; k < count; k++) out[k] = bit_of(q, static_cast<uint32_t>(idx[k]));
  return true;
}

void bits_binary(uint32_t which, const uint8_t* a, const uint8_t* b, uint8_t* out, uint32_t nbytes) {
  uint32_t i = 0;
  for (; i + 16 <= nbytes; i += 16) {
    const v128_t x = wasm_v128_load(a + i), y = wasm_v128_load(b + i);
    wasm_v128_store(out + i, which == 0 ? wasm_v128_and(x, y) : which == 1 ? wasm_v128_or(x, y) : wasm_v128_andnot(x, y));
  }
  for (; i < nbytes; i++) out[i] = static_cast<uint8_t>(which == 0 ? a[i] & b[i] : which == 1 ? a[i] | b[i] : a[i] & ~b[i]);
}

}  // namespace

namespace paris::predicates {

int32_t match_indices(const uint8_t* in, uint32_t len, uint32_t width, uint32_t count, const uint8_t* q,
                      uint32_t q_count, uint8_t* out, bool scalar) {
  if (width > 32) return paris::kCorrupt;
  constexpr uint32_t kPiece = 1024;
  int32_t* idx = paris::arena::alloc_array<int32_t>(kPiece);
  if (!idx) return paris::kNoMemory;
  const uint32_t value_bytes = (width + 7) >> 3;
  uint32_t pos = 0, n = 0;
  while (n < count && pos < len) {
    uint32_t header = 0;
    for (uint32_t shift = 0;; shift += 7) {
      if (pos >= len) return paris::kCorrupt;
      const uint32_t by = in[pos++];
      if (shift == 28 && by > 7) return paris::kCorrupt;
      header |= (by & 0x7f) << shift;
      if ((by & 0x80) == 0) break;
    }
    const uint32_t left = count - n;
    if (header & 1) {
      const uint64_t values = static_cast<uint64_t>(header >> 1) * 8;
      const uint32_t take = values < left ? static_cast<uint32_t>(values) : left;
      const uint64_t need = (static_cast<uint64_t>(take) * width + 7) >> 3;
      if (pos + need > len) return paris::kCorrupt;
      // pieces of a whole number of groups, so each piece starts on a byte
      for (uint32_t done = 0; done < take; done += kPiece) {
        const uint32_t m = take - done < kPiece ? take - done : kPiece;
        const uint32_t at = pos + static_cast<uint32_t>((static_cast<uint64_t>(done) * width) >> 3);
        paris::parquet::rle_unpack(in + at, len - at, width, m, idx, scalar);
        if (!lookup_bytes(idx, m, q, q_count, width, out + n + done, scalar)) return paris::kCorrupt;
      }
      n += take;
      const uint64_t next = pos + static_cast<uint64_t>(header >> 1) * width;
      pos = next < len ? static_cast<uint32_t>(next) : len;
    } else {
      if (pos + value_bytes > len) return paris::kCorrupt;
      uint32_t v = 0;
      for (uint32_t i = 0; i < value_bytes; i++) v |= static_cast<uint32_t>(in[pos + i]) << (8 * i);
      pos += value_bytes;
      if (v >= q_count) return paris::kCorrupt;
      const uint32_t run = header >> 1;
      const uint32_t take = run < left ? run : left;
      __builtin_memset(out + n, bit_of(q, v) ? 1 : 0, take);
      n += take;
    }
  }
  if (n < count) {
    // indices the runs do not reach are 0, as in the oracle
    if (q_count == 0) return paris::kCorrupt;
    __builtin_memset(out + n, bit_of(q, 0) ? 1 : 0, count - n);
  }
  return paris::kOk;
}

}  // namespace paris::predicates

// Compares numbers as a NumDesc (in the arena) says, writing a bit per value.
PARIS_EXPORT("pred_numbers") int32_t pred_numbers(NumDesc* d) {
  paris::arena::Scope scope;
  d->r_detail = numbers(*d);
  return d->r_detail == kDetailNone ? paris::kOk : d->r_detail == kDetailArena ? paris::kNoMemory : paris::kBadArgument;
}

// Compares text views as a TextDesc says: a bit per value, and an undecided bit where JS must decide.
PARIS_EXPORT("pred_text") int32_t pred_text(TextDesc* d) {
  paris::arena::Scope scope;
  d->r_undecided = 0;
  d->r_detail = text(*d);
  return d->r_detail == kDetailNone ? paris::kOk : d->r_detail == kDetailBytes ? paris::kCorrupt : paris::kBadArgument;
}

// Bit j of out = bit code[j] of q (`width` bytes per code; codes at or past q_count give 0).
PARIS_EXPORT("pred_codes")
int32_t pred_codes(uint32_t width, const uint8_t* codes, uint32_t n, const uint8_t* q, uint32_t q_count, uint8_t* out,
                   uint32_t flags) {
  if (width != 1 && width != 2 && width != 4) return paris::kBadArgument;
  codes_lookup(width, codes, n, q, q_count, out, (flags & kFlagScalar) != 0);
  return paris::kOk;
}

// Bit j of out = code[j] is one of list[0, k).
PARIS_EXPORT("pred_codes_in")
int32_t pred_codes_in(uint32_t width, const uint8_t* codes, uint32_t n, const uint32_t* list, uint32_t k, uint8_t* out,
                      uint32_t flags) {
  if (width != 1 && width != 2 && width != 4) return paris::kBadArgument;
  codes_in(width, codes, n, list, k, out, (flags & kFlagScalar) != 0);
  return paris::kOk;
}

// out = a AND b, a OR b, or a AND NOT b (which = 0, 1, 2), over nbytes bytes.
PARIS_EXPORT("bits_combine")
int32_t bits_combine(uint32_t which, const uint8_t* a, const uint8_t* b, uint8_t* out, uint32_t nbytes) {
  if (which > 2) return paris::kBadArgument;
  bits_binary(which, a, b, out, nbytes);
  return paris::kOk;
}

// How many of the first nbits bits are set.
PARIS_EXPORT("bits_count") uint32_t bits_count(const uint8_t* a, uint32_t nbits) {
  uint32_t total = 0, i = 0;
  const uint32_t whole = nbits >> 3;
  for (; i + 8 <= whole; i += 8) {
    uint64_t w;
    __builtin_memcpy(&w, a + i, 8);
    total += static_cast<uint32_t>(__builtin_popcountll(w));
  }
  for (; i < whole; i++) total += static_cast<uint32_t>(__builtin_popcount(a[i]));
  if (nbits & 7) total += static_cast<uint32_t>(__builtin_popcount(a[whole] & ((1u << (nbits & 7)) - 1)));
  return total;
}

// The positions of the set bits among the first nbits, plus base, in order: a selection vector, made with count
// trailing zeros a word at a time. Returns how many were written.
PARIS_EXPORT("bits_select") uint32_t bits_select(const uint8_t* a, uint32_t nbits, int32_t base, int32_t* out) {
  uint32_t k = 0, i = 0;
  const uint32_t whole = nbits >> 3;
  for (; i + 8 <= whole; i += 8) {
    uint64_t w;
    __builtin_memcpy(&w, a + i, 8);
    while (w) {
      out[k++] = base + static_cast<int32_t>(i * 8 + static_cast<uint32_t>(__builtin_ctzll(w)));
      w &= w - 1;
    }
  }
  for (; i * 8 < nbits; i++) {
    uint32_t w = a[i];
    if (i == whole) w &= (1u << (nbits & 7)) - 1;
    while (w) {
      out[k++] = base + static_cast<int32_t>(i * 8 + static_cast<uint32_t>(__builtin_ctz(w)));
      w &= w - 1;
    }
  }
  return k;
}
