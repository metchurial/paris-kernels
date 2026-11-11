// SPDX-License-Identifier: Apache-2.0
/// \file
/// Text as the engine compares it, shared by the predicate and aggregation kernels: bytes that JS reads as the same
/// string, and their order by code point (PostgreSQL's "C" collation, as compareText in paris-parquet has it), which
/// for valid UTF-8 is the order of the bytes.
#pragma once

#include <stdint.h>
#include <wasm_simd128.h>

namespace paris::text {

/// Returns whether p[0, n) holds only ASCII bytes, testing sixteen bytes at a time.
inline bool all_ascii(const uint8_t* p, uint32_t n) {
  uint32_t i = 0;
  v128_t acc = wasm_i8x16_splat(0);
  for (; i + 16 <= n; i += 16) acc = wasm_v128_or(acc, wasm_v128_load(p + i));
  uint32_t tail = 0;
  for (; i < n; i++) tail |= p[i];
  return (wasm_i8x16_bitmask(acc) | (tail & 0x80)) == 0;
}

/// Returns whether p[0, n) starts with the UTF-8 byte order mark EF BB BF.
inline bool starts_with_bom(const uint8_t* p, uint32_t n) { return n >= 3 && p[0] == 0xef && p[1] == 0xbb && p[2] == 0xbf; }

/// Valid UTF-8 as the WHATWG decoder reads it (no overlong forms, no surrogates, nothing past U+10FFFF): only then is
/// the string JS holds the bytes' own characters.
inline bool valid_utf8(const uint8_t* p, uint32_t n) {
  uint32_t i = 0;
  while (i < n) {
    const uint32_t c = p[i];
    if (c < 0x80) {
      i++;
      continue;
    }
    uint32_t need;
    uint32_t lo = 0x80, hi = 0xbf;
    if (c >= 0xc2 && c <= 0xdf) need = 1;
    else if (c == 0xe0) need = 2, lo = 0xa0;
    else if (c >= 0xe1 && c <= 0xec) need = 2;
    else if (c == 0xed) need = 2, hi = 0x9f;
    else if (c >= 0xee && c <= 0xef) need = 2;
    else if (c == 0xf0) need = 3, lo = 0x90;
    else if (c >= 0xf1 && c <= 0xf3) need = 3;
    else if (c == 0xf4) need = 3, hi = 0x8f;
    else return false;
    if (n - i - 1 < need) return false;
    if (p[i + 1] < lo || p[i + 1] > hi) return false;
    for (uint32_t k = 2; k <= need; k++) {
      if (p[i + k] < 0x80 || p[i + k] > 0xbf) return false;
    }
    i += need + 1;
  }
  return true;
}

/// a < b as the engine compares text: by code point (PostgreSQL's "C" collation, as compareText in paris-parquet has
/// it), which for valid UTF-8 is the order of the bytes.
inline int cmp_codepoint(const uint8_t* a, uint32_t na, const uint8_t* b, uint32_t nb) {
  const uint32_t n = na < nb ? na : nb;
  for (uint32_t i = 0; i < n; i++) {
    if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
  }
  return na < nb ? -1 : na > nb ? 1 : 0;
}

/// Returns whether a[0, na) and b[0, nb) hold the same bytes. The module has no libc, so this compares sixteen bytes
/// at a time with SIMD instead of calling memcmp.
inline bool same_bytes(const uint8_t* a, uint32_t na, const uint8_t* b, uint32_t nb) {
  if (na != nb) return false;
  uint32_t i = 0;
  for (; i + 16 <= na; i += 16) {
    if (!wasm_i8x16_all_true(wasm_i8x16_eq(wasm_v128_load(a + i), wasm_v128_load(b + i)))) return false;
  }
  for (; i < na; i++) {
    if (a[i] != b[i]) return false;
  }
  return true;
}

}  // namespace paris::text
