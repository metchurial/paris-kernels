// SPDX-License-Identifier: Apache-2.0
/// \file
/// What every codec kernel shares: little-endian loads and stores, the copy of an LZ77 match, and the result slot.
///
/// A codec kernel takes (src, n) and writes at most `cap` bytes to dst. Nothing here reads before src or at src + n,
/// or writes at dst + cap: the fast paths below take a 16-byte step only where the caller has checked that 16 bytes
/// remain on both sides, and fall back to exact copies near either end.
#pragma once

#include <stdint.h>

namespace paris::codec {

/// Returns the little-endian 16-bit value at p.
inline uint16_t load16(const uint8_t* p) {
  uint16_t v;
  __builtin_memcpy(&v, p, 2);
  return v;
}
/// Returns the little-endian 32-bit value at p.
inline uint32_t load32(const uint8_t* p) {
  uint32_t v;
  __builtin_memcpy(&v, p, 4);
  return v;
}
/// Returns the little-endian 64-bit value at p.
inline uint64_t load64(const uint8_t* p) {
  uint64_t v;
  __builtin_memcpy(&v, p, 8);
  return v;
}
/// Returns the little-endian 24-bit value at p.
inline uint32_t load24(const uint8_t* p) { return p[0] | (p[1] << 8) | (static_cast<uint32_t>(p[2]) << 16); }
/// Returns the big-endian 32-bit value at p.
inline uint32_t load32be(const uint8_t* p) {
  return (static_cast<uint32_t>(p[0]) << 24) | (p[1] << 16) | (p[2] << 8) | p[3];
}
/// Stores v at p, little-endian.
inline void store16(uint8_t* p, uint16_t v) { __builtin_memcpy(p, &v, 2); }
/// Stores v at p, little-endian.
inline void store32(uint8_t* p, uint32_t v) { __builtin_memcpy(p, &v, 4); }
/// Stores v at p, little-endian.
inline void store64(uint8_t* p, uint64_t v) { __builtin_memcpy(p, &v, 8); }

/// Returns the index of the highest set bit of v, from 0 to 31. v must not be 0.
inline uint32_t highbit32(uint32_t v) { return 31 - __builtin_clz(v); }

/// How far src[a + k] == src[b + k] keeps holding for k < limit - b, with a < b: eight bytes at a time, then one.
inline uint32_t extend_match(const uint8_t* src, uint32_t a, uint32_t b, uint32_t limit) {
  uint32_t k = 0;
  while (b + k + 8 <= limit) {
    const uint64_t x = load64(src + a + k) ^ load64(src + b + k);
    if (x) return k + (__builtin_ctzll(x) >> 3);
    k += 8;
  }
  while (b + k < limit && src[a + k] == src[b + k]) k++;
  return k;
}

/// Copies n literal bytes. Short runs go in 16-byte moves where both buffers have the room (`room` is how many bytes
/// may be touched at each side): most literals in an LZ77 stream are short, and memory.copy has a fixed cost per call
/// that dominates a copy of a few bytes.
inline void copy_literals(uint8_t* d, const uint8_t* s, uint32_t n, uint32_t room) {
  if (n <= 64 && room >= ((n + 15) & ~15u)) {
    for (uint32_t i = 0; i < n; i += 16) __builtin_memcpy(d + i, s + i, 16);
    return;
  }
  __builtin_memcpy(d, s, n);
}

/// Copies an LZ77 match of `len` bytes from `off` bytes back, which may overlap what it writes (off < len repeats
/// the last `off` bytes). The caller has checked 0 < off <= bytes written and that the match fits; `room` is how many
/// bytes from d may be written, so a step that runs past the match only lands on bytes written later.
inline void copy_match(uint8_t* d, uint32_t off, uint32_t len, uint32_t room) {
  const uint8_t* s = d - off;
  if (room >= len + 16) {
    uint8_t* const end = d + len;
    // a step never reads a byte it has not yet written: 16-byte steps need off >= 16, 8-byte steps off >= 8
    if (off >= 16) {
      do {
        __builtin_memcpy(d, s, 16);
        d += 16;
        s += 16;
      } while (d < end);
      return;
    }
    if (off >= 8) {
      do {
        __builtin_memcpy(d, s, 8);
        d += 8;
        s += 8;
      } while (d < end);
      return;
    }
    if (len <= 32) {
      for (uint32_t i = 0; i < len; i++) d[i] = s[i];
      return;
    }
  } else if (off >= len) {
    __builtin_memcpy(d, s, len);
    return;
  } else if (len <= 32) {
    for (uint32_t i = 0; i < len; i++) d[i] = s[i];
    return;
  }
  // a short period repeated many times: copy the pattern, then the doubled pattern, each time from s, so no copy
  // overlaps itself and the distance stays a multiple of off
  uint32_t have = off;
  while (len > 0) {
    const uint32_t n = len < have ? len : have;
    __builtin_memcpy(d, s, n);
    d += n;
    len -= n;
    have += n;
  }
}

}  // namespace paris::codec
