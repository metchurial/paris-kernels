// SPDX-License-Identifier: Apache-2.0
// Parquet's RLE / bit-packed hybrid encoding, decoded into int32 (dictionary indices, definition and repetition levels,
// booleans). The JS oracle is rleHybridJs in paris-parquet's `src/page/infrastructure/parquet/encoding.js`; on every
// input this kernel accepts (status kOk) its output is the oracle's, value for value.
//
// A run header is a ULEB128 varint. Odd: a bit-packed run of (header >> 1) groups of eight values, each group `width`
// bytes, values packed least significant bit first. Even: one value repeated (header >> 1) times, stored little-endian
// in ceil(width / 8) bytes.
//
// Every read is checked against the input length. A run whose bytes would reach past the end, or a header wider than 31
// bits, is kCorrupt; JS then decodes the page its own way, so a damaged file reads as it does without the kernel.
#include <wasm_simd128.h>

#include "rle-hybrid.h"

#include "../status/status.h"

namespace {

using Unpack = void (*)(const uint8_t* src, uint32_t avail, uint32_t count, int32_t* dst);

// Bit i of byte k is value bit (8k + i), so a little-endian load followed by a shift finds any value. Reads stay
// inside [src, src + avail): the last eight bytes are assembled one at a time.
inline uint64_t load64(const uint8_t* src, uint32_t avail, uint32_t at) {
  uint64_t word = 0;
  if (at + 8 <= avail) {
    __builtin_memcpy(&word, src + at, 8);
    return word;
  }
  for (uint32_t i = 0; at + i < avail && i < 8; i++) word |= static_cast<uint64_t>(src[at + i]) << (8 * i);
  return word;
}

// One value at a time. It is the path for widths 25 to 31, for the tail a vector load would overrun, and the "scalar
// wasm" column of paris-parquet's `tests/bench/kernels`; vectorizing is turned off so that column measures what it
// says.
template <unsigned W>
void unpack_scalar(const uint8_t* src, uint32_t avail, uint32_t count, int32_t* dst) {
  constexpr uint64_t mask = (1ull << W) - 1;
#pragma clang loop vectorize(disable) interleave(disable)
  for (uint32_t k = 0; k < count; k++) {
    const uint64_t bit = static_cast<uint64_t>(k) * W;
    const uint64_t word = load64(src, avail, static_cast<uint32_t>(bit >> 3));
    dst[k] = static_cast<int32_t>(static_cast<uint32_t>((word >> (bit & 7)) & mask));
  }
}

template <>
void unpack_scalar<0>(const uint8_t*, uint32_t, uint32_t count, int32_t* dst) {
#pragma clang loop vectorize(disable) interleave(disable)
  for (uint32_t k = 0; k < count; k++) dst[k] = 0;
}

// Byte index of value j's first byte, and its bit offset inside that byte, for values packed W bits apart
// starting `bit0` bits into a vector.
constexpr int8_t byte_of(unsigned W, unsigned bit0, unsigned j, unsigned extra) {
  return static_cast<int8_t>(((bit0 + j * W) >> 3) + extra);
}
constexpr unsigned shift_of(unsigned W, unsigned bit0, unsigned j) { return (bit0 + j * W) & 7; }

// Widths 1 to 7, sixteen values (two groups, 2W bytes) per 16-byte load. Each 16-bit lane gathers the two bytes
// holding one value. There is no per-lane variable shift in wasm SIMD, so the shift right by s is a multiply by
// 2^(8-s) (bits s..s+W-1 land on 8..8+W-1, which fits 16 bits since W <= 8) and one constant shift right by 8.
// Swizzle indices past 15 give zero bytes, which only ever stand for bits above the value.
template <unsigned W, unsigned B>
inline v128_t gather16() {
  return wasm_i8x16_make(byte_of(W, 8 * B, 0, 0), byte_of(W, 8 * B, 0, 1), byte_of(W, 8 * B, 1, 0),
                         byte_of(W, 8 * B, 1, 1), byte_of(W, 8 * B, 2, 0), byte_of(W, 8 * B, 2, 1),
                         byte_of(W, 8 * B, 3, 0), byte_of(W, 8 * B, 3, 1), byte_of(W, 8 * B, 4, 0),
                         byte_of(W, 8 * B, 4, 1), byte_of(W, 8 * B, 5, 0), byte_of(W, 8 * B, 5, 1),
                         byte_of(W, 8 * B, 6, 0), byte_of(W, 8 * B, 6, 1), byte_of(W, 8 * B, 7, 0),
                         byte_of(W, 8 * B, 7, 1));
}
template <unsigned W>
inline v128_t scale16() {
  return wasm_u16x8_make(1u << (8 - shift_of(W, 0, 0)), 1u << (8 - shift_of(W, 0, 1)), 1u << (8 - shift_of(W, 0, 2)),
                         1u << (8 - shift_of(W, 0, 3)), 1u << (8 - shift_of(W, 0, 4)), 1u << (8 - shift_of(W, 0, 5)),
                         1u << (8 - shift_of(W, 0, 6)), 1u << (8 - shift_of(W, 0, 7)));
}

template <unsigned W>
inline void store_group16(v128_t lanes, int32_t* dst) {
  const v128_t v = wasm_v128_and(wasm_u16x8_shr(wasm_i16x8_mul(lanes, scale16<W>()), 8), wasm_u16x8_splat((1u << W) - 1));
  wasm_v128_store(dst, wasm_u32x4_extend_low_u16x8(v));
  wasm_v128_store(dst + 4, wasm_u32x4_extend_high_u16x8(v));
}

template <unsigned W>
void unpack_simd_narrow(const uint8_t* src, uint32_t avail, uint32_t count, int32_t* dst) {
  uint32_t k = 0, at = 0;
  // a group of eight W-bit values is exactly W bytes, so the second group of a pair starts on byte W
  for (; k + 16 <= count && at + 16 <= avail; k += 16, at += 2 * W) {
    const v128_t in = wasm_v128_load(src + at);
    store_group16<W>(wasm_i8x16_swizzle(in, gather16<W, 0>()), dst + k);
    store_group16<W>(wasm_i8x16_swizzle(in, gather16<W, W>()), dst + k + 8);
  }
  unpack_scalar<W>(src + at, avail - at, count - k, dst + k);
}

// Width 8 is bytes: widen.
void unpack_simd_8(const uint8_t* src, uint32_t avail, uint32_t count, int32_t* dst) {
  uint32_t k = 0;
  for (; k + 16 <= count && k + 16 <= avail; k += 16) {
    const v128_t in = wasm_v128_load(src + k);
    const v128_t lo = wasm_u16x8_extend_low_u8x16(in), hi = wasm_u16x8_extend_high_u8x16(in);
    wasm_v128_store(dst + k, wasm_u32x4_extend_low_u16x8(lo));
    wasm_v128_store(dst + k + 4, wasm_u32x4_extend_high_u16x8(lo));
    wasm_v128_store(dst + k + 8, wasm_u32x4_extend_low_u16x8(hi));
    wasm_v128_store(dst + k + 12, wasm_u32x4_extend_high_u16x8(hi));
  }
  unpack_scalar<8>(src + k, avail - k, count - k, dst + k);
}

// Widths 9 to 24, four values per 32-bit lane vector, two vectors per group of eight. Half h of a group starts
// 4Wh bits in, which is byte 4Wh/8 and bit 0 or 4. Same multiply-for-shift as above: bits s..s+W-1 land on
// 8..8+W-1, which fits 32 bits while W <= 24.
template <unsigned W, unsigned H>
inline v128_t gather32() {
  constexpr unsigned b0 = (4 * W * H) & 7;
  return wasm_i8x16_make(byte_of(W, b0, 0, 0), byte_of(W, b0, 0, 1), byte_of(W, b0, 0, 2), byte_of(W, b0, 0, 3),
                         byte_of(W, b0, 1, 0), byte_of(W, b0, 1, 1), byte_of(W, b0, 1, 2), byte_of(W, b0, 1, 3),
                         byte_of(W, b0, 2, 0), byte_of(W, b0, 2, 1), byte_of(W, b0, 2, 2), byte_of(W, b0, 2, 3),
                         byte_of(W, b0, 3, 0), byte_of(W, b0, 3, 1), byte_of(W, b0, 3, 2), byte_of(W, b0, 3, 3));
}
template <unsigned W, unsigned H>
inline v128_t scale32() {
  constexpr unsigned b0 = (4 * W * H) & 7;
  return wasm_u32x4_make(1u << (8 - shift_of(W, b0, 0)), 1u << (8 - shift_of(W, b0, 1)), 1u << (8 - shift_of(W, b0, 2)),
                         1u << (8 - shift_of(W, b0, 3)));
}
template <unsigned W, unsigned H>
inline void store_half32(const uint8_t* group, int32_t* dst) {
  const v128_t lanes = wasm_i8x16_swizzle(wasm_v128_load(group + ((4 * W * H) >> 3)), gather32<W, H>());
  const v128_t v = wasm_v128_and(wasm_u32x4_shr(wasm_i32x4_mul(lanes, scale32<W, H>()), 8), wasm_u32x4_splat((1u << W) - 1));
  wasm_v128_store(dst + 4 * H, v);
}

template <unsigned W>
void unpack_simd_wide(const uint8_t* src, uint32_t avail, uint32_t count, int32_t* dst) {
  uint32_t k = 0, at = 0;
  // the second half's load starts W/2 bytes in and must also stay inside the input
  for (; k + 8 <= count && at + (W / 2) + 16 <= avail; k += 8, at += W) {
    store_half32<W, 0>(src + at, dst + k);
    store_half32<W, 1>(src + at, dst + k);
  }
  unpack_scalar<W>(src + at, avail - at, count - k, dst + k);
}

// Width 16 is little-endian u16: widen.
void unpack_simd_16(const uint8_t* src, uint32_t avail, uint32_t count, int32_t* dst) {
  uint32_t k = 0;
  for (; k + 8 <= count && 2 * k + 16 <= avail; k += 8) {
    const v128_t in = wasm_v128_load(src + 2 * k);
    wasm_v128_store(dst + k, wasm_u32x4_extend_low_u16x8(in));
    wasm_v128_store(dst + k + 4, wasm_u32x4_extend_high_u16x8(in));
  }
  unpack_scalar<16>(src + 2 * k, avail - 2 * k, count - k, dst + k);
}

// Width 32 is the values themselves.
void unpack_copy_32(const uint8_t* src, uint32_t, uint32_t count, int32_t* dst) {
  __builtin_memcpy(dst, src, static_cast<uint64_t>(count) * 4);
}

#define PARIS_SCALAR(W) unpack_scalar<W>
constexpr Unpack kScalar[33] = {
    PARIS_SCALAR(0),  PARIS_SCALAR(1),  PARIS_SCALAR(2),  PARIS_SCALAR(3),  PARIS_SCALAR(4),  PARIS_SCALAR(5),
    PARIS_SCALAR(6),  PARIS_SCALAR(7),  PARIS_SCALAR(8),  PARIS_SCALAR(9),  PARIS_SCALAR(10), PARIS_SCALAR(11),
    PARIS_SCALAR(12), PARIS_SCALAR(13), PARIS_SCALAR(14), PARIS_SCALAR(15), PARIS_SCALAR(16), PARIS_SCALAR(17),
    PARIS_SCALAR(18), PARIS_SCALAR(19), PARIS_SCALAR(20), PARIS_SCALAR(21), PARIS_SCALAR(22), PARIS_SCALAR(23),
    PARIS_SCALAR(24), PARIS_SCALAR(25), PARIS_SCALAR(26), PARIS_SCALAR(27), PARIS_SCALAR(28), PARIS_SCALAR(29),
    PARIS_SCALAR(30), PARIS_SCALAR(31), PARIS_SCALAR(32),
};
#undef PARIS_SCALAR

constexpr Unpack kSimd[33] = {
    unpack_scalar<0>,        unpack_simd_narrow<1>,   unpack_simd_narrow<2>,   unpack_simd_narrow<3>,
    unpack_simd_narrow<4>,   unpack_simd_narrow<5>,   unpack_simd_narrow<6>,   unpack_simd_narrow<7>,
    unpack_simd_8,           unpack_simd_wide<9>,     unpack_simd_wide<10>,    unpack_simd_wide<11>,
    unpack_simd_wide<12>,    unpack_simd_wide<13>,    unpack_simd_wide<14>,    unpack_simd_wide<15>,
    unpack_simd_16,          unpack_simd_wide<17>,    unpack_simd_wide<18>,    unpack_simd_wide<19>,
    unpack_simd_wide<20>,    unpack_simd_wide<21>,    unpack_simd_wide<22>,    unpack_simd_wide<23>,
    unpack_simd_wide<24>,    unpack_scalar<25>,       unpack_scalar<26>,       unpack_scalar<27>,
    unpack_scalar<28>,       unpack_scalar<29>,       unpack_scalar<30>,       unpack_scalar<31>,
    unpack_copy_32,
};

// a table one entry short compiles, with a null at the end; a call through it traps
constexpr bool complete(const Unpack* t) {
  for (unsigned w = 0; w <= 32; w++)
    if (t[w] == nullptr) return false;
  return true;
}
static_assert(complete(kScalar) && complete(kSimd), "an unpack table misses a width");

void fill_scalar(int32_t* dst, uint32_t count, int32_t v) {
#pragma clang loop vectorize(disable) interleave(disable)
  for (uint32_t k = 0; k < count; k++) dst[k] = v;
}

void fill_simd(int32_t* dst, uint32_t count, int32_t v) {
  const v128_t s = wasm_i32x4_splat(v);
  uint32_t k = 0;
  for (; k + 16 <= count; k += 16) {
    wasm_v128_store(dst + k, s);
    wasm_v128_store(dst + k + 4, s);
    wasm_v128_store(dst + k + 8, s);
    wasm_v128_store(dst + k + 12, s);
  }
  for (; k + 4 <= count; k += 4) wasm_v128_store(dst + k, s);
  fill_scalar(dst + k, count - k, v);
}

}  // namespace

namespace paris::parquet {

int32_t rle_hybrid(const uint8_t* in, uint32_t in_len, uint32_t width, uint32_t count, int32_t* out, bool scalar,
                   uint32_t* result) {
  result[0] = 0;
  result[1] = 0;
  if (width > 32) return paris::kBadArgument;
  const Unpack unpack = scalar ? kScalar[width] : kSimd[width];
  const uint32_t value_bytes = (width + 7) >> 3;
  uint32_t pos = 0, n = 0;
  paris::Status status = paris::kOk;
  while (n < count && pos < in_len) {
    uint32_t header = 0;
    for (uint32_t shift = 0;; shift += 7) {
      if (pos >= in_len) {
        status = paris::kCorrupt;
        break;
      }
      const uint32_t by = in[pos++];
      // a fifth byte may add only three bits: past 31 the JS decoder's header >> 1 means something else
      if (shift == 28 && by > 7) {
        status = paris::kCorrupt;
        break;
      }
      header |= (by & 0x7f) << shift;
      if ((by & 0x80) == 0) break;
    }
    if (status != paris::kOk) break;
    const uint32_t left = count - n;
    if (header & 1) {
      const uint64_t values = static_cast<uint64_t>(header >> 1) * 8;
      const uint32_t take = values < left ? static_cast<uint32_t>(values) : left;
      const uint64_t need = (static_cast<uint64_t>(take) * width + 7) >> 3;
      if (pos + need > in_len) {
        status = paris::kCorrupt;
        break;
      }
      unpack(in + pos, in_len - pos, take, out + n);
      n += take;
      const uint64_t next = pos + static_cast<uint64_t>(header >> 1) * width;
      pos = next < in_len ? static_cast<uint32_t>(next) : in_len;
    } else {
      if (pos + value_bytes > in_len) {
        status = paris::kCorrupt;
        break;
      }
      uint32_t v = 0;
      for (uint32_t i = 0; i < value_bytes; i++) v |= static_cast<uint32_t>(in[pos + i]) << (8 * i);
      pos += value_bytes;
      const uint32_t run = header >> 1;
      const uint32_t take = run < left ? run : left;
      if (scalar) fill_scalar(out + n, take, static_cast<int32_t>(v));
      else fill_simd(out + n, take, static_cast<int32_t>(v));
      n += take;
    }
  }
  result[0] = n;
  result[1] = pos;
  return status;
}

void rle_unpack(const uint8_t* src, uint32_t avail, uint32_t width, uint32_t count, int32_t* dst, bool scalar) {
  if (width > 32) return;
  (scalar ? kScalar[width] : kSimd[width])(src, avail, count, dst);
}

}  // namespace paris::parquet

// Flags for rle_hybrid_decode. Scalar exists for the benchmark's comparison column and for tests of both paths.
constexpr uint32_t kForceScalar = 1;

// Decodes up to `count` values from in[0, in_len) into out. On return result[0] holds how many values were
// written and result[1] how many input bytes the runs used. Fewer than `count` values with status kOk means the
// input ended on a run boundary first; the caller's zeros stand for the rest, as the JS decoder's do.
PARIS_EXPORT("rle_hybrid_decode")
int32_t rle_hybrid_decode(const uint8_t* in, uint32_t in_len, uint32_t width, uint32_t count, int32_t* out,
                          uint32_t flags, uint32_t* result) {
  return paris::parquet::rle_hybrid(in, in_len, width, count, out, (flags & kForceScalar) != 0, result);
}
