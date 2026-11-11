// SPDX-License-Identifier: Apache-2.0
// Snappy's block format, both ways. The JS oracles are snappyDecompress in paris-parquet's
// `src/page/infrastructure/parquet/codecs.js` and encSnappy in its `src/page/infrastructure/parquet/codecs-encode.js`:
// the decoder agrees with snappyDecompress on every input it accepts, and the encoder emits encSnappy's bytes exactly,
// so a file written with the kernel is the file written without it.
//
// Format: a varint of the uncompressed length, then tagged elements. Tag & 3 is 0 for a literal (length in the tag, or
// in 1 to 4 bytes after it), 1 for a copy with an 11-bit offset, 2 and 3 for copies with 2- and 4-byte offsets.
#include "../arena/arena.h"
#include "../status/status.h"
#include "bytes.h"

namespace {

using namespace paris::codec;

constexpr uint32_t kHashBits = 14;

// As encHash4 in paris-parquet's `codecs-encode.js`: a 32-bit multiply, then the top 14 bits
inline uint32_t hash4(const uint8_t* p) { return (load32(p) * 0x1e35a7bdu) >> (32 - kHashBits); }

struct Out {
  uint8_t* b;
  uint32_t n;
  uint32_t cap;
  bool full;
  void byte(uint32_t v) {
    if (n < cap) b[n++] = static_cast<uint8_t>(v);
    else full = true;
  }
  void bytes(const uint8_t* s, uint32_t len) {
    if (len > cap - n) {
      full = true;
      return;
    }
    __builtin_memcpy(b + n, s, len);
    n += len;
  }
};

void literal(Out& out, const uint8_t* src, uint32_t from, uint32_t to) {
  const uint32_t len = to - from, n = len - 1;
  if (n < 60) {
    out.byte(n << 2);
  } else if (n < 0x100) {
    out.byte(60 << 2);
    out.byte(n);
  } else if (n < 0x10000) {
    out.byte(61 << 2);
    out.byte(n & 0xff);
    out.byte(n >> 8);
  } else if (n < 0x1000000) {
    out.byte(62 << 2);
    out.byte(n & 0xff);
    out.byte((n >> 8) & 0xff);
    out.byte(n >> 16);
  } else {
    out.byte(63 << 2);
    out.byte(n & 0xff);
    out.byte((n >> 8) & 0xff);
    out.byte((n >> 16) & 0xff);
    out.byte(n >> 24);
  }
  out.bytes(src + from, len);
}

void copy(Out& out, uint32_t off, uint32_t len) {
  if (len >= 4 && len <= 11 && off < 2048) {
    out.byte(1 | ((len - 4) << 2) | ((off >> 8) << 5));
    out.byte(off & 0xff);
  } else if (off < 65536) {
    out.byte(2 | ((len - 1) << 2));
    out.byte(off & 0xff);
    out.byte(off >> 8);
  } else {
    out.byte(3 | ((len - 1) << 2));
    out.byte(off & 0xff);
    out.byte((off >> 8) & 0xff);
    out.byte((off >> 16) & 0xff);
    out.byte(off >> 24);
  }
}

}  // namespace

// Decodes a snappy block into dst[0, cap). res[0] is the length the block declares, res[1] the bytes written; a
// block that writes other than what it declares, or more than cap, is kCorrupt.
PARIS_EXPORT("snappy_decompress")
int32_t snappy_decompress(const uint8_t* src, uint32_t n, uint8_t* dst, uint32_t cap, uint32_t* res) {
  res[0] = res[1] = 0;
  uint32_t p = 0;
  uint64_t declared = 0;
  for (uint32_t shift = 0;; shift += 7) {
    if (p >= n || shift > 28) return paris::kCorrupt;
    const uint32_t b = src[p++];
    declared |= static_cast<uint64_t>(b & 0x7f) << shift;
    if (!(b & 0x80)) break;
  }
  if (declared > cap) return paris::kCorrupt;
  const uint32_t want = static_cast<uint32_t>(declared);
  res[0] = want;
  uint32_t o = 0;
  while (p < n) {
    const uint32_t tag = src[p++];
    if ((tag & 3) == 0) {
      uint32_t len = tag >> 2;
      if (len >= 60) {
        const uint32_t extra = len - 59;
        if (extra > n - p) return paris::kCorrupt;
        len = 0;
        for (uint32_t i = 0; i < extra; i++) len |= static_cast<uint32_t>(src[p + i]) << (8 * i);
        p += extra;
      }
      const uint64_t lit = static_cast<uint64_t>(len) + 1;
      if (lit > n - p || lit > want - o) return paris::kCorrupt;
      const uint32_t room = (n - p < want - o ? n - p : want - o);
      copy_literals(dst + o, src + p, static_cast<uint32_t>(lit), room);
      p += static_cast<uint32_t>(lit);
      o += static_cast<uint32_t>(lit);
      continue;
    }
    uint32_t len, off;
    if ((tag & 3) == 1) {
      if (p >= n) return paris::kCorrupt;
      len = 4 + ((tag >> 2) & 7);
      off = ((tag >> 5) << 8) | src[p++];
    } else if ((tag & 3) == 2) {
      if (n - p < 2) return paris::kCorrupt;
      len = (tag >> 2) + 1;
      off = load16(src + p);
      p += 2;
    } else {
      if (n - p < 4) return paris::kCorrupt;
      len = (tag >> 2) + 1;
      off = load32(src + p);
      p += 4;
    }
    if (off == 0 || off > o || len > want - o) return paris::kCorrupt;
    copy_match(dst + o, off, len, want - o);
    o += len;
  }
  res[1] = o;
  return o == want ? paris::kOk : paris::kCorrupt;
}

// The most bytes snappy_compress can write for n bytes of input (snappy's own bound).
PARIS_EXPORT("snappy_bound") uint32_t snappy_bound(uint32_t n) { return 32 + n + n / 6; }

// encSnappy, byte for byte: greedy, one 16K-entry hash table of the last position per 4-byte hash, matches extended
// as far as they go and cut into copies of at most 64 bytes. res[0] is the compressed length.
PARIS_EXPORT("snappy_compress")
int32_t snappy_compress(const uint8_t* src, uint32_t n, uint8_t* dst, uint32_t cap, uint32_t* res) {
  res[0] = 0;
  paris::arena::Scope scope;
  Out out{dst, 0, cap, false};
  for (uint32_t v = n; ; v >>= 7) {
    if (v < 0x80) {
      out.byte(v);
      break;
    }
    out.byte((v & 0x7f) | 0x80);
  }
  if (n > 0) {
    int32_t* table = paris::arena::alloc_array<int32_t>(1u << kHashBits);
    if (!table) return paris::kNoMemory;
    for (uint32_t i = 0; i < (1u << kHashBits); i++) table[i] = -1;
    uint32_t lit = 0, p = 0;
    const uint32_t limit = n >= 4 ? n - 4 : 0;
    while (p < limit) {
      const uint32_t h = hash4(src + p);
      const int32_t cand = table[h];
      table[h] = static_cast<int32_t>(p);
      if (cand >= 0 && load32(src + cand) == load32(src + p)) {
        if (lit < p) literal(out, src, lit, p);
        const uint32_t len = 4 + extend_match(src, static_cast<uint32_t>(cand) + 4, p + 4, n);
        const uint32_t off = p - static_cast<uint32_t>(cand);
        uint32_t rest = len;
        while (rest >= 68) {
          copy(out, off, 64);
          rest -= 64;
        }
        if (rest > 64) {
          copy(out, off, 60);
          rest -= 60;
        }
        copy(out, off, rest);
        p += len;
        lit = p;
        if (p < limit) table[hash4(src + p - 1)] = static_cast<int32_t>(p - 1);
      } else {
        p++;
      }
      if (out.full) return paris::kNoMemory;
    }
    if (lit < n) literal(out, src, lit, n);
  }
  if (out.full) return paris::kNoMemory;
  res[0] = out.n;
  return paris::kOk;
}
