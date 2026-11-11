// SPDX-License-Identifier: Apache-2.0
// LZ4's block format (parquet LZ4_RAW), its Hadoop framing (parquet's deprecated LZ4), and the block encoder. The JS
// oracles are lz4BlockDecompress and lz4HadoopDecompress in paris-parquet's `src/page/infrastructure/parquet/codecs.js`
// and encLz4Raw in its `src/page/infrastructure/parquet/codecs-encode.js`; the encoder emits encLz4Raw's bytes
// exactly.
//
// A block is a run of sequences: a token (literal length in the high nibble, match length - 4 in the low, 15 meaning
// "more in the bytes that follow, 255 at a time"), the literals, a 2-byte offset and the rest of the match length.
// The last sequence has literals only.
#include "../arena/arena.h"
#include "../status/status.h"
#include "bytes.h"

namespace {

using namespace paris::codec;

constexpr uint32_t kHashBits = 14;

inline uint32_t hash4(const uint8_t* p) { return (load32(p) * 0x1e35a7bdu) >> (32 - kHashBits); }

// One block into dst[0, cap); *produced is how far it wrote. kCorrupt where the block reads or writes out of bounds,
// or refers to a byte before the start.
int32_t block(const uint8_t* src, uint32_t n, uint8_t* dst, uint32_t cap, uint32_t* produced) {
  uint32_t p = 0, o = 0;
  *produced = 0;
  while (p < n) {
    const uint32_t token = src[p++];
    uint64_t lit = token >> 4;
    if (lit == 15) {
      uint32_t b;
      do {
        if (p >= n) return paris::kCorrupt;
        b = src[p++];
        lit += b;
      } while (b == 255 && lit <= cap);
    }
    if (lit > n - p || lit > cap - o) return paris::kCorrupt;
    const uint32_t room = n - p < cap - o ? n - p : cap - o;
    copy_literals(dst + o, src + p, static_cast<uint32_t>(lit), room);
    p += static_cast<uint32_t>(lit);
    o += static_cast<uint32_t>(lit);
    if (p >= n) break;
    if (n - p < 2) return paris::kCorrupt;
    const uint32_t off = load16(src + p);
    p += 2;
    uint64_t len = (token & 15) + 4;
    if ((token & 15) == 15) {
      uint32_t b;
      do {
        if (p >= n) return paris::kCorrupt;
        b = src[p++];
        len += b;
      } while (b == 255 && len <= cap);
    }
    if (off == 0 || off > o || len > cap - o) return paris::kCorrupt;
    copy_match(dst + o, off, static_cast<uint32_t>(len), cap - o);
    o += static_cast<uint32_t>(len);
  }
  *produced = o;
  return paris::kOk;
}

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
  void length_rest(uint32_t rest) {
    while (rest >= 255) {
      byte(255);
      rest -= 255;
    }
    byte(rest);
  }
};

}  // namespace

// A block that must fill dst[0, cap) exactly; res[0] is how many bytes it wrote.
PARIS_EXPORT("lz4_raw_decompress")
int32_t lz4_raw_decompress(const uint8_t* src, uint32_t n, uint8_t* dst, uint32_t cap, uint32_t* res) {
  res[0] = 0;
  const int32_t st = block(src, n, dst, cap, res);
  if (st != paris::kOk) return st;
  return res[0] == cap ? paris::kOk : paris::kCorrupt;
}

// Hadoop's framing, [u32 big-endian raw length][u32 big-endian compressed length][block] repeated, as
// lz4HadoopDecompress reads it: where the frames do not account for exactly cap bytes, the whole input is read as
// one bare block, which some writers emit.
PARIS_EXPORT("lz4_hadoop_decompress")
int32_t lz4_hadoop_decompress(const uint8_t* src, uint32_t n, uint8_t* dst, uint32_t cap, uint32_t* res) {
  res[0] = 0;
  uint32_t p = 0, o = 0;
  bool framed = true;
  while (n - p >= 8 && o < cap) {
    const uint32_t raw = load32be(src + p), comp = load32be(src + p + 4);
    p += 8;
    uint32_t got = 0;
    if (comp > n - p || raw > cap - o || block(src + p, comp, dst + o, raw, &got) != paris::kOk || got != raw) {
      framed = false;
      break;
    }
    p += comp;
    o += raw;
  }
  if (framed && o == cap) {
    res[0] = o;
    return paris::kOk;
  }
  return lz4_raw_decompress(src, n, dst, cap, res);
}

// The most bytes lz4_raw_compress can write for n bytes of input (LZ4's own bound).
PARIS_EXPORT("lz4_bound") uint32_t lz4_bound(uint32_t n) { return n + n / 255 + 16; }

// encLz4Raw, byte for byte: greedy, one 16K-entry hash table, offsets under 64K, the last match starting at least 12
// bytes before the end and the last 5 bytes literal (LZ4's end-of-block rules). res[0] is the compressed length.
PARIS_EXPORT("lz4_raw_compress")
int32_t lz4_raw_compress(const uint8_t* src, uint32_t n, uint8_t* dst, uint32_t cap, uint32_t* res) {
  res[0] = 0;
  if (n == 0) return paris::kOk;
  paris::arena::Scope scope;
  int32_t* table = paris::arena::alloc_array<int32_t>(1u << kHashBits);
  if (!table) return paris::kNoMemory;
  for (uint32_t i = 0; i < (1u << kHashBits); i++) table[i] = -1;
  Out out{dst, 0, cap, false};
  uint32_t lit = 0, p = 0;
  const uint32_t match_limit = n > 12 ? n - 12 : 0, end_limit = n > 5 ? n - 5 : 0;
  while (p < match_limit) {
    const uint32_t h = hash4(src + p);
    const int32_t cand = table[h];
    table[h] = static_cast<int32_t>(p);
    if (cand >= 0 && p - static_cast<uint32_t>(cand) < 65536 && load32(src + cand) == load32(src + p)) {
      const uint32_t len = 4 + extend_match(src, static_cast<uint32_t>(cand) + 4, p + 4, end_limit);
      const uint32_t lit_len = p - lit, ml = len - 4, off = p - static_cast<uint32_t>(cand);
      out.byte(((lit_len < 15 ? lit_len : 15) << 4) | (ml < 15 ? ml : 15));
      if (lit_len >= 15) out.length_rest(lit_len - 15);
      out.bytes(src + lit, lit_len);
      out.byte(off & 0xff);
      out.byte(off >> 8);
      if (ml >= 15) out.length_rest(ml - 15);
      if (out.full) return paris::kNoMemory;
      p += len;
      lit = p;
    } else {
      p++;
    }
  }
  const uint32_t lit_len = n - lit;
  if (lit_len < 15) {
    out.byte(lit_len << 4);
  } else {
    out.byte(15 << 4);
    out.length_rest(lit_len - 15);
  }
  out.bytes(src + lit, lit_len);
  if (out.full) return paris::kNoMemory;
  res[0] = out.n;
  return paris::kOk;
}
