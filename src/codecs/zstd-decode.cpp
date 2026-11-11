// SPDX-License-Identifier: Apache-2.0
// Zstandard frames (RFC 8878) decoded into dst[0, cap). The JS oracle is zstdDecompress in paris-parquet's
// `src/page/infrastructure/parquet/codecs.js`; on every input this kernel accepts its output is the oracle's, byte for
// byte.
//
// Covered: any number of frames and skippable frames, raw, RLE and compressed blocks, raw, RLE, Huffman and treeless
// literals with one or four streams, FSE sequences with predefined, RLE, described and repeated tables, the three
// repeat offsets, and the content checksum (checked when the caller asks). Not covered: dictionaries, which parquet
// does not use; such a frame is kCorrupt and JS refuses it by name.
//
// Every read is bounded by the input and every write by cap. The backward bit reader never loads a byte outside its
// stream: past the stream's first byte it keeps shifting in zeros and reports the overrun, which makes the block
// kCorrupt. A match may reach back only into the current frame.
#include "../arena/arena.h"
#include "../status/status.h"
#include "bytes.h"
#include "xxhash64.h"
#include "zstd-tables.h"

namespace {

using namespace paris::codec;
using namespace paris::zstd;

constexpr int32_t kOk = paris::kOk, kCorrupt = paris::kCorrupt, kNoMemory = paris::kNoMemory;

// Reads a stream written forwards, from its last byte back to its first. The last byte's highest set bit marks
// where the data ends; `used` counts the bits taken from the top of the 64-bit container.
struct BitIn {
  const uint8_t* start;
  const uint8_t* ptr;
  uint64_t bits;
  uint32_t used;

  bool init(const uint8_t* s, uint32_t size) {
    if (size == 0 || s[size - 1] == 0) return false;
    start = s;
    const uint32_t marker = 8 - highbit32(s[size - 1]);
    if (size >= 8) {
      ptr = s + size - 8;
      bits = load64(ptr);
      used = marker;
    } else {
      ptr = s;
      bits = 0;
      for (uint32_t i = 0; i < size; i++) bits |= static_cast<uint64_t>(s[i]) << (8 * i);
      used = marker + (8 - size) * 8;
    }
    return true;
  }
  // the next nb bits (nb <= 57), without taking them; 0 bits look like 0
  uint64_t look(uint32_t nb) const { return ((bits << (used & 63)) >> 1) >> ((63 - nb) & 63); }
  void skip(uint32_t nb) { used += nb; }
  uint64_t read(uint32_t nb) {
    const uint64_t v = look(nb);
    used += nb;
    return v;
  }
  void reload() {
    if (used > 64) return;
    if (ptr >= start + 8) {
      ptr -= used >> 3;
      used &= 7;
      bits = load64(ptr);
      return;
    }
    if (ptr == start) return;
    uint32_t n = used >> 3;
    if (n > static_cast<uint32_t>(ptr - start)) n = static_cast<uint32_t>(ptr - start);
    ptr -= n;
    used -= n * 8;
    bits = load64(ptr);
  }
  bool overflowed() const { return used > 64; }
  bool finished() const { return ptr == start && used == 64; }
};

// An FSE table description (RFC 8878 section 4.1.1), as fseReadNCount reads it. *used is its length in bytes.
int32_t read_ncount(const uint8_t* b, uint32_t avail, uint32_t max_sv, uint32_t max_log, int16_t* norm,
                    uint32_t* max_symbol, uint32_t* log, uint32_t* used) {
  for (uint32_t i = 0; i <= max_sv; i++) norm[i] = 0;
  uint32_t bit_pos = 0;
  auto peek = [&](uint32_t nb) -> uint32_t {
    const uint32_t at = bit_pos >> 3;
    uint32_t w = 0;
    if (at + 4 <= avail) {
      w = load32(b + at);
    } else {
      for (uint32_t i = 0; i < 4 && at + i < avail; i++) w |= static_cast<uint32_t>(b[at + i]) << (8 * i);
    }
    return (w >> (bit_pos & 7)) & ((1u << nb) - 1);
  };
  const uint32_t acc_log = peek(4) + 5;
  bit_pos += 4;
  if (acc_log > max_log) return kCorrupt;
  int32_t remaining = (1 << acc_log) + 1, threshold = 1 << acc_log;
  uint32_t nb_bits = acc_log + 1, charnum = 0;
  bool previous0 = false;
  for (;;) {
    if (previous0) {
      uint32_t rep = peek(2);
      bit_pos += 2;
      while (rep == 3) {
        charnum += 3;
        rep = peek(2);
        bit_pos += 2;
        if (charnum > max_sv || bit_pos > avail * 8) return kCorrupt;
      }
      charnum += rep;
      if (charnum > max_sv) break;
    }
    const int32_t max = (2 * threshold - 1) - remaining;
    const int32_t bs = static_cast<int32_t>(peek(nb_bits));
    int32_t count;
    if ((bs & (threshold - 1)) < max) {
      count = bs & (threshold - 1);
      bit_pos += nb_bits - 1;
    } else {
      count = bs & (2 * threshold - 1);
      if (count >= threshold) count -= max;
      bit_pos += nb_bits;
    }
    count--;
    remaining -= count < 0 ? 1 : count;
    norm[charnum++] = static_cast<int16_t>(count);
    previous0 = count == 0;
    if (remaining < threshold) {
      if (remaining <= 1) break;
      nb_bits = highbit32(static_cast<uint32_t>(remaining)) + 1;
      threshold = 1 << (nb_bits - 1);
    }
    if (charnum > max_sv || bit_pos > avail * 8) break;
  }
  if (remaining != 1) return kCorrupt;
  *used = (bit_pos + 7) >> 3;
  if (*used > avail) return kCorrupt;
  *max_symbol = charnum - 1;
  *log = acc_log;
  return kOk;
}

// One state of a sequence table: where the next state starts and how many bits pick it, then the code's baseline
// and how many extra bits follow it in the stream.
struct SeqEntry {
  uint16_t next;
  uint8_t nb;
  uint8_t add;
  uint32_t base;
};

struct SeqTable {
  SeqEntry e[1 << 9];
  uint32_t log;
};

uint32_t g_of_base[kMaxOF + 1];
uint8_t g_of_bits[kMaxOF + 1];

bool build_seq(const int16_t* norm, uint32_t max_symbol, uint32_t log, const uint32_t* base, const uint8_t* add,
               SeqTable* t) {
  uint8_t symbol_at[1 << 9];
  if (!fse_spread(norm, max_symbol, log, symbol_at)) return false;
  uint16_t next[kMaxML + 1];
  for (uint32_t s = 0; s <= max_symbol; s++) next[s] = norm[s] == -1 ? 1 : static_cast<uint16_t>(norm[s]);
  const uint32_t size = 1u << log;
  for (uint32_t u = 0; u < size; u++) {
    const uint32_t s = symbol_at[u], ns = next[s]++;
    const uint32_t nb = log - highbit32(ns);
    t->e[u] = SeqEntry{static_cast<uint16_t>((ns << nb) - size), static_cast<uint8_t>(nb), add[s], base[s]};
  }
  t->log = log;
  return true;
}

void rle_seq(uint32_t symbol, const uint32_t* base, const uint8_t* add, SeqTable* t) {
  t->e[0] = SeqEntry{0, 0, add[symbol], base[symbol]};
  t->log = 0;
}

SeqTable g_ll_pre, g_ml_pre, g_of_pre;
bool g_pre_ready = false;

void predefined() {
  if (g_pre_ready) return;
  for (uint32_t c = 0; c <= kMaxOF; c++) {
    g_of_base[c] = 1u << c;
    g_of_bits[c] = static_cast<uint8_t>(c);
  }
  build_seq(kLLDefault, kMaxLL, kLLDefaultLog, kLLBase, kLLBits, &g_ll_pre);
  build_seq(kMLDefault, kMaxML, kMLDefaultLog, kMLBase, kMLBits, &g_ml_pre);
  build_seq(kOFDefault, 28, kOFDefaultLog, g_of_base, g_of_bits, &g_of_pre);
  g_pre_ready = true;
}

// Huffman decoding table for literals: entry = symbol | (bits << 8), looked up by the next max_bits bits.
struct Huf {
  uint16_t t[1 << 11];
  uint32_t max_bits;
  bool ready;
};

// The Huffman weights, FSE-compressed with two interleaved states (RFC 8878 section 4.2.1.2), into weights[0, 258).
int32_t fse_weights(const uint8_t* b, uint32_t size, uint8_t* weights, uint32_t* count) {
  int16_t norm[256];
  uint32_t max_symbol, log, used;
  if (read_ncount(b, size, 255, 6, norm, &max_symbol, &log, &used) != kOk) return kCorrupt;
  uint8_t symbol_at[64], sym[64], nbits[64];
  uint16_t next_state[64];
  if (!fse_spread(norm, max_symbol, log, symbol_at)) return kCorrupt;
  uint16_t next[256];
  for (uint32_t s = 0; s <= max_symbol; s++) next[s] = norm[s] == -1 ? 1 : static_cast<uint16_t>(norm[s]);
  const uint32_t tsize = 1u << log;
  for (uint32_t u = 0; u < tsize; u++) {
    const uint32_t s = symbol_at[u], ns = next[s]++;
    const uint32_t nb = log - highbit32(ns);
    sym[u] = static_cast<uint8_t>(s);
    nbits[u] = static_cast<uint8_t>(nb);
    next_state[u] = static_cast<uint16_t>((ns << nb) - tsize);
  }
  BitIn br;
  if (used >= size || !br.init(b + used, size - used)) return kCorrupt;
  uint32_t s1 = static_cast<uint32_t>(br.read(log)), s2 = static_cast<uint32_t>(br.read(log));
  br.reload();
  uint32_t n = 0;
  // a description has at most 255 weights; weights has room for the three one more turn may write
  for (;;) {
    if (n > 255) return kCorrupt;
    weights[n++] = sym[s1];
    s1 = next_state[s1] + static_cast<uint32_t>(br.read(nbits[s1]));
    br.reload();
    if (br.overflowed()) {
      weights[n++] = sym[s2];
      break;
    }
    weights[n++] = sym[s2];
    s2 = next_state[s2] + static_cast<uint32_t>(br.read(nbits[s2]));
    br.reload();
    if (br.overflowed()) {
      weights[n++] = sym[s1];
      break;
    }
  }
  if (n > 255) return kCorrupt;
  *count = n;
  return kOk;
}

// A Huffman tree description (RFC 8878 section 4.2.1); *used is its length in bytes.
int32_t read_huffman(const uint8_t* b, uint32_t avail, Huf* h, uint32_t* used) {
  if (avail < 1) return kCorrupt;
  const uint32_t head = b[0];
  uint8_t weights[260];
  uint32_t n;
  if (head >= 128) {
    n = head - 127;
    const uint32_t bytes = (n + 1) >> 1;
    if (1 + bytes > avail) return kCorrupt;
    for (uint32_t i = 0; i < n; i += 2) {
      weights[i] = b[1 + (i >> 1)] >> 4;
      if (i + 1 < n) weights[i + 1] = b[1 + (i >> 1)] & 15;
    }
    *used = 1 + bytes;
  } else {
    if (1 + head > avail) return kCorrupt;
    if (fse_weights(b + 1, head, weights, &n) != kOk) return kCorrupt;
    *used = 1 + head;
  }
  uint32_t total = 0;
  for (uint32_t i = 0; i < n; i++) {
    if (weights[i] > 11) return kCorrupt;
    total += (1u << weights[i]) >> 1;
  }
  if (total == 0) return kCorrupt;
  const uint32_t max_bits = highbit32(total) + 1;
  if (max_bits > 11) return kCorrupt;
  const uint32_t rest = (1u << max_bits) - total;
  if (rest != (1u << highbit32(rest))) return kCorrupt;
  if (n > 255) return kCorrupt;
  weights[n++] = static_cast<uint8_t>(highbit32(rest) + 1);
  uint32_t rank_count[13] = {0}, rank_idx[13] = {0};
  for (uint32_t s = 0; s < n; s++)
    if (weights[s]) rank_count[max_bits + 1 - weights[s]]++;
  rank_idx[max_bits] = 0;
  for (uint32_t i = max_bits; i >= 1; i--) rank_idx[i - 1] = rank_idx[i] + rank_count[i] * (1u << (max_bits - i));
  for (uint32_t s = 0; s < n; s++) {
    const uint32_t w = weights[s];
    if (!w) continue;
    const uint32_t bits = max_bits + 1 - w, len = 1u << (max_bits - bits), at = rank_idx[bits];
    const uint16_t e = static_cast<uint16_t>(s | (bits << 8));
    for (uint32_t k = 0; k < len; k++) h->t[at + k] = e;
    rank_idx[bits] += len;
  }
  h->max_bits = max_bits;
  h->ready = true;
  return kOk;
}

// Decodes symbols [i, count) of one Huffman stream into out, four between reloads (4 x 11 bits fit the 57 a reload
// guarantees), then checks the stream's bits are used up exactly.
bool huf_finish(BitIn& br, const Huf* h, uint8_t* out, uint32_t i, uint32_t count) {
  const uint32_t mb = h->max_bits;
  const uint16_t* t = h->t;
  while (i + 4 <= count) {
    for (int k = 0; k < 4; k++) {
      const uint16_t e = t[br.look(mb)];
      out[i++] = static_cast<uint8_t>(e);
      br.skip(e >> 8);
    }
    br.reload();
  }
  while (i < count) {
    const uint16_t e = t[br.look(mb)];
    out[i++] = static_cast<uint8_t>(e);
    br.skip(e >> 8);
  }
  br.reload();
  return br.finished();
}

// One Huffman stream of `count` symbols.
bool huf_stream(const Huf* h, const uint8_t* b, uint32_t size, uint8_t* out, uint32_t count) {
  BitIn br;
  if (!br.init(b, size)) return false;
  br.reload();
  return huf_finish(br, h, out, 0, count);
}

// The four streams of a literals section, decoded side by side while all four have symbols left: four independent
// chains of table lookups keep the engine busy where one stream would wait on each lookup.
bool huf_4streams(const Huf* h, const uint8_t* b, const uint32_t* sizes, uint8_t* out, uint32_t seg, uint32_t last) {
  BitIn br[4];
  for (uint32_t k = 0; k < 4; k++) {
    if (!br[k].init(b, sizes[k])) return false;
    br[k].reload();
    b += sizes[k];
  }
  const uint32_t mb = h->max_bits;
  const uint16_t* t = h->t;
  uint8_t* o[4] = {out, out + seg, out + 2 * seg, out + 3 * seg};
  uint32_t i = 0;
  for (; i + 4 <= last; i += 4) {
    for (uint32_t j = 0; j < 4; j++) {
      for (uint32_t k = 0; k < 4; k++) {
        const uint16_t e = t[br[k].look(mb)];
        o[k][i + j] = static_cast<uint8_t>(e);
        br[k].skip(e >> 8);
      }
    }
    for (uint32_t k = 0; k < 4; k++) br[k].reload();
  }
  for (uint32_t k = 0; k < 4; k++)
    if (!huf_finish(br[k], h, o[k], i, k == 3 ? last : seg)) return false;
  return true;
}

struct Frame {
  const uint8_t* src;
  uint32_t n;
  uint8_t* dst;
  uint32_t cap;
  uint32_t o;
  uint32_t frame_start;
  uint8_t* lit_buf;
  Huf* huf;
  SeqTable* slot[3];
  const SeqTable* prev[3];
  uint32_t rep[3];
};

// A sequence table for one of the three codes, by its mode (RFC 8878 section 3.1.1.3.2.1).
int32_t pick_table(Frame& f, uint32_t which, uint32_t mode, uint32_t& lp, uint32_t block_end, const SeqTable** out) {
  static constexpr uint32_t kMax[3] = {kMaxLL, kMaxOF, kMaxML};
  static constexpr uint32_t kLog[3] = {kLLLog, kOFLog, kMLLog};
  const uint32_t* base = which == 0 ? kLLBase : which == 1 ? g_of_base : kMLBase;
  const uint8_t* add = which == 0 ? kLLBits : which == 1 ? g_of_bits : kMLBits;
  if (mode == 0) {
    *out = which == 0 ? &g_ll_pre : which == 1 ? &g_of_pre : &g_ml_pre;
  } else if (mode == 1) {
    if (lp >= block_end) return kCorrupt;
    const uint32_t sym = f.src[lp++];
    if (sym > kMax[which]) return kCorrupt;
    rle_seq(sym, base, add, f.slot[which]);
    *out = f.slot[which];
  } else if (mode == 2) {
    int16_t norm[kMaxML + 1];
    uint32_t max_symbol, log, used;
    if (read_ncount(f.src + lp, block_end - lp, kMax[which], kLog[which], norm, &max_symbol, &log, &used) != kOk)
      return kCorrupt;
    lp += used;
    if (!build_seq(norm, max_symbol, log, base, add, f.slot[which])) return kCorrupt;
    *out = f.slot[which];
  } else {
    if (!f.prev[which]) return kCorrupt;
    *out = f.prev[which];
  }
  f.prev[which] = *out;
  return kOk;
}

int32_t compressed_block(Frame& f, uint32_t p, uint32_t block_end) {
  const uint8_t* src = f.src;
  uint32_t lp = p;
  const uint32_t lh = src[lp], ltype = lh & 3, lfmt = (lh >> 2) & 3;
  uint32_t regen = 0;
  const uint8_t* lit;
  if (ltype == 0 || ltype == 1) {
    if (lfmt == 1) {
      if (block_end - lp < 2) return kCorrupt;
      regen = load16(src + lp) >> 4;
      lp += 2;
    } else if (lfmt == 3) {
      if (block_end - lp < 3) return kCorrupt;
      regen = load24(src + lp) >> 4;
      lp += 3;
    } else {
      regen = lh >> 3;
      lp += 1;
    }
    if (regen > kBlockMax) return kCorrupt;
    if (ltype == 0) {
      if (regen > block_end - lp) return kCorrupt;
      lit = src + lp;
      lp += regen;
    } else {
      if (lp >= block_end) return kCorrupt;
      for (uint32_t i = 0; i < regen; i++) f.lit_buf[i] = src[lp];
      lit = f.lit_buf;
      lp += 1;
    }
  } else {
    uint32_t comp, streams = 4;
    if (lfmt <= 1) {
      if (block_end - lp < 3) return kCorrupt;
      const uint32_t h = load24(src + lp);
      regen = (h >> 4) & 0x3ff;
      comp = (h >> 14) & 0x3ff;
      lp += 3;
      streams = lfmt == 0 ? 1 : 4;
    } else if (lfmt == 2) {
      if (block_end - lp < 4) return kCorrupt;
      const uint32_t h = load32(src + lp);
      regen = (h >> 4) & 0x3fff;
      comp = (h >> 18) & 0x3fff;
      lp += 4;
    } else {
      if (block_end - lp < 5) return kCorrupt;
      const uint32_t h = load32(src + lp);
      regen = (h >> 4) & 0x3ffff;
      comp = (h >> 22) + (static_cast<uint32_t>(src[lp + 4]) << 10);
      lp += 5;
    }
    if (regen > kBlockMax || comp > block_end - lp) return kCorrupt;
    const uint32_t section_end = lp + comp;
    if (ltype == 2) {
      uint32_t used;
      if (read_huffman(src + lp, comp, f.huf, &used) != kOk) return kCorrupt;
      lp += used;
    } else if (!f.huf->ready) {
      return kCorrupt;
    }
    if (streams == 1) {
      if (!huf_stream(f.huf, src + lp, section_end - lp, f.lit_buf, regen)) return kCorrupt;
    } else {
      if (section_end - lp < 6) return kCorrupt;
      const uint32_t s1 = load16(src + lp), s2 = load16(src + lp + 2), s3 = load16(src + lp + 4);
      uint32_t q = lp + 6;
      const uint32_t total = section_end - q;
      if (static_cast<uint64_t>(s1) + s2 + s3 > total) return kCorrupt;
      const uint32_t s4 = total - s1 - s2 - s3, seg = (regen + 3) >> 2;
      if (3 * seg > regen) return kCorrupt;
      const uint32_t sizes[4] = {s1, s2, s3, s4};
      if (!huf_4streams(f.huf, src + q, sizes, f.lit_buf, seg, regen - 3 * seg)) return kCorrupt;
    }
    lit = f.lit_buf;
    lp = section_end;
  }

  uint32_t nb_seq = 0;
  if (lp < block_end) {
    const uint32_t b0 = src[lp++];
    if (b0 < 128) {
      nb_seq = b0;
    } else if (b0 < 255) {
      if (lp >= block_end) return kCorrupt;
      nb_seq = ((b0 - 128) << 8) + src[lp++];
    } else {
      if (block_end - lp < 2) return kCorrupt;
      nb_seq = load16(src + lp) + 0x7f00;
      lp += 2;
    }
  }
  uint8_t* const dst = f.dst;
  const uint32_t cap = f.cap;
  uint32_t o = f.o, lit_pos = 0;
  if (nb_seq > 0) {
    if (lp >= block_end) return kCorrupt;
    const uint32_t modes = src[lp++];
    const SeqTable *ll_t, *of_t, *ml_t;
    if (pick_table(f, 0, modes >> 6, lp, block_end, &ll_t) != kOk) return kCorrupt;
    if (pick_table(f, 1, (modes >> 4) & 3, lp, block_end, &of_t) != kOk) return kCorrupt;
    if (pick_table(f, 2, (modes >> 2) & 3, lp, block_end, &ml_t) != kOk) return kCorrupt;
    BitIn br;
    if (lp >= block_end || !br.init(src + lp, block_end - lp)) return kCorrupt;
    uint32_t ll_s = static_cast<uint32_t>(br.read(ll_t->log));
    uint32_t of_s = static_cast<uint32_t>(br.read(of_t->log));
    uint32_t ml_s = static_cast<uint32_t>(br.read(ml_t->log));
    br.reload();
    uint32_t* const rep = f.rep;
    const uint32_t window = f.frame_start;
    for (uint32_t i = 0; i < nb_seq; i++) {
      const SeqEntry lle = ll_t->e[ll_s], mle = ml_t->e[ml_s], ofe = of_t->e[of_s];
      const uint32_t ofv = ofe.base + static_cast<uint32_t>(br.read(ofe.add));
      br.reload();
      const uint32_t ml = mle.base + static_cast<uint32_t>(br.read(mle.add));
      const uint32_t ll = lle.base + static_cast<uint32_t>(br.read(lle.add));
      br.reload();
      uint32_t off;
      if (ofv > 3) {
        off = ofv - 3;
        rep[2] = rep[1];
        rep[1] = rep[0];
        rep[0] = off;
      } else {
        const uint32_t idx = ofv - 1 + (ll == 0 ? 1 : 0);
        if (idx == 0) {
          off = rep[0];
        } else {
          off = idx == 3 ? rep[0] - 1 : rep[idx];
          if (idx != 1) rep[2] = rep[1];
          rep[1] = rep[0];
          rep[0] = off;
        }
      }
      if (i + 1 < nb_seq) {
        ll_s = lle.next + static_cast<uint32_t>(br.read(lle.nb));
        ml_s = mle.next + static_cast<uint32_t>(br.read(mle.nb));
        of_s = ofe.next + static_cast<uint32_t>(br.read(ofe.nb));
        br.reload();
      }
      if (ll > regen - lit_pos || ll > cap - o) return kCorrupt;
      const uint32_t lroom = regen - lit_pos < cap - o ? regen - lit_pos : cap - o;
      copy_literals(dst + o, lit + lit_pos, ll, lroom);
      o += ll;
      lit_pos += ll;
      if (off == 0 || off > o - window || ml > cap - o) return kCorrupt;
      copy_match(dst + o, off, ml, cap - o);
      o += ml;
    }
    br.reload();
    if (!br.finished()) return kCorrupt;
  }
  const uint32_t rest = regen - lit_pos;
  if (rest > cap - o) return kCorrupt;
  __builtin_memcpy(dst + o, lit + lit_pos, rest);
  f.o = o + rest;
  return kOk;
}

// One frame from src[p] (just past the magic); *next is where the frame ends.
int32_t frame(Frame& f, uint32_t p, bool verify, uint32_t* next) {
  const uint8_t* src = f.src;
  const uint32_t n = f.n;
  if (p >= n) return kCorrupt;
  const uint32_t fhd = src[p++];
  const uint32_t fcs_flag = fhd >> 6, single = (fhd >> 5) & 1, checksum = (fhd >> 2) & 1, dict_flag = fhd & 3;
  if ((fhd >> 3) & 1) return kCorrupt;
  if (dict_flag) return kCorrupt;
  const uint32_t header = (single ? 0 : 1) + (fcs_flag == 0 ? single : (fcs_flag == 1 ? 2 : fcs_flag == 2 ? 4 : 8));
  if (header > n - p) return kCorrupt;
  p += header;
  f.frame_start = f.o;
  f.huf->ready = false;
  f.prev[0] = f.prev[1] = f.prev[2] = nullptr;
  f.rep[0] = 1;
  f.rep[1] = 4;
  f.rep[2] = 8;
  for (;;) {
    if (n - p < 3) return kCorrupt;
    const uint32_t h = load24(src + p);
    p += 3;
    const uint32_t last = h & 1, type = (h >> 1) & 3, size = h >> 3;
    if (type == 0) {
      if (size > n - p || size > f.cap - f.o) return kCorrupt;
      __builtin_memcpy(f.dst + f.o, src + p, size);
      f.o += size;
      p += size;
    } else if (type == 1) {
      if (p >= n || size > f.cap - f.o) return kCorrupt;
      __builtin_memset(f.dst + f.o, src[p], size);
      f.o += size;
      p += 1;
    } else if (type == 2) {
      if (size == 0 || size > n - p) return kCorrupt;
      const int32_t st = compressed_block(f, p, p + size);
      if (st != kOk) return st;
      p += size;
    } else {
      return kCorrupt;
    }
    if (last) break;
  }
  if (checksum) {
    if (n - p < 4) return kCorrupt;
    if (verify) {
      const uint64_t hsh = xxhash64(f.dst + f.frame_start, f.o - f.frame_start, 0);
      if (static_cast<uint32_t>(hsh) != load32(src + p)) return kCorrupt;
    }
    p += 4;
  }
  *next = p;
  return kOk;
}

}  // namespace

namespace paris::zstd {

bool weights_decode_to(const uint8_t* b, uint32_t size, const uint8_t* want, uint32_t n) {
  uint8_t got[260];
  uint32_t count = 0;
  if (fse_weights(b, size, got, &count) != kOk || count != n) return false;
  for (uint32_t i = 0; i < n; i++)
    if (got[i] != want[i]) return false;
  return true;
}

}  // namespace paris::zstd

// Decodes zstd frames into dst[0, cap); res[0] is the bytes written. verify != 0 checks each frame's content checksum
// where it has one. A frame that would write past cap is kCorrupt (the caller knows the size from the page header).
PARIS_EXPORT("zstd_decompress")
int32_t zstd_decompress(const uint8_t* src, uint32_t n, uint8_t* dst, uint32_t cap, uint32_t verify, uint32_t* res) {
  res[0] = 0;
  predefined();
  paris::arena::Scope scope;
  Frame f{};
  f.src = src;
  f.n = n;
  f.dst = dst;
  f.cap = cap;
  f.lit_buf = paris::arena::alloc_array<uint8_t>(kBlockMax);
  f.huf = paris::arena::alloc_array<Huf>(1);
  SeqTable* slots = paris::arena::alloc_array<SeqTable>(3);
  if (!f.lit_buf || !f.huf || !slots) return kNoMemory;
  f.slot[0] = slots;
  f.slot[1] = slots + 1;
  f.slot[2] = slots + 2;
  uint32_t p = 0;
  while (p < n) {
    if (n - p < 4) {
      if (p == 0) return kCorrupt;
      break;
    }
    const uint32_t magic = load32(src + p);
    if ((magic & 0xfffffff0u) == 0x184d2a50u) {
      if (n - p < 8) return kCorrupt;
      const uint32_t len = load32(src + p + 4);
      p = len > n - p - 8 ? n : p + 8 + len;
      continue;
    }
    if (magic != kMagic) {
      if (p == 0) return kCorrupt;
      break;
    }
    uint32_t next = 0;
    const int32_t st = frame(f, p + 4, verify != 0, &next);
    if (st != kOk) return st;
    p = next;
  }
  res[0] = f.o;
  return kOk;
}
