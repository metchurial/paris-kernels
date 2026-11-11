// SPDX-License-Identifier: Apache-2.0
// A Zstandard encoder for the writer, at a basic level: one frame with the content size, 128 KB blocks, each stored as
// RLE when it is one byte repeated, else compressed when that is smaller, else raw. A compressed block holds raw
// literals and sequences coded with the predefined FSE tables, so no table is described; the matches come from a hash
// chain searched a few candidates deep, plus the last offset. The output is deterministic and is read by the reference
// zstd, by pyarrow and by DuckDB (paris-parquet's `tests/integration/check-codecs.mjs`), and by zstdDecompress.
//
// What a stronger level would add, and this one does not: Huffman-coded literals, tables fitted to each block's
// statistics, lazy or optimal parsing. Parquet pages are mostly dictionary indices and plain values, where matching is
// what pays.
#include "../arena/arena.h"
#include "../status/status.h"
#include "bytes.h"
#include "zstd-tables.h"

namespace {

using namespace paris::codec;
using namespace paris::zstd;

constexpr uint32_t kHashLog = 16;
constexpr uint32_t kChainLog = 18;
constexpr uint32_t kDepth = 4;
constexpr uint32_t kMinMatch = 4;
// the predefined offset table codes up to 28: an offset value (offset + 3) must stay below 2^29
constexpr uint32_t kMaxOffset = (1u << 29) - 4;

// FSE encoding table built from normalized counts (zstd's FSE_buildCTable), for the three predefined distributions.
struct CTable {
  uint16_t state[1 << 9];
  int32_t find[kMaxML + 1];
  uint32_t nb[kMaxML + 1];
  uint32_t log;
};

void build_ctable(const int16_t* norm, uint32_t max_symbol, uint32_t log, CTable* t) {
  const uint32_t size = 1u << log;
  uint8_t symbol_at[1 << 9];
  fse_spread(norm, max_symbol, log, symbol_at);
  uint32_t cumul[kMaxML + 2];
  cumul[0] = 0;
  for (uint32_t s = 0; s <= max_symbol; s++) cumul[s + 1] = cumul[s] + (norm[s] == -1 ? 1 : static_cast<uint32_t>(norm[s]));
  for (uint32_t u = 0; u < size; u++) t->state[cumul[symbol_at[u]]++] = static_cast<uint16_t>(size + u);
  int32_t total = 0;
  for (uint32_t s = 0; s <= max_symbol; s++) {
    const int32_t c = norm[s];
    if (c == 0) {
      t->nb[s] = ((log + 1) << 16) - size;
    } else if (c == -1 || c == 1) {
      t->nb[s] = (log << 16) - size;
      t->find[s] = total - 1;
      total++;
    } else {
      const uint32_t max_bits_out = log - highbit32(static_cast<uint32_t>(c - 1));
      t->nb[s] = (max_bits_out << 16) - (static_cast<uint32_t>(c) << max_bits_out);
      t->find[s] = total - c;
      total += c;
    }
  }
  t->log = log;
}

CTable g_ll, g_ml, g_of;
bool g_ready = false;

void tables() {
  if (g_ready) return;
  build_ctable(kLLDefault, kMaxLL, kLLDefaultLog, &g_ll);
  build_ctable(kMLDefault, kMaxML, kMLDefaultLog, &g_ml);
  build_ctable(kOFDefault, 28, kOFDefaultLog, &g_of);
  g_ready = true;
}

// Bits written forwards, least significant first, for the decoder to read from the end.
struct BitOut {
  uint8_t* b;
  uint32_t cap;
  uint32_t n;
  uint64_t acc;
  uint32_t nbits;
  bool full;
  void add(uint32_t v, uint32_t nb) {
    acc |= static_cast<uint64_t>(v & ((1ull << nb) - 1)) << nbits;
    nbits += nb;
    if (nbits >= 32) {
      if (cap - n < 4) {
        full = true;
        n = cap;
      } else {
        store32(b + n, static_cast<uint32_t>(acc));
        n += 4;
      }
      acc >>= 32;
      nbits -= 32;
    }
  }
  void close() {
    add(1, 1);
    while (nbits > 0) {
      if (n >= cap) {
        full = true;
        return;
      }
      b[n++] = static_cast<uint8_t>(acc);
      acc >>= 8;
      nbits = nbits > 8 ? nbits - 8 : 0;
    }
  }
};

struct State {
  uint32_t value;
  const CTable* t;
  void init(const CTable* table, uint32_t symbol) {
    t = table;
    const uint32_t nb_out = (t->nb[symbol] + (1u << 15)) >> 16;
    const uint32_t v = (nb_out << 16) - t->nb[symbol];
    value = t->state[(v >> nb_out) + t->find[symbol]];
  }
  void encode(BitOut& out, uint32_t symbol) {
    const uint32_t nb_out = (value + t->nb[symbol]) >> 16;
    out.add(value, nb_out);
    value = t->state[(value >> nb_out) + t->find[symbol]];
  }
  void flush(BitOut& out) { out.add(value, t->log); }
};

inline uint32_t ll_code(uint32_t ll) {
  if (ll < 16) return ll;
  if (ll >= 64) return highbit32(ll) + 19;
  uint32_t c = 16;
  while (c < 25 && kLLBase[c + 1] <= ll) c++;
  return c;
}

inline uint32_t ml_code(uint32_t ml) {
  const uint32_t b = ml - 3;
  if (b < 32) return b;
  if (b >= 128) return highbit32(b) + 36;
  uint32_t c = 32;
  while (c < 42 && kMLBase[c + 1] <= ml) c++;
  return c;
}

struct Seq {
  uint32_t ll, ml, ofv;
};

inline uint32_t hash4(const uint8_t* p) { return (load32(p) * 2654435761u) >> (32 - kHashLog); }

struct Writer {
  uint8_t* dst;
  uint32_t cap;
  uint32_t n;
  bool put(const uint8_t* s, uint32_t len) {
    if (len > cap - n) return false;
    __builtin_memcpy(dst + n, s, len);
    n += len;
    return true;
  }
  bool byte(uint32_t v) {
    if (n >= cap) return false;
    dst[n++] = static_cast<uint8_t>(v);
    return true;
  }
  bool header(uint32_t last, uint32_t type, uint32_t size) {
    const uint32_t h = last | (type << 1) | (size << 3);
    return byte(h & 0xff) && byte((h >> 8) & 0xff) && byte(h >> 16);
  }
};

// Huffman code lengths for a literal histogram, at most kHufMaxBits long and forming a complete code (zstd implies
// the last symbol's weight from the others, so the code must be complete). Returns the longest length, or 0 when
// fewer than two symbols occur.
constexpr uint32_t kHufMaxBits = 11;

uint32_t huf_lengths(const uint32_t* count, uint32_t max_sym, uint8_t* len) {
  uint16_t order[256];
  uint32_t k = 0;
  for (uint32_t s = 0; s <= max_sym; s++) {
    len[s] = 0;
    if (count[s]) order[k++] = static_cast<uint16_t>(s);
  }
  if (k < 2) return 0;
  // least frequent first; ties by symbol, so the code is the same on every run
  for (uint32_t i = 1; i < k; i++) {
    const uint16_t v = order[i];
    uint32_t j = i;
    while (j > 0 && (count[order[j - 1]] > count[v] || (count[order[j - 1]] == count[v] && order[j - 1] > v))) {
      order[j] = order[j - 1];
      j--;
    }
    order[j] = v;
  }
  // Huffman's construction with two queues: leaves in order, internal nodes in the order they are made
  uint32_t weight[512];
  uint16_t parent[512];
  for (uint32_t i = 0; i < k; i++) weight[i] = count[order[i]];
  uint32_t leaf = 0, inner = k;
  for (uint32_t node = k; node < 2 * k - 1; node++) {
    uint32_t pick[2];
    for (uint32_t& p : pick) {
      if (leaf < k && (inner >= node || weight[leaf] <= weight[inner])) p = leaf++;
      else p = inner++;
    }
    weight[node] = weight[pick[0]] + weight[pick[1]];
    parent[pick[0]] = parent[pick[1]] = static_cast<uint16_t>(node);
  }
  uint8_t depth[512];
  depth[2 * k - 2] = 0;
  for (uint32_t node = 2 * k - 2; node-- > 0;) depth[node] = static_cast<uint8_t>(depth[parent[node]] + 1 > 30 ? 30 : depth[parent[node]] + 1);
  // cap the lengths, then lengthen the least frequent short codes until the Kraft sum is 1 again, then shorten the
  // most frequent codes while room is left
  constexpr uint32_t kOne = 1u << kHufMaxBits;
  uint32_t kraft = 0;
  for (uint32_t i = 0; i < k; i++) {
    const uint32_t l = depth[i] > kHufMaxBits ? kHufMaxBits : depth[i];
    len[order[i]] = static_cast<uint8_t>(l);
    kraft += kOne >> l;
  }
  while (kraft > kOne) {
    uint32_t best = k;
    for (uint32_t i = 0; i < k; i++) {
      const uint32_t l = len[order[i]];
      if (l < kHufMaxBits && (best == k || l > len[order[best]])) best = i;
    }
    kraft -= kOne >> (len[order[best]] + 1);
    len[order[best]]++;
  }
  while (kraft < kOne) {
    for (uint32_t i = k; i-- > 0;) {
      const uint32_t l = len[order[i]];
      if (l > 1 && kraft + (kOne >> l) <= kOne) {
        kraft += kOne >> l;
        len[order[i]]--;
        break;
      }
    }
  }
  uint32_t max_bits = 0;
  for (uint32_t i = 0; i < k; i++) max_bits = len[order[i]] > max_bits ? len[order[i]] : max_bits;
  return max_bits;
}

// FSE_writeNCount: the table description read_ncount reads back.
bool write_ncount(Writer& w, const int16_t* norm, uint32_t max_symbol, uint32_t log) {
  uint32_t bits = (log - 5), nbits = 4;
  const int32_t size = 1 << log;
  int32_t remaining = size + 1, threshold = size;
  uint32_t width = log + 1, symbol = 0;
  bool previous0 = false;
  auto flush16 = [&]() {
    if (nbits > 16) {
      if (!w.byte(bits & 0xff) || !w.byte((bits >> 8) & 0xff)) return false;
      bits >>= 16;
      nbits -= 16;
    }
    return true;
  };
  while (symbol <= max_symbol && remaining > 1) {
    if (previous0) {
      uint32_t start = symbol;
      while (symbol <= max_symbol && !norm[symbol]) symbol++;
      if (symbol > max_symbol) return false;
      while (symbol >= start + 24) {
        start += 24;
        bits |= 0xffffu << nbits;
        nbits += 16;
        if (!w.byte(bits & 0xff) || !w.byte((bits >> 8) & 0xff)) return false;
        bits >>= 16;
        nbits -= 16;
      }
      while (symbol >= start + 3) {
        start += 3;
        bits |= 3u << nbits;
        nbits += 2;
      }
      bits |= (symbol - start) << nbits;
      nbits += 2;
      if (!flush16()) return false;
    }
    int32_t count = norm[symbol++];
    const int32_t max = (2 * threshold - 1) - remaining;
    remaining -= count < 0 ? -count : count;
    count++;
    if (count >= threshold) count += max;
    bits |= static_cast<uint32_t>(count) << nbits;
    nbits += width;
    nbits -= count < max ? 1 : 0;
    previous0 = count == 1;
    while (remaining < threshold) {
      width--;
      threshold >>= 1;
    }
    if (!flush16()) return false;
  }
  if (remaining != 1) return false;
  while (nbits > 0) {
    if (!w.byte(bits & 0xff)) return false;
    bits >>= 8;
    nbits = nbits > 8 ? nbits - 8 : 0;
  }
  return true;
}

// The weights of symbols 0 .. n-1 FSE-compressed (HUF_compressWeights), after a header byte holding the length.
bool fse_weights(Writer& w, const uint8_t* weights, uint32_t n) {
  if (n < 2) return false;
  uint32_t hist[16] = {0}, max_w = 0;
  for (uint32_t i = 0; i < n; i++) {
    hist[weights[i]]++;
    max_w = weights[i] > max_w ? weights[i] : max_w;
  }
  constexpr uint32_t kLog = 6;
  int16_t norm[16] = {0};
  int32_t sum = 0;
  uint32_t biggest = 0;
  for (uint32_t s = 0; s <= max_w; s++) {
    if (!hist[s]) continue;
    int32_t v = static_cast<int32_t>((hist[s] * (1u << kLog) + n / 2) / n);
    if (v < 1) v = 1;
    norm[s] = static_cast<int16_t>(v);
    sum += v;
    if (hist[s] > hist[biggest]) biggest = s;
  }
  norm[biggest] = static_cast<int16_t>(norm[biggest] + (1 << kLog) - sum);
  if (norm[biggest] < 1) return false;
  const uint32_t at = w.n;
  if (!w.byte(0) || !write_ncount(w, norm, max_w, kLog)) return false;
  CTable t;
  build_ctable(norm, max_w, kLog, &t);
  BitOut bits{w.dst, w.cap, w.n, 0, 0, false};
  State s1, s2;
  // the decoder takes weight 0 from its first state, weight 1 from its second, and so on, reading from the end
  const bool odd = n & 1;
  (odd ? s1 : s2).init(&t, weights[n - 1]);
  (odd ? s2 : s1).init(&t, weights[n - 2]);
  for (uint32_t i = n - 2; i-- > 0;) (i & 1 ? s2 : s1).encode(bits, weights[i]);
  s2.flush(bits);
  s1.flush(bits);
  bits.close();
  if (bits.full) return false;
  const uint32_t size = bits.n - at - 1;
  if (size >= 128 || !weights_decode_to(w.dst + at + 1, size, weights, n)) return false;
  w.dst[at] = static_cast<uint8_t>(size);
  w.n = bits.n;
  return true;
}

// One Huffman stream of literals, read back from its end: the first literal is written last.
bool huf_stream(Writer& w, const uint8_t* lits, uint32_t n, const uint16_t* code, const uint8_t* len) {
  BitOut bits{w.dst, w.cap, w.n, 0, 0, false};
  for (uint32_t i = n; i-- > 0;) bits.add(code[lits[i]], len[lits[i]]);
  bits.close();
  if (bits.full) return false;
  w.n = bits.n;
  return true;
}

// The literals section of a compressed block: Huffman-coded when that is smaller, one byte repeated as RLE, else raw.
bool literals(Writer& b, const uint8_t* lits, uint32_t nlit) {
  const uint32_t start = b.n;
  uint32_t count[256] = {0}, max_sym = 0;
  for (uint32_t i = 0; i < nlit; i++) count[lits[i]]++;
  for (uint32_t s = 0; s < 256; s++)
    if (count[s]) max_sym = s;
  if (nlit > 0 && count[lits[0]] == nlit) {
    if (nlit < 32) return b.byte((nlit << 3) | 1) && b.byte(lits[0]);
    if (nlit < 4096) return b.byte(((nlit << 4) | (1 << 2) | 1) & 0xff) && b.byte(nlit >> 4) && b.byte(lits[0]);
    return b.byte(((nlit << 4) | (3 << 2) | 1) & 0xff) && b.byte((nlit >> 4) & 0xff) && b.byte(nlit >> 12) && b.byte(lits[0]);
  }
  uint8_t len[256];
  const uint32_t max_bits = nlit >= 64 ? huf_lengths(count, max_sym, len) : 0;
  if (max_bits) {
    const bool four = nlit >= 256;
    const uint32_t head = four ? (nlit < 1024 ? 3 : nlit < 16384 ? 4 : 5) : 3;
    Writer h{b.dst, b.cap, b.n + head};
    uint8_t weights[256];
    for (uint32_t s = 0; s < max_sym; s++) weights[s] = len[s] ? static_cast<uint8_t>(max_bits + 1 - len[s]) : 0;
    bool ok = fse_weights(h, weights, max_sym);
    if (!ok && max_sym <= 128) {
      h.n = b.n + head;
      ok = h.byte(127 + max_sym);
      for (uint32_t s = 0; ok && s < max_sym; s += 2) ok = h.byte((weights[s] << 4) | (s + 1 < max_sym ? weights[s + 1] : 0));
    }
    // canonical codes laid out as the decoder's table lays them out: longest codes first, by symbol within a length
    uint16_t code[256];
    if (ok) {
      uint32_t rank[kHufMaxBits + 2] = {0}, next[kHufMaxBits + 2];
      for (uint32_t s = 0; s <= max_sym; s++)
        if (len[s]) rank[len[s]]++;
      uint32_t at = 0;
      for (uint32_t l = max_bits; l >= 1; l--) {
        next[l] = at;
        at += rank[l] << (max_bits - l);
      }
      for (uint32_t s = 0; s <= max_sym; s++) {
        if (!len[s]) continue;
        code[s] = static_cast<uint16_t>(next[len[s]] >> (max_bits - len[s]));
        next[len[s]] += 1u << (max_bits - len[s]);
      }
    }
    if (ok && !four) {
      ok = huf_stream(h, lits, nlit, code, len);
    } else if (ok) {
      const uint32_t jump = h.n, seg = (nlit + 3) / 4;
      h.n += 6;
      uint32_t sizes[4];
      for (uint32_t i = 0; ok && i < 4; i++) {
        const uint32_t from = i * seg, cnt = i == 3 ? nlit - 3 * seg : seg, before = h.n;
        ok = h.n <= h.cap && huf_stream(h, lits + from, cnt, code, len);
        sizes[i] = h.n - before;
      }
      ok = ok && sizes[0] < 65536 && sizes[1] < 65536 && sizes[2] < 65536;
      for (uint32_t i = 0; ok && i < 3; i++) store16(h.dst + jump + 2 * i, static_cast<uint16_t>(sizes[i]));
    }
    const uint32_t comp = h.n - (b.n + head);
    const uint32_t limit = !four ? 1023 : head == 3 ? 1023 : head == 4 ? 16383 : 262143;
    if (ok && comp <= limit && h.n - start < nlit + 3) {
      uint8_t* p = b.dst + start;
      const uint32_t sf = !four ? 0 : head == 3 ? 1 : head == 4 ? 2 : 3;
      if (head == 3) {
        const uint32_t v = 2 | (sf << 2) | (nlit << 4) | (comp << 14);
        p[0] = v & 0xff;
        p[1] = (v >> 8) & 0xff;
        p[2] = (v >> 16) & 0xff;
      } else if (head == 4) {
        store32(p, 2 | (sf << 2) | (nlit << 4) | (comp << 18));
      } else {
        store32(p, 2 | (sf << 2) | (nlit << 4) | (comp << 22));
        p[4] = static_cast<uint8_t>(comp >> 10);
      }
      b.n = h.n;
      return true;
    }
  }
  b.n = start;
  if (nlit < 32) {
    if (!b.byte(nlit << 3)) return false;
  } else if (nlit < 4096) {
    if (!b.byte(((nlit << 4) | (1 << 2)) & 0xff) || !b.byte(nlit >> 4)) return false;
  } else {
    if (!b.byte(((nlit << 4) | (3 << 2)) & 0xff) || !b.byte((nlit >> 4) & 0xff) || !b.byte(nlit >> 12)) return false;
  }
  return b.put(lits, nlit);
}

// log2(x) in 1/256 bits for x >= 1: the integer part from the highest bit, the fraction from the next eight bits read
// as a line between powers of two, which is close enough to choose between tables.
inline uint32_t log2_256(uint32_t x) {
  const uint32_t h = highbit32(x);
  const uint32_t frac = h >= 8 ? (x >> (h - 8)) & 0xff : (x << (8 - h)) & 0xff;
  return (h << 8) + frac;
}

// What coding hist with a table costs, in 1/256 bits: count * log2(table size / probability) over the symbols.
uint32_t table_cost(const uint32_t* hist, uint32_t max_sym, const int16_t* norm, uint32_t log) {
  uint64_t cost = 0;
  for (uint32_t s = 0; s <= max_sym; s++) {
    if (!hist[s]) continue;
    const uint32_t p = norm[s] < 0 ? 1 : static_cast<uint32_t>(norm[s]);
    if (p == 0) return 0xffffffffu;
    cost += static_cast<uint64_t>(hist[s]) * ((log << 8) - log2_256(p));
  }
  return cost > 0xffffffffu ? 0xffffffffu : static_cast<uint32_t>(cost);
}

// Normalized counts summing to 2^log for this histogram, every symbol that occurs at least 1; false when rounding
// cannot be squared with that.
bool fit_table(const uint32_t* hist, uint32_t max_sym, uint32_t total, uint32_t max_log, int16_t* norm, uint32_t* log_out,
               uint32_t* max_out) {
  uint32_t distinct = 0, last = 0;
  for (uint32_t s = 0; s <= max_sym; s++)
    if (hist[s]) {
      distinct++;
      last = s;
    }
  uint32_t log = highbit32(total) + 1;
  if (log > max_log) log = max_log;
  if (log < 5) log = 5;
  while ((1u << log) < 2 * distinct && log < max_log) log++;
  const int32_t size = 1 << log;
  int32_t sum = 0;
  for (uint32_t s = 0; s <= last; s++) {
    int32_t v = 0;
    if (hist[s]) {
      v = static_cast<int32_t>((static_cast<uint64_t>(hist[s]) * size + total / 2) / total);
      if (v < 1) v = 1;
    }
    norm[s] = static_cast<int16_t>(v);
    sum += v;
  }
  // square the sum by taking from (or giving to) the largest counts, never below 1
  while (sum != size) {
    uint32_t big = 0;
    for (uint32_t s = 1; s <= last; s++)
      if (norm[s] > norm[big]) big = s;
    if (sum < size) {
      norm[big] = static_cast<int16_t>(norm[big] + (size - sum));
      sum = size;
    } else {
      const int32_t take = sum - size < norm[big] - 1 ? sum - size : norm[big] - 1;
      if (take <= 0) return false;
      norm[big] = static_cast<int16_t>(norm[big] - take);
      sum -= take;
    }
  }
  *log_out = log;
  *max_out = last;
  return true;
}

// The compressed form of one block's literals and sequences into w; false if it does not fit before `limit`.
bool block_body(Writer& w, uint32_t limit, const uint8_t* lits, uint32_t nlit, const Seq* seqs, uint32_t nseq) {
  Writer b{w.dst, limit, w.n};
  if (!literals(b, lits, nlit)) return false;
  if (nseq < 128) {
    if (!b.byte(nseq)) return false;
  } else if (nseq < 0x7f00) {
    if (!b.byte((nseq >> 8) + 128) || !b.byte(nseq & 0xff)) return false;
  } else {
    if (!b.byte(255) || !b.byte((nseq - 0x7f00) & 0xff) || !b.byte((nseq - 0x7f00) >> 8)) return false;
  }
  if (nseq > 0) {
    // each code's table: the predefined one, one symbol (RLE), or one fitted to this block, whichever costs least
    uint32_t hist[3][kMaxML + 1] = {{0}};
    for (uint32_t i = 0; i < nseq; i++) {
      hist[0][ll_code(seqs[i].ll)]++;
      hist[1][highbit32(seqs[i].ofv)]++;
      hist[2][ml_code(seqs[i].ml)]++;
    }
    const uint32_t modes_at = b.n;
    if (!b.byte(0)) return false;
    static constexpr uint32_t kMaxSym[3] = {kMaxLL, 28, kMaxML}, kMaxLog[3] = {kLLLog, kOFLog, kMLLog};
    const CTable* pre[3] = {&g_ll, &g_of, &g_ml};
    static constexpr const int16_t* kPreNorm[3] = {kLLDefault, kOFDefault, kMLDefault};
    static constexpr uint32_t kPreLog[3] = {kLLDefaultLog, kOFDefaultLog, kMLDefaultLog};
    CTable fitted[3];
    const CTable* use[3];
    uint32_t modes = 0;
    for (uint32_t c = 0; c < 3; c++) {
      uint32_t distinct = 0, only = 0;
      for (uint32_t x = 0; x <= kMaxSym[c]; x++)
        if (hist[c][x]) {
          distinct++;
          only = x;
        }
      uint32_t mode = 0;
      use[c] = pre[c];
      if (distinct == 1 && nseq > 2) {
        int16_t one[kMaxML + 1] = {0};
        one[only] = 1;
        build_ctable(one, only, 0, &fitted[c]);
        if (!b.byte(only)) return false;
        use[c] = &fitted[c];
        mode = 1;
      } else if (nseq >= 16) {
        int16_t norm[kMaxML + 1];
        uint32_t log, max_sym;
        const uint32_t pre_cost = table_cost(hist[c], kMaxSym[c], kPreNorm[c], kPreLog[c]);
        if (fit_table(hist[c], kMaxSym[c], nseq, kMaxLog[c], norm, &log, &max_sym)) {
          const uint32_t at = b.n;
          if (!write_ncount(b, norm, max_sym, log)) return false;
          const uint32_t fit_cost = table_cost(hist[c], max_sym, norm, log) + (b.n - at) * 8 * 256;
          if (fit_cost < pre_cost) {
            build_ctable(norm, max_sym, log, &fitted[c]);
            use[c] = &fitted[c];
            mode = 2;
          } else {
            b.n = at;
          }
        }
      }
      modes |= mode << (6 - 2 * c);
    }
    b.dst[modes_at] = static_cast<uint8_t>(modes);
    BitOut bits{b.dst, limit, b.n, 0, 0, false};
    const Seq& lastq = seqs[nseq - 1];
    uint32_t llc = ll_code(lastq.ll), mlc = ml_code(lastq.ml), ofc = highbit32(lastq.ofv);
    State ml_s, of_s, ll_s;
    ml_s.init(use[2], mlc);
    of_s.init(use[1], ofc);
    ll_s.init(use[0], llc);
    bits.add(lastq.ll - kLLBase[llc], kLLBits[llc]);
    bits.add(lastq.ml - kMLBase[mlc], kMLBits[mlc]);
    bits.add(lastq.ofv - (1u << ofc), ofc);
    for (uint32_t i = nseq - 1; i-- > 0;) {
      const Seq& q = seqs[i];
      llc = ll_code(q.ll);
      mlc = ml_code(q.ml);
      ofc = highbit32(q.ofv);
      of_s.encode(bits, ofc);
      ml_s.encode(bits, mlc);
      ll_s.encode(bits, llc);
      bits.add(q.ll - kLLBase[llc], kLLBits[llc]);
      bits.add(q.ml - kMLBase[mlc], kMLBits[mlc]);
      bits.add(q.ofv - (1u << ofc), ofc);
      if (bits.full) return false;
    }
    ml_s.flush(bits);
    of_s.flush(bits);
    ll_s.flush(bits);
    bits.close();
    if (bits.full) return false;
    b.n = bits.n;
  }
  w.n = b.n;
  return true;
}

}  // namespace

// The most bytes zstd_compress can write for n bytes of input: every block raw, plus the frame header.
PARIS_EXPORT("zstd_bound") uint32_t zstd_bound(uint32_t n) { return n + 3 * (n / kBlockMax + 1) + 32; }

// Compresses src into one zstd frame in dst[0, cap); res[0] is its length.
PARIS_EXPORT("zstd_compress")
int32_t zstd_compress(const uint8_t* src, uint32_t n, uint8_t* dst, uint32_t cap, uint32_t* res) {
  res[0] = 0;
  tables();
  paris::arena::Scope scope;
  Writer w{dst, cap, 0};
  // magic, then a single-segment frame header: the window is the content, whose size follows in 1, 2, 4 bytes
  uint8_t head[9];
  store32(head, kMagic);
  uint32_t hn;
  if (n < 256) {
    head[4] = 0x20;
    head[5] = static_cast<uint8_t>(n);
    hn = 6;
  } else if (n < 65536 + 256) {
    head[4] = 0x60;
    store16(head + 5, static_cast<uint16_t>(n - 256));
    hn = 7;
  } else {
    head[4] = 0xa0;
    store32(head + 5, n);
    hn = 9;
  }
  if (!w.put(head, hn)) return paris::kNoMemory;
  if (n == 0) {
    if (!w.header(1, 0, 0)) return paris::kNoMemory;
    res[0] = w.n;
    return paris::kOk;
  }
  uint32_t chain_size = 1;
  while (chain_size < n && chain_size < (1u << kChainLog)) chain_size <<= 1;
  const uint32_t chain_mask = chain_size - 1;
  int32_t* head_of = paris::arena::alloc_array<int32_t>(1u << kHashLog);
  int32_t* chain = paris::arena::alloc_array<int32_t>(chain_size);
  uint8_t* lits = paris::arena::alloc_array<uint8_t>(kBlockMax);
  Seq* seqs = paris::arena::alloc_array<Seq>(kBlockMax / kMinMatch + 1);
  if (!head_of || !chain || !lits || !seqs) return paris::kNoMemory;
  for (uint32_t i = 0; i < (1u << kHashLog); i++) head_of[i] = -1;
  // the decoder's repeat offsets, kept in step so that a sequence may say "the last offset again" in one code
  uint32_t rep[3] = {1, 4, 8};
  uint32_t next_insert = 0;
  auto insert_to = [&](uint32_t end) {
    for (; next_insert < end; next_insert++) {
      const uint32_t h = hash4(src + next_insert);
      chain[next_insert & chain_mask] = head_of[h];
      head_of[h] = static_cast<int32_t>(next_insert);
    }
  };
  for (uint32_t bs = 0; bs < n; bs += kBlockMax) {
    const uint32_t be = n - bs > kBlockMax ? bs + kBlockMax : n, len = be - bs;
    const uint32_t last = be == n ? 1 : 0;
    bool same = true;
    for (uint32_t i = bs + 1; i < be && same; i++) same = src[i] == src[bs];
    if (same) {
      if (!w.header(last, 1, len) || !w.byte(src[bs])) return paris::kNoMemory;
      if (n >= 4) insert_to(be + 3 < n ? be : n - 3);
      continue;
    }
    uint32_t nlit = 0, nseq = 0, lit_start = bs, p = bs, misses = 0;
    const uint32_t rep_save[3] = {rep[0], rep[1], rep[2]};
    const uint32_t hash_end = be + 3 <= n ? be : (n >= 3 ? n - 3 : 0);
    while (p + kMinMatch <= be) {
      insert_to(p < hash_end ? p : hash_end);
      uint32_t best_len = 0, best_off = 0;
      if (rep[0] <= p && load32(src + p - rep[0]) == load32(src + p)) {
        best_len = 4 + extend_match(src, p - rep[0] + 4, p + 4, be);
        best_off = rep[0];
      }
      if (p < hash_end) {
        int32_t cand = head_of[hash4(src + p)];
        for (uint32_t d = 0; d < kDepth && cand >= 0; d++) {
          const uint32_t c = static_cast<uint32_t>(cand);
          if (p - c > kMaxOffset) break;
          if (load32(src + c) == load32(src + p)) {
            const uint32_t l = 4 + extend_match(src, c + 4, p + 4, be);
            if (l > best_len) {
              best_len = l;
              best_off = p - c;
            }
          }
          // the chain is a ring of the last chain_size positions: a link from further back may have been overwritten
          if (p - c > chain_mask) break;
          const int32_t nx = chain[c & chain_mask];
          if (nx >= cand) break;
          cand = nx;
        }
      }
      if (best_len < kMinMatch) {
        // skip ahead faster through data that does not match, as LZ4 does
        p += 1 + (misses++ >> 6);
        continue;
      }
      misses = 0;
      const uint32_t ll = p - lit_start;
      __builtin_memcpy(lits + nlit, src + lit_start, ll);
      nlit += ll;
      uint32_t ofv;
      if (best_off == rep[0] && ll > 0) {
        ofv = 1;
      } else {
        ofv = best_off + 3;
        rep[2] = rep[1];
        rep[1] = rep[0];
        rep[0] = best_off;
      }
      seqs[nseq++] = Seq{ll, best_len, ofv};
      p += best_len;
      lit_start = p;
    }
    const uint32_t tail = be - lit_start;
    __builtin_memcpy(lits + nlit, src + lit_start, tail);
    nlit += tail;
    insert_to(hash_end);
    const uint32_t at = w.n;
    w.n += 3;
    bool compressed = false;
    if (nseq > 0 && w.n <= cap) {
      const uint32_t limit = cap - w.n > len ? w.n + len - 1 : cap;
      compressed = block_body(w, limit, lits, nlit, seqs, nseq);
    }
    if (compressed) {
      const uint32_t size = w.n - at - 3;
      const uint32_t h = last | (2 << 1) | (size << 3);
      dst[at] = h & 0xff;
      dst[at + 1] = (h >> 8) & 0xff;
      dst[at + 2] = static_cast<uint8_t>(h >> 16);
    } else {
      // the block goes raw, and the decoder's repeat offsets stay as they were before it
      rep[0] = rep_save[0];
      rep[1] = rep_save[1];
      rep[2] = rep_save[2];
      w.n = at;
      if (!w.header(last, 0, len) || !w.put(src + bs, len)) return paris::kNoMemory;
    }
  }
  res[0] = w.n;
  return paris::kOk;
}
