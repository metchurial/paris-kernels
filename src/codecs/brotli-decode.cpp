// SPDX-License-Identifier: Apache-2.0
// A brotli decoder (RFC 7932), for parquet's BROTLI pages: Chromium has no DecompressionStream("brotli"), so without
// this the page could not read them there. There is no JS oracle; the decoder is checked against the RFC's test
// vectors (google/brotli tests/testdata), the brotli command at every quality and window, and pyarrow's files.
//
// The whole output is in dst, so the sliding window is dst itself: a backward reference may reach min(window size,
// bytes produced) back, and anything further names a word of the static dictionary. That dictionary (122,784 bytes)
// rides in the module zstd-compressed (brotli-dictionary.zst, 54 KB); the first brotli call inflates it into static
// memory with this module's own zstd decoder and checks the RFC's CRC-32 of it.
//
// Every read is bounded by the input: past its end the bit reader shifts in zeros and the decoder notices the overrun
// before it trusts what it read. Every write is bounded by the meta-block's declared length and by cap. Prefix codes
// are checked complete before a table is built from them, so table lookups stay inside their tables.
#include "../arena/arena.h"
#include "../status/status.h"
#include "brotli-data.h"
#include "bytes.h"

extern "C" int32_t zstd_decompress(const uint8_t* src, uint32_t n, uint8_t* dst, uint32_t cap, uint32_t verify,
                                   uint32_t* res);

namespace {

using namespace paris::codec;
using namespace paris::brotli;

constexpr int32_t kOk = paris::kOk, kCorrupt = paris::kCorrupt, kNoMemory = paris::kNoMemory;

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
const uint8_t kDictionaryZstd[] = {
#embed "brotli-dictionary.zst"
};
#pragma clang diagnostic pop

uint8_t g_dict[kDictionarySize];
// 0 not yet inflated, 1 ready, -1 the embedded copy did not inflate to the RFC's dictionary
int32_t g_dict_state = 0;

uint32_t crc32(const uint8_t* p, uint32_t n) {
  uint32_t table[256];
  for (uint32_t i = 0; i < 256; i++) {
    uint32_t c = i;
    for (int k = 0; k < 8; k++) c = c & 1 ? 0xedb88320u ^ (c >> 1) : c >> 1;
    table[i] = c;
  }
  uint32_t crc = 0xffffffffu;
  for (uint32_t i = 0; i < n; i++) crc = table[(crc ^ p[i]) & 0xff] ^ (crc >> 8);
  return crc ^ 0xffffffffu;
}

bool dictionary() {
  if (g_dict_state == 0) {
    uint32_t res = 0;
    const int32_t st = zstd_decompress(kDictionaryZstd, sizeof(kDictionaryZstd), g_dict, kDictionarySize, 0, &res);
    g_dict_state = st == kOk && res == kDictionarySize && crc32(g_dict, kDictionarySize) == kDictionaryCrc ? 1 : -1;
  }
  return g_dict_state == 1;
}

// NDBITS (RFC 7932 section 8): log2 of the number of words of each length; DOFFSET follows from it.
constexpr uint8_t kNdBits[25] = {0, 0, 0, 0, 10, 10, 11, 11, 10, 10, 10, 10, 10, 9, 9, 8, 7, 7, 8, 7, 7, 6, 6, 5, 5};
uint32_t g_doffset[25];

// Bits are read least significant first. Past the input's end the reader shifts in zero bytes; consumed() then
// passes 8 * n and the caller treats what it read as corrupt.
struct Bits {
  const uint8_t* src;
  uint32_t n;
  uint32_t pos;
  uint64_t acc;
  uint32_t avail;

  void fill() {
    if (avail > 56) return;
    if (n >= 8 && pos <= n - 8) {
      // the bits above `avail` that this sets are the same stream bits a later fill would set
      acc |= load64(src + pos) << avail;
      const uint32_t k = (63 - avail) >> 3;
      pos += k;
      avail += k * 8;
      return;
    }
    while (avail <= 56) {
      const uint64_t b = pos < n ? src[pos] : 0;
      acc |= b << avail;
      pos++;
      avail += 8;
    }
  }
  uint32_t read(uint32_t nb) {
    if (avail < nb) fill();
    const uint32_t v = static_cast<uint32_t>(acc & ((1ull << nb) - 1));
    acc >>= nb;
    avail -= nb;
    return v;
  }
  uint64_t consumed() const { return static_cast<uint64_t>(pos) * 8 - avail; }
  bool overrun() const { return consumed() > static_cast<uint64_t>(n) * 8; }
  // skips to the next byte boundary; the skipped bits must be zero
  bool align() {
    const uint32_t k = static_cast<uint32_t>(consumed() & 7);
    return k == 0 || read(8 - k) == 0;
  }
  // where the next whole byte is, once aligned; the reader restarts there after bytes are taken directly
  uint32_t byte_pos() const { return static_cast<uint32_t>(consumed() >> 3); }
  void restart(uint32_t at) {
    pos = at;
    acc = 0;
    avail = 0;
  }
};

// A prefix code's decoding table: 256 root entries indexed by the next 8 bits, then second-level tables for longer
// codes. An entry is (bits << 16) | value; a root entry with bits > 8 points at a second-level table of 2^(bits - 8)
// entries starting at `value`.
constexpr uint32_t kRoot = 8;
using Table = uint32_t;

inline uint32_t entry(uint32_t bits, uint32_t value) { return (bits << 16) | value; }

inline uint32_t decode(Bits& br, const Table* t) {
  br.fill();
  uint32_t e = t[br.acc & 0xff];
  if ((e >> 16) > kRoot) {
    br.acc >>= kRoot;
    br.avail -= kRoot;
    e = t[(e & 0xffff) + (br.acc & ((1u << ((e >> 16) - kRoot)) - 1))];
  }
  br.acc >>= e >> 16;
  br.avail -= e >> 16;
  return e & 0xffff;
}

inline uint32_t reverse_bits(uint32_t code, uint32_t len) {
  uint32_t r = 0;
  for (uint32_t i = 0; i < len; i++) r |= ((code >> i) & 1) << (len - 1 - i);
  return r;
}

// Builds the table of a complete canonical code (Kraft sum exactly 1) from its code lengths, or measures it when t
// is null. Returns the table's size in entries, or 0 when the lengths do not form a complete code.
uint32_t build(Table* t, uint32_t root, const uint8_t* len, uint32_t alphabet) {
  uint32_t count[16] = {0};
  for (uint32_t s = 0; s < alphabet; s++) count[len[s]]++;
  count[0] = 0;
  uint32_t kraft = 0, max_len = 0;
  for (uint32_t l = 1; l <= 15; l++) {
    kraft += count[l] << (15 - l);
    if (count[l]) max_len = l;
  }
  if (kraft != (1u << 15)) return 0;
  uint32_t next_code[16], code = 0;
  for (uint32_t l = 1; l <= 15; l++) {
    code = (code + count[l - 1]) << 1;
    next_code[l] = code;
  }
  uint32_t start[16], at = 0;
  for (uint32_t l = 1; l <= 15; l++) {
    start[l] = at;
    at += count[l];
  }
  uint16_t sorted[704];
  for (uint32_t s = 0; s < alphabet; s++)
    if (len[s]) sorted[start[len[s]]++] = static_cast<uint16_t>(s);
  uint32_t remaining[16];
  for (uint32_t l = 0; l <= 15; l++) remaining[l] = count[l];
  const uint32_t size = 1u << root;
  uint32_t total = size, sub_prefix = 0xffffffffu, sub_start = 0, sub_bits = 0;
  for (uint32_t i = 0; i < at; i++) {
    const uint32_t s = sorted[i], l = len[s];
    const uint32_t rev = reverse_bits(next_code[l]++, l);
    if (l <= root) {
      if (t)
        for (uint32_t k = rev; k < size; k += 1u << l) t[k] = entry(l, s);
    } else {
      const uint32_t prefix = rev & (size - 1);
      if (prefix != sub_prefix) {
        // as wide as the codes sharing this prefix need: the remaining codes fill it in order (zlib's inflate_table)
        sub_bits = l - root;
        int32_t left = 1 << sub_bits;
        while (sub_bits + root < max_len) {
          left -= static_cast<int32_t>(remaining[sub_bits + root]);
          if (left <= 0) break;
          sub_bits++;
          left <<= 1;
        }
        sub_prefix = prefix;
        sub_start = total;
        total += 1u << sub_bits;
        if (t) t[prefix] = entry(root + sub_bits, sub_start);
      }
      if (t)
        for (uint32_t k = rev >> root; k < (1u << sub_bits); k += 1u << (l - root)) t[sub_start + k] = entry(l - root, s);
    }
    remaining[l]--;
  }
  return total;
}

Table* single_symbol(uint32_t symbol) {
  Table* t = paris::arena::alloc_array<Table>(1u << kRoot);
  if (t)
    for (uint32_t k = 0; k < (1u << kRoot); k++) t[k] = entry(0, symbol);
  return t;
}

// The code length code's own code (RFC 7932 section 3.5), indexed by the next 4 bits: its length and its symbol.
constexpr uint8_t kClPrefixLen[16] = {2, 2, 2, 3, 2, 2, 2, 4, 2, 2, 2, 3, 2, 2, 2, 4};
constexpr uint8_t kClPrefixValue[16] = {0, 4, 3, 2, 0, 4, 3, 1, 0, 4, 3, 2, 0, 4, 3, 5};
constexpr uint8_t kClOrder[18] = {1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15};

// Reads one prefix code over `alphabet` symbols (simple or complex, sections 3.4 and 3.5) and builds its table in
// the arena; *out is null on a corrupt code or an arena with no room (*status says which).
int32_t read_code(Bits& br, uint32_t alphabet, Table** out) {
  *out = nullptr;
  uint8_t len[704];
  for (uint32_t s = 0; s < alphabet; s++) len[s] = 0;
  const uint32_t hskip = br.read(2);
  if (hskip == 1) {
    uint32_t bits = 0;
    while ((1u << bits) < alphabet) bits++;
    const uint32_t nsym = br.read(2) + 1;
    uint32_t sym[4];
    for (uint32_t i = 0; i < nsym; i++) {
      sym[i] = br.read(bits);
      if (sym[i] >= alphabet) return kCorrupt;
      for (uint32_t j = 0; j < i; j++)
        if (sym[j] == sym[i]) return kCorrupt;
    }
    if (nsym == 1) {
      *out = single_symbol(sym[0]);
      return *out ? kOk : kNoMemory;
    }
    if (nsym == 2) {
      len[sym[0]] = len[sym[1]] = 1;
    } else if (nsym == 3) {
      len[sym[0]] = 1;
      len[sym[1]] = len[sym[2]] = 2;
    } else if (br.read(1) == 0) {
      len[sym[0]] = len[sym[1]] = len[sym[2]] = len[sym[3]] = 2;
    } else {
      len[sym[0]] = 1;
      len[sym[1]] = 2;
      len[sym[2]] = len[sym[3]] = 3;
    }
  } else {
    uint8_t cl_len[18] = {0};
    int32_t space = 32;
    uint32_t num_codes = 0, single = 0;
    for (uint32_t i = hskip; i < 18; i++) {
      br.fill();
      const uint32_t v = static_cast<uint32_t>(br.acc & 15);
      br.acc >>= kClPrefixLen[v];
      br.avail -= kClPrefixLen[v];
      const uint32_t clen = kClPrefixValue[v];
      cl_len[kClOrder[i]] = static_cast<uint8_t>(clen);
      if (clen) {
        space -= 32 >> clen;
        num_codes++;
        single = kClOrder[i];
        if (space <= 0) break;
      }
    }
    if (!(num_codes == 1 || space == 0)) return kCorrupt;
    Table cl_table[32];
    if (num_codes == 1) {
      for (uint32_t k = 0; k < 32; k++) cl_table[k] = entry(0, single);
    } else if (build(cl_table, 5, cl_len, 18) == 0) {
      return kCorrupt;
    }
    uint32_t symbol = 0, prev = 8, repeat = 0, repeat_len = 0;
    int32_t room = 32768;
    while (symbol < alphabet && room > 0) {
      if (br.overrun()) return kCorrupt;
      br.fill();
      const Table e = cl_table[br.acc & 31];
      br.acc >>= e >> 16;
      br.avail -= e >> 16;
      const uint32_t code = e & 0xffff;
      if (code < 16) {
        repeat = 0;
        len[symbol++] = static_cast<uint8_t>(code);
        if (code) {
          prev = code;
          room -= 32768 >> code;
        }
        continue;
      }
      const uint32_t extra = code == 16 ? 2 : 3, new_len = code == 16 ? prev : 0;
      if (repeat_len != new_len) {
        repeat = 0;
        repeat_len = new_len;
      }
      const uint32_t old = repeat;
      if (repeat > 0) repeat = (repeat - 2) << extra;
      repeat += br.read(extra) + 3;
      const uint32_t delta = repeat - old;
      if (delta > alphabet - symbol) return kCorrupt;
      for (uint32_t k = 0; k < delta; k++) len[symbol + k] = static_cast<uint8_t>(repeat_len);
      symbol += delta;
      if (repeat_len) room -= static_cast<int32_t>(delta << (15 - repeat_len));
    }
    if (room != 0) return kCorrupt;
  }
  const uint32_t size = build(nullptr, kRoot, len, alphabet);
  if (size == 0) return kCorrupt;
  Table* t = paris::arena::alloc_array<Table>(size);
  if (!t) return kNoMemory;
  build(t, kRoot, len, alphabet);
  *out = t;
  return kOk;
}

// NBLTYPES, NTREES (section 9.2): 1..256 in a variable-length code.
uint32_t read_count256(Bits& br) {
  if (!br.read(1)) return 1;
  const uint32_t n = br.read(3);
  if (n == 0) return 2;
  return (1u << n) + br.read(n) + 1;
}

constexpr uint32_t kBlockBase[26] = {1,   5,   9,   13,  17,  25,   33,   41,   49,   65,   81,   97,    113,
                                     145, 177, 209, 241, 305, 369, 497, 753, 1265, 2289, 4337, 8433, 16625};
constexpr uint8_t kBlockExtra[26] = {2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 7, 8, 9, 10, 11, 12, 13, 24};

constexpr uint32_t kInsBase[24] = {0,  1,  2,  3,  4,   5,   6,   8,   10,  14,   18,   26,
                                   34, 50, 66, 98, 130, 194, 322, 578, 1090, 2114, 6210, 22594};
constexpr uint8_t kInsExtra[24] = {0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 12, 14, 24};
constexpr uint32_t kCopyBase[24] = {2,  3,  4,  5,  6,  7,   8,   9,   10,  12,  14,   18,
                                    22, 30, 38, 54, 70, 102, 134, 198, 326, 582, 1094, 2118};
constexpr uint8_t kCopyExtra[24] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 24};
// for each 64-code cell of the insert-and-copy alphabet, the first insert and copy length codes (section 5)
constexpr uint8_t kCellIns[11] = {0, 0, 0, 0, 8, 8, 0, 16, 8, 16, 16};
constexpr uint8_t kCellCopy[11] = {0, 8, 0, 8, 0, 8, 16, 0, 16, 8, 16};

// One block category's state (section 6): its codes, the current and previous block types, and what is left of the
// current block.
struct Category {
  uint32_t types;
  Table* type_code;
  Table* count_code;
  uint32_t type;
  uint32_t prev;
  uint32_t left;
};

uint32_t block_count(Bits& br, const Table* code) {
  const uint32_t c = decode(br, code);
  return kBlockBase[c] + br.read(kBlockExtra[c]);
}

int32_t read_category(Bits& br, Category& c) {
  c.types = read_count256(br);
  c.type = 0;
  c.prev = 1;
  c.left = 1u << 24;
  c.type_code = c.count_code = nullptr;
  if (c.types < 2) return kOk;
  int32_t st = read_code(br, c.types + 2, &c.type_code);
  if (st != kOk) return st;
  st = read_code(br, 26, &c.count_code);
  if (st != kOk) return st;
  c.left = block_count(br, c.count_code);
  return kOk;
}

void switch_block(Bits& br, Category& c) {
  // a category with one block type never switches; its block outlasts any meta-block (2^24 bytes at most)
  if (c.types < 2) {
    c.left = 1u << 24;
    return;
  }
  const uint32_t code = decode(br, c.type_code);
  uint32_t t;
  if (code == 0) t = c.prev;
  else if (code == 1) t = c.type + 1 >= c.types ? 0 : c.type + 1;
  else t = code - 2;
  c.prev = c.type;
  c.type = t;
  c.left = block_count(br, c.count_code);
}

// A context map (section 7.3): `size` tree indices, run-length coded and optionally move-to-front transformed.
int32_t read_context_map(Bits& br, uint32_t size, uint32_t trees, uint8_t* map) {
  if (trees < 2) {
    for (uint32_t i = 0; i < size; i++) map[i] = 0;
    return kOk;
  }
  const uint32_t rle_max = br.read(1) ? br.read(4) + 1 : 0;
  Table* code;
  const int32_t st = read_code(br, trees + rle_max, &code);
  if (st != kOk) return st;
  for (uint32_t i = 0; i < size;) {
    if (br.overrun()) return kCorrupt;
    const uint32_t v = decode(br, code);
    if (v == 0) {
      map[i++] = 0;
    } else if (v <= rle_max) {
      const uint32_t reps = (1u << v) + br.read(v);
      if (reps > size - i) return kCorrupt;
      for (uint32_t k = 0; k < reps; k++) map[i + k] = 0;
      i += reps;
    } else {
      map[i++] = static_cast<uint8_t>(v - rle_max);
    }
  }
  if (br.read(1)) {
    uint8_t mtf[256];
    for (uint32_t i = 0; i < 256; i++) mtf[i] = static_cast<uint8_t>(i);
    for (uint32_t i = 0; i < size; i++) {
      const uint32_t idx = map[i];
      const uint8_t v = mtf[idx];
      map[i] = v;
      for (uint32_t k = idx; k > 0; k--) mtf[k] = mtf[k - 1];
      mtf[0] = v;
    }
  }
  return kOk;
}

// The upper-casing of section 8, on word[pos] within a word of `len` bytes; returns how many bytes it stepped over.
uint32_t ferment(uint8_t* word, uint32_t len, uint32_t pos) {
  if (word[pos] < 192) {
    if (word[pos] >= 97 && word[pos] <= 122) word[pos] ^= 32;
    return 1;
  }
  if (word[pos] < 224) {
    if (pos + 1 < len) word[pos + 1] ^= 32;
    return 2;
  }
  if (pos + 2 < len) word[pos + 2] ^= 5;
  return 3;
}

// The dictionary word of `len` bytes and index `index`, transformed by `tid`, into out (at most 38 bytes).
uint32_t dictionary_word(uint32_t len, uint32_t index, uint32_t tid, uint8_t* out) {
  const Transform& tr = kTransforms[tid];
  uint32_t n = 0;
  for (uint32_t i = 0; i < tr.prefix_len; i++) out[n++] = kTransformBytes[tr.prefix_at + i];
  const uint8_t* word = g_dict + g_doffset[len] + index * len;
  uint32_t wl = len;
  if (tr.element >= 3 && tr.element <= 11) {
    const uint32_t k = tr.element - 2;
    if (k >= wl) {
      wl = 0;
    } else {
      word += k;
      wl -= k;
    }
  } else if (tr.element >= 12) {
    const uint32_t k = tr.element - 11;
    wl = k >= wl ? 0 : wl - k;
  }
  uint8_t* w = out + n;
  for (uint32_t i = 0; i < wl; i++) out[n++] = word[i];
  if (tr.element == 1 && wl > 0) {
    ferment(w, wl, 0);
  } else if (tr.element == 2) {
    for (uint32_t i = 0; i < wl;) i += ferment(w, wl, i);
  }
  for (uint32_t i = 0; i < tr.suffix_len; i++) out[n++] = kTransformBytes[tr.suffix_at + i];
  return n;
}

struct Stream {
  Bits br;
  uint8_t* dst;
  uint32_t cap;
  uint32_t pos;
  uint32_t max_backward;
  uint32_t dist[4];
};

inline uint32_t literal_context(uint32_t mode, uint32_t p1, uint32_t p2) {
  switch (mode) {
    case 0: return p1 & 0x3f;
    case 1: return p1 >> 2;
    case 2: return kLut0[p1] | kLut1[p2];
    default: return (kLut2[p1] << 3) | kLut2[p2];
  }
}

// The compressed part of a meta-block of mlen bytes (section 9.3): header, then commands until mlen bytes are out.
int32_t compressed_metablock(Stream& s, uint32_t mlen) {
  Bits& br = s.br;
  paris::arena::Scope scope;
  Category cat[3];
  for (int i = 0; i < 3; i++) {
    const int32_t st = read_category(br, cat[i]);
    if (st != kOk) return st;
  }
  Category &L = cat[0], &I = cat[1], &D = cat[2];
  const uint32_t npostfix = br.read(2);
  const uint32_t ndirect = br.read(4) << npostfix;
  uint8_t modes[256];
  for (uint32_t i = 0; i < L.types; i++) modes[i] = static_cast<uint8_t>(br.read(2));
  const uint32_t ntrees_l = read_count256(br);
  uint8_t* cmap_l = paris::arena::alloc_array<uint8_t>(64 * L.types);
  if (!cmap_l) return kNoMemory;
  int32_t st = read_context_map(br, 64 * L.types, ntrees_l, cmap_l);
  if (st != kOk) return st;
  const uint32_t ntrees_d = read_count256(br);
  uint8_t* cmap_d = paris::arena::alloc_array<uint8_t>(4 * D.types);
  if (!cmap_d) return kNoMemory;
  st = read_context_map(br, 4 * D.types, ntrees_d, cmap_d);
  if (st != kOk) return st;
  Table** lit = paris::arena::alloc_array<Table*>(ntrees_l);
  Table** cmd = paris::arena::alloc_array<Table*>(I.types);
  Table** dis = paris::arena::alloc_array<Table*>(ntrees_d);
  if (!lit || !cmd || !dis) return kNoMemory;
  const uint32_t dist_alphabet = 16 + ndirect + (48u << npostfix);
  for (uint32_t i = 0; i < ntrees_l; i++)
    if ((st = read_code(br, 256, &lit[i])) != kOk) return st;
  for (uint32_t i = 0; i < I.types; i++)
    if ((st = read_code(br, 704, &cmd[i])) != kOk) return st;
  for (uint32_t i = 0; i < ntrees_d; i++)
    if ((st = read_code(br, dist_alphabet, &dis[i])) != kOk) return st;
  if (br.overrun()) return kCorrupt;

  uint8_t* const dst = s.dst;
  uint32_t pos = s.pos;
  const uint32_t end = pos + mlen;
  const uint32_t postfix_mask = (1u << npostfix) - 1;
  const uint8_t* lmap = cmap_l;
  uint32_t lmode = modes[0];
  const uint8_t* dmap = cmap_d;
  while (pos < end) {
    if (br.overrun()) return kCorrupt;
    if (I.left == 0) switch_block(br, I);
    I.left--;
    const uint32_t c = decode(br, cmd[I.type]);
    const uint32_t cell = c >> 6;
    const uint32_t ic = kCellIns[cell] + ((c >> 3) & 7), cc = kCellCopy[cell] + (c & 7);
    const uint32_t ilen = kInsBase[ic] + br.read(kInsExtra[ic]);
    const uint32_t clen = kCopyBase[cc] + br.read(kCopyExtra[cc]);
    if (ilen > end - pos) return kCorrupt;
    uint32_t p1 = pos > 0 ? dst[pos - 1] : 0, p2 = pos > 1 ? dst[pos - 2] : 0;
    for (uint32_t k = 0; k < ilen; k++) {
      if (L.left == 0) {
        switch_block(br, L);
        lmap = cmap_l + 64 * L.type;
        lmode = modes[L.type];
      }
      L.left--;
      const uint32_t tree = lmap[literal_context(lmode, p1, p2)];
      if (tree >= ntrees_l) return kCorrupt;
      const uint32_t b = decode(br, lit[tree]);
      dst[pos++] = static_cast<uint8_t>(b);
      p2 = p1;
      p1 = b;
    }
    if (br.overrun()) return kCorrupt;
    if (pos == end) break;
    uint32_t distance, dcode = 0;
    if (cell < 2) {
      distance = s.dist[0];
    } else {
      if (D.left == 0) {
        switch_block(br, D);
        dmap = cmap_d + 4 * D.type;
      }
      D.left--;
      const uint32_t tree = dmap[clen > 4 ? 3 : clen - 2];
      if (tree >= ntrees_d) return kCorrupt;
      dcode = decode(br, dis[tree]);
      if (dcode < 16) {
        static constexpr uint8_t kSlot[16] = {0, 1, 2, 3, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1};
        static constexpr int8_t kDelta[16] = {0, 0, 0, 0, -1, 1, -2, 2, -3, 3, -1, 1, -2, 2, -3, 3};
        const int64_t d = static_cast<int64_t>(s.dist[kSlot[dcode]]) + kDelta[dcode];
        if (d <= 0) return kCorrupt;
        distance = static_cast<uint32_t>(d);
      } else if (dcode < 16 + ndirect) {
        distance = dcode - 15;
      } else {
        const uint32_t x = dcode - ndirect - 16;
        const uint32_t nbits = 1 + (x >> (npostfix + 1));
        const uint32_t offset = ((2 + ((x >> npostfix) & 1)) << nbits) - 4;
        distance = ((offset + br.read(nbits)) << npostfix) + (x & postfix_mask) + ndirect + 1;
      }
    }
    const uint32_t max_distance = pos < s.max_backward ? pos : s.max_backward;
    if (distance > max_distance) {
      if (clen < 4 || clen > 24) return kCorrupt;
      const uint32_t word_id = distance - max_distance - 1, nb = kNdBits[clen];
      const uint32_t tid = word_id >> nb;
      if (tid >= 121) return kCorrupt;
      // only a module whose embedded dictionary is damaged gets here; the page then reads brotli another way
      if (!dictionary()) return paris::kBadArgument;
      uint8_t word[40];
      const uint32_t n = dictionary_word(clen, word_id & ((1u << nb) - 1), tid, word);
      if (n > end - pos) return kCorrupt;
      for (uint32_t k = 0; k < n; k++) dst[pos + k] = word[k];
      pos += n;
    } else {
      if (dcode != 0) {
        s.dist[3] = s.dist[2];
        s.dist[2] = s.dist[1];
        s.dist[1] = s.dist[0];
        s.dist[0] = distance;
      }
      if (clen > end - pos) return kCorrupt;
      copy_match(dst + pos, distance, clen, s.cap - pos);
      pos += clen;
    }
  }
  s.pos = pos;
  return kOk;
}

}  // namespace

// Decodes a brotli stream into dst[0, cap); res[0] is the bytes written. A stream that would write past cap, or that
// ends before its last meta-block does, is kCorrupt.
PARIS_EXPORT("brotli_decompress")
int32_t brotli_decompress(const uint8_t* src, uint32_t n, uint8_t* dst, uint32_t cap, uint32_t* res) {
  res[0] = 0;
  if (g_doffset[24] == 0)
    for (uint32_t l = 4; l < 24; l++) g_doffset[l + 1] = g_doffset[l] + l * (1u << kNdBits[l]);
  Stream s{};
  s.br = Bits{src, n, 0, 0, 0};
  s.dst = dst;
  s.cap = cap;
  s.dist[0] = 4;
  s.dist[1] = 11;
  s.dist[2] = 15;
  s.dist[3] = 16;
  Bits& br = s.br;
  // WBITS (section 9.1)
  uint32_t wbits = 16;
  if (br.read(1)) {
    const uint32_t a = br.read(3);
    if (a) {
      wbits = 17 + a;
    } else {
      const uint32_t b = br.read(3);
      if (b == 1) return kCorrupt;
      wbits = b ? 8 + b : 17;
    }
  }
  s.max_backward = (1u << wbits) - 16;
  for (;;) {
    if (br.overrun()) return kCorrupt;
    const uint32_t last = br.read(1);
    if (last && br.read(1)) break;
    const uint32_t nibbles_code = br.read(2);
    if (nibbles_code == 3) {
      if (br.read(1)) return kCorrupt;
      const uint32_t skip_bytes = br.read(2);
      uint32_t skip = 0;
      for (uint32_t i = 0; i < skip_bytes; i++) {
        const uint32_t b = br.read(8);
        if (i + 1 == skip_bytes && skip_bytes > 1 && b == 0) return kCorrupt;
        skip |= b << (8 * i);
      }
      if (skip_bytes) skip++;
      if (!br.align() || br.overrun()) return kCorrupt;
      const uint32_t at = br.byte_pos();
      if (skip > n - at) return kCorrupt;
      br.restart(at + skip);
      if (last) break;
      continue;
    }
    const uint32_t nibbles = 4 + nibbles_code;
    uint32_t mlen = 0;
    for (uint32_t i = 0; i < nibbles; i++) {
      const uint32_t nib = br.read(4);
      if (i + 1 == nibbles && nibbles > 4 && nib == 0) return kCorrupt;
      mlen |= nib << (4 * i);
    }
    mlen++;
    if (mlen > cap - s.pos) return kCorrupt;
    if (!last && br.read(1)) {
      if (!br.align() || br.overrun()) return kCorrupt;
      const uint32_t at = br.byte_pos();
      if (mlen > n - at) return kCorrupt;
      __builtin_memcpy(dst + s.pos, src + at, mlen);
      s.pos += mlen;
      br.restart(at + mlen);
      continue;
    }
    const int32_t st = compressed_metablock(s, mlen);
    if (st != kOk) return st;
    if (last) break;
  }
  // the bits that fill the last byte must be zero (section 9.2), as the reference decoder also insists
  if (!br.align() || br.overrun()) return kCorrupt;
  res[0] = s.pos;
  return kOk;
}
