// SPDX-License-Identifier: Apache-2.0
// Grouping and aggregate folds in the arena, and the key-only pass that sketches a file's keys before grouping.
//
// Groups live in an open-addressing hash table split into 1,024 partitions by the top ten bits of the key's hash, the
// same buckets the key-only pass counts and slices are made of, so a slice is a set of partitions and a pass never
// touches the others. A partition grows by doubling into a block from a power-of-two free list, and the block it leaves
// goes back on that list for another partition, so a bump arena that cannot free still does not keep every size a table
// had. Records (key, row count, fold states) sit in pages of 4,096 by group id and never move.
//
// A dictionary-encoded key is looked up once per dictionary entry a call meets, not once per row: the call's rows then
// find their group by code, and a slice is decided per entry too.
//
// The oracle is the JS fold each Op names, in paris-parquet (feedGroups in
// `src/page/application/engine/builder/query.js` for the builder, `src/page/application/engine/expressions/funcs.js`
// for SQL): a fold adds the same doubles in the same order, so what comes out is the same to the last bit.
#include "aggregate.h"

#include "../arena/arena.h"
#include "../codecs/xxhash64.h"
#include "../status/status.h"
#include "../text/text.h"

extern "C" void arena_reset();

namespace {

using namespace paris::agg;
using i128 = __int128;
using u128 = unsigned __int128;

constexpr uint32_t kNone = 0xffffffffu;
// A key looked up and not there, when a pass may not add keys (a join's probe): the row matches nothing.
constexpr uint32_t kMiss = 0xfffffffeu;
constexpr uint32_t kPageShift = 12;
constexpr uint32_t kPageRows = 1u << kPageShift;
constexpr uint32_t kPiece = 2048;
constexpr uint32_t kHeapChunk = 1u << 20;

enum Detail : uint32_t { kDetailNone = 0, kDetailArgument = 1, kDetailArena = 2, kDetailText = 3 };

template <typename T>
inline T* ptr(uint32_t at) {
  return reinterpret_cast<T*>(static_cast<uintptr_t>(at));
}
inline uint32_t addr(const void* p) { return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p)); }
inline bool bit_of(const uint8_t* bits, uint32_t i) { return (bits[i >> 3] >> (i & 7)) & 1; }

inline i128 load128(const uint8_t* p) {
  i128 v;
  __builtin_memcpy(&v, p, 16);
  return v;
}
inline void store128(uint8_t* p, i128 v) { __builtin_memcpy(p, &v, 16); }
inline uint64_t load64(const uint8_t* p) {
  uint64_t v;
  __builtin_memcpy(&v, p, 8);
  return v;
}
inline void store64(uint8_t* p, uint64_t v) { __builtin_memcpy(p, &v, 8); }
inline double loadf(const uint8_t* p) {
  double v;
  __builtin_memcpy(&v, p, 8);
  return v;
}
inline void storef(uint8_t* p, double v) { __builtin_memcpy(p, &v, 8); }
inline uint32_t load32(const uint8_t* p) {
  uint32_t v;
  __builtin_memcpy(&v, p, 4);
  return v;
}
inline void store32(uint8_t* p, uint32_t v) { __builtin_memcpy(p, &v, 4); }

inline uint64_t fbits(double x) {
  uint64_t b;
  __builtin_memcpy(&b, &x, 8);
  return b;
}
inline double bitsf(uint64_t b) {
  double x;
  __builtin_memcpy(&x, &b, 8);
  return x;
}
inline bool is_nan(double x) { return x != x; }

// x * x, exactly, or false when it leaves 128 bits. There is no runtime library to multiply 128-bit numbers, so the
// square of a value that fits 64 bits is made from 32-bit halves.
inline bool square(i128 x, i128* out) {
  if (x < -static_cast<i128>(0x7fffffffffffffffll) || x > static_cast<i128>(0x7fffffffffffffffll)) return false;
  const uint64_t m = static_cast<uint64_t>(x < 0 ? -x : x);
  const uint64_t lo = m & 0xffffffffull, hi = m >> 32;
  const uint64_t ll = lo * lo, lh = lo * hi, hh = hi * hi;
  // m * m = hh * 2^64 + 2 * lh * 2^32 + ll, with m < 2^63 so it stays below 2^126
  const u128 sq = (static_cast<u128>(hh) << 64) + (static_cast<u128>(lh) << 33) + ll;
  *out = static_cast<i128>(sq);
  return true;
}
inline bool is_finite(double x) { return x - x == 0.0; }

// A key's hash is the same in the key-only pass's sketch, in every pass and for a dictionary entry as for the same
// text read without one: a slice is a set of hash buckets, so it has to name the same keys every time it is read.
inline uint64_t fmix(uint64_t k) {
  k ^= k >> 33;
  k *= 0xff51afd7ed558ccdull;
  k ^= k >> 33;
  k *= 0xc4ceb9fe1a85ec53ull;
  k ^= k >> 33;
  return k;
}
constexpr uint64_t kNullHash = 0x6a09e667f3bcc909ull;
inline uint64_t hash_word(uint64_t w) { return fmix(w + 0x9e3779b97f4a7c15ull); }
inline uint64_t hash_wide(i128 v) {
  const u128 u = static_cast<u128>(v);
  return fmix(hash_word(static_cast<uint64_t>(u)) ^ (static_cast<uint64_t>(u >> 64) + 0x243f6a8885a308d3ull));
}
inline uint64_t hash_text(const uint8_t* p, uint32_t n) { return paris::codec::xxhash64(p, n, 0x5bd1e995ull); }
// A tuple of several keys' hashes; one key is its own hash.
inline uint64_t hash_combine(uint64_t h, uint64_t part) { return fmix(h ^ (part + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2))); }
inline uint32_t bucket_of(uint64_t h) { return static_cast<uint32_t>(h >> 54); }

// A double's key: -0 is 0 and every NaN is one NaN, as String(v) and PostgreSQL's float8 equality have them.
inline uint64_t float_key(double x) {
  if (is_nan(x)) return 0x7ff8000000000000ull;
  if (x == 0.0) return 0;
  return fbits(x);
}

const double kPow10[19] = {1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9,
                           1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18};

// Blocks of a power-of-two size, reused through a free list per size: what a table that doubled left behind is
// the next table's (or partition's) room.
struct Blocks {
  uint32_t head[32];
};
inline uint32_t log2_ceil(uint32_t n) { return n <= 1 ? 0 : 32 - __builtin_clz(n - 1); }
uint8_t* block_alloc(Blocks* b, uint32_t bytes) {
  const uint32_t lg = log2_ceil(bytes < 16 ? 16 : bytes);
  if (lg >= 31) return nullptr;
  if (b->head[lg]) {
    uint8_t* p = ptr<uint8_t>(b->head[lg]);
    b->head[lg] = load32(p);
    return p;
  }
  return ptr<uint8_t>(paris::arena::alloc(1u << lg, 16));
}
void block_free(Blocks* b, uint8_t* p, uint32_t bytes) {
  if (!p) return;
  const uint32_t lg = log2_ceil(bytes < 16 ? 16 : bytes);
  store32(p, b->head[lg]);
  b->head[lg] = addr(p);
}

// The instance's blocks: every table, every call's scratch and the inputs JS stages share them. Nothing here is
// given back to the arena (a table that grew during a call must outlive the call), so a call's scratch is a block too.
Blocks g_blocks;

// Scratch for one call, given back to the free lists when the call returns.
class Scratch {
 public:
  Scratch() = default;
  Scratch(const Scratch&) = delete;
  Scratch& operator=(const Scratch&) = delete;
  ~Scratch() {
    for (uint32_t i = 0; i < n_; i++) block_free(&g_blocks, p_[i], bytes_[i]);
  }
  template <typename T>
  T* get(uint32_t count) {
    if (n_ == 64) return nullptr;
    const uint32_t bytes = count * static_cast<uint32_t>(sizeof(T));
    uint8_t* q = block_alloc(&g_blocks, bytes);
    if (!q) return nullptr;
    p_[n_] = q;
    bytes_[n_++] = bytes;
    return reinterpret_cast<T*>(q);
  }

 private:
  uint8_t* p_[64];
  uint32_t bytes_[64];
  uint32_t n_ = 0;
};

struct Part {
  uint32_t slots;  // (u32 tag, u32 id + 1) pairs; 0 = no slots yet
  uint32_t cap;
  uint32_t used;
  uint32_t pad;
};

// A hash table of records. A record is its key (words, then the text's pointer and length when it has text) and a
// payload the owner lays out; records are numbered in the order they were made.
struct Table {
  uint32_t words;
  uint32_t has_text;
  uint32_t key_bytes;
  uint32_t record;
  uint32_t count;
  uint32_t dir_cap;
  uint32_t dir;      // u32 page pointers
  uint32_t heap;     // where the next text bytes go in the current chunk
  uint32_t heap_left;
  uint32_t chunks;   // the last chunk of text: each starts with the previous one's address and its own size
  uint32_t oom;
  Blocks* blocks;
  Part parts[kBuckets];
};

uint8_t* record_at(const Table* t, uint32_t id) {
  return ptr<uint8_t>(ptr<uint32_t>(t->dir)[id >> kPageShift]) + (id & (kPageRows - 1)) * t->record;
}

Table* table_new(Blocks* blocks, uint32_t words, bool has_text, uint32_t payload) {
  Table* t = paris::arena::alloc_array<Table>(1);
  if (!t) return nullptr;
  __builtin_memset(t, 0, sizeof(Table));
  t->words = words;
  t->has_text = has_text ? 1 : 0;
  t->key_bytes = words * 8 + (has_text ? 8 : 0);
  t->record = (t->key_bytes + payload + 7) & ~7u;
  if (t->record == 0) t->record = 8;
  t->blocks = blocks;
  return t;
}

// Empties the table: its slots and text go back to the free lists; its pages stay with it for the records to come
// (they are exactly a page of its records, which no other table could use).
void table_clear(Table* t) {
  for (uint32_t p = 0; p < kBuckets; p++) {
    Part& part = t->parts[p];
    if (part.slots) block_free(t->blocks, ptr<uint8_t>(part.slots), part.cap * 8);
    part.slots = 0;
    part.cap = 0;
    part.used = 0;
  }
  for (uint32_t c = t->chunks; c;) {
    uint8_t* chunk = ptr<uint8_t>(c);
    c = load32(chunk);
    block_free(t->blocks, chunk, load32(chunk + 4));
  }
  t->chunks = 0;
  t->count = 0;
  t->heap = 0;
  t->heap_left = 0;
}

// A chunk for text, on the table's list so clearing the table gives it back.
uint8_t* text_chunk(Table* t, uint32_t bytes) {
  uint8_t* chunk = block_alloc(t->blocks, bytes + 8);
  if (!chunk) return nullptr;
  store32(chunk, t->chunks);
  store32(chunk + 4, bytes + 8);
  t->chunks = addr(chunk);
  return chunk + 8;
}

// Text bytes kept for as long as the table lives (or until it is cleared).
uint8_t* keep_text(Table* t, const uint8_t* s, uint32_t n) {
  if (n == 0) return ptr<uint8_t>(16);
  if (n > kHeapChunk / 4) {
    uint8_t* p = text_chunk(t, n);
    if (p) __builtin_memcpy(p, s, n);
    return p;
  }
  if (t->heap_left < n) {
    uint8_t* chunk = text_chunk(t, kHeapChunk - 8);
    if (!chunk) return nullptr;
    t->heap = addr(chunk);
    t->heap_left = kHeapChunk - 8;
  }
  uint8_t* p = ptr<uint8_t>(t->heap);
  __builtin_memcpy(p, s, n);
  t->heap += n;
  t->heap_left -= n;
  return p;
}

bool part_grow(Table* t, Part& part) {
  const uint32_t cap = part.cap ? part.cap * 2 : 8;
  uint32_t* slots = reinterpret_cast<uint32_t*>(block_alloc(t->blocks, cap * 8));
  if (!slots) return false;
  __builtin_memset(slots, 0, cap * 8);
  const uint32_t mask = cap - 1;
  if (part.slots) {
    const uint32_t* old = ptr<uint32_t>(part.slots);
    for (uint32_t i = 0; i < part.cap; i++) {
      if (!old[2 * i + 1]) continue;
      uint32_t j = old[2 * i] & mask;
      while (slots[2 * j + 1]) j = (j + 1) & mask;
      slots[2 * j] = old[2 * i];
      slots[2 * j + 1] = old[2 * i + 1];
    }
    block_free(t->blocks, ptr<uint8_t>(part.slots), part.cap * 8);
  }
  part.slots = addr(slots);
  part.cap = cap;
  return true;
}

uint8_t* new_record(Table* t) {
  const uint32_t id = t->count;
  const uint32_t page = id >> kPageShift;
  if ((id & (kPageRows - 1)) == 0) {
    if (page >= t->dir_cap) {
      const uint32_t cap = t->dir_cap ? t->dir_cap * 2 : 16;
      uint32_t* dir = reinterpret_cast<uint32_t*>(block_alloc(t->blocks, cap * 4));
      if (!dir) return nullptr;
      __builtin_memset(dir, 0, cap * 4);
      if (t->dir) {
        __builtin_memcpy(dir, ptr<uint32_t>(t->dir), t->dir_cap * 4);
        block_free(t->blocks, ptr<uint8_t>(t->dir), t->dir_cap * 4);
      }
      t->dir = addr(dir);
      t->dir_cap = cap;
    }
    // a page is exactly 4,096 records from the arena (a power-of-two block would round most record sizes up by half)
    if (!ptr<uint32_t>(t->dir)[page]) {
      const uint32_t p = paris::arena::alloc(kPageRows * t->record, 16);
      if (!p) return nullptr;
      ptr<uint32_t>(t->dir)[page] = p;
    }
  }
  uint8_t* rec = record_at(t, id);
  __builtin_memset(rec, 0, t->record);
  return rec;
}

// The record of a key, made when there is none and `insert` allows; kNone when there is none (or no room, which sets
// oom). `part_of` is the partition (the bucket of the hash that slices this table), `h` the hash the slots use.
uint32_t table_find(Table* t, uint32_t part_of, uint32_t h, const uint64_t* words, const uint8_t* s, uint32_t n,
                    bool insert, bool* made) {
  Part& part = t->parts[part_of];
  if (part.cap) {
    const uint32_t* slots = ptr<uint32_t>(part.slots);
    const uint32_t mask = part.cap - 1;
    for (uint32_t j = h & mask;; j = (j + 1) & mask) {
      const uint32_t id1 = slots[2 * j + 1];
      if (!id1) break;
      if (slots[2 * j] != h) continue;
      const uint8_t* rec = record_at(t, id1 - 1);
      bool same = true;
      for (uint32_t w = 0; w < t->words && same; w++) same = load64(rec + 8 * w) == words[w];
      if (same && t->has_text) {
        const uint8_t* at = rec + 8 * t->words;
        same = paris::text::same_bytes(ptr<uint8_t>(load32(at)), load32(at + 4), s, n);
      }
      if (same) return id1 - 1;
    }
  }
  if (!insert) return kNone;
  if ((part.used + 1) * 4 > part.cap * 3 && !part_grow(t, part)) {
    t->oom = 1;
    return kNone;
  }
  uint8_t* rec = new_record(t);
  if (!rec) {
    t->oom = 1;
    return kNone;
  }
  for (uint32_t w = 0; w < t->words; w++) store64(rec + 8 * w, words[w]);
  if (t->has_text) {
    uint8_t* kept = keep_text(t, s, n);
    if (!kept) {
      t->oom = 1;
      return kNone;
    }
    store32(rec + 8 * t->words, addr(kept));
    store32(rec + 8 * t->words + 4, n);
  }
  const uint32_t id = t->count++;
  uint32_t* slots = ptr<uint32_t>(part.slots);
  const uint32_t mask = part.cap - 1;
  uint32_t j = h & mask;
  while (slots[2 * j + 1]) j = (j + 1) & mask;
  slots[2 * j] = h;
  slots[2 * j + 1] = id + 1;
  part.used++;
  if (made) *made = true;
  return id;
}

// The bytes of view j: inline, or out of line in the copied bytes.
inline const uint8_t* view_bytes(const uint8_t* views, uint32_t bytes, uint32_t bytes_lo, uint32_t j, uint32_t* len) {
  const uint8_t* v = views + 16 * j;
  const uint32_t n = load32(v);
  *len = n;
  if (n <= 12) return v + 4;
  return ptr<uint8_t>(bytes + (load32(v + 8) - bytes_lo));
}

// Text JS holds as its bytes' own characters (paris-parquet's `src/page/domain/values/column-batch.js` decodes with
// TextDecoder, which drops a leading byte order mark and replaces invalid sequences): anything else is JS's to fold.
inline bool text_exact(const uint8_t* s, uint32_t n) {
  if (paris::text::all_ascii(s, n)) return true;
  return !paris::text::starts_with_bom(s, n) && paris::text::valid_utf8(s, n);
}

inline uint32_t code_at(const Column& c, uint32_t r) {
  if (c.code_width == 1) return ptr<uint8_t>(c.values)[r];
  if (c.code_width == 2) return ptr<uint16_t>(c.values)[r];
  return ptr<uint32_t>(c.values)[r];
}

inline bool present(const Column& c, uint32_t r) { return !c.validity || bit_of(ptr<uint8_t>(c.validity), r); }

// A stored integer as the double a temporal column's value is (to_doubles in
// `predicates.cpp`, after paris-parquet's `src/page/infrastructure/parquet/types.js`).
inline double transformed(const Column& c, int64_t x) {
  switch (c.transform) {
    case kTrMultiply: return static_cast<double>(x) * c.k;
    case kTrDivide: return static_cast<double>(x) / c.k;
    case kTrNanos: {
      constexpr int64_t kSafe = (int64_t{1} << 53);
      return x > -kSafe && x < kSafe ? static_cast<double>(x) / 1e6 : static_cast<double>(x / 1000) / 1e3;
    }
    default: return static_cast<double>(x);
  }
}

// Value r of a numeric column as a double (the builder's numeric(v), PostgreSQL's float8 of it).
inline double double_at(const Column& c, uint32_t r) {
  switch (c.store) {
    case kStI32: return c.domain == kDomDec ? static_cast<double>(ptr<int32_t>(c.values)[r]) / kPow10[c.scale]
                                            : transformed(c, ptr<int32_t>(c.values)[r]);
    case kStI64: {
      const int64_t x = static_cast<int64_t>(load64(ptr<uint8_t>(c.values) + 8 * r));
      return c.domain == kDomDec ? static_cast<double>(x) / kPow10[c.scale] : transformed(c, x);
    }
    case kStF32: return static_cast<double>(ptr<float>(c.values)[r]);
    case kStF64: return loadf(ptr<uint8_t>(c.values) + 8 * r);
    case kStI128: return static_cast<double>(static_cast<int64_t>(load128(ptr<uint8_t>(c.values) + 16 * r))) / kPow10[c.scale];
    case kStBool: return bit_of(ptr<uint8_t>(c.values), r) ? 1.0 : 0.0;
    default: return 0.0;
  }
}

// Value r of an integer or decimal column, exactly.
inline i128 wide_at(const Column& c, uint32_t r) {
  switch (c.store) {
    case kStI32: return ptr<int32_t>(c.values)[r];
    case kStI64: return static_cast<int64_t>(load64(ptr<uint8_t>(c.values) + 8 * r));
    case kStF64: return static_cast<int64_t>(loadf(ptr<uint8_t>(c.values) + 8 * r));
    case kStF32: return static_cast<int64_t>(ptr<float>(c.values)[r]);
    case kStI128: return load128(ptr<uint8_t>(c.values) + 16 * r);
    case kStBool: return bit_of(ptr<uint8_t>(c.values), r) ? 1 : 0;
    default: return 0;
  }
}

// A value as it is kept, compared and keyed: a number in `wide` (an integer, a decimal's unscaled integer, a
// double's bits, a boolean), or text.
struct Val {
  i128 wide;
  const uint8_t* s;
  uint32_t n;
};

// Value r of any column, for a min, max, distinct or mode fold or a key; false where the text is not exact.
inline bool value_at(const Column& c, uint32_t r, Val* v) {
  if (c.domain == kDomText) {
    if (c.store == kStCodes) {
      const uint32_t e = code_at(c, r);
      v->s = view_bytes(ptr<uint8_t>(c.dict_values), c.dict_bytes, c.dict_bytes_lo, e, &v->n);
    } else {
      v->s = view_bytes(ptr<uint8_t>(c.values), c.bytes, c.bytes_lo, r, &v->n);
    }
    return text_exact(v->s, v->n);
  }
  if (c.domain == kDomFloat) v->wide = static_cast<i128>(fbits(double_at(c, r)));
  else v->wide = wide_at(c, r);
  return true;
}

// The key of a value: its words and its hash.
inline uint64_t value_hash(uint32_t domain, const Val& v) {
  if (domain == kDomText) return hash_text(v.s, v.n);
  if (domain == kDomFloat) return hash_word(float_key(bitsf(static_cast<uint64_t>(v.wide))));
  if (domain == kDomDec) return hash_wide(v.wide);
  return hash_word(static_cast<uint64_t>(static_cast<int64_t>(v.wide)));
}
inline uint32_t value_words(uint32_t domain) { return domain == kDomText ? 0 : domain == kDomDec ? 2 : 1; }
inline void value_key(uint32_t domain, const Val& v, uint64_t* out) {
  if (domain == kDomFloat) out[0] = float_key(bitsf(static_cast<uint64_t>(v.wide)));
  else if (domain == kDomDec) {
    out[0] = static_cast<uint64_t>(static_cast<u128>(v.wide));
    out[1] = static_cast<uint64_t>(static_cast<u128>(v.wide) >> 64);
  } else if (domain != kDomText) out[0] = static_cast<uint64_t>(static_cast<int64_t>(v.wide));
}

// a < b in a fold's order (kFoldTotal: PostgreSQL's; else the builder's lessThan, where NaN is never less).
inline bool value_less(uint32_t domain, bool total, const Val& a, const Val& b) {
  if (domain == kDomText) return paris::text::cmp_codepoint(a.s, a.n, b.s, b.n) < 0;
  if (domain == kDomFloat) {
    const double x = bitsf(static_cast<uint64_t>(a.wide)), y = bitsf(static_cast<uint64_t>(b.wide));
    if (total) {
      if (is_nan(x)) return false;
      if (is_nan(y)) return true;
    }
    return x < y;
  }
  return a.wide < b.wide;
}

// The state of a min, max or mode fold holds a value as {.., u32 len, u32 ptr, .., i128 v}.
inline Val kept_value(const uint8_t* st) {
  Val v;
  v.n = load32(st + 4);
  v.s = ptr<uint8_t>(load32(st + 8));
  v.wide = load128(st + 16);
  return v;
}

struct Agg;
bool keep_value(Agg* a, uint8_t* st, uint32_t domain, const Val& v);

// A grouped aggregate: its keys, its folds, its group table and what a call reports.
struct Agg {
  uint32_t nkeys;
  uint32_t key_domains[16];
  uint32_t nfolds;
  Fold folds[64];
  uint32_t slice_mode;
  const uint16_t* slice_table;
  uint32_t slice_k;
  uint32_t value_only;
  uint32_t rows_at;            // record offset of the group's row count
  uint32_t rep_at[16];         // record offset of a float key's first value as it was (-0 or 0), or 0
  uint32_t key_word_at[16];    // which key word a key starts at
  uint32_t key_words;
  Table* groups;               // keyed by the key words, or by the text of a single text key
  Table* interned[16];         // a text key's text -> id, when the key has several columns
  Table* values[64];           // a distinct or mode fold's (group, value) table
  uint32_t null_group;         // the group of a single key's NULL
  int64_t direct_min;          // a single integer key's direct ids: value - direct_min indexes direct (id + 1; 0 = none)
  uint32_t direct_n;
  uint32_t* direct;
  Table* text_heap;            // text min, max and mode values are kept here
  uint32_t oom;
  uint32_t declined;
  uint32_t join;               // kSpecJoin: a NULL in any key column is in no group
};

bool keep_value(Agg* a, uint8_t* st, uint32_t domain, const Val& v) {
  if (domain == kDomText) {
    uint8_t* kept = keep_text(a->text_heap, v.s, v.n);
    if (!kept) {
      a->oom = 1;
      return false;
    }
    store32(st + 4, v.n);
    store32(st + 8, addr(kept));
  } else store128(st + 16, v.wide);
  return true;
}

uint32_t state_bytes(uint32_t op) {
  switch (op) {
    case kOpNonNull: return 4;
    case kOpSumNeumaier:
    case kOpWelford:
    case kOpYoungs: return 24;
    case kOpSumOrdered: return 16;
    case kOpSumExact: return 32;
    case kOpSumSqExact: return 48;
    case kOpMin:
    case kOpMax:
    case kOpMode: return 32;
    case kOpDistinct: return 4;
    default: return 0;
  }
}

// Per call: what a dictionary entry of a key column came to (its hash, and its group or interned id).
struct EntryMemo {
  uint64_t* hash;
  uint32_t* id;     // kNone until met
  uint8_t* seen;
};

struct Piece {
  uint32_t rows[kPiece];
  uint32_t gid[kPiece];
  uint64_t hash[kPiece];
  uint64_t words[2 * kPiece];
  i128 wide[kPiece];
  uint32_t h32[kPiece];
  uint32_t vs[kPiece];
  uint32_t vn[kPiece];
  uint32_t rec[kPiece];
  uint8_t skip[kPiece];
};

// Loads a slot's cache line of each row's partition before the rows are probed, so the misses of a piece overlap
// instead of coming one after another (group prefetching; wasm has no prefetch instruction, a load is one).
volatile uint32_t g_sink;
inline uint32_t touch(const Table* t, uint32_t part_of, uint32_t h) {
  const Part& part = t->parts[part_of];
  return part.cap ? ptr<uint32_t>(part.slots)[2 * (h & (part.cap - 1))] : 0;
}

// A distinct or mode fold over a piece: every row's value hashed (and its slot touched) first, then each found or
// added in its (group, value) table.
bool fold_values(Agg* a, uint32_t f, const Column& c, Piece* pc, uint32_t len) {
  const Fold& fd = a->folds[f];
  Table* t = a->values[f];
  uint32_t sink = 0;
  for (uint32_t i = 0; i < len; i++) {
    pc->skip[i] = 1;
    const uint32_t g = pc->gid[i], r = pc->rows[i];
    if (g == kNone || !present(c, r)) continue;
    Val v;
    if (!value_at(c, r, &v)) {
      a->declined = 1;
      return false;
    }
    const uint64_t vh = value_hash(fd.domain, v);
    if (a->slice_mode == kSliceValues && a->slice_table[bucket_of(vh)] != a->slice_k) continue;
    pc->skip[i] = 0;
    pc->hash[i] = vh;
    pc->h32[i] = static_cast<uint32_t>(fmix(vh ^ (static_cast<uint64_t>(g) * 0x9e3779b97f4a7c15ull)));
    pc->vs[i] = addr(v.s);
    pc->vn[i] = v.n;
    pc->wide[i] = v.wide;
    sink += touch(t, bucket_of(vh), pc->h32[i]);
  }
  g_sink = sink;
  for (uint32_t i = 0; i < len; i++) {
    if (pc->skip[i]) continue;
    const uint32_t g = pc->gid[i];
    Val v;
    v.s = ptr<uint8_t>(pc->vs[i]);
    v.n = pc->vn[i];
    v.wide = pc->wide[i];
    uint64_t words[3];
    words[0] = g;
    value_key(fd.domain, v, words + 1);
    bool made = false;
    const uint32_t id = table_find(t, bucket_of(pc->hash[i]), pc->h32[i], words, v.s, v.n, true, &made);
    if (id == kNone) {
      a->oom = 1;
      return false;
    }
    uint8_t* st = ptr<uint8_t>(pc->rec[i]) + fd.offset;
    if (fd.op == kOpDistinct) {
      if (made) store32(st, load32(st) + 1);
    } else {
      // {u32 count, pad, i128 the value as it first came} after the key: the first value is what the mode gives
      // (-0 or 0, as the oracle keeps the first)
      uint8_t* e = record_at(t, id) + t->key_bytes;
      if (made && fd.domain != kDomText) store128(e + 16, v.wide);
      store32(e, load32(e) + 1);
    }
  }
  return true;
}

inline void fold_row(Agg* a, uint32_t f, const Column& c, uint8_t* rec, uint32_t r, uint32_t) {
  const Fold& fd = a->folds[f];
  uint8_t* st = rec + fd.offset;
  if (c.store != kStNone && !present(c, r)) return;
  switch (fd.op) {
    case kOpNonNull:
      store32(st, load32(st) + 1);
      return;
    case kOpSumNeumaier: {
      store32(st, load32(st) + 1);
      const double x = double_at(c, r);
      if (is_nan(x)) return;
      store32(st + 4, load32(st + 4) + 1);
      const double s = loadf(st + 8), t = s + x;
      const double fx = x < 0 ? -x : x, fs = s < 0 ? -s : s;
      storef(st + 16, loadf(st + 16) + (fs >= fx ? (s - t) + x : (x - t) + s));
      storef(st + 8, t);
      return;
    }
    case kOpWelford: {
      store32(st, load32(st) + 1);
      const double x = double_at(c, r);
      if (is_nan(x)) return;
      const uint32_t k = load32(st + 4) + 1;
      store32(st + 4, k);
      double mean = loadf(st + 8);
      const double d = x - mean;
      mean += d / static_cast<double>(k);
      storef(st + 8, mean);
      storef(st + 16, loadf(st + 16) + d * (x - mean));
      return;
    }
    case kOpSumOrdered: {
      store32(st, load32(st) + 1);
      const double s = loadf(st + 8), x = double_at(c, r);
      double t = s + x;
      if (fd.flags & kFoldSingle) t = static_cast<double>(static_cast<float>(t));
      if (!is_finite(t) && !is_nan(t) && is_finite(s) && is_finite(x)) store32(st + 4, load32(st + 4) | kStateOverflow);
      storef(st + 8, t);
      return;
    }
    case kOpYoungs: {
      const uint32_t n = load32(st) + 1;
      store32(st, n);
      const double f = double_at(c, r), old = loadf(st + 8);
      const double sx = old + f;
      storef(st + 8, sx);
      double sxx = loadf(st + 16);
      if (n > 1) {
        const double dn = static_cast<double>(n);
        const double tmp = f * dn - sx;
        sxx += (tmp * tmp) / (dn * (dn - 1));
        if ((!is_finite(sx) && !is_nan(sx)) || (!is_finite(sxx) && !is_nan(sxx))) {
          if (is_finite(old) && is_finite(f)) store32(st + 4, load32(st + 4) | kStateOverflow);
          sxx = __builtin_nan("");
        }
      } else if (!is_finite(f)) sxx = __builtin_nan("");
      storef(st + 16, sxx);
      return;
    }
    case kOpSumExact: {
      store32(st, load32(st) + 1);
      i128 s = load128(st + 16);
      if (__builtin_add_overflow(s, wide_at(c, r), &s)) store32(st + 4, load32(st + 4) | kStateOverflow);
      store128(st + 16, s);
      return;
    }
    case kOpSumSqExact: {
      store32(st, load32(st) + 1);
      const i128 x = wide_at(c, r);
      i128 sx = load128(st + 16), sx2 = load128(st + 32), sq;
      bool over = __builtin_add_overflow(sx, x, &sx);
      over |= !square(x, &sq);
      over |= __builtin_add_overflow(sx2, sq, &sx2);
      if (over) store32(st + 4, load32(st + 4) | kStateOverflow);
      store128(st + 16, sx);
      store128(st + 32, sx2);
      return;
    }
    case kOpMin:
    case kOpMax: {
      Val v;
      if (!value_at(c, r, &v)) {
        a->declined = 1;
        return;
      }
      const bool total = fd.flags & kFoldTotal;
      if (load32(st)) {
        const Val best = kept_value(st);
        if (fd.op == kOpMin ? !value_less(fd.domain, total, v, best) : !value_less(fd.domain, total, best, v)) return;
      }
      if (keep_value(a, st, fd.domain, v)) store32(st, 1);
      return;
    }
    default: return;
  }
}

// The groups of a piece's rows under one key that is not text: each row's key and hash first (and its slot touched),
// then the lookups. A key the footer bounds finds its group by its value (Agg.direct) with no hashing at all.
int32_t group_single_number(Agg* a, const Column& c, Piece* pc, uint32_t len) {
  const uint32_t dom = a->key_domains[0];
  const bool groups_sliced = a->slice_mode == kSliceGroups;
  uint32_t sink = 0;
  for (uint32_t i = 0; i < len; i++) {
    const uint32_t r = pc->rows[i];
    pc->skip[i] = 0;
    if (!present(c, r)) {
      pc->skip[i] = a->join ? 1 : 2;  // NULL: no group in a join, else the NULL group
      if (!a->join && groups_sliced && a->slice_table[bucket_of(kNullHash)] != a->slice_k) pc->skip[i] = 1;
      continue;
    }
    Val v;
    value_at(c, r, &v);
    if (a->direct) {
      const uint64_t off = static_cast<uint64_t>(static_cast<int64_t>(v.wide)) - static_cast<uint64_t>(a->direct_min);
      if (off < a->direct_n) {
        if (groups_sliced && a->slice_table[bucket_of(hash_word(static_cast<uint64_t>(static_cast<int64_t>(v.wide))))] != a->slice_k) {
          pc->skip[i] = 1;
          continue;
        }
        // found (or made) in the second loop with the others, so groups are numbered in the order rows meet them
        pc->hash[i] = off;
        pc->wide[i] = v.wide;
        pc->skip[i] = 3;
        continue;
      }
    }
    const uint64_t h = value_hash(dom, v);
    if (groups_sliced && a->slice_table[bucket_of(h)] != a->slice_k) {
      pc->skip[i] = 1;
      continue;
    }
    value_key(dom, v, pc->words + 2 * i);
    pc->hash[i] = h;
    pc->wide[i] = v.wide;
    sink += touch(a->groups, bucket_of(h), static_cast<uint32_t>(h));
  }
  g_sink = sink;
  for (uint32_t i = 0; i < len; i++) {
    const uint8_t k = pc->skip[i];
    if (k == 3) {
      const uint64_t off = pc->hash[i];
      uint32_t id1 = a->direct[off];
      if (!id1 && !a->value_only) {
        uint8_t* rec = new_record(a->groups);
        if (!rec) {
          a->oom = 1;
          return paris::kNoMemory;
        }
        store64(rec, static_cast<uint64_t>(static_cast<int64_t>(pc->wide[i])));
        id1 = ++a->groups->count;
        a->direct[off] = id1;
      }
      pc->gid[i] = id1 ? id1 - 1 : kNone;
      continue;
    }
    if (k == 1) {
      pc->gid[i] = kNone;
      continue;
    }
    if (k == 2) {
      if (a->null_group == kNone && !a->value_only) {
        if (!new_record(a->groups)) {
          a->oom = 1;
          return paris::kNoMemory;
        }
        a->null_group = a->groups->count++;
      }
      pc->gid[i] = a->null_group;
      continue;
    }
    bool made = false;
    const uint64_t h = pc->hash[i];
    const uint32_t id = table_find(a->groups, bucket_of(h), static_cast<uint32_t>(h), pc->words + 2 * i, nullptr, 0, !a->value_only, &made);
    if (id == kNone && a->groups->oom) {
      a->oom = 1;
      return paris::kNoMemory;
    }
    if (made && a->rep_at[0]) store64(record_at(a->groups, id) + a->rep_at[0], static_cast<uint64_t>(pc->wide[i]));
    pc->gid[i] = id;
  }
  return paris::kOk;
}

// Interns text for a multi-column key: the same text is the same id in every row.
// A pass that may not add groups (a join's probe) only looks the text up: text never interned is in no group (kMiss).
uint32_t intern(Agg* a, uint32_t k, uint64_t h, const uint8_t* s, uint32_t n) {
  Table* t = a->interned[k];
  const uint32_t id = table_find(t, bucket_of(h), static_cast<uint32_t>(h), nullptr, s, n, !a->value_only, nullptr);
  if (id != kNone) return id;
  if (a->value_only) return kMiss;
  a->oom = 1;
  return kNone;
}

int32_t feed(Agg* a, Feed* fd) {
  const Column* keys = ptr<Column>(fd->keys);
  const Column* args = ptr<Column>(fd->args);
  const uint32_t total = fd->sel ? fd->sel_n : fd->n;
  const uint32_t* sel = fd->sel ? ptr<uint32_t>(fd->sel) : nullptr;
  Scratch scratch;
  Piece* pc = scratch.get<Piece>(1);
  if (!pc) {
    fd->r_detail = kDetailArena;
    return paris::kNoMemory;
  }
  // per dictionary-encoded key: what each entry met came to
  EntryMemo memo[16];
  for (uint32_t k = 0; k < a->nkeys; k++) {
    memo[k] = {nullptr, nullptr, nullptr};
    if (keys[k].store != kStCodes) continue;
    const uint32_t d = keys[k].dict_n;
    memo[k].hash = scratch.get<uint64_t>(d + 1);
    memo[k].id = scratch.get<uint32_t>(d + 1);
    memo[k].seen = scratch.get<uint8_t>(d + 1);
    if (!memo[k].hash || !memo[k].id || !memo[k].seen) {
      fd->r_detail = kDetailArena;
      return paris::kNoMemory;
    }
    __builtin_memset(memo[k].seen, 0, d + 1);
  }
  const bool single = a->nkeys == 1;
  const bool single_text = single && a->key_domains[0] == kDomText;
  uint32_t folded = 0;
  for (uint32_t from = 0; from < total; from += kPiece) {
    const uint32_t len = total - from < kPiece ? total - from : kPiece;
    for (uint32_t i = 0; i < len; i++) pc->rows[i] = sel ? sel[from + i] : from + i;
    // which group each row is in (kNone: none, in this slice)
    if (single && !single_text) {
      const int32_t status = group_single_number(a, keys[0], pc, len);
      if (status != paris::kOk) {
        fd->r_detail = kDetailArena;
        return status;
      }
    } else for (uint32_t i = 0; i < len; i++) {
      const uint32_t r = pc->rows[i];
      if (a->nkeys == 0) {
        pc->gid[i] = 0;
        continue;
      }
      uint64_t h = 0;
      uint64_t words[24];
      uint64_t raw[16];
      const uint8_t* s = nullptr;
      uint32_t n = 0;
      bool null_single = false;
      uint32_t gid = kNone;
      bool resolved = false;
      bool miss = false;
      if (a->join) {
        bool null_key = false;
        for (uint32_t k = 0; k < a->nkeys; k++) null_key |= !present(keys[k], r);
        if (null_key) {
          pc->gid[i] = kNone;
          continue;
        }
      }
      for (uint32_t k = 0; k < a->nkeys; k++) {
        const Column& c = keys[k];
        const uint32_t dom = a->key_domains[k];
        const uint32_t at = a->key_word_at[k];
        uint64_t hk;
        if (!present(c, r)) {
          hk = kNullHash;
          if (single) null_single = true;
          else {
            words[at] = 0;
            if (dom == kDomDec) words[at + 1] = 0;
            words[a->key_words - 1] |= 0;  // the null mask is set below
          }
        } else if (c.store == kStCodes) {
          const uint32_t e = code_at(c, r);
          if (e >= c.dict_n) {
            fd->r_detail = kDetailArgument;
            return paris::kCorrupt;
          }
          if (!memo[k].seen[e]) {
            uint32_t vn;
            const uint8_t* vs = view_bytes(ptr<uint8_t>(c.dict_values), c.dict_bytes, c.dict_bytes_lo, e, &vn);
            if (!text_exact(vs, vn)) {
              fd->r_detail = kDetailText;
              return paris::kDecline;
            }
            memo[k].hash[e] = hash_text(vs, vn);
            memo[k].id[e] = kNone;
            memo[k].seen[e] = 1;
          }
          hk = memo[k].hash[e];
          if (single_text) {
            // the entry's group, found once per call: a row then finds it by its code
            if (a->slice_mode == kSliceGroups && a->slice_table[bucket_of(hk)] != a->slice_k) {
              gid = kNone;
              resolved = true;
            } else {
              if (memo[k].id[e] == kNone) {
                uint32_t vn;
                const uint8_t* vs = view_bytes(ptr<uint8_t>(c.dict_values), c.dict_bytes, c.dict_bytes_lo, e, &vn);
                memo[k].id[e] = table_find(a->groups, bucket_of(hk), static_cast<uint32_t>(hk), nullptr, vs, vn,
                                           !a->value_only, nullptr);
                if (memo[k].id[e] == kNone && a->groups->oom) {
                  a->oom = 1;
                  fd->r_detail = kDetailArena;
                  return paris::kNoMemory;
                }
              }
              gid = memo[k].id[e];
              resolved = true;
            }
          } else {
            if (memo[k].id[e] == kNone) {
              uint32_t vn;
              const uint8_t* vs = view_bytes(ptr<uint8_t>(c.dict_values), c.dict_bytes, c.dict_bytes_lo, e, &vn);
              memo[k].id[e] = intern(a, k, hk, vs, vn);
              if (memo[k].id[e] == kNone) {
                fd->r_detail = kDetailArena;
                return paris::kNoMemory;
              }
            }
            words[at] = memo[k].id[e];
            miss |= memo[k].id[e] == kMiss;
          }
        } else if (dom == kDomText) {
          const uint8_t* vs;
          uint32_t vn;
          vs = view_bytes(ptr<uint8_t>(c.values), c.bytes, c.bytes_lo, r, &vn);
          if (!text_exact(vs, vn)) {
            fd->r_detail = kDetailText;
            return paris::kDecline;
          }
          hk = hash_text(vs, vn);
          if (single) {
            s = vs;
            n = vn;
          } else {
            if (a->slice_mode == kSliceGroups) {
              // interning waits for the slice test below; the text is kept by its place for now
              words[at] = 0;
              raw[k] = addr(vs) | (static_cast<uint64_t>(vn) << 32);
            } else {
              const uint32_t id = intern(a, k, hk, vs, vn);
              if (id == kNone) {
                fd->r_detail = kDetailArena;
                return paris::kNoMemory;
              }
              words[at] = id;
              miss |= id == kMiss;
            }
          }
        } else {
          Val v;
          value_at(c, r, &v);
          hk = value_hash(dom, v);
          value_key(dom, v, words + at);
          if (dom == kDomFloat) raw[k] = static_cast<uint64_t>(v.wide);
        }
        h = single ? hk : hash_combine(h, hk);
      }
      if (resolved) {
        pc->gid[i] = gid;
        continue;
      }
      if (miss || (a->slice_mode == kSliceGroups && a->slice_table[bucket_of(h)] != a->slice_k)) {
        pc->gid[i] = kNone;
        continue;
      }
      if (single && null_single) {
        if (a->null_group == kNone && !a->value_only) {
          uint8_t* rec = new_record(a->groups);
          if (!rec) {
            a->oom = 1;
            fd->r_detail = kDetailArena;
            return paris::kNoMemory;
          }
          a->null_group = a->groups->count++;
        }
        pc->gid[i] = a->null_group;
        continue;
      }
      if (!single) {
        // the null mask, and the interning a slice test held back
        uint64_t mask = 0;
        for (uint32_t k = 0; k < a->nkeys; k++) {
          if (!present(keys[k], r)) mask |= 1ull << k;
          else if (a->key_domains[k] == kDomText && keys[k].store != kStCodes && a->slice_mode == kSliceGroups) {
            const uint8_t* vs = ptr<uint8_t>(static_cast<uint32_t>(raw[k]));
            const uint32_t vn = static_cast<uint32_t>(raw[k] >> 32);
            const uint32_t id = intern(a, k, hash_text(vs, vn), vs, vn);
            if (id == kNone) {
              fd->r_detail = kDetailArena;
              return paris::kNoMemory;
            }
            words[a->key_word_at[k]] = id;
            miss |= id == kMiss;
          }
        }
        words[a->key_words - 1] = mask;
        if (miss) {
          pc->gid[i] = kNone;
          continue;
        }
      }
      bool made = false;
      const uint32_t id = table_find(a->groups, bucket_of(h), static_cast<uint32_t>(h), words, s, n, !a->value_only, &made);
      if (id == kNone && a->groups->oom) {
        a->oom = 1;
        fd->r_detail = kDetailArena;
        return paris::kNoMemory;
      }
      if (made) {
        uint8_t* rec = record_at(a->groups, id);
        for (uint32_t k = 0; k < a->nkeys; k++) {
          if (a->rep_at[k] && present(keys[k], r)) store64(rec + a->rep_at[k], raw[k]);
        }
      }
      pc->gid[i] = id;
    }
    if (fd->gids) __builtin_memcpy(ptr<uint32_t>(fd->gids) + from, pc->gid, len * 4);
    // the folds, one at a time over the piece, each in row order: what a group sees is what it would see in JS
    // (folds do not touch each other's state, so their order between themselves does not matter)
    for (uint32_t i = 0; i < len; i++) {
      const uint32_t g = pc->gid[i];
      if (g == kNone) continue;
      uint8_t* rec = record_at(a->groups, g);
      pc->rec[i] = addr(rec);
      folded++;
      if (!a->value_only) store32(rec + a->rows_at, load32(rec + a->rows_at) + 1);
    }
    for (uint32_t f = 0; f < a->nfolds; f++) {
      const uint32_t op = a->folds[f].op;
      if (op == kOpDistinct || op == kOpMode) fold_values(a, f, args[f], pc, len);
      else if (!a->value_only) {
        for (uint32_t i = 0; i < len; i++) {
          if (pc->gid[i] != kNone) fold_row(a, f, args[f], ptr<uint8_t>(pc->rec[i]), pc->rows[i], pc->gid[i]);
        }
      }
      if (a->oom) {
        fd->r_detail = kDetailArena;
        return paris::kNoMemory;
      }
      if (a->declined) {
        fd->r_detail = kDetailText;
        return paris::kDecline;
      }
    }
  }
  fd->r_rows = folded;
  return paris::kOk;
}

// After a value slice (and before reading the answer): each group's mode becomes the best of what it had and what
// this slice counted, and the slice's (group, value) tables are emptied for the next.
void settle_values(Agg* a) {
  for (uint32_t f = 0; f < a->nfolds; f++) {
    const Fold& fd = a->folds[f];
    Table* t = a->values[f];
    if (!t) continue;
    if (fd.op == kOpMode) {
      const bool total = fd.flags & kFoldTotal;
      for (uint32_t id = 0; id < t->count; id++) {
        const uint8_t* e = record_at(t, id);
        const uint32_t gid = static_cast<uint32_t>(load64(e));
        const uint8_t* pay = e + t->key_bytes;
        Val v;
        if (fd.domain == kDomText) {
          v.s = ptr<uint8_t>(load32(e + 8 * t->words));
          v.n = load32(e + 8 * t->words + 4);
        } else v.wide = load128(pay + 16);
        const uint32_t count = load32(pay);
        uint8_t* st = record_at(a->groups, gid) + fd.offset;
        const uint32_t best = load32(st);
        if (best && (count < best || (count == best && !value_less(fd.domain, total, v, kept_value(st))))) continue;
        if (!keep_value(a, st, fd.domain, v)) return;
        store32(st, count);
      }
    }
    table_clear(t);
  }
}

}  // namespace

// Makes a grouped aggregate from `spec`; 0 when the arena cannot hold it (spec->r_detail says why).
PARIS_EXPORT("agg_create") uint32_t agg_create(Spec* spec) {
  if (spec->nkeys > 15 || spec->nfolds > 64) {
    spec->r_detail = kDetailArgument;
    return 0;
  }
  Agg* a = paris::arena::alloc_array<Agg>(1);
  if (!a) {
    spec->r_detail = kDetailArena;
    return 0;
  }
  __builtin_memset(a, 0, sizeof(Agg));
  a->nkeys = spec->nkeys;
  a->nfolds = spec->nfolds;
  a->slice_mode = spec->slice_mode;
  a->slice_table = spec->slice_table ? ptr<uint16_t>(spec->slice_table) : nullptr;
  a->slice_k = spec->slice_k;
  a->value_only = spec->value_only;
  a->null_group = kNone;
  a->join = spec->flags & kSpecJoin;
  if (a->slice_mode != kSliceNone && !a->slice_table) {
    spec->r_detail = kDetailArgument;
    return 0;
  }
  // the record: the key, then the row count, then a first value per float key, then each fold's state
  const bool single = a->nkeys == 1;
  const bool single_text = single && ptr<uint32_t>(spec->key_domains)[0] == kDomText;
  uint32_t words = 0;
  for (uint32_t k = 0; k < a->nkeys; k++) {
    const uint32_t dom = ptr<uint32_t>(spec->key_domains)[k];
    if (dom > kDomBool) {
      spec->r_detail = kDetailArgument;
      return 0;
    }
    a->key_domains[k] = dom;
    a->key_word_at[k] = words;
    if (!single_text) words += dom == kDomDec ? 2 : 1;
  }
  if (a->nkeys > 1) words++;  // the null mask
  a->key_words = words;
  const uint32_t key_bytes = words * 8 + (single_text ? 8 : 0);
  uint32_t at = key_bytes;
  a->rows_at = at;
  at += 4;
  at = (at + 7) & ~7u;
  for (uint32_t k = 0; k < a->nkeys; k++) {
    if (a->key_domains[k] == kDomFloat) {
      a->rep_at[k] = at;
      at += 8;
    }
  }
  const Fold* folds = ptr<Fold>(spec->folds);
  for (uint32_t f = 0; f < a->nfolds; f++) {
    a->folds[f] = folds[f];
    const uint32_t bytes = state_bytes(folds[f].op);
    if (!bytes || folds[f].domain > kDomBool) {
      spec->r_detail = kDetailArgument;
      return 0;
    }
    if (bytes >= 16) at = (at + 15) & ~15u;
    a->folds[f].offset = at;
    ptr<Fold>(spec->folds)[f].offset = at;
    at += bytes;
  }
  a->groups = table_new(&g_blocks, words, single_text, at - key_bytes);
  a->text_heap = table_new(&g_blocks, 0, false, 0);
  if (!a->groups || !a->text_heap) {
    spec->r_detail = kDetailArena;
    return 0;
  }
  for (uint32_t k = 0; k < a->nkeys && !single; k++) {
    if (a->key_domains[k] != kDomText) continue;
    a->interned[k] = table_new(&g_blocks, 0, true, 0);
    if (!a->interned[k]) {
      spec->r_detail = kDetailArena;
      return 0;
    }
  }
  for (uint32_t f = 0; f < a->nfolds; f++) {
    const uint32_t op = a->folds[f].op;
    if (op != kOpDistinct && op != kOpMode) continue;
    const uint32_t dom = a->folds[f].domain;
    a->values[f] = table_new(&g_blocks, 1 + value_words(dom), dom == kDomText, op == kOpMode ? 32 : 0);
    if (!a->values[f]) {
      spec->r_detail = kDetailArena;
      return 0;
    }
  }
  spec->record_bytes = a->groups->record;
  spec->key_words = words;
  if (spec->direct_n && single && a->key_domains[0] == kDomInt) {
    a->direct_min = static_cast<int64_t>(static_cast<uint64_t>(spec->direct_min_lo) | (static_cast<uint64_t>(spec->direct_min_hi) << 32));
    a->direct_n = spec->direct_n;
    a->direct = paris::arena::alloc_array<uint32_t>(spec->direct_n);
    if (!a->direct) {
      spec->r_detail = kDetailArena;
      return 0;
    }
    __builtin_memset(a->direct, 0, static_cast<uint64_t>(spec->direct_n) * 4);
  }
  if (a->nkeys == 0) {
    // one group, there before any row is: an aggregate over no rows is one row (GROUP BY () in PostgreSQL)
    if (!new_record(a->groups)) {
      spec->r_detail = kDetailArena;
      return 0;
    }
    a->groups->count = 1;
  }
  return addr(a);
}

// Folds a call's rows into the aggregate. kNoMemory: the arena is full (the aggregate is then not to be used further:
// JS slices or refuses); kDecline: a value the kernel cannot take as JS would (JS does the work instead).
PARIS_EXPORT("agg_feed") int32_t agg_feed(uint32_t agg, Feed* fd) {
  Agg* a = ptr<Agg>(agg);
  if (!a || a->oom) {
    fd->r_detail = kDetailArena;
    return paris::kNoMemory;
  }
  return feed(a, fd);
}

// Moves a value-sliced aggregate to slice k; `value_only` for every slice after the first (no new groups, and only
// distinct and mode folds).
PARIS_EXPORT("agg_slice") void agg_slice(uint32_t agg, uint32_t k, uint32_t value_only) {
  Agg* a = ptr<Agg>(agg);
  a->slice_k = k;
  a->value_only = value_only;
}

// Settles a value slice: modes take what this slice counted, and the (group, value) tables start empty.
PARIS_EXPORT("agg_settle") int32_t agg_settle(uint32_t agg) {
  Agg* a = ptr<Agg>(agg);
  settle_values(a);
  return a->oom ? paris::kNoMemory : paris::kOk;
}

// A block of at least `bytes` from the instance's free lists (inputs JS stages for a call, a sketch, what agg_gather
// writes), or 0; agg_unblock gives it back.
PARIS_EXPORT("agg_block") uint32_t agg_block(uint32_t bytes) { return addr(block_alloc(&g_blocks, bytes)); }
PARIS_EXPORT("agg_unblock") void agg_unblock(uint32_t at, uint32_t bytes) { block_free(&g_blocks, ptr<uint8_t>(at), bytes); }

// Empties the instance for the next aggregate (or the next slice of one): the arena and every free list.
PARIS_EXPORT("agg_reset") void agg_reset() {
  __builtin_memset(&g_blocks, 0, sizeof(g_blocks));
  arena_reset();
}

// How many groups there are.
PARIS_EXPORT("agg_groups") uint32_t agg_groups(uint32_t agg) { return ptr<Agg>(agg)->groups->count; }

// Copies `width` bytes at `offset` of records [from, from + n) to out, one after another, for JS to read.
PARIS_EXPORT("agg_gather")
void agg_gather(uint32_t agg, uint32_t offset, uint32_t width, uint32_t from, uint32_t n, uint8_t* out) {
  const Table* t = ptr<Agg>(agg)->groups;
  for (uint32_t i = 0; i < n; i++) __builtin_memcpy(out + i * width, record_at(t, from + i) + offset, width);
}

// The text a multi-column key interned as `id` for key k: its pointer and length into out[0], out[1].
PARIS_EXPORT("agg_interned") void agg_interned(uint32_t agg, uint32_t k, uint32_t id, uint32_t* out) {
  const Table* t = ptr<Agg>(agg)->interned[k];
  const uint8_t* rec = record_at(t, id);
  out[0] = load32(rec);
  out[1] = load32(rec + 4);
}

// Which group a single key's NULL is, or 0xffffffff.
PARIS_EXPORT("agg_null_group") uint32_t agg_null_group(uint32_t agg) { return ptr<Agg>(agg)->null_group; }

namespace {

constexpr uint32_t kIndexMask = 4 * kSketchHeavy - 1;

uint32_t heavy_slot(const Sketch* sk, uint64_t h) {
  uint32_t j = static_cast<uint32_t>(h) & kIndexMask;
  while (sk->index[j] && sk->heavy[sk->index[j] - 1].hash != h) j = (j + 1) & kIndexMask;
  return j;
}

// Takes entry e's hash out of the index, moving later entries of its run back so every search still finds them.
void heavy_unindex(Sketch* sk, uint32_t e) {
  uint32_t j = heavy_slot(sk, sk->heavy[e].hash);
  sk->index[j] = 0;
  for (uint32_t k = (j + 1) & kIndexMask; sk->index[k]; k = (k + 1) & kIndexMask) {
    const uint32_t home = static_cast<uint32_t>(sk->heavy[sk->index[k] - 1].hash) & kIndexMask;
    // the entry at k stays unless the hole at j lies between its home and k (cyclically)
    if (j <= k ? (home <= j || home > k) : (home <= j && home > k)) {
      sk->index[j] = sk->index[k];
      sk->index[k] = 0;
      j = k;
    }
  }
}

void heavy_add(Sketch* sk, uint64_t h) {
  const uint32_t j = heavy_slot(sk, h);
  if (sk->index[j]) {
    sk->heavy[sk->index[j] - 1].count++;
    return;
  }
  if (sk->heavy_n < kSketchHeavy) {
    sk->heavy[sk->heavy_n] = {h, 1, 0};
    sk->index[j] = static_cast<uint16_t>(++sk->heavy_n);
    if (sk->heavy_n == kSketchHeavy) {
      sk->min_count = 0xffffffffu;
      for (uint32_t e = 0; e < kSketchHeavy; e++) {
        if (sk->heavy[e].count < sk->min_count) sk->min_count = sk->heavy[e].count;
      }
    }
    return;
  }
  // SpaceSaving: an entry of the least count gives way, and the newcomer inherits that count as the error it may
  // carry. The search for one resumes where the last stopped, so a stream of distinct keys costs a step or two each.
  uint32_t victim = kNone;
  for (;;) {
    for (uint32_t step = 0; step < kSketchHeavy; step++) {
      const uint32_t e = (sk->cursor + step) & (kSketchHeavy - 1);
      if (sk->heavy[e].count == sk->min_count) {
        victim = e;
        break;
      }
    }
    if (victim != kNone) break;
    uint32_t least = 0xffffffffu;
    for (uint32_t e = 0; e < kSketchHeavy; e++) {
      if (sk->heavy[e].count < least) least = sk->heavy[e].count;
    }
    sk->min_count = least;
  }
  heavy_unindex(sk, victim);
  const uint32_t c = sk->heavy[victim].count;
  sk->heavy[victim] = {h, c + 1, c};
  sk->index[heavy_slot(sk, h)] = static_cast<uint16_t>(victim + 1);
  sk->cursor = (victim + 1) & (kSketchHeavy - 1);
}

}  // namespace

// Adds a call's rows to a sketch: the key hash of every row (the same hash a pass slices by), its bucket's rows and
// key bytes, the bucket's HyperLogLog registers and the heavy keys. Each row's key bytes are its text keys' lengths
// plus 8 per other key. kDecline: text the kernel cannot hash as JS reads it.
PARIS_EXPORT("agg_sketch") int32_t agg_sketch(Sketch* sk, Feed* fd) {
  const Column* keys = ptr<Column>(fd->keys);
  const uint32_t* domains = ptr<uint32_t>(sk->key_domains);
  const uint32_t total = fd->sel ? fd->sel_n : fd->n;
  const uint32_t* sel = fd->sel ? ptr<uint32_t>(fd->sel) : nullptr;
  Scratch scratch;
  uint64_t* dict_hash[16];
  for (uint32_t k = 0; k < sk->nkeys; k++) {
    dict_hash[k] = nullptr;
    if (keys[k].store != kStCodes) continue;
    const uint32_t d = keys[k].dict_n;
    dict_hash[k] = scratch.get<uint64_t>(d + 1);
    if (!dict_hash[k]) {
      fd->r_detail = kDetailArena;
      return paris::kNoMemory;
    }
    // every entry once: what the rows then look up by code
    for (uint32_t e = 0; e < d; e++) {
      uint32_t vn;
      const uint8_t* vs = view_bytes(ptr<uint8_t>(keys[k].dict_values), keys[k].dict_bytes, keys[k].dict_bytes_lo, e, &vn);
      dict_hash[k][e] = text_exact(vs, vn) ? hash_text(vs, vn) : 0;
    }
  }
  const bool single = sk->nkeys == 1;
  for (uint32_t i = 0; i < total; i++) {
    const uint32_t r = sel ? sel[i] : i;
    uint64_t h = 0;
    double width = 0;
    for (uint32_t k = 0; k < sk->nkeys; k++) {
      const Column& c = keys[k];
      const uint32_t dom = domains[k];
      uint64_t hk;
      if (!present(c, r)) {
        hk = kNullHash;
        width += 8;
      } else if (c.store == kStCodes) {
        const uint32_t e = code_at(c, r);
        if (e >= c.dict_n) {
          fd->r_detail = kDetailArgument;
          return paris::kCorrupt;
        }
        uint32_t vn;
        const uint8_t* vs = view_bytes(ptr<uint8_t>(c.dict_values), c.dict_bytes, c.dict_bytes_lo, e, &vn);
        hk = dict_hash[k][e];
        if (!hk && !text_exact(vs, vn)) {
          fd->r_detail = kDetailText;
          return paris::kDecline;
        }
        width += vn;
      } else if (dom == kDomText) {
        uint32_t vn;
        const uint8_t* vs = view_bytes(ptr<uint8_t>(c.values), c.bytes, c.bytes_lo, r, &vn);
        if (!text_exact(vs, vn)) {
          fd->r_detail = kDetailText;
          return paris::kDecline;
        }
        hk = hash_text(vs, vn);
        width += vn;
      } else {
        Val v;
        value_at(c, r, &v);
        hk = value_hash(dom, v);
        width += dom == kDomDec ? 16 : 8;
      }
      h = single ? hk : hash_combine(h, hk);
    }
    const uint32_t b = bucket_of(h);
    sk->rows[b]++;
    sk->bytes[b] += width;
    // the bucket's 64 registers: the next 6 bits pick one, the rank of the 48 below is what it keeps
    const uint32_t reg = (b << 6) | static_cast<uint32_t>((h >> 48) & 63);
    const uint64_t rest = (h << 16) | 0x8000ull;
    const uint8_t rank = static_cast<uint8_t>(__builtin_clzll(rest) + 1);
    if (rank > sk->registers[reg]) sk->registers[reg] = rank;
    heavy_add(sk, h);
  }
  return paris::kOk;
}

namespace paris::agg {

int32_t row_hashes(const Column* keys, const uint32_t* domains, uint32_t nkeys, const uint32_t* rows, uint32_t len,
                   uint64_t* hashes, uint8_t* has_null) {
  Scratch scratch;
  uint64_t* dict_hash[16];
  uint8_t* dict_ok[16];
  for (uint32_t k = 0; k < nkeys; k++) {
    dict_hash[k] = nullptr;
    dict_ok[k] = nullptr;
    if (keys[k].store != kStCodes) continue;
    const uint32_t d = keys[k].dict_n;
    dict_hash[k] = scratch.get<uint64_t>(d + 1);
    dict_ok[k] = scratch.get<uint8_t>(d + 1);
    if (!dict_hash[k] || !dict_ok[k]) return paris::kNoMemory;
    // each entry hashed once, as the grouping does: rows then find theirs by code
    for (uint32_t e = 0; e < d; e++) {
      uint32_t vn;
      const uint8_t* vs = view_bytes(ptr<uint8_t>(keys[k].dict_values), keys[k].dict_bytes, keys[k].dict_bytes_lo, e, &vn);
      dict_ok[k][e] = text_exact(vs, vn) ? 1 : 0;
      dict_hash[k][e] = dict_ok[k][e] ? hash_text(vs, vn) : 0;
    }
  }
  const bool single = nkeys == 1;
  for (uint32_t i = 0; i < len; i++) {
    const uint32_t r = rows ? rows[i] : i;
    uint64_t h = 0;
    uint8_t null_key = 0;
    for (uint32_t k = 0; k < nkeys; k++) {
      const Column& c = keys[k];
      const uint32_t dom = domains[k];
      uint64_t hk;
      if (!present(c, r)) {
        hk = kNullHash;
        null_key = 1;
      } else if (c.store == kStCodes) {
        const uint32_t e = code_at(c, r);
        if (e >= c.dict_n) return paris::kCorrupt;
        if (!dict_ok[k][e]) return paris::kDecline;
        hk = dict_hash[k][e];
      } else if (dom == kDomText) {
        uint32_t vn;
        const uint8_t* vs = view_bytes(ptr<uint8_t>(c.values), c.bytes, c.bytes_lo, r, &vn);
        if (!text_exact(vs, vn)) return paris::kDecline;
        hk = hash_text(vs, vn);
      } else {
        Val v;
        value_at(c, r, &v);
        hk = value_hash(dom, v);
      }
      h = single ? hk : hash_combine(h, hk);
    }
    hashes[i] = h;
    if (has_null) has_null[i] = null_key;
  }
  return paris::kOk;
}

}  // namespace paris::agg
