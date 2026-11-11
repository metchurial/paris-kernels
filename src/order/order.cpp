// SPDX-License-Identifier: Apache-2.0
// Ranking rows by ORDER BY keys (order.h): the best k of a row group's rows, with the bounds a top-N or a stretch of a
// sorted scroll puts on them (order_top), or every row of a call in order (order_sort).
//
// The oracle is paris-parquet's builder comparator (buildComparator in `src/page/application/engine/builder/query.js`):
// text by code point (for valid UTF-8, the order of its bytes), numbers by their double, NULL and NaN together at the
// end the key's flags name, and rows that tie on every key in the order they come. With kNanHigh and kExact it is the
// SQL executor's (rxComparator in `src/page/application/engine/executor/exec.js`), where NaN is a number above every
// other and integers and decimals compare by value.
//
// order_top compares a row first by its first key's first word (below) against the worst row kept and the bounds, so
// most rows are settled by one integer. order_sort turns each key into one 64-bit word per row whose order is the key's
// (a double's bits made to sort as unsigned integers, an exact integer with its sign bit turned, text its rank among
// the call's texts, NULL below or above every value), and sorts the rows by those words a byte at a time, least
// significant first. That sort is stable, so sorting by the last key first and the first key last gives the order of
// all the keys, with rows that tie on every key in the order they came.
#include "order.h"

#include "../aggregate/aggregate.h"
#include "../arena/arena.h"
#include "../status/status.h"
#include "../text/text.h"

namespace {

using paris::agg::Column;
using paris::order::Key;
using paris::order::Top;

constexpr uint32_t kDetailNone = 0, kDetailArgument = 1, kDetailArena = 2, kDetailText = 3;

template <typename T>
inline T* ptr(uint32_t at) {
  return reinterpret_cast<T*>(static_cast<uintptr_t>(at));
}
inline bool bit_of(const uint8_t* bits, uint32_t i) { return (bits[i >> 3] >> (i & 7)) & 1; }
inline uint32_t load32(const uint8_t* p) {
  uint32_t v;
  __builtin_memcpy(&v, p, 4);
  return v;
}
inline uint64_t load64(const uint8_t* p) {
  uint64_t v;
  __builtin_memcpy(&v, p, 8);
  return v;
}
inline double loadf(const uint8_t* p) {
  double v;
  __builtin_memcpy(&v, p, 8);
  return v;
}

// The first four bytes of a text, as an integer whose order is theirs (a shorter text is padded with zeros, so a
// tie on it is settled by the bytes).
inline uint32_t head_of(const uint8_t* s, uint32_t n) {
  uint32_t h = 0;
  for (uint32_t i = 0; i < 4; i++) h = (h << 8) | (i < n ? s[i] : 0);
  return h;
}

// Text, read from a column's views or its dictionary's.
struct Text {
  const uint8_t* s;
  uint32_t n;
  uint32_t head;
};

inline Text view_text(const uint8_t* views, uint32_t bytes, uint32_t bytes_lo, uint32_t j) {
  const uint8_t* v = views + 16 * j;
  const uint32_t n = load32(v);
  const uint8_t* s = n <= 12 ? v + 4 : ptr<uint8_t>(bytes + (load32(v + 8) - bytes_lo));
  return {s, n, head_of(v + 4, n)};
}

inline int cmp_text(const Text& a, const Text& b) {
  if (a.head != b.head) return a.head < b.head ? -1 : 1;
  return paris::text::cmp_codepoint(a.s, a.n, b.s, b.n);
}

// Text JS holds as its bytes' own characters (TextDecoder drops a leading byte order mark and replaces invalid
// sequences): anything else is JS's to order.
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

// Value r of a numeric column as the double the builder compares (numeric(v): an int64 rounds as Number(v) does).
inline double number_at(const Column& c, uint32_t r) {
  switch (c.store) {
    case paris::agg::kStI32: return static_cast<double>(ptr<int32_t>(c.values)[r]);
    case paris::agg::kStI64: return static_cast<double>(static_cast<int64_t>(load64(ptr<uint8_t>(c.values) + 8 * r)));
    case paris::agg::kStF32: return static_cast<double>(ptr<float>(c.values)[r]);
    default: return loadf(ptr<uint8_t>(c.values) + 8 * r);
  }
}

inline bool numeric_store(uint32_t store) {
  return store == paris::agg::kStI32 || store == paris::agg::kStI64 || store == paris::agg::kStF32 || store == paris::agg::kStF64;
}

// Value r of an exact key's column (kExact: an integer, or a decimal's unscaled integer) as an int64, and whether it is
// one a word stands for: it fits 64 bits and is neither end of their range (those words are NULL's).
inline int64_t exact_at(const Column& c, uint32_t r, bool* fits) {
  if (c.store == paris::agg::kStI32) return ptr<int32_t>(c.values)[r];
  const uint8_t* at = ptr<uint8_t>(c.values) + (c.store == paris::agg::kStI128 ? 16 : 8) * r;
  const int64_t v = static_cast<int64_t>(load64(at));
  if (c.store == paris::agg::kStI128 && load64(at + 8) != static_cast<uint64_t>(v >> 63)) *fits = false;
  if (v == INT64_MIN || v == INT64_MAX) *fits = false;
  return v;
}
inline int64_t exact_at(const Column& c, uint32_t r) {
  bool fits = true;
  return exact_at(c, r, &fits);
}
// An int64 as a word whose unsigned order is its order.
inline uint64_t exact_word(int64_t v) { return static_cast<uint64_t>(v) ^ (1ull << 63); }

// One key as a call compares it: for dictionary text, each entry's rank and where the bounds fall among the ranks.
struct Ord {
  const Column* c;
  bool text, codes, desc, nulls_first, nan_high, exact;
  uint32_t* rank;  // per dictionary entry; for text without one, per row (order_sort ranks the rows' texts)
  // a bound's value: null, a number (an exact key's as its integer), or text (for codes: the first rank at or above it,
  // and whether that rank equals it)
  struct Bound {
    bool on, null;
    double x;
    int64_t v;
    Text t;
    uint32_t rank;
    bool equal;
  } upper, lower;
};

// Sorts n (word, row) pairs by word, keeping the order of equal words: a byte at a time from the lowest, each pass
// counting then placing, and a byte every word shares skipped. The pairs end in *w and *r, the other two arrays used as
// scratch.
void radix_sort(uint64_t** w, uint32_t** r, uint64_t** w2, uint32_t** r2, uint32_t n, uint32_t* count) {
  __builtin_memset(count, 0, 8 * 256 * sizeof(uint32_t));
  const uint64_t* in = *w;
  for (uint32_t i = 0; i < n; i++) {
    const uint64_t x = in[i];
    for (uint32_t b = 0; b < 8; b++) count[256 * b + ((x >> (8 * b)) & 255)]++;
  }
  for (uint32_t b = 0; b < 8; b++) {
    uint32_t* c = count + 256 * b;
    if (!n || c[((*w)[0] >> (8 * b)) & 255] == n) continue;
    uint32_t at = 0;
    for (uint32_t d = 0; d < 256; d++) {
      const uint32_t k = c[d];
      c[d] = at;
      at += k;
    }
    const uint64_t* sw = *w;
    const uint32_t* sr = *r;
    uint64_t* dw = *w2;
    uint32_t* dr = *r2;
    for (uint32_t i = 0; i < n; i++) {
      const uint32_t j = c[(sw[i] >> (8 * b)) & 255]++;
      dw[j] = sw[i];
      dr[j] = sr[i];
    }
    uint64_t* tw = *w;
    *w = *w2;
    *w2 = tw;
    uint32_t* tr = *r;
    *r = *r2;
    *r2 = tr;
  }
}

// Sorts n indexes into t by their texts' bytes: a merge sort, the result in a or in scratch (the pointer returned).
uint32_t* sort_by_text(const Text* t, uint32_t* a, uint32_t* scratch, uint32_t n) {
  for (uint32_t w = 1; w < n; w *= 2) {
    for (uint32_t lo = 0; lo < n; lo += 2 * w) {
      const uint32_t mid = lo + w < n ? lo + w : n, hi = lo + 2 * w < n ? lo + 2 * w : n;
      uint32_t i = lo, j = mid, o = lo;
      while (i < mid && j < hi) scratch[o++] = cmp_text(t[a[j]], t[a[i]]) < 0 ? a[j++] : a[i++];
      while (i < mid) scratch[o++] = a[i++];
      while (j < hi) scratch[o++] = a[j++];
    }
    uint32_t* s = a;
    a = scratch;
    scratch = s;
  }
  return a;
}

// A text's first eight bytes as a word whose order is theirs (a shorter text padded with zeros).
inline uint64_t prefix_word(const Text& t) {
  uint64_t w = 0;
  for (uint32_t i = 0; i < 8; i++) w = (w << 8) | (i < t.n ? t.s[i] : 0);
  return w;
}

// Sorts d texts into dense ranks: equal texts share one. The texts are sorted by their first eight bytes as words (the
// radix sort rows are sorted with), then each run sharing those by the rest of their bytes; scratch from the arena.
bool rank_texts(const Text* t, uint32_t d, uint32_t* rank) {
  if (!d) return true;
  uint64_t* w = paris::arena::alloc_array<uint64_t>(d);
  uint64_t* w2 = paris::arena::alloc_array<uint64_t>(d);
  uint32_t* a = paris::arena::alloc_array<uint32_t>(d);
  uint32_t* b = paris::arena::alloc_array<uint32_t>(d);
  uint32_t* count = paris::arena::alloc_array<uint32_t>(8 * 256);
  if (!w || !w2 || !a || !b || !count) return false;
  for (uint32_t e = 0; e < d; e++) {
    w[e] = prefix_word(t[e]);
    a[e] = e;
  }
  radix_sort(&w, &a, &w2, &b, d, count);
  for (uint32_t i = 0, j; i < d; i = j) {
    for (j = i + 1; j < d && w[j] == w[i];) j++;
    if (j - i < 2) continue;
    const uint32_t* sorted = sort_by_text(t, a + i, b + i, j - i);
    if (sorted != a + i) __builtin_memcpy(a + i, sorted, 4 * (j - i));
  }
  uint32_t r = 0;
  rank[a[0]] = 0;
  for (uint32_t i = 1; i < d; i++) {
    if (w[i] != w[i - 1] || cmp_text(t[a[i - 1]], t[a[i]]) != 0) r++;
    rank[a[i]] = r;
  }
  return true;
}

// A dictionary's entries as ranks.
bool rank_dictionary(const Column& c, uint32_t* rank) {
  const uint32_t d = c.dict_n;
  if (!d) return true;
  Text* t = paris::arena::alloc_array<Text>(d);
  if (!t) return false;
  const uint8_t* views = ptr<uint8_t>(c.dict_values);
  for (uint32_t e = 0; e < d; e++) t[e] = view_text(views, c.dict_bytes, c.dict_bytes_lo, e);
  return rank_texts(t, d, rank);
}

// A column's rows of text as ranks (rows that are NULL get one too, which nothing reads).
bool rank_rows(const Column& c, uint32_t n, uint32_t* rank) {
  Text* t = paris::arena::alloc_array<Text>(n ? n : 1);
  if (!t) return false;
  const uint8_t* views = ptr<uint8_t>(c.values);
  for (uint32_t r = 0; r < n; r++) t[r] = present(c, r) ? view_text(views, c.bytes, c.bytes_lo, r) : Text{views, 0, 0};
  return rank_texts(t, n, rank);
}

// Where a bound's text falls among a dictionary's ranks: the least rank whose entry is at or above it.
void place_bound(const Column& c, const uint32_t* rank, Ord::Bound* b) {
  uint32_t at = 0xffffffffu;
  bool equal = false;
  const uint8_t* views = ptr<uint8_t>(c.dict_values);
  for (uint32_t e = 0; e < c.dict_n; e++) {
    const int s = cmp_text(view_text(views, c.dict_bytes, c.dict_bytes_lo, e), b->t);
    if (s < 0) continue;
    if (rank[e] < at || (rank[e] == at && s == 0)) {
      at = rank[e];
      equal = s == 0;
    }
  }
  b->rank = at;
  b->equal = equal;
}

int32_t read_bound(const Ord& o, uint32_t col, Ord::Bound* b) {
  b->on = col != 0;
  if (!b->on) return paris::kOk;
  const Column& c = *ptr<Column>(col);
  b->null = !present(c, 0);
  if (b->null) return paris::kOk;
  if (o.text) {
    if (c.store != paris::agg::kStView) return paris::kBadArgument;
    b->t = view_text(ptr<uint8_t>(c.values), c.bytes, c.bytes_lo, 0);
    if (!text_exact(b->t.s, b->t.n)) return paris::kDecline;
    if (o.codes) place_bound(*o.c, o.rank, b);
    return paris::kOk;
  }
  if (o.exact) {
    if (c.store != paris::agg::kStI32 && c.store != paris::agg::kStI64 && c.store != paris::agg::kStI128) return paris::kBadArgument;
    bool fits = true;
    b->v = exact_at(c, 0, &fits);
    return fits ? paris::kOk : paris::kDecline;
  }
  if (!numeric_store(c.store)) return paris::kBadArgument;
  b->x = number_at(c, 0);
  b->null = b->x != b->x && !o.nan_high;
  return paris::kOk;
}

// NULL against a value or NULL, in the key's order (the comparator's nullAt).
inline int nulls(bool an, bool bn, bool first) {
  if (an && bn) return 0;
  return an == first ? -1 : 1;
}

// Two numbers, NaN (where it is not a NULL) above every other and equal to itself.
inline int cmp_number(double x, double y) {
  if (x < y) return -1;
  if (x > y) return 1;
  return (x != x) - (y != y);
}

// Row a against row b of the call, on one key.
inline int cmp_rows(const Ord& o, uint32_t a, uint32_t b) {
  const Column& c = *o.c;
  int s;
  if (o.text) {
    const bool an = !present(c, a), bn = !present(c, b);
    if (an || bn) return nulls(an, bn, o.nulls_first);
    if (o.codes) {
      const uint32_t x = o.rank[code_at(c, a)], y = o.rank[code_at(c, b)];
      s = x < y ? -1 : x > y ? 1 : 0;
    } else {
      const uint8_t* views = ptr<uint8_t>(c.values);
      s = cmp_text(view_text(views, c.bytes, c.bytes_lo, a), view_text(views, c.bytes, c.bytes_lo, b));
    }
  } else if (o.exact) {
    const bool an = !present(c, a), bn = !present(c, b);
    if (an || bn) return nulls(an, bn, o.nulls_first);
    const int64_t x = exact_at(c, a), y = exact_at(c, b);
    s = x < y ? -1 : x > y ? 1 : 0;
  } else {
    const double x = number_at(c, a), y = number_at(c, b);
    const bool an = !present(c, a) || (x != x && !o.nan_high), bn = !present(c, b) || (y != y && !o.nan_high);
    if (an || bn) return nulls(an, bn, o.nulls_first);
    s = cmp_number(x, y);
  }
  return o.desc ? -s : s;
}

// Row a of the call against a bound, on one key.
inline int cmp_bound(const Ord& o, uint32_t a, const Ord::Bound& b) {
  const Column& c = *o.c;
  int s;
  if (o.text) {
    const bool an = !present(c, a);
    if (an || b.null) return nulls(an, b.null, o.nulls_first);
    if (o.codes) {
      const uint32_t x = o.rank[code_at(c, a)];
      s = x < b.rank ? -1 : x == b.rank && b.equal ? 0 : 1;
    } else {
      s = cmp_text(view_text(ptr<uint8_t>(c.values), c.bytes, c.bytes_lo, a), b.t);
    }
  } else if (o.exact) {
    const bool an = !present(c, a);
    if (an || b.null) return nulls(an, b.null, o.nulls_first);
    const int64_t x = exact_at(c, a);
    s = x < b.v ? -1 : x > b.v ? 1 : 0;
  } else {
    const double x = number_at(c, a);
    const bool an = !present(c, a) || (x != x && !o.nan_high);
    if (an || b.null) return nulls(an, b.null, o.nulls_first);
    s = cmp_number(x, b.x);
  }
  return o.desc ? -s : s;
}

// A double as a 64-bit word whose unsigned order is the number's: its bits with the sign bit set, or a negative
// double's bits all turned round. -0 is written as 0 and every NaN as one NaN, as the comparators hold them equal.
inline uint64_t double_word(double x) {
  if (x != x) x = __builtin_nan("");
  if (x == 0) x = 0;
  uint64_t b;
  __builtin_memcpy(&b, &x, 8);
  return b >> 63 ? ~b : b | (1ull << 63);
}

// Row r's value under one key as a 64-bit word whose unsigned order is the key's order: a number's double_word (an
// exact key's exact_word), text its rank plus one, each turned round for a descending key; NULL (and NaN where it
// sorts as NULL) is 0 or all ones, where the key puts NULLs, which no value's word is.
inline uint64_t word_of(const Ord& o, uint32_t r) {
  const Column& c = *o.c;
  const uint64_t null_word = o.nulls_first ? 0 : ~0ull;
  uint64_t v;
  if (o.text) {
    if (!present(c, r)) return null_word;
    v = 1ull + (o.codes ? o.rank[code_at(c, r)] : o.rank[r]);
  } else if (o.exact) {
    if (!present(c, r)) return null_word;
    v = exact_word(exact_at(c, r));
  } else {
    const double x = number_at(c, r);
    if (!present(c, r) || (x != x && !o.nan_high)) return null_word;
    v = double_word(x);
  }
  return o.desc ? ~v : v;
}

struct Ranker {
  Ord* ord;
  uint32_t nkeys;
  uint32_t last;  // with `reverse`, n - 1: a row's position is last - its number; else 0, and it is its number
  bool reverse;

  uint32_t pos(uint32_t r) const { return reverse ? last - r : r; }
  // a before b: by the keys, then by their positions
  bool before(uint32_t a, uint32_t b) const {
    for (uint32_t k = 0; k < nkeys; k++) {
      const int s = cmp_rows(ord[k], a, b);
      if (s) return s < 0;
    }
    return pos(a) < pos(b);
  }
  // r before the upper bound, and after the lower one
  bool below_upper(uint32_t r, const Top* tp) const {
    int s = 0;
    for (uint32_t k = 0; k < nkeys && !s; k++) s = cmp_bound(ord[k], r, ord[k].upper);
    return s < 0 || (s == 0 && pos(r) < tp->upper_tie);
  }
  bool above_lower(uint32_t r, const Top* tp) const {
    int s = 0;
    for (uint32_t k = 0; k < nkeys && !s; k++) s = cmp_bound(ord[k], r, ord[k].lower);
    return s > 0 || (s == 0 && pos(r) >= tp->lower_tie);
  }
};

// A max-heap of row numbers by `before`: the root is the worst row kept.
void sift_down(const Ranker& rk, uint32_t* h, uint32_t n, uint32_t i) {
  for (;;) {
    const uint32_t l = 2 * i + 1, r = l + 1;
    uint32_t m = i;
    if (l < n && rk.before(h[m], h[l])) m = l;
    if (r < n && rk.before(h[m], h[r])) m = r;
    if (m == i) return;
    const uint32_t s = h[i];
    h[i] = h[m];
    h[m] = s;
    i = m;
  }
}
void sift_up(const Ranker& rk, uint32_t* h, uint32_t i) {
  while (i > 0) {
    const uint32_t p = (i - 1) / 2;
    if (!rk.before(h[p], h[i])) return;
    const uint32_t s = h[i];
    h[i] = h[p];
    h[p] = s;
    i = p;
  }
}

// One key's column and flags: what it is, checked, and for dictionary text (with `ranks`) its entries' ranks.
int32_t prepare_key(Ord& o, uint32_t column, uint32_t flags, bool ranks) {
  o.c = ptr<Column>(column);
  const Column& c = *o.c;
  o.desc = flags & paris::order::kDesc;
  o.nulls_first = flags & paris::order::kNullsFirst;
  o.nan_high = flags & paris::order::kNanHigh;
  o.text = c.domain == paris::agg::kDomText;
  o.codes = o.text && c.store == paris::agg::kStCodes;
  o.exact = (flags & paris::order::kExact) && (c.domain == paris::agg::kDomInt || c.domain == paris::agg::kDomDec);
  o.rank = nullptr;
  o.upper.on = o.lower.on = false;
  if (o.text) {
    if (c.store != paris::agg::kStView && !(o.codes && c.dict_store == paris::agg::kStView)) return paris::kBadArgument;
  } else if (o.exact) {
    if ((c.store != paris::agg::kStI32 && c.store != paris::agg::kStI64 && c.store != paris::agg::kStI128) ||
        c.transform != paris::agg::kTrNone) {
      return paris::kBadArgument;
    }
  } else if (!(c.domain == paris::agg::kDomInt || c.domain == paris::agg::kDomFloat) || !numeric_store(c.store) ||
             c.transform != paris::agg::kTrNone) {
    return paris::kBadArgument;
  }
  if (o.codes) {
    // every entry is checked once: a row is its entry's rank (or words), which stand for the entry's bytes
    const uint8_t* views = ptr<uint8_t>(c.dict_values);
    for (uint32_t e = 0; e < c.dict_n; e++) {
      const Text t = view_text(views, c.dict_bytes, c.dict_bytes_lo, e);
      if (!text_exact(t.s, t.n)) return paris::kDecline;
    }
    if (ranks) {
      o.rank = paris::arena::alloc_array<uint32_t>(c.dict_n ? c.dict_n : 1);
      if (!o.rank || !rank_dictionary(c, o.rank)) return paris::kNoMemory;
    }
  }
  return paris::kOk;
}

int32_t prepare(Top* tp, Ord* ord) {
  const Key* keys = ptr<Key>(tp->keys);
  const bool upper = keys[0].upper != 0, lower = keys[0].lower != 0;
  for (uint32_t k = 0; k < tp->nkeys; k++) {
    const Key& key = keys[k];
    Ord& o = ord[k];
    if ((key.upper != 0) != upper || (key.lower != 0) != lower) return paris::kBadArgument;
    int32_t s = prepare_key(o, key.column, key.flags, true);
    if (s == paris::kOk) s = read_bound(o, key.upper, &o.upper);
    if (s == paris::kOk) s = read_bound(o, key.lower, &o.lower);
    if (s != paris::kOk) return s;
  }
  return paris::kOk;
}

// Checks the rows a call reads before any is compared: row numbers within the call, codes within their dictionary
// (kBadArgument), exact numbers a word stands for and text JS reads as its bytes (kDecline; codes were checked per
// entry), for the keys from `from`
// on (order_top checks its first key's text as it ranks). A view's bytes lie in the range the staging copied, which it
// took from the views themselves.
int32_t check_rows(uint32_t n, uint32_t sel_at, uint32_t sel_n, const Ord* ord, uint32_t nkeys, uint32_t from = 0) {
  const uint32_t total = sel_at ? sel_n : n;
  const uint32_t* sel = sel_at ? ptr<uint32_t>(sel_at) : nullptr;
  if (sel) {
    for (uint32_t i = 0; i < total; i++) {
      if (sel[i] >= n) return paris::kBadArgument;
    }
  }
  for (uint32_t k = from; k < nkeys; k++) {
    const Ord& o = ord[k];
    if (o.exact) {
      for (uint32_t i = 0; i < total; i++) {
        const uint32_t r = sel ? sel[i] : i;
        bool fits = true;
        if (present(*o.c, r)) exact_at(*o.c, r, &fits);
        if (!fits) return paris::kDecline;
      }
      continue;
    }
    if (!o.text) continue;
    const Column& c = *o.c;
    const uint8_t* views = ptr<uint8_t>(c.values);
    for (uint32_t i = 0; i < total; i++) {
      const uint32_t r = sel ? sel[i] : i;
      if (!present(c, r)) continue;
      if (o.codes) {
        if (code_at(c, r) >= c.dict_n) return paris::kBadArgument;
        continue;
      }
      const Text t = view_text(views, c.bytes, c.bytes_lo, r);
      if (!text_exact(t.s, t.n)) return paris::kDecline;
    }
  }
  return paris::kOk;
}
int32_t check_rows(const Top* tp, const Ord* ord, uint32_t from = 0) { return check_rows(tp->n, tp->sel, tp->sel_n, ord, tp->nkeys, from); }

inline uint32_t detail_of(int32_t status) {
  return status == paris::kDecline ? kDetailText : status == paris::kNoMemory ? kDetailArena : kDetailArgument;
}

// Word j of a text (order.h): its bytes 7j to 7j + 6, zeros past its end, then how many bytes are left from 7j, up to
// eight, plus one. The first word is read as one load: a view holds at least eight bytes from where its text starts
// (twelve inline, and a text kept out of line is longer than twelve).
inline uint64_t text_word(const Text& t, uint32_t j) {
  if (j == 0) {
    uint64_t w = __builtin_bswap64(load64(t.s));
    if (t.n < 7) w = t.n ? w & (~0ull << (64 - 8 * t.n)) : 0;
    return (w & ~0xffull) | (1 + (t.n < 8 ? t.n : 8));
  }
  const uint32_t at = 7 * j;
  uint64_t w = 0;
  for (uint32_t i = 0; i < 7; i++) w = (w << 8) | (at + i < t.n ? t.s[at + i] : 0);
  const uint32_t left = t.n > at ? t.n - at : 0;
  return (w << 8) | (1 + (left < 8 ? left : 8));
}

// Word j of row r under one key, the same in every call (order.h): a number's word_of, a text's text_word.
inline uint64_t row_word(const Ord& o, uint32_t r, uint32_t j) {
  if (!o.text) return j == 0 ? word_of(o, r) : 0;
  const Column& c = *o.c;
  if (!present(c, r)) return o.nulls_first ? 0 : ~0ull;
  const Text t = o.codes ? view_text(ptr<uint8_t>(c.dict_values), c.dict_bytes, c.dict_bytes_lo, code_at(c, r))
                         : view_text(ptr<uint8_t>(c.values), c.bytes, c.bytes_lo, r);
  const uint64_t v = text_word(t, j);
  return o.desc ? ~v : v;
}

// A bound's first word under one key, as row_word gives a row's.
inline uint64_t bound_word(const Ord& o, const Ord::Bound& b) {
  if (b.null) return o.nulls_first ? 0 : ~0ull;
  const uint64_t v = o.text ? text_word(b.t, 0) : o.exact ? exact_word(b.v) : double_word(b.x);
  return o.desc ? ~v : v;
}

inline int cmp_word(uint64_t a, uint64_t b) { return a < b ? -1 : a > b ? 1 : 0; }

// Whether a word agrees with a pinned one on its top `bits` bits (all 64 when bits is 64).
inline bool agrees(uint64_t w, uint64_t pin, uint32_t bits) {
  return bits >= 64 ? w == pin : bits == 0 || ((w ^ pin) >> (64 - bits)) == 0;
}

}  // namespace

// The best tp->k rows of a call between its bounds, best first, in tp->out.
PARIS_EXPORT("order_top") int32_t order_top(Top* tp) {
  tp->r_count = 0;
  tp->r_inside = 0;
  tp->r_detail = kDetailNone;
  if (!tp->nkeys || tp->nkeys > 16 || (tp->sel && tp->sel_n > tp->n)) {
    tp->r_detail = kDetailArgument;
    return paris::kBadArgument;
  }
  paris::arena::Scope scope;
  Ord ord[16];
  int32_t status = prepare(tp, ord);
  // the first key's text, unless it has a dictionary, is checked as the ranking reads it (below)
  const bool quick = status == paris::kOk && !ord[0].codes;
  if (status == paris::kOk) status = check_rows(tp, ord, quick && ord[0].text ? 1 : 0);
  if (status != paris::kOk) {
    tp->r_detail = detail_of(status);
    return status;
  }
  const Ranker rk{ord, tp->nkeys, tp->n ? tp->n - 1 : 0, tp->reverse != 0};
  uint32_t* heap = ptr<uint32_t>(tp->out);
  const uint32_t total = tp->sel ? tp->sel_n : tp->n;
  const uint32_t* sel = tp->sel ? ptr<uint32_t>(tp->sel) : nullptr;
  // A row is compared first by its first key's first word (row_word), against the worst row kept and the bounds: where
  // the words differ they settle it, and only a tie compares the rows key by key. Most rows of a top-N lose to the
  // worst kept by that one word. A dictionary's rank is one integer already: a key with codes compares as before.
  const Ord& o0 = ord[0];
  const bool view_text0 = quick && o0.text;
  bool exact = true;
  const uint64_t upper_w = quick && o0.upper.on ? bound_word(o0, o0.upper) : 0;
  const uint64_t lower_w = quick && o0.lower.on ? bound_word(o0, o0.lower) : 0;
  uint64_t worst_w = 0;
  uint32_t kept = 0, inside = 0;
  for (uint32_t i = 0; i < total; i++) {
    const uint32_t r = sel ? sel[i] : i;
    uint64_t w = 0;
    if (view_text0 && present(*o0.c, r)) {
      const Text t = view_text(ptr<uint8_t>(o0.c->values), o0.c->bytes, o0.c->bytes_lo, r);
      exact &= text_exact(t.s, t.n);
      w = o0.desc ? ~text_word(t, 0) : text_word(t, 0);
    } else if (quick) {
      w = row_word(o0, r, 0);
    }
    if (o0.upper.on) {
      const int s = quick ? cmp_word(w, upper_w) : 0;
      if (s > 0 || (s == 0 && !rk.below_upper(r, tp))) continue;
    }
    if (o0.lower.on) {
      const int s = quick ? cmp_word(w, lower_w) : 0;
      if (s < 0 || (s == 0 && !rk.above_lower(r, tp))) continue;
    }
    inside++;
    if (kept < tp->k) {
      heap[kept] = r;
      sift_up(rk, heap, kept++);
    } else {
      const int s = quick ? cmp_word(w, worst_w) : 0;
      if (!tp->k || s > 0 || (s == 0 && !rk.before(r, heap[0]))) continue;
      heap[0] = r;
      sift_down(rk, heap, kept, 0);
    }
    if (quick && kept == tp->k) worst_w = row_word(o0, heap[0], 0);
  }
  // the heap, sorted in place: the worst goes to the end each time
  for (uint32_t n = kept; n > 1; n--) {
    const uint32_t s = heap[0];
    heap[0] = heap[n - 1];
    heap[n - 1] = s;
    sift_down(rk, heap, n - 1, 0);
  }
  if (!exact) {
    tp->r_detail = kDetailText;
    return paris::kDecline;
  }
  tp->r_count = kept;
  tp->r_inside = inside;
  return paris::kOk;
}

namespace {

// What order_sort and order_select share: the keys of a call with no bounds, checked, and text without a dictionary
// ranked among the call's rows, so that every key is one word per row (word_of).
int32_t prepare_words(Top* tp, Ord* ord) {
  int32_t status = prepare(tp, ord);
  if (status == paris::kOk && (ord[0].upper.on || ord[0].lower.on)) status = paris::kBadArgument;
  if (status == paris::kOk) status = check_rows(tp, ord);
  for (uint32_t k = 0; k < tp->nkeys && status == paris::kOk; k++) {
    Ord& o = ord[k];
    if (o.text && !o.codes) {
      o.rank = paris::arena::alloc_array<uint32_t>(tp->n ? tp->n : 1);
      if (!o.rank || !rank_rows(*o.c, tp->n, o.rank)) status = paris::kNoMemory;
    }
  }
  return status;
}

// Rows at or below this many are ordered by comparing them, not counted further.
constexpr uint32_t kFewRows = 64;

// Which of 65,536 buckets, counted in `count`, holds the pair at place *rel of the pairs counted; *rel becomes its
// place within the bucket.
uint32_t bucket_of(const uint32_t* count, uint32_t* rel) {
  uint32_t b = 0;
  while (*rel >= count[b]) *rel -= count[b++];
  return b;
}

// Of n (word, row) pairs, keeps those whose 16 bits at `shift` are b, in the order they are, in wo and ro from the
// start (which may be w and r themselves); how many.
uint32_t keep_bucket(const uint64_t* w, const uint32_t* r, uint32_t n, uint32_t shift, uint32_t b, uint64_t* wo, uint32_t* ro) {
  uint32_t m = 0;
  for (uint32_t i = 0; i < n; i++) {
    if (((w[i] >> shift) & 0xffff) != b) continue;
    wo[m] = w[i];
    ro[m++] = r[i];
  }
  return m;
}

}  // namespace

// Every row of a call in order, the first tp->k of them in tp->out: the keys from the last to the first, each turned
// into words and the rows sorted by them, which leaves them in the order of all the keys.
PARIS_EXPORT("order_sort") int32_t order_sort(Top* tp) {
  tp->r_count = 0;
  tp->r_inside = 0;
  tp->r_detail = kDetailNone;
  const uint32_t total = tp->sel ? tp->sel_n : tp->n;
  if (!tp->nkeys || tp->nkeys > 16 || (tp->sel && tp->sel_n > tp->n) || tp->reverse || tp->k > total) {
    tp->r_detail = kDetailArgument;
    return paris::kBadArgument;
  }
  paris::arena::Scope scope;
  Ord ord[16];
  int32_t status = prepare_words(tp, ord);
  uint32_t* rows = nullptr;
  uint32_t* rows2 = nullptr;
  uint64_t* words = nullptr;
  uint64_t* words2 = nullptr;
  uint32_t* count = nullptr;
  if (status == paris::kOk) {
    const uint32_t m = total ? total : 1;
    rows = paris::arena::alloc_array<uint32_t>(m);
    rows2 = paris::arena::alloc_array<uint32_t>(m);
    words = paris::arena::alloc_array<uint64_t>(m);
    words2 = paris::arena::alloc_array<uint64_t>(m);
    count = paris::arena::alloc_array<uint32_t>(8 * 256);
    if (!rows || !rows2 || !words || !words2 || !count) status = paris::kNoMemory;
  }
  if (status != paris::kOk) {
    tp->r_detail = detail_of(status);
    return status;
  }
  const uint32_t* sel = tp->sel ? ptr<uint32_t>(tp->sel) : nullptr;
  for (uint32_t i = 0; i < total; i++) rows[i] = sel ? sel[i] : i;
  for (uint32_t k = tp->nkeys; k-- > 0;) {
    for (uint32_t i = 0; i < total; i++) words[i] = word_of(ord[k], rows[i]);
    radix_sort(&words, &rows, &words2, &rows2, total, count);
  }
  __builtin_memcpy(ptr<uint32_t>(tp->out), rows, 4 * tp->k);
  tp->r_count = tp->k;
  tp->r_inside = total;
  return paris::kOk;
}

// The row at each of tp->k places of the order, written over the place in tp->out: radix selection. The rows are
// counted by the top 16 bits of the first key's word, only the bucket that holds the place is kept, and the next 16
// bits of those rows are counted, and so on through the words of every key, until a few rows are left (then they are
// compared) or the rest tie on every key (then they are in the order they came).
PARIS_EXPORT("order_select") int32_t order_select(Top* tp) {
  tp->r_count = 0;
  tp->r_inside = 0;
  tp->r_detail = kDetailNone;
  const uint32_t total = tp->sel ? tp->sel_n : tp->n;
  uint32_t* places = ptr<uint32_t>(tp->out);
  bool bad = !tp->nkeys || tp->nkeys > 16 || (tp->sel && tp->sel_n > tp->n) || tp->reverse;
  for (uint32_t t = 0; t < tp->k && !bad; t++) bad = places[t] >= total;
  if (bad) {
    tp->r_detail = kDetailArgument;
    return paris::kBadArgument;
  }
  paris::arena::Scope scope;
  Ord ord[16];
  int32_t status = prepare_words(tp, ord);
  const uint32_t m = total ? total : 1;
  uint32_t* rows = nullptr;
  uint64_t* words = nullptr;
  uint32_t* cand = nullptr;
  uint64_t* cand_w = nullptr;
  uint32_t* first = nullptr;
  uint32_t* count = nullptr;
  if (status == paris::kOk) {
    rows = paris::arena::alloc_array<uint32_t>(m);
    words = paris::arena::alloc_array<uint64_t>(m);
    cand = paris::arena::alloc_array<uint32_t>(m);
    cand_w = paris::arena::alloc_array<uint64_t>(m);
    first = paris::arena::alloc_array<uint32_t>(65536);
    count = paris::arena::alloc_array<uint32_t>(65536);
    if (!rows || !words || !cand || !cand_w || !first || !count) status = paris::kNoMemory;
  }
  if (status != paris::kOk) {
    tp->r_detail = detail_of(status);
    return status;
  }
  const uint32_t* sel = tp->sel ? ptr<uint32_t>(tp->sel) : nullptr;
  for (uint32_t i = 0; i < total; i++) {
    rows[i] = sel ? sel[i] : i;
    words[i] = word_of(ord[0], rows[i]);
  }
  // the first count is every place's
  __builtin_memset(first, 0, 65536 * sizeof(uint32_t));
  for (uint32_t i = 0; i < total; i++) first[words[i] >> 48]++;
  const Ranker rk{ord, tp->nkeys, 0, false};
  for (uint32_t t = 0; t < tp->k; t++) {
    uint32_t rel = places[t], c = total, key = 0, shift = 48;
    if (total > kFewRows) {
      c = keep_bucket(words, rows, total, 48, bucket_of(first, &rel), cand_w, cand);
    } else {
      __builtin_memcpy(cand, rows, 4 * total);
      __builtin_memcpy(cand_w, words, 8 * total);
      shift = 64;
    }
    while (c > kFewRows) {
      if (shift == 0) {
        // the rows left tie on this key: the next key's words
        if (++key == tp->nkeys) break;
        for (uint32_t i = 0; i < c; i++) cand_w[i] = word_of(ord[key], cand[i]);
        shift = 64;
      }
      shift -= 16;
      __builtin_memset(count, 0, 65536 * sizeof(uint32_t));
      for (uint32_t i = 0; i < c; i++) count[(cand_w[i] >> shift) & 0xffff]++;
      c = keep_bucket(cand_w, cand, c, shift, bucket_of(count, &rel), cand_w, cand);
    }
    if (c <= kFewRows) {
      // a few rows: in order by every key, then as they came
      for (uint32_t i = 1; i < c; i++) {
        const uint32_t x = cand[i];
        uint32_t j = i;
        for (; j > 0 && rk.before(x, cand[j - 1]); j--) cand[j] = cand[j - 1];
        cand[j] = x;
      }
    }
    places[t] = cand[rel];
  }
  tp->r_count = tp->k;
  tp->r_inside = total;
  return paris::kOk;
}

// A counting pass of radix selection over one call's rows (order.h Count): the rows that begin with the pins' words,
// counted, and their next word's next 16 bits counted (with each bucket's least and greatest word) or the rows
// gathered.
PARIS_EXPORT("order_count") int32_t order_count(paris::order::Count* cp) {
  cp->r_count = 0;
  cp->r_detail = kDetailNone;
  if (!cp->nkeys || cp->nkeys > 16 || (cp->sel && cp->sel_n > cp->n) || cp->bits > 63 || (cp->gather && !cp->gather_cap) ||
      (cp->hist != 0) != (cp->bounds != 0)) {
    cp->r_detail = kDetailArgument;
    return paris::kBadArgument;
  }
  paris::arena::Scope scope;
  const paris::order::Pin* pins = ptr<paris::order::Pin>(cp->keys);
  const uint32_t last = cp->nkeys - 1, bits = cp->bits;
  Ord ord[16];
  int32_t status = paris::kOk;
  for (uint32_t k = 0; k < cp->nkeys && status == paris::kOk; k++) status = prepare_key(ord[k], pins[k].column, pins[k].flags, false);
  if (status == paris::kOk) status = check_rows(cp->n, cp->sel, cp->sel_n, ord, cp->nkeys);
  // a dictionary's entries are pinned once: whether each begins with the pins' words, and the last key's next word
  uint8_t* entry_ok[16] = {};
  uint64_t* entry_word = nullptr;
  for (uint32_t k = 0; k < cp->nkeys && status == paris::kOk; k++) {
    const Ord& o = ord[k];
    if (!o.codes) continue;
    const Column& c = *o.c;
    const uint32_t d = c.dict_n ? c.dict_n : 1, nw = pins[k].nwords;
    const uint64_t* pin = ptr<uint64_t>(pins[k].words);
    entry_ok[k] = paris::arena::alloc_array<uint8_t>(d);
    if (k == last) entry_word = paris::arena::alloc_array<uint64_t>(d);
    if (!entry_ok[k] || (k == last && !entry_word)) {
      status = paris::kNoMemory;
      break;
    }
    const uint8_t* views = ptr<uint8_t>(c.dict_values);
    for (uint32_t e = 0; e < c.dict_n; e++) {
      const Text t = view_text(views, c.dict_bytes, c.dict_bytes_lo, e);
      bool ok = true;
      for (uint32_t j = 0; j < nw && ok; j++) ok = (o.desc ? ~text_word(t, j) : text_word(t, j)) == pin[j];
      const uint64_t next = o.desc ? ~text_word(t, nw) : text_word(t, nw);
      if (k == last) {
        ok = ok && agrees(next, pin[nw], bits);
        entry_word[e] = next;
      }
      entry_ok[k][e] = ok;
    }
  }
  if (status != paris::kOk) {
    cp->r_detail = detail_of(status);
    return status;
  }
  uint32_t* hist = cp->hist ? ptr<uint32_t>(cp->hist) : nullptr;
  uint64_t* least = cp->bounds ? ptr<uint64_t>(cp->bounds) : nullptr;
  uint64_t* most = least ? least + 65536 : nullptr;
  uint32_t* gather = cp->gather ? ptr<uint32_t>(cp->gather) : nullptr;
  if (hist) {
    __builtin_memset(hist, 0, 65536 * sizeof(uint32_t));
    __builtin_memset(least, 0xff, 65536 * sizeof(uint64_t));
    __builtin_memset(most, 0, 65536 * sizeof(uint64_t));
  }
  const uint32_t total = cp->sel ? cp->sel_n : cp->n;
  const uint32_t* sel = cp->sel ? ptr<uint32_t>(cp->sel) : nullptr;
  const uint32_t last_nw = pins[last].nwords;
  uint32_t found = 0;
  for (uint32_t i = 0; i < total; i++) {
    const uint32_t r = sel ? sel[i] : i;
    bool ok = true;
    for (uint32_t k = 0; k < cp->nkeys && ok; k++) {
      const Ord& o = ord[k];
      if (o.codes && present(*o.c, r)) {
        ok = entry_ok[k][code_at(*o.c, r)];
        continue;
      }
      const uint32_t nw = pins[k].nwords;
      const uint64_t* pin = ptr<uint64_t>(pins[k].words);
      for (uint32_t j = 0; j < nw && ok; j++) ok = row_word(o, r, j) == pin[j];
      if (ok && k == last && bits) ok = agrees(row_word(o, r, nw), pin[nw], bits);
    }
    if (!ok) continue;
    const Ord& o = ord[last];
    const uint64_t w = o.codes && present(*o.c, r) ? entry_word[code_at(*o.c, r)] : row_word(o, r, last_nw);
    if (gather) {
      if (found == cp->gather_cap) {
        cp->r_detail = kDetailArgument;
        return paris::kBadArgument;
      }
      gather[found] = r;
    }
    found++;
    if (hist) {
      const uint32_t b = static_cast<uint32_t>((w << bits) >> 48);
      hist[b]++;
      if (w < least[b]) least[b] = w;
      if (w > most[b]) most[b] = w;
    }
  }
  cp->r_count = found;
  return paris::kOk;
}
