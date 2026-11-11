// SPDX-License-Identifier: Apache-2.0
/// \file
/// Order without strings. Field order is part of the ABI; paris-parquet's `src/page/infrastructure/kernels/order.js`
/// mirrors it.
///
/// Within one call (a row group's sort columns), every key compares as a fixed-width integer: a dictionary's entries
/// are sorted once into ranks, so a row's text is its entry's rank; a number is its double (or, exactly, its integer).
/// Text without a dictionary compares by its first word (below: its first seven bytes and whether it goes on) and
/// reads further only when those tie. Values of different calls are compared by bytes, and only by JS, when it merges
/// the winners of several row groups.
///
/// A row's words: each key's value as 64-bit words whose unsigned order, word by word, is the key's order, the same in
/// every call. A number is one word (its double's bits made to sort as unsigned integers; with kExact, the integer with
/// its sign bit turned, for a value that fits 64 bits short of their two ends, which are NULL's words: a call holding
/// another declines). A text is a word per seven bytes: the bytes, then a byte saying how many of its bytes are left
/// from there, up to eight, plus one, so a text that ends within a word sorts below one that goes on. NULL is 0 or all
/// ones as the key puts NULLs, in place of the first word; a descending key's value words are turned round. Within one
/// call order_sort and order_select stand for a text by its rank among the call's texts instead, which is one word;
/// across calls only these words compare.
///
/// order_top, order_sort and order_select take a Top; order_count takes a Count.
#pragma once

#include <stdint.h>

namespace paris::order {

/// How a key sorts, in the order the result is wanted (a descending key has both flags as the caller wants them).
/// kNanHigh is PostgreSQL's float order, as the SQL executor's comparator has it: NaN is a number above every other,
/// not a NULL. kExact orders an integer or a decimal (unscaled, at the call's one scale) by its value, as the SQL
/// executor's comparator does, where without it an integer is its double, as the builder's comparator has it.
constexpr uint32_t kDesc = 1;
constexpr uint32_t kNullsFirst = 2;
constexpr uint32_t kNanHigh = 4;
constexpr uint32_t kExact = 8;

/// One ORDER BY key. `column` is an aggregate.h Column over the call's rows, staged as the aggregation kernels stage
/// one (text: views or dictionary codes over views, kDomText; numbers: i32, i64, f32 or f64 with no transform, kDomInt
/// or kDomFloat; with kExact, i32, i64 or i128 of kDomInt or kDomDec). A bound is a Column of one row holding this
/// key's value in the bound's row (0: the call has no such bound). NaN sorts as NULL does, as the builder's comparator
/// has it, unless the key says kNanHigh.
struct Key {
  uint32_t column;
  uint32_t flags;
  uint32_t upper;  ///< the row every kept row must come before
  uint32_t lower;  ///< the row every kept row must come after
};
static_assert(sizeof(Key) == 16, "Key is part of the ABI: order.js mirrors it");

/// One call of order_top: the best `k` rows of those in `sel` (or of every row) that lie strictly between the bounds,
/// in order. Rows that tie on every key keep the order they come in, or the reverse order with `reverse` (a pass that
/// walks the order backwards). A row's position is its number, or n - 1 - its number with `reverse`; a row that ties a
/// bound on every key is inside it only when its position is below `upper_tie` (the upper bound) or at or above
/// `lower_tie` (the lower bound): where the bound's own row sits relative to this call's rows.
///
/// order_sort takes the same Top with no bounds and `reverse` 0: every row of those in `sel` (or of every row) in
/// order, the first `k` of them in `out`. It is what a whole ORDER BY wants, where a heap of k rows would hold most of
/// them.
///
/// order_select takes the same Top as order_sort, with `out` holding `k` places in the order (each below the rows
/// ranked): it writes over each place the row order_sort would put there. It finds the row by counting, not by sorting
/// (radix selection): a percentile wants one or two rows of the order, not all of them.
struct Top {
  uint32_t n;          ///< rows the columns hold
  uint32_t sel;        ///< u32 row numbers to rank, ascending; 0 = every row
  uint32_t sel_n;
  uint32_t nkeys;
  uint32_t keys;       ///< Key[nkeys]
  uint32_t k;          ///< how many rows to keep at most
  uint32_t upper_tie;
  uint32_t lower_tie;
  uint32_t reverse;
  uint32_t out;        ///< u32[k]: the kept rows, best first
  uint32_t r_count;    ///< out: how many were kept
  uint32_t r_inside;   ///< out: rows between the bounds
  uint32_t r_detail;
  uint32_t pad[3];
};
static_assert(sizeof(Top) == 64, "Top is part of the ABI: order.js mirrors it");

/// One key of order_count: the column as in Key, and the words of the value the rows counted must begin with.
struct Pin {
  uint32_t column;
  uint32_t flags;
  uint32_t words;   ///< u64[]: the words fixed (and, for the last key, the partly fixed word after them)
  uint32_t nwords;  ///< how many words are fixed whole
};
static_assert(sizeof(Pin) == 16, "Pin is part of the ABI: order.js mirrors it");

/// One call of order_count, a counting pass of radix selection over one call's rows (a row group's): the rows of those
/// in `sel` (or of every row) whose words begin with the pins' (every key but the last fixed whole, the last's first
/// `nwords` words whole and the top `bits` bits of its next word, words[nwords]). It counts them, and writes how the
/// next 16 bits of that next word fall (`hist`) with the least and the greatest next word in each of those buckets
/// (`bounds`), or writes the rows to `gather`.
struct Count {
  uint32_t n;
  uint32_t sel;
  uint32_t sel_n;
  uint32_t nkeys;
  uint32_t keys;        ///< Pin[nkeys]
  uint32_t bits;        ///< 0 to 63
  uint32_t hist;        ///< u32[65536]: the counts; 0 = none
  uint32_t bounds;      ///< u64[2 * 65536]: each bucket's least next word, then each one's greatest (with hist)
  uint32_t gather;      ///< u32[gather_cap]: the rows, ascending; 0 = none
  uint32_t gather_cap;
  uint32_t r_count;     ///< out: rows that begin with the pins
  uint32_t r_detail;
  uint32_t pad[4];
};
static_assert(sizeof(Count) == 64, "Count is part of the ABI: order.js mirrors it");

}  // namespace paris::order
