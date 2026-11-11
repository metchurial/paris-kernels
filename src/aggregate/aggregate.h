// SPDX-License-Identifier: Apache-2.0
/// \file
/// Grouping and aggregate folds in the arena, and the sketch a key-only pass gathers before grouping. Field order is
/// part of the ABI; paris-parquet's `src/page/infrastructure/kernels/aggregate.js` mirrors it.
///
/// A grouped aggregate is one Agg in a kernel instance of its own (JS makes the instance with an arena sized from the
/// memory budget and drops it when the answer is out). Every group is one record in a hash table: its key, its row
/// count and each fold's state, side by side. JS feeds it a row group (or any stretch of rows) at a time, as Column
/// descriptors over the stretch's values copied into the arena, and reads the records back when the work is done.
/// What a fold leaves (a count, an exact sum, Welford's mean and M2) is turned into the SQL value by JS, which knows
/// PostgreSQL's result types; the kernel only folds, exactly as the JS fold it replaces would.
#pragma once

#include <stdint.h>

namespace paris::agg {

/// How a column's values are stored in the call: as the column batch kinds (paris-parquet's
/// `src/page/domain/values/column-batch.js`).
enum Store : uint32_t {
  kStNone = 0,
  kStI32 = 1,
  kStI64 = 2,
  kStF32 = 3,
  kStF64 = 4,
  kStI128 = 5,
  kStBool = 6,   ///< one bit per row
  kStView = 7,   ///< 16-byte views over UTF-8 bytes
  kStCodes = 8,  ///< dictionary codes (u8, u16 or u32), the dictionary beside them
};

/// What the values mean: how they are keyed (equal keys are one group), compared and summed.
enum Domain : uint32_t {
  kDomInt = 0,    ///< an integer, exactly (int32 or int64; a double holding an integer, as int64AsDouble writes one)
  kDomFloat = 1,  ///< a double: -0 and 0 are one key, every NaN is one key (String(v), and PostgreSQL's float8 equality)
  kDomDec = 2,    ///< a decimal's unscaled integer, at the column's one scale
  kDomText = 3,   ///< UTF-8 bytes; text JS would read differently from its bytes (invalid UTF-8, a leading BOM) declines
  kDomBool = 4,
};

/// How a stored integer becomes the double a temporal value is (paris-parquet's
/// `src/page/infrastructure/parquet/types.js`, as predicates.h has it).
enum Transform : uint32_t { kTrNone = 0, kTrMultiply = 1, kTrDivide = 2, kTrNanos = 3 };

/// One column over the call's rows (row 0 is the call's first row). Pointers are byte offsets into linear memory.
struct Column {
  uint32_t store;
  uint32_t domain;
  uint32_t values;         ///< values, views or codes
  uint32_t validity;       ///< a bit per row, 1 = present; 0 when every row is
  uint32_t bytes;          ///< where the views' out-of-line bytes were copied
  uint32_t bytes_lo;       ///< the offset (as the views count it) of bytes[0]
  uint32_t code_width;     ///< kStCodes: 1, 2 or 4 bytes per code
  uint32_t dict_store;     ///< kStCodes: how the dictionary's entries are stored (never kStCodes)
  uint32_t dict_values;
  uint32_t dict_bytes;
  uint32_t dict_bytes_lo;
  uint32_t dict_n;
  uint32_t transform;
  uint32_t scale;          ///< kDomDec: the decimal's scale (for a double of it: unscaled / 10^scale)
  double k;                ///< the transform's factor
};
static_assert(sizeof(Column) == 64, "Column is part of the ABI: aggregate.js mirrors it");

/// What a fold keeps per group. The state's layout is the comment's; JS reads it at Fold.offset in each record.
enum Op : uint32_t {
  kOpNonNull = 0,      ///< {u32 n}: the column's non-null values
  kOpSumNeumaier = 1,  ///< {u32 n, u32 k, f64 sum, f64 c}: the builder's sum of the doubles that are not NaN (addSum)
  kOpWelford = 2,      ///< {u32 n, u32 k, f64 mean, f64 m2}: the builder's variance (feedGroups)
  kOpSumOrdered = 3,   ///< {u32 n, u32 flags, f64 sum}: PostgreSQL's float8pl in row order (float4 when kFoldSingle)
  kOpYoungs = 4,       ///< {u32 n, u32 flags, f64 sx, f64 sxx}: PostgreSQL's float8_accum (Youngs-Cramer)
  kOpSumExact = 5,     ///< {u32 n, u32 flags, u64 pad, i128 sum}: an exact integer or decimal sum
  kOpSumSqExact = 6,   ///< {u32 n, u32 flags, u64 pad, i128 sx, i128 sx2}: exact sums of x and x * x
  kOpMin = 7,          ///< {u32 has, u32 len, u32 ptr, u32 pad, i128 v}: the least value (text: len bytes at ptr)
  kOpMax = 8,          ///< the same, the greatest
  kOpDistinct = 9,     ///< {u32 count}: distinct non-null values, kept in a table of (group, value)
  kOpMode = 10,        ///< {u32 count, u32 len, u32 ptr, u32 pad, i128 v}: the most common value so far (count 0: none)
};

/// Flags of a fold.
constexpr uint32_t kFoldSingle = 1;  ///< kOpSumOrdered: real (float4), each step rounded to a float
constexpr uint32_t kFoldTotal = 2;   ///< min, max, mode: PostgreSQL's float order (NaN above every number, NaN = NaN);
                                     ///< without it IEEE <, and of two values neither is less than, the first stays
                                     ///< (the builder's lessThan)
/// Flags a fold's state reports in its flags word.
constexpr uint32_t kStateOverflow = 1;  ///< an exact sum left 128 bits, or a float sum overflowed: JS redoes the work

/// One fold of a grouped aggregate.
struct Fold {
  uint32_t op;
  uint32_t domain;  ///< of the column it folds (kDomInt for a fold with no column)
  uint32_t flags;
  uint32_t offset;  ///< out: where its state starts in a group record
};
static_assert(sizeof(Fold) == 16, "Fold is part of the ABI");

/// How a pass is sliced, so that memory stays bounded at the cost of reading the input again:
/// a hash's bucket is its top 10 bits, and `slice_table` names each bucket's slice. Slicing groups keeps only the rows
/// whose key hashes into slice `slice_k`; slicing values keeps every group but only the distinct and mode values that
/// hash into it.
constexpr uint32_t kBuckets = 1024;
/// How a pass is sliced: not at all, by groups, or by distinct and mode values.
constexpr uint32_t kSliceNone = 0, kSliceGroups = 1, kSliceValues = 2;

/// A grouped aggregate's keys, folds and slicing, as agg_create takes them.
struct Spec {
  uint32_t nkeys;
  uint32_t key_domains;    ///< u32[nkeys]
  uint32_t nfolds;
  uint32_t folds;          ///< Fold[nfolds]
  uint32_t slice_mode;
  uint32_t slice_table;    ///< u16[kBuckets]
  uint32_t slice_k;
  uint32_t value_only;     ///< a later pass of a value-sliced run: no new groups, and only distinct and mode folds
  uint32_t record_bytes;   ///< out: one group record's size
  uint32_t key_words;      ///< out: 8-byte words of a record's key (text keys of a multi-column key are interned ids)
  uint32_t r_detail;
  uint32_t flags;          ///< kSpecJoin
  /// a single integer key whose values the footer puts in [direct_min, direct_min + direct_n) finds its group by
  /// value - direct_min in an array of direct_n ids, with no hashing (a value outside goes to the hash table)
  uint32_t direct_min_lo;
  uint32_t direct_min_hi;
  uint32_t direct_n;
  uint32_t pad2;
};
static_assert(sizeof(Spec) == 64, "Spec is part of the ABI");

/// A join's key table: a row whose key has a NULL in any column is in no group and makes none, because in SQL a
/// NULL key never equals another (PostgreSQL's join semantics). An aggregate keeps NULL as a group of its own.
constexpr uint32_t kSpecJoin = 1;

/// One call's rows.
struct Feed {
  uint32_t n;              ///< rows the columns hold
  uint32_t sel;            ///< u32 row numbers to fold, ascending; 0 = every row
  uint32_t sel_n;
  uint32_t keys;           ///< Column[nkeys]
  uint32_t args;           ///< Column[nfolds]; store kStNone for a fold that reads no column
  uint32_t r_detail;
  uint32_t r_rows;         ///< out: rows folded (in the slice)
  uint32_t gids;           ///< out, when not 0: u32 per row taken (in `sel` order), its group id or 0xffffffff for none
};
static_assert(sizeof(Feed) == 32, "Feed is part of the ABI");

/// The sketch of one key-only pass over a file's keys: per hash bucket the rows and the key bytes; a HyperLogLog of 64
/// registers per bucket (65,536 in all), so a bucket's distinct keys are estimated without keeping them; and a
/// SpaceSaving summary of the heaviest keys (Metwally et al., ICDT 2005) by hash.
constexpr uint32_t kSketchHeavy = 256;
/// One heavy key of the SpaceSaving summary.
struct Heavy {
  uint64_t hash;
  uint32_t count;
  uint32_t error;
};
/// The sketch one key-only pass fills, as agg_sketch writes it.
struct Sketch {
  uint32_t rows[kBuckets];
  double bytes[kBuckets];
  uint8_t registers[kBuckets * 64];
  Heavy heavy[kSketchHeavy];
  uint16_t index[4 * kSketchHeavy];  ///< a heavy key's place by its hash (entry + 1; 0 = empty), so a row costs no search
  uint32_t heavy_n;
  uint32_t nkeys;
  uint32_t key_domains;  ///< u32[nkeys], as Spec
  uint32_t min_count;    ///< no heavy entry counts fewer
  uint32_t cursor;       ///< where the search for an entry of min_count resumes
  uint32_t pad[3];
};
static_assert(sizeof(Sketch) == 84000, "Sketch is part of the ABI: aggregate.js reads it");

/// The hash of each row's key, the same one a pass slices by and the sketch counts (a tuple of keys combined as the
/// grouping does), so a join's Bloom filter and its slices name the same keys on both sides. `rows` are the call's row
/// numbers; `has_null` is 1 where any key column is NULL. kDecline: text the kernel cannot hash as JS reads it.
int32_t row_hashes(const Column* keys, const uint32_t* domains, uint32_t nkeys, const uint32_t* rows, uint32_t len,
                   uint64_t* hashes, uint8_t* has_null);

}  // namespace paris::agg
