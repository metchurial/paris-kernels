// SPDX-License-Identifier: Apache-2.0
/// \file
/// What the predicate kernels share with the page decoder and with JS: the descriptors JS fills in the arena, and the
/// evaluation of a dictionary's bitset over a page's encoded indices. Field order is part of the ABI;
/// paris-parquet's `src/page/infrastructure/kernels/predicates.js` mirrors it.
#pragma once

#include <stdint.h>

namespace paris::predicates {

/// A comparison's operator. kIsNan to kNone are what JS rewrites a comparison with a NaN literal into under SQL's
/// order (NaN equals NaN and sorts above every number); kLike takes a pattern instead of literals.
enum Op : uint32_t {
  kEq = 0,
  kNe = 1,
  kLt = 2,
  kLe = 3,
  kGt = 4,
  kGe = 5,
  kBetween = 6,
  kIn = 7,
  kIsNan = 8,
  kNotNan = 9,
  kAll = 10,
  kNone = 11,
  kLike = 12,
};

/// What the values are, for pred_numbers: read as doubles (after an optional transform) unless kFlagExact asks for
/// integer comparison (int32 and int64 against int64 literals, int128 decimals against int128 literals).
enum NumKind : uint32_t { kNumI32 = 0, kNumI64 = 1, kNumF32 = 2, kNumF64 = 3, kNumI128 = 4 };

/// How a stored number becomes the double the engine compares, exactly as paris-parquet's
/// `src/page/infrastructure/parquet/types.js` converts it: a date's days times 86,400,000; microseconds divided by
/// 1,000; nanoseconds as toMillis reads them (an int64 past 2^53 is divided by 1,000 as an integer first).
enum Transform : uint32_t { kNoTransform = 0, kMultiply = 1, kDivide = 2, kNanos = 3 };

constexpr uint32_t kFlagTotalOrder = 1;  ///< NaN equals NaN and sorts above every number
constexpr uint32_t kFlagExact = 2;       ///< compare integers as integers, literals as int64 (or int128)
constexpr uint32_t kFlagScalar = 4;      ///< the one-value-at-a-time path, for the benchmark and the tests

/// Flags of a pred_text call.
constexpr uint32_t kTextFold = 2;        ///< ASCII letters match either case (the pattern is already lower case)
constexpr uint32_t kTextAsciiOnly = 8;   ///< a value with a byte above 0x7f is undecided (Unicode case folding decides it)
constexpr uint32_t kTextScalar = 16;

/// LIKE pattern tokens (uint16 each): a byte is itself, these two are the wildcards.
constexpr uint16_t kAnyRun = 0x100;   ///< %
constexpr uint16_t kAnyOne = 0x101;   ///< _

/// One pred_numbers call. Pointers are byte offsets into linear memory.
struct NumDesc {
  uint32_t kind;
  uint32_t op;
  uint32_t flags;
  uint32_t transform;
  uint32_t values;
  uint32_t n;
  uint32_t lits;         ///< double[lit_count], int64[lit_count] or int128[lit_count] (low word first)
  uint32_t lit_count;
  uint32_t out;          ///< ceil(n / 8) bytes: bit j is 1 where value j satisfies the comparison
  uint32_t r_detail;
  uint32_t pad0;
  uint32_t pad1;
  double k;              ///< the transform's factor
};
static_assert(sizeof(NumDesc) == 56, "NumDesc is part of the ABI: predicates.js mirrors it");

/// One pred_text call over 16-byte views (P7, decision 5).
struct TextDesc {
  uint32_t op;
  uint32_t flags;
  uint32_t views;
  uint32_t n;
  uint32_t bytes;        ///< where the views' out-of-line bytes were copied
  uint32_t bytes_lo;     ///< the offset (as the views hold it) of bytes[0]
  uint32_t bytes_len;
  uint32_t lits;         ///< uint32 pairs: pointer and length of each literal's UTF-8 bytes
  uint32_t lit_count;
  uint32_t pattern;      ///< uint16 tokens
  uint32_t pattern_len;
  uint32_t out;          ///< bits: the condition holds (meaningless where undecided)
  uint32_t undecided;    ///< bits: the kernel cannot decide this value as JS would; JS evaluates it
  uint32_t r_undecided;  ///< how many undecided bits were set
  uint32_t r_detail;
  uint32_t pad;
};
static_assert(sizeof(TextDesc) == 64, "TextDesc is part of the ABI: predicates.js mirrors it");

/// Evaluates a dictionary's bitset `q` (bit e = entry e satisfies the predicate) over a page's RLE / bit-packed indices
/// in[0, len): out[k] becomes 1 where index k's entry is in q, else 0. An RLE run is one lookup and a fill; bit-packed
/// indices of 8 bits or fewer are looked up sixteen at a time with i8x16.swizzle. Indices the runs do not reach are
/// 0, as in the oracle; an index at or past q_count is kCorrupt.
int32_t match_indices(const uint8_t* in, uint32_t len, uint32_t width, uint32_t count, const uint8_t* q,
                      uint32_t q_count, uint8_t* out, bool scalar);

}  // namespace paris::predicates
