// SPDX-License-Identifier: Apache-2.0
/// \file
/// What the page decoder and the nested-list assembler share with JS: the descriptor JS fills in the arena for one
/// call, and the numbers it uses for physical types, encodings and output kinds. The field order is part of the ABI;
/// paris-parquet's `src/page/infrastructure/kernels/pages.js` mirrors it.
#pragma once

#include <stdint.h>

namespace paris::parquet {

/// parquet's Type enum.
enum Physical : uint32_t {
  kBoolean = 0,
  kInt32 = 1,
  kInt64 = 2,
  kInt96 = 3,
  kFloat = 4,
  kDouble = 5,
  kByteArray = 6,
  kFixed = 7,
};

/// parquet's Encoding enum (the ones a data page may use for values or levels).
enum Encoding : uint32_t {
  kPlain = 0,
  kPlainDictionary = 2,
  kRle = 3,
  kBitPacked = 4,
  kDeltaBinaryPacked = 5,
  kDeltaLengthByteArray = 6,
  kDeltaByteArray = 7,
  kRleDictionary = 8,
  kByteStreamSplit = 9,
};

/// What a value becomes in the batch (P7, decision 5). Conversions happen on the way: INT96 becomes int64
/// nanoseconds since the epoch, a FLOAT16 (fixed[2]) becomes a float32, and a decimal stored as big-endian bytes
/// (fixed or variable, at most 16) becomes a little-endian int128. Codes are dictionary indices, kept as they are.
enum Output : uint32_t {
  kOutI32 = 0,
  kOutI64 = 1,
  kOutF32 = 2,
  kOutF64 = 3,
  kOutBool = 4,
  kOutView = 5,
  kOutI128 = 6,
  kOutCodes = 7,
  /// a predicate's verdict per row, as bits: `dict` is the bitset of the dictionary entries it holds for (one bit per
  /// entry), and a dictionary-encoded page's indices are looked up in it without being decoded into codes first
  kOutMatch = 8,
};

constexpr uint32_t kFlagDictionaryPage = 1;
constexpr uint32_t kFlagV2 = 2;
constexpr uint32_t kFlagScalar = 4;

/// One page_decode call. Pointers are byte offsets into linear memory; capacities are in bytes.
///
/// Flat columns (max_rep 0) come out spaced: slot i of the page's num_levels is row i, a null row holds zeros, and
/// its validity bit (bit_offset + i of `validity`) is 0. Nested columns come out dense (one value per defined leaf)
/// with their levels as bytes, for nested_assemble to turn into offsets once the chunk is whole. A dictionary page is
/// num_levels values, dense, no levels.
struct PageDesc {
  uint32_t encoding;
  uint32_t physical;
  uint32_t type_length;
  uint32_t output;
  uint32_t flags;
  uint32_t page;         ///< v1: levels then values; v2: the levels only (they are never compressed)
  uint32_t page_len;
  uint32_t values;       ///< v2: the values section, decompressed on its own
  uint32_t values_len;
  uint32_t num_levels;
  uint32_t max_def;
  uint32_t max_rep;
  uint32_t rep_len;      ///< v2
  uint32_t def_len;      ///< v2
  uint32_t v2_values;    ///< v2: num_values - num_nulls from the header, checked against the definition levels
  uint32_t out;
  uint32_t out_cap;
  uint32_t validity;
  uint32_t validity_cap;
  uint32_t bit_offset;   ///< where row 0 of this page falls in the first byte of `validity` (and of `out` for booleans)
  uint32_t defs_out;
  uint32_t reps_out;
  uint32_t bytes;        ///< text and binary longer than a view holds inline go here
  uint32_t bytes_cap;
  uint32_t bytes_base;   ///< added to every out-of-line offset, so views point into the chunk's byte area
  uint32_t dict;         ///< the dictionary's values (or views), for a dictionary-encoded page not asked for codes
  uint32_t dict_count;
  /// selection pushdown (flat data pages): only the rows whose bit (select_offset + row) of `select` is set come out,
  /// one slot each, in order; out, validity and bit_offset count those slots. 0 = every row.
  uint32_t select;
  uint32_t select_offset;
  uint32_t r_values;     ///< out: values decoded (defined slots)
  uint32_t r_bytes;      ///< out: bytes written to `bytes`; with kNoMemory, how many it needed
  uint32_t r_detail;     ///< out: which check failed, for tests (0 when ok)
  uint32_t r_selected;   ///< out, with select: the slots written (rows selected, nulls included)
};
static_assert(sizeof(PageDesc) == 33 * 4, "PageDesc is part of the ABI: pages.js mirrors its 33 fields");

/// One nested_assemble call: a nested chunk's levels (one byte each) turned into Arrow's layout. Depth 0 is the rows,
/// depth d (1..depth) the elements of the d-th repeated node; for each depth below the leaf, offsets (slots + 1 int32)
/// into the next depth and a validity bit per slot (0 where the list itself is null); at the leaf, a validity bit per
/// slot and the values moved from dense to one per slot.
///
/// A chunk can be fed in pieces: `state` carries the slots made so far at each depth and how deep the last entry went,
/// so a piece's outputs hold only the slots it makes. Its offsets start at its first slot (the last piece also writes
/// the closing offset); its bits start at bit (slots before it) % 8 of the first byte, whose lower bits are kept.
struct NestDesc {
  uint32_t defs;
  uint32_t reps;
  uint32_t n;
  uint32_t depth;        ///< the column's max repetition level
  uint32_t max_def;
  uint32_t thresholds;   ///< uint32[depth]: the definition level reached just above each repeated node
  uint32_t offsets;      ///< uint32[depth]: where each depth's offsets go (n + 1 int32 each)
  uint32_t validity;     ///< uint32[depth + 1]: where each depth's validity bits go ((n + 15) / 8 bytes each)
  uint32_t counts;       ///< uint32[depth + 1]: slots made by this piece at each depth, written back
  uint32_t values;       ///< the piece's dense leaf values
  uint32_t values_count;
  uint32_t width;        ///< bytes per value; 0 for booleans, which are bits
  uint32_t leaf_out;     ///< one value per leaf slot of the piece (booleans from the carried bit, as validity)
  uint32_t state;        ///< uint32[depth + 2]: slots before this piece per depth, then the reach; updated
  uint32_t flags;        ///< kNestFirst: the chunk's first piece; kNestLast: its last
  uint32_t r_detail;
};
static_assert(sizeof(NestDesc) == 16 * 4, "NestDesc is part of the ABI: pages.js mirrors its 16 fields");

constexpr uint32_t kNestFirst = 1;
constexpr uint32_t kNestLast = 2;
constexpr uint32_t kMaxNesting = 32;

}  // namespace paris::parquet
