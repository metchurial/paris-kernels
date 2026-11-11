// SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
/// \file
/// Zstandard's fixed tables (RFC 8878 section 3.1.1.3.2): the literal length, match length and offset codes' baselines
/// and extra bits, and the predefined distributions both the decoder and the encoder build FSE tables from. They are
/// the same numbers as LL_BASE, ML_BASE and friends in paris-parquet's
/// `src/page/infrastructure/parquet/codecs.js`. The tables are RFC 8878's, under the IETF Trust's license
/// (`THIRD_PARTY_NOTICES.md`).
#pragma once

#include <stdint.h>

namespace paris::zstd {

/// The magic number that starts a Zstandard frame.
constexpr uint32_t kMagic = 0xfd2fb528u;
/// The largest block content, in bytes.
constexpr uint32_t kBlockMax = 128 * 1024;
constexpr uint32_t kMaxLL = 35, kMaxML = 52, kMaxOF = 31;
constexpr uint32_t kLLLog = 9, kMLLog = 9, kOFLog = 8;

inline constexpr uint32_t kLLBase[36] = {0,  1,  2,  3,  4,  5,  6,  7,  8,   9,   10,  11,   12,   13,   14,   15,    16,    18,
                                         20, 22, 24, 28, 32, 40, 48, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536};
inline constexpr uint8_t kLLBits[36] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  0,  0,  0,  1,  1,
                                        1, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
inline constexpr uint32_t kMLBase[53] = {3,  4,  5,  6,  7,  8,  9,  10, 11, 12,  13,  14,  15,  16,   17,   18,   19,   20,
                                         21, 22, 23, 24, 25, 26, 27, 28, 29, 30,  31,  32,  33,  34,   35,   37,   39,   41,
                                         43, 47, 51, 59, 67, 83, 99, 131, 259, 515, 1027, 2051, 4099, 8195, 16387, 32771, 65539};
inline constexpr uint8_t kMLBits[53] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  0,  0,  0,  0,  0,  0,  0, 0,
                                        0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};

inline constexpr int16_t kLLDefault[36] = {4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2,
                                           2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1, -1, -1, -1, -1};
inline constexpr int16_t kMLDefault[53] = {1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1, 1,
                                           1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1};
inline constexpr int16_t kOFDefault[29] = {1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1};
constexpr uint32_t kLLDefaultLog = 6, kMLDefaultLog = 6, kOFDefaultLog = 5;

/// Where FSE puts each symbol's states in a table of 2^log entries (RFC 8878 section 4.1.1): symbols of probability
/// "less than 1" (-1) at the top, the others spread with a fixed step. The decoder and the encoder must agree, so both
/// call this. Returns false when the counts do not fill the table exactly.
inline bool fse_spread(const int16_t* norm, uint32_t max_symbol, uint32_t log, uint8_t* symbol_at) {
  const uint32_t size = 1u << log, mask = size - 1;
  uint32_t high = size - 1;
  for (uint32_t s = 0; s <= max_symbol; s++) {
    if (norm[s] == -1) {
      symbol_at[high] = static_cast<uint8_t>(s);
      if (high == 0) return false;
      high--;
    }
  }
  const uint32_t step = (size >> 1) + (size >> 3) + 3;
  uint32_t pos = 0;
  for (uint32_t s = 0; s <= max_symbol; s++) {
    for (int32_t i = 0; i < norm[s]; i++) {
      symbol_at[pos] = static_cast<uint8_t>(s);
      do pos = (pos + step) & mask;
      while (pos > high);
    }
  }
  return pos == 0;
}

/// Whether an FSE-compressed Huffman weight description (without its header byte) decodes to exactly want[0, n) by
/// the decoder's own reading of it: the encoder checks each one it writes (zstd-decode.cpp).
bool weights_decode_to(const uint8_t* b, uint32_t size, const uint8_t* want, uint32_t n);

}  // namespace paris::zstd
