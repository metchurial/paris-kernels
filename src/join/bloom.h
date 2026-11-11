// SPDX-License-Identifier: Apache-2.0
/// \file
/// Blocked Bloom filters for predicate transfer between join inputs. Field order is part of the ABI; paris-parquet's
/// `src/page/infrastructure/kernels/join.js` mirrors it.
///
/// The layout is Parquet's split block Bloom filter: 32-byte blocks of eight 32-bit words, a key setting one bit in
/// each word of the one block its hash picks. A test is one block load and one compare (two v128 lanes), so a probe
/// costs a single cache miss however many bits a key sets. Keys are hashed exactly as the grouping hashes them
/// (aggregate.h row_hashes), so a filter built from one side's keys tests the other side's keys of the same domain.
#pragma once

#include <stdint.h>

namespace paris::join {

/// One Bloom filter, as bloom_add, bloom_test and bloom_and take it.
struct Bloom {
  uint32_t blocks;       ///< nblocks blocks of 32 bytes, 16-aligned
  uint32_t nblocks;
  uint32_t nkeys;
  uint32_t key_domains;  ///< u32[nkeys], aggregate.h Domain
  uint32_t r_detail;
  uint32_t r_count;      ///< out: keys added (bloom_add), rows passing (bloom_test)
  uint32_t pad[2];
};
static_assert(sizeof(Bloom) == 32, "Bloom is part of the ABI: join.js mirrors it");

}  // namespace paris::join
