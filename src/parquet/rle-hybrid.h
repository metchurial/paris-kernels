// SPDX-License-Identifier: Apache-2.0
/// \file
/// The RLE / bit-packed hybrid decoder, for kernels that decode levels and dictionary indices themselves (the page
/// decoder) as well as for its own export.
#pragma once

#include <stdint.h>

namespace paris::parquet {

/// Decodes up to `count` values from in[0, in_len) into out; result[0] is how many were written and result[1] how many
/// input bytes the runs used. Returns a paris::Status. `scalar` takes the one-value-at-a-time path.
int32_t rle_hybrid(const uint8_t* in, uint32_t in_len, uint32_t width, uint32_t count, int32_t* out, bool scalar,
                   uint32_t* result);

/// Unpacks `count` values of a bit-packed run (`width` <= 32 bits each, least significant bit first) from
/// src[0, avail) into dst, for kernels that walk the runs themselves (predicates over dictionary indices, selected
/// decoding). The caller has checked that ceil(count * width / 8) <= avail.
void rle_unpack(const uint8_t* src, uint32_t avail, uint32_t width, uint32_t count, int32_t* dst, bool scalar);

}  // namespace paris::parquet
