# Third-party notices

paris-kernels is under Apache-2.0 (`LICENSE`). The files below hold data taken from two IETF documents, and carry the
IETF Trust's license for it as well. Each file's SPDX line names both licenses; `brotli-dictionary.zst`, which is
binary, names its license in `src/codecs/brotli-dictionary.zst.license`.

| File | Data | Source |
|---|---|---|
| `src/codecs/brotli-dictionary.zst` | Brotli's static dictionary, 122,784 bytes, Zstandard-compressed | RFC 7932, Appendix A |
| `src/codecs/brotli-data.h` | Brotli's context lookup tables and its 121 word transforms | RFC 7932, section 7.1 and Appendix B |
| `src/codecs/zstd-tables.h` | Zstandard's literal length, match length and offset code tables and its predefined distributions | RFC 8878, section 3.1.1.3.2 |

`tools/build/brotli-data.mjs` extracts the Brotli data from the RFC's text and checks each table against the CRC-32
the RFC prints for it.

The codec code (Snappy, LZ4, Zstandard, Brotli and XXH64) is written for this repository from the format
specifications named in each file's header: RFC 7932, RFC 8878, the Snappy and LZ4 block formats, and the XXH64
algorithm. It contains no source files of the reference implementations.

## RFC 7932 and RFC 8878

RFC 7932, "Brotli Compressed Data Format", J. Alakuijala and Z. Szabadka, 2016:
https://www.rfc-editor.org/rfc/rfc7932

RFC 8878, "Zstandard Compression and the 'application/zstd' Media Type", Y. Collet and M. Kucherawy, 2021:
https://www.rfc-editor.org/rfc/rfc8878

Both documents are subject to BCP 78 and the IETF Trust's Legal Provisions Relating to IETF Documents
(https://trustee.ietf.org/license-info). Code Components extracted from them are licensed under the Revised BSD
License of section 4.c of those provisions, whose text matches SPDX `BSD-3-Clause`:

```text
Copyright (c) 2016 IETF Trust and the persons identified as authors of the code (RFC 7932).
Copyright (c) 2021 IETF Trust and the persons identified as authors of the code (RFC 8878).
All rights reserved.

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the
following conditions are met:

- Redistributions of source code must retain the above copyright notice, this list of conditions and the following
  disclaimer.

- Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following
  disclaimer in the documentation and/or other materials provided with the distribution.

- Neither the name of Internet Society, IETF or IETF Trust, nor the names of specific contributors, may be used to
  endorse or promote products derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,
INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
