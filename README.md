# paris-kernels

paris-kernels is a C++20 library of data kernels compiled to one WebAssembly module, `paris-kernels.wasm`, of about
272 KiB. The kernels decompress (Snappy, LZ4, Zstandard, Brotli), decode Parquet pages into columnar batches, evaluate
predicates on encoded data, group and aggregate, build join filters and rank rows for ORDER BY. paris-parquet runs them
in the browser; the design is P7.

The module has no imports, no libc, no exceptions and no RTTI. A kernel cannot do I/O, read the clock or allocate on
its own: it reads and writes the linear memory its caller gives it, and returns a status.

## Build

You need clang++ with the wasm32 target, wasm-ld and Node.js 20 or later. On macOS, Apple's `/usr/bin/clang` has no
wasm32 target; install LLVM from Homebrew:

```sh
brew install llvm lld
node tools/build/build.mjs
```

The script writes `dist/paris-kernels.wasm` and its SHA-256 in `dist/paris-kernels.wasm.sha256`, and prints the size,
the hash and the clang that built it. `--out <folder>` writes to another folder. It looks for
the compiler in `$PARIS_CLANG`, then Homebrew's `llvm`, then `clang++` on `PATH`, and for the linker in
`$PARIS_WASM_LD`, then Homebrew's `lld`, then `wasm-ld` on `PATH`. On Ubuntu with LLVM 23 from apt.llvm.org:

```sh
PARIS_CLANG=clang++-23 PARIS_WASM_LD=wasm-ld-23 node tools/build/build.mjs
```

The build is reproducible. The sources compile in sorted order under names relative to `src/`, the link strips names
and custom sections, and the script refuses a module that contains a path of the machine that built it. Two builds
with the same clang are byte equal; a different clang version or build of clang emits different bytes. To build twice
and fail if the two differ:

```sh
node tools/build/build.mjs --check
```

## Release build

A release module comes from the Docker image in `tools/release/Dockerfile`: LLVM 23.1.4 from the LLVM project's
release on GitHub, and Node.js 24.22.3 on Debian 13, for linux/amd64, each pinned by sha256. The workflow builds with
the same image. You need Docker; on an Apple silicon Mac, Docker Desktop runs the amd64 image under emulation.

From a clean checkout of the commit to release:

```sh
tools/release/build.sh
cat dist/release/paris-kernels.wasm.sha256
```

The script refuses a working tree with changes or untracked files. It builds the image (the first build downloads
1.2 GB), then runs `node tools/build/build.mjs --check` in a container with no network, the checkout mounted
read-only and `SOURCE_DATE_EPOCH` set to the time of the HEAD commit. It writes `paris-kernels.wasm` and
`paris-kernels.wasm.sha256` to `dist/release/`, or to the folder you pass as its first argument. Attach both files to
the GitHub release and put the hash in its notes.

To check a published release, check out its tag, run the script and compare the hash with the release's.

The flags are in `tools/build/build.mjs`:

| Step | Flags |
|---|---|
| Compile | `--target=wasm32 -std=c++20 -O3 -mcpu=mvp -msimd128 -mbulk-memory -msign-ext -mmultivalue -nostdlib -fno-exceptions -fno-rtti -Wall -Wextra -Werror` |
| Link | `--no-entry --stack-first -z stack-size=65536 --max-memory=1073741824 --strip-all` |

The features are spelled out from the MVP up: SIMD128, bulk memory, sign extension and multi-value, which Chromium,
Firefox and WebKit have shipped since 2022 or earlier (P7, decision 3). The module uses no threads, shared memory,
relaxed SIMD, memory64 or multi-memory.

The Brotli decoder's static dictionary and tables come from the text of RFC 7932. `tools/build/brotli-data.mjs`
regenerates `src/codecs/brotli-dictionary.zst` and `src/codecs/brotli-data.h` from it, and needs the `zstd` command:

```sh
curl -sfO https://www.rfc-editor.org/rfc/rfc7932.txt
node tools/build/brotli-data.mjs rfc7932.txt
```

## Use the module

Instantiate it with an empty import object, check its ABI version, then size its arena:

```js
const { instance } = await WebAssembly.instantiate(bytes, {});
const k = instance.exports;
if (k.kernel_abi() !== 4) throw new Error("unknown kernel ABI " + k.kernel_abi());
if (k.arena_init(16 << 20, 256 << 20) !== 0) throw new Error("no room for the arena");
```

`kernel_abi` returns `PARIS_KERNEL_ABI` from `src/status/status.h`, 4 in this release. A change to an export's
signature, to a descriptor's layout or to the meaning of a status increments it. Refuse an instance whose ABI you do
not know.

Every pointer is a byte offset into the module's exported `memory`. Descriptors (`PageDesc`, `NumDesc`, `TextDesc`,
`Column`, `Spec`, `Feed`, `Top`, `Count`, `Bloom`, `NestDesc`) are C structs of 32-bit fields, plus a `double` in
`NumDesc` and `Column`, in the order their header declares them. Each header asserts the struct's size; your
mirror of it must match field for field. Fields whose comment starts with `out:` are written by the kernel.

## Memory contract

The module's linear memory holds a 64 KiB stack, then static data (about 195 KiB, most of it the Brotli dictionary: 53 KiB
compressed and 120 KiB that it inflates into on first use), then the arena from `__heap_base` up, 16-byte aligned.

1. You set the arena once per instance with `arena_init(initial, ceiling)`, both in bytes. The arena grows linear
   memory on demand up to `ceiling` and never past it, nor past the module's 1 GiB maximum. A second call starts the
   arena over.
2. A kernel takes memory only from the arena. You copy inputs in with `arena_alloc(n, align)`, which returns 0 when
   the arena cannot hold `n` more bytes; it never traps.
3. Nothing is freed one by one. Call `arena_mark` before a batch and `arena_release(mark)` after it, or
   `arena_reset` to empty the arena. Every kernel gives back its own scratch on every return path.
4. Linear memory never shrinks. To give memory back to the browser, drop the instance and make a new one.
5. A kernel that would not fit returns `kNoMemory` and gives back its scratch. Slice the input further, or refuse
   it.
6. The arena grows linear memory by at least what it already has, up to 64 MiB a step, because one `memory.grow`
   costs more than the bytes it adds.

`arena_used` and `arena_capacity` report the bytes in use and the ceiling.

## Statuses

Every kernel that can fail returns an `int32_t` status (`src/status/status.h`):

| Value | Name | Meaning |
|---|---|---|
| 0 | `kOk` | The kernel did what was asked. |
| 1 | `kNoMemory` | The arena cannot hold what the kernel needs. |
| 2 | `kCorrupt` | The input contradicts itself, for example a run that reaches past the end of its bytes. |
| 3 | `kBadArgument` | An argument no valid input could produce, such as a bit width above 32. |
| 4 | `kDecline` | The kernel cannot answer exactly as the JavaScript reference would, for example for text that is not valid UTF-8. Run the reference instead. |

A kernel checks every read and write against its bounds and never traps on bad input.

## Exports

| Module | Exports | What they do |
|---|---|---|
| `arena/` | `arena_init`, `arena_alloc`, `arena_mark`, `arena_release`, `arena_reset`, `arena_used`, `arena_capacity`, `kernel_abi` | The bump allocator every kernel takes memory from, and the ABI version. |
| `codecs/` | `snappy_decompress`, `snappy_compress`, `snappy_bound`, `lz4_raw_decompress`, `lz4_hadoop_decompress`, `lz4_raw_compress`, `lz4_bound`, `zstd_decompress`, `zstd_compress`, `zstd_bound`, `brotli_decompress` | Snappy and LZ4 both ways, Zstandard both ways with XXH64 checksums, and Brotli decoding. A `*_bound` export returns the most bytes its compressor writes for `n` input bytes. |
| `parquet/` | `rle_hybrid_decode`, `page_decode`, `nested_assemble` | Parquet's RLE/bit-packed hybrid; a data or dictionary page into a column batch (plain, dictionary, delta and byte-stream-split encodings, with a match mode that yields predicate verdicts and a selection mode that decodes only selected rows); repetition and definition levels into list offsets. |
| `predicates/` | `pred_numbers`, `pred_text`, `pred_codes`, `pred_codes_in`, `bits_combine`, `bits_count`, `bits_select` | Comparisons, LIKE, ILIKE and IN on numbers, on 16-byte text views and on dictionary codes; AND, OR and AND NOT on bitmaps; selection vectors. |
| `aggregate/` | `agg_create`, `agg_feed`, `agg_slice`, `agg_settle`, `agg_groups`, `agg_gather`, `agg_interned`, `agg_null_group`, `agg_block`, `agg_unblock`, `agg_reset`, `agg_sketch` | Grouping in a hash table of 1,024 partitions with PostgreSQL's folds (count, exact 128-bit sums, row-order float sums, Welford, min, max, count distinct, mode), and a key-only sketch that sizes the groups before grouping. |
| `join/` | `bloom_add`, `bloom_test`, `bloom_and`, `bloom_piece_bytes` | Split-block Bloom filters, in Parquet's layout, that pass surviving keys from one join input to another. |
| `order/` | `order_top`, `order_sort`, `order_select`, `order_count` | The best k rows between two bounds, every row in order, radix selection within a call, and radix counting across calls. |

The comment above each export in its `.cpp` file states its arguments and results. The headers of each module state
the descriptors it takes.

## Columnar batches

| Data | Layout |
|---|---|
| Numbers | A values buffer of `int32`, `int64`, `float`, `double` or `int128` (low word first); booleans as bits. |
| Nulls | A validity bitmap, one bit per row, least significant bit first. |
| Text and binary | A 16-byte view per value: the length and 12 inline bytes, or the length, a 4-byte prefix and an offset into the batch's byte area. UTF-8, never a JavaScript string. |
| Dictionary columns | Codes of 1, 2 or 4 bytes per row, and the dictionary as a batch beside them. |
| Predicate results | Bitmaps; a selection vector only when the caller asks for row numbers. |

## Source layout

```text
src/<module>/        one folder per module; <module>.h is its public header where the module has one
src/status/          the status codes, PARIS_KERNEL_ABI and PARIS_EXPORT
src/text/            text compared by code point, as PostgreSQL's "C" collation orders it
tools/build/         build.mjs builds the module; brotli-data.mjs regenerates the Brotli data
tools/release/       the release toolchain image and build.sh, which builds a release in it
dist/                the built module, and release builds in dist/release/ (not committed)
```

## Tests

The tests live in paris-parquet, which keeps a JavaScript reference implementation of every kernel and checks each
kernel against it value for value and byte for byte, fuzzes the kernels that read untrusted bytes, and benchmarks each
kernel against its reference (P7, decisions 7 and 8). The Brotli decoder has no JavaScript reference and is checked
against RFC 7932's test vectors, the `brotli` command at every quality and window, and files written by pyarrow.

## License

Apache-2.0, in `LICENSE`. The Brotli dictionary and tables and the Zstandard tables are data of RFC 7932 and RFC 8878,
under the IETF Trust's license; `THIRD_PARTY_NOTICES.md` names the files and holds the license text.
