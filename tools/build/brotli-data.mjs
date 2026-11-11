#!/usr/bin/env node
// SPDX-License-Identifier: Apache-2.0
/**
 * Writes the brotli decoder's fixed data (`src/codecs/brotli-decode.cpp`) from the text of RFC 7932 itself:
 *
 * - `src/codecs/brotli-dictionary.zst`: the static dictionary (Appendix A, 122,784 bytes), zstd-compressed to about
 *   54 KB; the kernel inflates it with its own zstd decoder on first use.
 * - `src/codecs/brotli-data.h`: the context lookup tables (section 7.1) and the 121 word transforms (Appendix B).
 *
 * ```sh
 * curl -sfO https://www.rfc-editor.org/rfc/rfc7932.txt
 * node tools/build/brotli-data.mjs rfc7932.txt
 * ```
 *
 * Every table is checked against the CRC-32 the RFC prints for it before anything is written. Compressing the
 * dictionary needs the zstd command (1.4 or later); the two files are committed, so building the kernels does not.
 * Both files hold data of RFC 7932 and carry its license (`THIRD_PARTY_NOTICES.md`).
 *
 * @module tools/build/brotli-data
 */
import { spawnSync } from "node:child_process";
import { readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
const outDir = path.join(root, "src", "codecs");
const rfcPath = process.argv[2];
if (!rfcPath) {
  console.error("usage: node tools/build/brotli-data.mjs <rfc7932.txt>");
  process.exit(2);
}
// Page breaks put a footer and a header line in the middle of every table; they never look like table rows.
const lines = readFileSync(rfcPath, "utf-8").split("\n").filter((l) => !/^(RFC 7932 |Alakuijala & Szabadka )/.test(l) && !l.includes("\f"));

function crc32(bytes) {
  let crc = 0xffffffff;
  for (const b of bytes) {
    let c = (crc ^ b) & 0xff;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    crc = (c ^ (crc >>> 8)) >>> 0;
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function check(name, bytes, length, crc) {
  if (bytes.length !== length || crc32(bytes) !== crc) {
    throw new Error(`${name}: ${bytes.length} bytes with CRC-32 0x${crc32(bytes).toString(16)}, RFC 7932 says ${length} and 0x${crc.toString(16)}`);
  }
}

function indexOfLine(re, from = 0) {
  for (let i = from; i < lines.length; i++) if (re.test(lines[i])) return i;
  throw new Error("RFC 7932: no line matching " + re);
}

function dictionary() {
  const start = indexOfLine(/^Appendix A\.\s+Static Dictionary Data/);
  const end = indexOfLine(/The number of words for each length/, start);
  const hex = lines.slice(start, end).filter((l) => /^\s+[0-9a-f]{2,64}\s*$/.test(l)).map((l) => l.trim()).join("");
  const bytes = Buffer.from(hex, "hex");
  check("the dictionary", bytes, 122784, 0x5136cb04);
  return bytes;
}

function lut(name) {
  const at = indexOfLine(new RegExp(`^\\s+${name} :=`));
  const values = [];
  for (let i = at + 1; values.length < 256 && i < lines.length; i++) {
    for (const v of lines[i].split(",")) if (v.trim() !== "") values.push(Number(v.trim()));
  }
  const bytes = Uint8Array.from(values);
  check(name, bytes, 256, { Lut0: 0x8e91efb7, Lut1: 0xd01a32f4, Lut2: 0x0dd7a0d6 }[name]);
  return bytes;
}

function cString(literal) {
  const body = literal.slice(1, -1);
  const out = [];
  for (let i = 0; i < body.length; i++) {
    if (body[i] !== "\\") { out.push(body.charCodeAt(i)); continue; }
    const e = body[++i];
    if (e === "x") { out.push(parseInt(body.slice(i + 1, i + 3), 16)); i += 2; }
    else out.push({ n: 10, t: 9, r: 13, '"': 34, "\\": 92 }[e]);
  }
  return out;
}

// The element transforms as the RFC numbers them for the check value (Appendix B).
function elementCode(name) {
  if (name === "Identity") return 0;
  if (name === "FermentFirst") return 1;
  if (name === "FermentAll") return 2;
  const m = name.match(/^Omit(First|Last)([1-9])$/);
  if (!m) throw new Error("unknown transform " + name);
  return (m[1] === "First" ? 2 : 11) + Number(m[2]);
}

function transforms() {
  const start = indexOfLine(/^Appendix B\.\s+List of Word Transformations/);
  const row = /^\s+(\d+)\s+("(?:[^"\\]|\\.)*")\s+(\w+)\s+("(?:[^"\\]|\\.)*")\s*$/;
  const list = [];
  for (let i = start; i < lines.length && list.length < 121; i++) {
    const m = lines[i].match(row);
    if (!m) continue;
    if (Number(m[1]) !== list.length) throw new Error("transform " + m[1] + " out of order");
    list.push({ prefix: cString(m[2]), element: elementCode(m[3]), suffix: cString(m[4]) });
  }
  const serial = list.flatMap((t) => [...t.prefix, 0, t.element, ...t.suffix, 0]);
  check("the transforms", Uint8Array.from(serial), 648, 0x3d965f81);
  return list;
}

const dict = dictionary();
const tables = { Lut0: lut("Lut0"), Lut1: lut("Lut1"), Lut2: lut("Lut2") };
const list = transforms();

const zstd = spawnSync("zstd", ["-q", "-c", "--ultra", "-22", "--no-check"], { input: dict, maxBuffer: 1 << 24 });
if (zstd.status !== 0) throw new Error("zstd failed: " + String(zstd.stderr));
const packed = zstd.stdout;
const back = spawnSync("zstd", ["-q", "-d", "-c"], { input: packed, maxBuffer: 1 << 24 });
if (back.status !== 0 || !Buffer.from(back.stdout).equals(dict)) throw new Error("zstd did not give the dictionary back");
const version = "zstd " + (spawnSync("zstd", ["--version"], { encoding: "utf-8" }).stdout.match(/v\d+(\.\d+)*/) || ["?"])[0] + " --ultra -22";

const array = (bytes, per = 16) => {
  const rows = [];
  for (let i = 0; i < bytes.length; i += per) rows.push("    " + Array.from(bytes.slice(i, i + per)).join(", ") + ",");
  return rows.join("\n");
};
const pool = [];
const at = (bytes) => {
  const offset = pool.length;
  pool.push(...bytes);
  return offset;
};
const rows = list.map((t) => `    {${at(t.prefix)}, ${t.prefix.length}, ${t.element}, ${at(t.suffix)}, ${t.suffix.length}},`);

const header = `// SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
/// \\file
/// Generated by \`tools/build/brotli-data.mjs\` from the text of RFC 7932; do not edit.
///
/// The context lookup tables (section 7.1) and the word transforms (Appendix B), each checked against the CRC-32 the
/// RFC gives for it. The static dictionary itself is brotli-dictionary.zst (${packed.length} bytes, ${version}). The
/// data is RFC 7932's, under the IETF Trust's license (\`THIRD_PARTY_NOTICES.md\`).
#pragma once

#include <stdint.h>

namespace paris::brotli {

/// The size of the static dictionary, in bytes.
inline constexpr uint32_t kDictionarySize = ${dict.length};
/// The CRC-32 of the dictionary (RFC 7932 Appendix A); the decoder checks it after inflating the dictionary.
inline constexpr uint32_t kDictionaryCrc = 0x5136cb04u;

${Object.entries(tables).map(([name, t]) => `/// Context lookup table ${name} (RFC 7932 section 7.1).\ninline constexpr uint8_t k${name}[256] = {\n${array(t)}\n};`).join("\n")}

/// One word transform: its prefix and suffix as offsets into kTransformBytes, and its element transform as Appendix B
/// numbers them: 0 Identity, 1 FermentFirst, 2 FermentAll, 3..11 OmitFirst1..9, 12..20 OmitLast1..9.
struct Transform {
  uint16_t prefix_at;
  uint8_t prefix_len;
  uint8_t element;
  uint16_t suffix_at;
  uint8_t suffix_len;
};

/// The prefixes and suffixes of every transform, end to end.
inline constexpr uint8_t kTransformBytes[${pool.length}] = {
${array(pool)}
};

/// The 121 word transforms of Appendix B, in order.
inline constexpr Transform kTransforms[${list.length}] = {
${rows.join("\n")}
};

}  // namespace paris::brotli
`;
writeFileSync(path.join(outDir, "brotli-dictionary.zst"), packed);
writeFileSync(path.join(outDir, "brotli-data.h"), header);
console.log(`wrote brotli-data.h and brotli-dictionary.zst (${dict.length} bytes of dictionary in ${packed.length}, ${version})`);
