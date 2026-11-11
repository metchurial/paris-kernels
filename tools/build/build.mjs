#!/usr/bin/env node
// SPDX-License-Identifier: Apache-2.0
/**
 * Builds the kernels in `src/` into `dist/paris-kernels.wasm`.
 *
 * ```sh
 * node tools/build/build.mjs            # write dist/paris-kernels.wasm
 * node tools/build/build.mjs --check    # build twice and fail if the two builds differ
 * ```
 *
 * The compiler is clang++ with the wasm32 target, and the linker is wasm-ld: `$PARIS_CLANG` and `$PARIS_WASM_LD`,
 * else Homebrew's `llvm` and `lld`, else `clang++` and `wasm-ld` on `PATH`. Apple's `/usr/bin/clang` has no wasm32
 * target.
 *
 * The output is reproducible: the sources compile in sorted order under names relative to `src/`, the link strips
 * names and custom sections, and the script refuses a module that contains a path of the machine that built it. Two
 * builds with one clang are byte equal.
 *
 * @module tools/build/build
 */
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
const srcDir = path.join(root, "src");
const outFile = path.join(root, "dist", "paris-kernels.wasm");

/** Environment variables that name the toolchain. */
const ENV = Object.freeze({ clang: "PARIS_CLANG", wasmLd: "PARIS_WASM_LD" });

// The feature set is spelled out from the MVP up rather than taken from clang's default CPU, which gains features
// between releases: these are the features every supported browser has shipped (P7, decision 3).
const COMPILE = ["--target=wasm32", "-std=c++20", "-O3", "-mcpu=mvp", "-msimd128", "-mbulk-memory", "-msign-ext",
  "-mmultivalue", "-nostdlib", "-fno-exceptions", "-fno-rtti", "-Wall", "-Wextra", "-Werror"];
// The stack goes first, so that overflowing it traps instead of overwriting static data. The initial memory is what
// the stack and static data need (wasm-ld's default), about 320 KB with the brotli dictionary. The 1 GiB maximum is
// the ceiling no arena can pass (`src/arena/arena.cpp`).
const LINK = ["-Wl,--no-entry", "-Wl,--stack-first", "-Wl,-z,stack-size=65536",
  "-Wl,--max-memory=1073741824", "-Wl,--strip-all"];

/**
 * Returns the full path of a command on `PATH`.
 *
 * @param {string} name the command
 * @returns {string | null} its path, or null when it is not on `PATH`
 */
function which(name) {
  const r = spawnSync("/bin/sh", ["-c", 'command -v "$0"', name], { encoding: "utf-8" });
  return r.status === 0 ? r.stdout.trim() : null;
}

/**
 * Returns the first of the given paths that exists.
 *
 * @param {...string} candidates paths to try, in order
 * @returns {string | null} the first existing path, or null
 */
function firstExisting(...candidates) {
  for (const c of candidates) if (c && existsSync(c)) return c;
  return null;
}

/**
 * Returns the path of a tool named by an environment variable: the value itself when it holds a slash, else the
 * command of that name on `PATH`. clang's `-fuse-ld` takes a path, not a command name.
 *
 * @param {string} name the environment variable
 * @returns {string | null} the tool's path, or null when the variable is unset or names no command
 */
function fromEnv(name) {
  const value = process.env[name];
  if (!value) return null;
  return value.includes("/") ? value : which(value);
}

/**
 * Returns the compiler and linker to use and the compiler's version line, or the reason there are none.
 *
 * @returns {{clang: string, ld: string, version: string} | {missing: string}} the toolchain, or why it is missing
 */
function toolchain() {
  const clang = fromEnv(ENV.clang) ||
    firstExisting("/opt/homebrew/opt/llvm/bin/clang++", "/usr/local/opt/llvm/bin/clang++") || which("clang++");
  const ld = fromEnv(ENV.wasmLd) ||
    firstExisting("/opt/homebrew/opt/lld/bin/wasm-ld", "/usr/local/opt/lld/bin/wasm-ld") || which("wasm-ld");
  if (!clang) return { missing: `no clang++ found (set ${ENV.clang})` };
  if (!ld) return { missing: `no wasm-ld found (set ${ENV.wasmLd})` };
  const v = spawnSync(clang, ["--version"], { encoding: "utf-8" });
  if (v.status !== 0) return { missing: `${clang} --version failed` };
  const targets = spawnSync(clang, ["-print-targets"], { encoding: "utf-8" });
  if (targets.status === 0 && !/\bwasm32\b/.test(targets.stdout)) return { missing: `${clang} has no wasm32 target` };
  return { clang, ld, version: v.stdout.split("\n")[0].trim() };
}

/**
 * Returns every `.cpp` file under a folder, in sorted order, depth first.
 *
 * @param {string} dir the folder to walk
 * @returns {string[]} absolute paths of the sources
 */
function sources(dir) {
  const out = [];
  for (const name of readdirSync(dir).sort()) {
    const p = path.join(dir, name);
    if (statSync(p).isDirectory()) out.push(...sources(p));
    else if (name.endsWith(".cpp")) out.push(p);
  }
  return out;
}

/**
 * Compiles and links the kernels.
 *
 * @param {{clang: string, ld: string}} tc the toolchain
 * @returns {Buffer} the WebAssembly module's bytes
 * @throws {Error} if clang fails, or if the module contains a path of this machine
 */
function compile(tc) {
  const tmp = mkdtempSync(path.join(tmpdir(), "paris-kernels-"));
  try {
    const wasm = path.join(tmp, "paris-kernels.wasm");
    const files = sources(srcDir).map((f) => path.relative(srcDir, f));
    const args = [...COMPILE, `-ffile-prefix-map=${srcDir}=.`, `-fuse-ld=${tc.ld}`, ...LINK, ...files, "-o", wasm];
    const r = spawnSync(tc.clang, args, { cwd: srcDir, encoding: "utf-8" });
    if (r.status !== 0) throw new Error(`clang failed:\n${r.stderr}`);
    const bytes = readFileSync(wasm);
    for (const leak of [root, srcDir, tmp, process.env.HOME].filter(Boolean)) {
      if (bytes.includes(Buffer.from(leak))) throw new Error(`the built module contains the path ${leak}`);
    }
    return bytes;
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
}

/**
 * Returns the SHA-256 of some bytes, in hex.
 *
 * @param {Buffer} bytes the bytes to hash
 * @returns {string} 64 hex digits
 */
function sha256(bytes) {
  return createHash("sha256").update(bytes).digest("hex");
}

const tc = toolchain();
if (tc.missing) {
  console.error(`cannot build the kernels: ${tc.missing}`);
  process.exit(1);
}
if (process.argv.includes("--check")) {
  const first = compile(tc);
  const second = compile(tc);
  if (!first.equals(second)) {
    console.error(`two builds differ: sha256 ${sha256(first)} and ${sha256(second)}`);
    process.exit(1);
  }
  console.log(`reproducible: ${first.length} bytes, sha256 ${sha256(first)}, ${tc.version}`);
} else {
  const bytes = compile(tc);
  mkdirSync(path.dirname(outFile), { recursive: true });
  writeFileSync(outFile, bytes);
  console.log(`built ${path.relative(root, outFile)}: ${bytes.length} bytes, sha256 ${sha256(bytes)}, ${tc.version}`);
}
