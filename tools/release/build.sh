#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Builds a release of paris-kernels.wasm in the toolchain image of tools/release/Dockerfile, and writes the module
# and its SHA-256 to the output folder.
#
#   tools/release/build.sh              # writes dist/release/
#   tools/release/build.sh /tmp/rel     # writes /tmp/rel/
#
# The checkout is mounted read-only, the container has no network, and SOURCE_DATE_EPOCH is the time of the HEAD
# commit. The script refuses a working tree with changes or untracked files, since they would not be in the commit
# the release names.
set -eu

image=paris-kernels-release
platform=linux/amd64

root=$(cd "$(dirname "$0")/../.." && pwd)
out=${1:-"$root/dist/release"}

if [ -n "$(git -C "$root" status --porcelain --untracked-files=all)" ]; then
  echo "the working tree has changes; commit or stash them first" >&2
  git -C "$root" status --short >&2
  exit 1
fi
epoch=$(git -C "$root" log -1 --format=%ct)

docker build --platform "$platform" --tag "$image" "$root/tools/release"
mkdir -p "$out"
out=$(cd "$out" && pwd)

docker run --rm --platform "$platform" --network none --read-only --tmpfs /tmp \
  --user "$(id -u):$(id -g)" --env HOME=/tmp --env SOURCE_DATE_EPOCH="$epoch" \
  --mount "type=bind,source=$root,target=/src,readonly" \
  --mount "type=bind,source=$out,target=/out" \
  "$image" node /src/tools/build/build.mjs --check --out /out

echo "image $(docker image inspect --format '{{.Id}}' "$image")"
echo "commit $(git -C "$root" rev-parse HEAD), SOURCE_DATE_EPOCH=$epoch"
