#!/bin/sh
# check-no-labkit.sh: fail if any file or folder of the paid lab kit is in this public repository.
#
# The finished model code here is MIT, but the lab kit built on it (its workbook, step tests, starters
# and licence) is a paid product kept in a private repository. This check stops it from coming back by
# accident: it fails if anything named `labkit` or `labkits` (a folder or a file), `WORKBOOK.md` or
# `LICENSE-LABKIT.md` exists anywhere in the tree, at any depth, in any letter case. CI runs it on every
# pull request and push to main (.github/workflows/ci.yml); `sh scripts/check-no-labkit.sh` runs it
# locally. Exit status 1 lists every match.
set -eu
cd "$(dirname "$0")/.."
found=$(find . \( -path ./.git -o -path ./node_modules -o -path ./web/node_modules -o -path ./.venv \) -prune -o \
  \( -iname labkit -o -iname labkits -o -iname WORKBOOK.md -o -iname LICENSE-LABKIT.md \) -print)
if [ -n "$found" ]; then
  echo "check-no-labkit: paid lab kit files must not be in this public repository:" >&2
  printf '%s\n' "$found" >&2
  exit 1
fi
echo "check-no-labkit: ok (no labkit/, WORKBOOK.md or LICENSE-LABKIT.md in the tree)"
