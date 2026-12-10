#!/usr/bin/env bash
# Package the VectorForge working tree (including uncommitted work) for Colab.
#
#   benchmarks/colab/make_source_archive.sh [OUTPUT_DIR]
#
# Produces vectorforge-src-<git-sha>[-dirty].tar.gz, a file manifest and a
# SHA-256 checksum file. Excludes .git, build trees, logs, datasets, indexes
# and benchmark outputs. Nothing is uploaded: copy the archive to your own
# Google Drive (or Colab session) yourself.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
OUT=${1:-dist}
mkdir -p "$OUT"
SHA=$(git rev-parse --short HEAD)
DIRTY=$([ -n "$(git status --porcelain)" ] && echo "-dirty" || true)
NAME="vectorforge-src-${SHA}${DIRTY}"

# Tracked files plus untracked-but-not-ignored files (intentional WIP).
git ls-files --cached --others --exclude-standard | grep -vE '^(data|dist|build[^/]*|benchmarks/results)/' | sort > "$OUT/$NAME.manifest"
tar --create --gzip --file "$OUT/$NAME.tar.gz" --transform "s,^,$NAME/," --files-from "$OUT/$NAME.manifest"
(cd "$OUT" && sha256sum "$NAME.tar.gz" > "$NAME.tar.gz.sha256" && sha256sum -c "$NAME.tar.gz.sha256")
echo "files: $(wc -l < "$OUT/$NAME.manifest")  archive: $OUT/$NAME.tar.gz ($(du -h "$OUT/$NAME.tar.gz" | cut -f1))"
