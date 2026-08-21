#!/usr/bin/env bash
set -eu

paper_dir="$(cd "$(dirname "$0")" && pwd)"
project_dir="$(cd "$paper_dir/.." && pwd)"
cache_root="$(cd "$project_dir/../archive_c/cache" && pwd)"

XDG_CACHE_HOME="$cache_root/.latex-cache"
  "$cache_root/.latex-tools/tectonic" \
  --keep-logs \
  --outdir "$paper_dir" \
  "$paper_dir/topic_c_paper.tex"
