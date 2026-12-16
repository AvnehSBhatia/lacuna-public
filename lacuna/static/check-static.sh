#!/usr/bin/env bash
# Lightweight, dependency-free sanity check for Lacuna's single-file static app.
# Usage: ./lacuna/static/check-static.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
PAGE="$ROOT/index.html"
TMP="$(mktemp "${TMPDIR:-/tmp}/lacuna-static.XXXXXX.js")"
trap 'rm -f "$TMP"' EXIT
python3 - "$PAGE" "$TMP" <<'PY'
from pathlib import Path
import re, sys
page = Path(sys.argv[1]).read_text(encoding='utf-8')
assert '<main id="stage">' in page, 'missing app stage'
assert 'prefers-reduced-motion' in page, 'missing reduced-motion support'
assert 'trackUi(' in page, 'missing telemetry hook'
assert 'friendlyError(' in page, 'missing graceful error UI'
assert 'paperProvenance(' in page, 'missing source provenance renderer'
scripts = re.findall(r'<script>(.*?)</script>', page, flags=re.S)
assert scripts, 'missing inline application script'
Path(sys.argv[2]).write_text(scripts[-1], encoding='utf-8')
print('HTML structure checks passed')
PY
node --check "$TMP"
printf 'Inline JavaScript syntax checks passed\n'
