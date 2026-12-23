#!/bin/bash
# make_all.sh - regenerate every number and every figure of the paper and the poster from the CSVs.
#
#   bash mfgen/paper/make_all.sh                                   # dev CSVs (numbers print orange)
#   bash mfgen/paper/make_all.sh --results mfgen/results/shakti \
#        --machine skylake_gold6148 --tag "PARAM Shakti" --final    # paper machine (numbers print black)
#
# Steps: paper_numbers.py -> numbers.tex + numbers.json
#        figs.py          -> figures/*.pdf (paper) and figures/*_poster.png (poster)
#        LaTeX build of main.tex in a temporary copy (cs-bridge if present, else latexmk/pdflatex)
#        list of poster numbers that changed against the previous numbers.json
# Nothing is copied by hand: change a CSV, rerun this, and the text, figures and poster all follow.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULTS="$HERE/../results"; MACHINE="dev_goldencove"; TAG="dev VM"; FINAL=""
while [ $# -gt 0 ]; do
  case "$1" in
    --results) RESULTS="$2"; shift 2 ;;
    --machine) MACHINE="$2"; shift 2 ;;
    --tag) TAG="$2"; shift 2 ;;
    --final) FINAL="--final"; shift ;;
    -h|--help) sed -n 2,12p "$0"; exit 0 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
PY="${PYTHON:-python3}"
PREV="$(mktemp)"; trap 'rm -f "$PREV"' EXIT
[ -f "$HERE/numbers.json" ] && cp "$HERE/numbers.json" "$PREV" || echo '{"numbers":{}}' > "$PREV"

echo "== 1/4 numbers"
"$PY" "$HERE/paper_numbers.py" --results "$RESULTS" --machine "$MACHINE" --out "$HERE" $FINAL

echo "== 2/4 figures (paper pdf, poster png)"
"$PY" "$HERE/figs.py" --results "$RESULTS" --machine "$MACHINE" --tag "$TAG" --out "$HERE/figures" 2>&1 \
  | grep -v -E "UserWarning|fig.legend\(" || true
"$PY" "$HERE/figs.py" --results "$RESULTS" --machine "$MACHINE" --tag "$TAG" --out "$HERE/figures" \
  --poster --fmt png 2>&1 | grep -v -E "UserWarning|fig.legend\(" || true

echo "== 3/4 LaTeX build check"
TMP="$(mktemp -d)"; cp "$HERE"/main.tex "$HERE"/refs.bib "$HERE"/numbers.tex "$TMP"/; cp -r "$HERE/figures" "$TMP/"
BRIDGE="${CS_BRIDGE:-$(ls -d /root/.claude/plugins/synced/*/claude-science/scripts/cs-bridge 2>/dev/null | head -1 || true)}"
LATEX_OK=0
if [ -n "$BRIDGE" ] && [ -x "$BRIDGE" ]; then
  "$BRIDGE" latex build "$TMP/main.tex" > "$TMP/build.out" 2>&1 || true
  tail -5 "$TMP/build.out"
elif command -v latexmk >/dev/null; then
  (cd "$TMP" && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex > build.out 2>&1) || true
elif command -v pdflatex >/dev/null; then
  (cd "$TMP" && pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex \
     && pdflatex -interaction=nonstopmode main.tex) > "$TMP/build.out" 2>&1 || true
else
  echo "no LaTeX route found (set CS_BRIDGE or install latexmk); build check skipped"; LATEX_OK=2
fi
if [ "$LATEX_OK" != 2 ]; then
  LOG="$(ls "$TMP"/main.log "$TMP"/*/main.log 2>/dev/null | head -1 || true)"
  PDF="$(ls "$TMP"/main.pdf "$TMP"/*/main.pdf 2>/dev/null | head -1 || true)"
  ERR=0; UND=0
  if [ -n "$LOG" ]; then ERR=$(grep -c '^!' "$LOG" || true); UND=$(grep -c -E 'Undefined control|undefined references' "$LOG" || true); fi
  if [ -n "$PDF" ] && [ "$ERR" = 0 ] && [ "$UND" = 0 ]; then
    echo "LaTeX OK: $(pdfinfo "$PDF" 2>/dev/null | awk '/^Pages/{print $2}') pages, 0 errors, 0 undefined ($TMP)"
  else
    echo "LaTeX FAILED: pdf=${PDF:-none} errors=$ERR undefined=$UND; see $TMP"; exit 1
  fi
fi

echo "== 4/4 poster numbers changed vs previous numbers.json"
"$PY" - "$PREV" "$HERE/numbers.json" <<'EOF'
import json, sys
old = json.load(open(sys.argv[1])).get("numbers", {})
new = json.load(open(sys.argv[2]))
nn = new["numbers"]
ch = [(k, old.get(k, {}).get("value"), v["value"]) for k, v in sorted(nn.items()) if old.get(k, {}).get("value") != v["value"]]
gone = sorted(set(old) - set(nn))
for k, a, b in ch:
    print(f"  {k:28s} {str(a):>18s} -> {b}   [{nn[k]['source']}]")
for k in gone:
    print(f"  {k:28s} removed")
print(f"{len(ch)} changed, {len(gone)} removed, {len(nn)} total; "
      f"static (not from a CSV): {', '.join(new['static']) or 'none'}; missing: {', '.join(new['missing']) or 'none'}")
if new["final"] is False:
    print("numbers are DEV (orange in the PDF); pass --final for the paper machine")
EOF
