#!/usr/bin/env bash
# Recall A/B on LongMemEval-S (balanced, stratified by question_type): the new biomem
# recall system (working-memory window + RRF + bge-reranker) vs the flat-RAG baseline.
# Judges both with the upstream GPT-4o judge and prints per-category accuracy.
#
# Usage:
#   bash biomem/run_recall_ab.sh            # n=70, biomem vs flat
#   bash biomem/run_recall_ab.sh 40         # smaller/cheaper n
#   ABLATIONS=1 bash biomem/run_recall_ab.sh   # also run window-only / reranker-only
#
# Needs OPENAI_API_KEY (or ~/.openai_key) for extraction+reader+judge. Embeddings + the
# reranker run locally/free. Compare the biomem overall + per-category to A4 = 0.729.

set -eu
cd "$(dirname "$0")/.."                       # repo root
PY=.venv/bin/python
N="${1:-70}"
DATA=biomem/data/longmemeval_s_cleaned.json
JUDGE=../LongMemEval/src/evaluation/evaluate_qa.py
HYP=biomem/data

# --- keys / provider -------------------------------------------------------------------
if [ -z "${OPENAI_API_KEY:-}" ] && [ -f "$HOME/.openai_key" ]; then
  export OPENAI_API_KEY="$(cat "$HOME/.openai_key")"
fi
[ -n "${OPENAI_API_KEY:-}" ] || { echo "ERROR: no OPENAI_API_KEY (and no ~/.openai_key)"; exit 1; }
unset BIOMEM_EMBED_PROVIDER                   # force local bge embedder (isolate the change)
[ -f "$DATA" ]  || { echo "ERROR: missing $DATA"; exit 1; }
[ -f "$JUDGE" ] || { echo "ERROR: missing judge at $JUDGE (clone LongMemEval next to the repo)"; exit 1; }

judge () {   # <hyp.jsonl> <label>
  echo
  echo "==================== JUDGE: $2 ($1) ===================="
  $PY "$JUDGE" gpt-4o "$1" "$DATA" 2>&1 | tail -n 15 || echo "(judge failed for $1)"
}

echo "############################################################"
echo " Recall A/B | LongMemEval-S | n=$N balanced | local bge embedder"
echo "############################################################"

# --- arms ------------------------------------------------------------------------------
echo; echo ">>> BIOMEM ARM (working-memory window + RRF + bge-reranker)"
$PY -m biomem.eval_lme --data "$DATA" --variant s --n "$N" --balanced

echo; echo ">>> FLAT BASELINE ARM (episodic-only RAG)"
$PY -m biomem.eval_lme --data "$DATA" --variant s --n "$N" --balanced --baseline

judge "$HYP/hyp_s_biomem_bal.jsonl" "biomem (window+reranker)"
judge "$HYP/hyp_s_flat_bal.jsonl"   "flat baseline"

# --- optional ablations (attribute the delta) ------------------------------------------
if [ "${ABLATIONS:-0}" = "1" ]; then
  echo; echo ">>> ABLATION A: reranker OFF (RRF order only), window ON"
  BIOMEM_RERANK=0 $PY -m biomem.eval_lme --data "$DATA" --variant s --n "$N" --balanced
  mv "$HYP/hyp_s_biomem_bal.jsonl" "$HYP/hyp_s_biomem_bal_norerank.jsonl"
  judge "$HYP/hyp_s_biomem_bal_norerank.jsonl" "no-reranker"

  echo; echo ">>> ABLATION B: window OFF, reranker ON"
  BIOMEM_WINDOW=0 $PY -m biomem.eval_lme --data "$DATA" --variant s --n "$N" --balanced
  mv "$HYP/hyp_s_biomem_bal.jsonl" "$HYP/hyp_s_biomem_bal_nowindow.jsonl"
  judge "$HYP/hyp_s_biomem_bal_nowindow.jsonl" "no-window"
fi

echo
echo "############################################################"
echo " DONE. Eval-result files saved next to each hyp_*.jsonl."
echo " Compare biomem overall + per-category vs A4 baseline 0.729 / flat 0.457."
echo "############################################################"
