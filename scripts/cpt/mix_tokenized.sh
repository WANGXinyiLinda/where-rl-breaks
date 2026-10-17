#!/bin/bash
#SBATCH --job-name=mix_tokenized
#SBATCH --output=logs/%x.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --time=03:00:00
# Replay-mix corpus: env TARGETED (tokenized dir), REPLAY (tokenized dir), OUT (tokenized dir), TOTAL (sequences, default 244140).
set -e
cd "${VERL_DIR:?source scripts/env.sh first}"
  env PYTHONPATH="$(pwd)" python mining/mix_tokenized.py --targeted "$TARGETED" --replay "$REPLAY" --out "$OUT" --total "${TOTAL:-244140}" ${TARGETED_SEQS:+--targeted_seqs $TARGETED_SEQS}
