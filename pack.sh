#!/usr/bin/env bash
# ./pack.sh        -> lecturemcq_to_gpu.tar.gz   (code + audio + notes, for the GPU/LLM machine)
# ./pack.sh back   -> lecturemcq_results.tar.gz  (run on GPU machine: data/out only)
# Unpack on the other side with:  tar xzf <file>
set -e
cd "$(dirname "$0")"
if [ "$1" = back ]; then
  tar czf lecturemcq_results.tar.gz data/out
  echo "-> lecturemcq_results.tar.gz"
else
  tar czf lecturemcq_to_gpu.tar.gz lecturemcq.py .env.example README.md requirements.txt pack.sh \
      data/lecture.en.vtt data/out/lecture.whisper.srt \
      $(ls data/notes.* data/ref_*.txt 2>/dev/null)
  echo "-> lecturemcq_to_gpu.tar.gz"
fi
