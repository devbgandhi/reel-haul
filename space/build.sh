#!/usr/bin/env bash
# Assemble a folder that can be pushed as-is to a Hugging Face Space:
#   bash space/build.sh && cd build/space && git init && git remote add origin \
#     https://huggingface.co/spaces/<user>/<space> && git add . && git commit -m deploy && git push
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=build/space
for f in models/best.pt models/pca_512_TF2.npz; do
  [[ -f $f ]] || { echo "missing $f (train on Kaggle / run 'make pca' first)"; exit 1; }
done
rm -rf "$OUT" && mkdir -p "$OUT/models"
cp space/README.md space/requirements.txt space/packages.txt "$OUT/"
cp app/gradio_app.py "$OUT/app.py"
cp -R configs "$OUT/configs"
rsync -a --exclude '__pycache__' --exclude '*.egg-info' src "$OUT/"
cp models/best.pt models/pca_512_TF2.npz "$OUT/models/"
# HF Spaces stores files > 10 MB with Git LFS; the PCA file is ~8 MB, best.pt a few MB.
echo "Built $OUT:"; du -sh "$OUT"/* | sed 's/^/  /'
