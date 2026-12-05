#!/usr/bin/env bash
# Train both emotion models, one after the other (running them side by side would oversubscribe
# the CPU and slow both down):
#
#   1. commercial   models/            text only, commercially usable sources; its pretraining
#                                      (public-domain books in 58 languages) is shared with ...
#   2. research     models/research/   ... the research model: every text set, plus faces
#
#   scripts/train_models.sh                  # both, with the settings below
#   STEPS=300 EPOCHS=1 RL=20 scripts/train_models.sh    # a quick end-to-end check
#
# Each stage can be resumed after a crash or reboot: unikoodi emotion train --resume
# (with UNIKOODI_MODEL_DIR=models/research for the research model).
set -euo pipefail
cd "$(dirname "$0")/.."
UNIKOODI=${UNIKOODI:-.venv/bin/unikoodi}
STEPS=${STEPS:-6000}      # pretraining steps
EPOCHS=${EPOCHS:-3}       # supervised epochs
RL=${RL:-2000}            # reinforcement steps
MODELS=${UNIKOODI_MODEL_DIR:-models}

echo "== commercial model -> $MODELS ($(date))"
UNIKOODI_MODEL_DIR="$MODELS" "$UNIKOODI" emotion train --licence commercial \
    --pretrain-steps "$STEPS" --sft-epochs "$EPOCHS" --rl-steps "$RL" \
    2>&1 | tee "$MODELS/train.log"

echo "== research model (text and faces) -> $MODELS/research ($(date))"
mkdir -p "$MODELS/research"
UNIKOODI_MODEL_DIR="$MODELS/research" "$UNIKOODI" emotion train --licence research --pictures \
    --start sft --pretrained "$MODELS/pretrain.pt" --sft-epochs "$EPOCHS" --rl-steps "$RL" \
    2>&1 | tee "$MODELS/research/train.log"

echo "== both models trained; recolouring the books with the commercial model ($(date))"
"$UNIKOODI" corpus colour unit_library/books --model "$MODELS/emotion_color.pt" > "$MODELS/recolour.log" 2>&1
echo "== done ($(date))"
