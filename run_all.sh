#!/usr/bin/env bash
# Full experiment, in order. Run from the project root:  bash run_all.sh
set -e
python src/prepare_data.py                                   # 1. metadata, dedup, folds
python src/baselines.py --group gsm                          # 2. baselines (strict grouping)
python src/baselines.py --group folder                       #    baselines (swatch-wise)
python src/train_cv.py --group gsm                           # 3. CNN, ResNet-18 (strict)
python src/train_cv.py --group folder                        #    CNN, ResNet-18 (swatch-wise)
python src/train_cv.py --group gsm --backbone efficientnet_b0   #  EfficientNet-B0 comparison
python src/evaluate.py                                       # 4. table + plots
python src/train_final.py                                    # 5. deployment model
