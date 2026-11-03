"""Central settings. Edit here, not inside the scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "gsm"          # juniors' folders: <serial>-<gsm>/*.jpg
NEW_RAW_DIR = ROOT / "data" / "raw" / "new_data"  # newly collected physical swatches
META_CSV = ROOT / "data" / "metadata.csv"        # built by prepare_data.py
REVIEW_CSV = ROOT / "data" / "swatch_review.csv"  # your by-eye verdicts on swatch pairs flagged as conflicts
OUT_DIR = ROOT / "outputs"

SEED = 42
N_FOLDS = 5

# How to keep physical samples apart in cross-validation:
#   "folder" -> each <serial>-<gsm> folder is one swatch (swatch-wise split)
#   "gsm"    -> folders with the SAME GSM value are kept together, in case they are
#               pieces of the same fabric (stricter; guards against fabric-level leakage)
GROUP_BY = "gsm"

# Near-duplicate removal: frames inside one swatch whose perceptual hashes differ by
# <= this many bits (out of 64) are treated as the same frame and only one is kept.
DHASH_MAX_DIST = 4

# Image geometry. Raw frames are 640x480. We downscale by a FIXED factor (never a random
# scale) so one pixel always covers the same physical area - yarn spacing is the signal.
SCALE = 0.7          # juniors' frames: 640x480 -> 448x336
# Resize factor per local collection, so 1 mm is the same number of pixels in every photo.
# Set "new_data" from the output of:  python src/check_scale.py
COLLECTION_SCALE = {"junior": SCALE, "new_data": SCALE}
CROP = 224           # ResNet input size; random crops in training, 5 fixed crops at test

# Model / training
BACKBONE = "resnet18"        # or "efficientnet_b0"
FREEZE_UPTO = "layer2"       # resnet18: conv1,bn1,layer1,layer2 frozen; layer3,layer4,head trained
EPOCHS = 40
BATCH_SIZE = 16
LR_HEAD = 1e-3
LR_BACKBONE = 1e-4
WEIGHT_DECAY = 1e-4
LOSS = "mse"                 # "mse" (as in methodology) or "huber"
NUM_WORKERS = 2
