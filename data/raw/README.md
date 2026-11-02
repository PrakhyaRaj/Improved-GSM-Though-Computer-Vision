# Locally collected fabric GSM dataset

## Collections and storage

- `gsm/`: the juniors' original collection, 37 physical swatches and 198 raw images.
- `new_data/`: the additional collection captured on 2 November 2026, 27 physical swatches (serials 32-58) and 135 raw images, five per swatch. All new images are 640 x 480 pixels, saved as JPG.
- Combined raw collection: 64 swatches and 333 images before duplicate/conflict filtering.
- FabricNet is a separate online dataset, not part of either local collection or this raw-data merge.

Each `<serial>-<gsm>/` folder represents one physical swatch. The integer after the hyphen is its GSM label. Original photographs and filenames are retained in their respective collection directories.

## New collection: microscope setup

**The distance from the microscope tip to the cloth was 3.5 cm (35 mm).** This is the user-reported capture distance for `new_data/`; the juniors' capture distance has not been confirmed.

The following specifications are transcribed from the microscope packaging photograph supplied by the collector. They describe the product, rather than measured capture settings:

| Item | Packaging specification |
| --- | --- |
| Product description | Digital Microscope / USB Digital Microscope |
| Image sensor | CMOS |
| Focusing range | 0-40 mm |
| Transmission rate | 26 FPS |
| Interface | USB 3.0 / 2.0 / 1.1 |
| Photo format | JPG |
| Video format | AVI |
| Listed dimensions | 14.3 x 9.8 x 4.6 cm |
| Listed operating systems | Android 6.0+; Windows XP / 7 / 8 / 10+; Mac OS X 10.5+ |

The brand, exact model number, magnification used, and calibrated field of view are not established by the supplied photograph. The 3.5 cm tip-to-cloth distance and matching pixel resolution do not by themselves establish that the new and junior images have the same physical image scale.

## Combined metadata

From the project root, run `python src/prepare_data.py` to rebuild `data/metadata.csv` from both `gsm/` and `new_data/`. The `collection` column records `junior` or `new_data`, while `image` retains the original project-relative path. FabricNet is not read by this command.

The preparation step checks exact/near duplicates and cross-swatch conflicts, marks excluded frames using `keep` and `drop_reason`, and recomputes both grouped cross-validation fold assignments. No raw photographs are deleted. Inspect these flags before training.

### Merge validation (2 November 2026)

| Collection | Swatches | Raw images | Images retained by existing filter |
| --- | --- | --- | --- |
| Juniors (`gsm/`) | 37 | 198 | 194 |
| New collection (`new_data/`) | 27 | 135 | 122 |
| Combined | 64 | 333 | 316 |

All 64 swatches retain at least one image. All image paths were verified, original junior image hashes match the pre-merge metadata, and both swatch-wise and GSM-wise fold grouping checks passed. The default dataset loader successfully reads all 316 retained local images.

The existing perceptual-hash filter flags 17 images as `cross_swatch_conflict`: four existing junior images in `3-100` and `4-102`, plus 13 new images in `36-141` (2), `41-156` (1), `42-147` (3), `52-226` (3), and `53-224` (4). These new flags are potential conflicts, not confirmed duplicate photographs or confirmed incorrect GSM labels. A coarse perceptual hash can match different repeating fabric textures; manually review these exclusions before model training. All flagged originals remain available in their sample folders.

The original 198-row metadata was preserved as `data/metadata_before_new_data.csv` before the merge. Existing trained models and saved evaluation outputs describe the earlier dataset; results must be regenerated for the expanded dataset and its new folds. The model's existing `source='junior'` category covers both local collections; `collection` records their separate provenance.
