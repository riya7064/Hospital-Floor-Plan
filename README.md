# Hospital Floor-Plan Object Counter

Detects **beds**, **ICU beds**, **chairs**, and **tables** on a hospital floor-plan
image and saves annotated result images + a JSON summary.

`main.py` is the only file you run. It is also the only file that contains
any file paths, folder names, or filenames — `bed_detect.py`,
`icu_bed_detect.py`, and `chair_table_detect.py` are pure logic modules with
no hardcoded paths anywhere in them.

---

## 1. Folder layout

Put all four `.py` files in the same folder, alongside your data:

```
floor_counter_v2/
│
├── main.py                  ← run this
├── bed_detect.py
├── icu_bed_detect.py
├── chair_table_detect.py
│
├── data/                    ← your floor plan images go here
│   └── 8.jpg.jpeg
│
├── templates/                ← chair & table template images
│   ├── chair_01.jpg
│   ├── chair_02.jpg
│   ├── table_01.jpg
│   └── table_02.jpg
│
├── templates_aug/            ← ICU bed template images
│   └── bed_01.jpeg
│
└── output/                   ← created automatically, all results land here
```

Template filenames **must** start with `chair_`, `table_`, or `bed_` —
that prefix is how each detector finds its own templates.

---

## 2. Install requirements

```
pip install opencv-python numpy
```

---

## 3. Running it

The only thing you must always provide is `--image`, pointing at the floor
plan you want to analyze. Everything else has a default.

```
python main.py --image data\8.jpg.jpeg
```

With a full path (quote it if it contains spaces):

```
python main.py --image "C:\Users\riyar\Desktop\hospital_floor_plans\floor_counter_v2\data\8.jpg.jpeg"
```

### All available flags

| Flag                | Default          | What it does                                              |
|----------------------|------------------|-------------------------------------------------------------|
| `--image`            | *(required)*     | Path to the floor plan image to analyze                    |
| `--output`           | `output`         | Folder where all result images + `summary.json` are saved  |
| `--templates`        | `templates`      | Folder containing `chair_*` and `table_*` template images  |
| `--templates_aug`    | `templates_aug`  | Folder containing `bed_*` template images for ICU detection|
| `--debug_prefix`     | `debug`          | Filename prefix for chair/table debug images               |
| `--chair_threshold`  | `0.70`           | Match confidence threshold for chairs (0–1, higher = stricter) |
| `--table_threshold`  | `0.75`           | Match confidence threshold for tables (0–1, higher = stricter) |
| `--icu_threshold`    | `0.50`           | Match confidence threshold for ICU beds (0–1, higher = stricter) |

Example overriding everything:

```
python main.py ^
    --image data\11.jpg ^
    --templates templates ^
    --templates_aug templates_aug ^
    --output output ^
    --chair_threshold 0.72 ^
    --table_threshold 0.78 ^
    --icu_threshold 0.55
```

(`^` is the Windows line-continuation character — on Mac/Linux use `\` instead.)

---

## 4. What each file does

**`main.py`**
The only entry point. Reads the CLI flags above, then calls the three
detectors below in order on the same image, and writes everything to one
output folder. Contains zero detection logic itself.

**`bed_detect.py`** → `detect_beds(image_path, output_dir)`
Finds regular beds using a shape heuristic: looks for mattress-sized
rectangles, then checks for a pillow-shaped blob just above or below each
candidate to confirm it's really a bed (filters out staircases and other
rectangle clutter). No template images needed.

**`icu_bed_detect.py`** → `detect_icu_beds(image_path, template_glob, output_dir, threshold)`
Finds ICU beds using multi-scale template matching against your
`templates_aug/bed_*` images, then rejects matches that are just plain
empty rectangles (e.g. furniture outlines with no internal detail).

**`chair_table_detect.py`** → `detect(image_path, chair_template_prefix, table_template_prefix, output_dir, debug_prefix, ...)`
First isolates the actual floor-plan area by detecting and excluding
title-block/schedule strips along the image edges, then runs multi-scale,
multi-rotation template matching for chairs and tables inside that area
only, and finally groups nearby chairs with their nearest table.

---

## 5. What you get in `output/`

| File                          | What it is                                                   |
|--------------------------------|---------------------------------------------------------------|
| `bed_detection_result.jpg`     | Floor plan with detected beds boxed in green                 |
| `icu_detection_result.jpg`     | Floor plan with detected ICU beds boxed in green + score     |
| `result.jpg`                   | Floor plan with chairs (orange), tables (green), and chair–table links, plus a summary line |
| `debug_0_strip_mask.jpg`       | Title-block/schedule strips that were excluded from the search area |
| `debug_1_binary.jpg`           | Binarized ink image used to find the floor-plan boundary     |
| `debug_2_closed.jpg`           | After morphological closing (rooms filled in)                |
| `debug_3_mask.jpg`             | Final floor-plan area mask used to restrict chair/table search |
| `debug_4_roi_overlay.jpg`      | Original image with the detected floor-plan boundary drawn on it |
| `debug_heatmap_chairs.jpg`     | Match-confidence heatmap for chairs (for tuning `--chair_threshold`) |
| `debug_heatmap_tables.jpg`     | Match-confidence heatmap for tables (for tuning `--table_threshold`) |
| `summary.json`                 | `{"image": ..., "beds": N, "icu_beds": N, "chairs": N, "tables": N, "chair_table_groups": N}` |

---

## 6. Tuning tips

If a count is too high (false positives), **raise** the matching threshold
for that object (e.g. `--chair_threshold 0.78`). If a count is too low
(missed detections), **lower** the threshold (e.g. `--chair_threshold 0.62`)
or check that your template image actually matches the symbol style used
in that floor plan. The `debug_heatmap_*.jpg` files are the fastest way to
see why a threshold is or isn't catching a symbol — bright (red/yellow)
regions are high-confidence matches, so compare where the bright spots
sit relative to where the real chairs/tables are on the plan.

If `chairs`, `tables`, or `icu_beds` come back as `0`, check the matching
`templates*` folder actually contains files starting with the expected
prefix (`chair_`, `table_`, or `bed_`) and a supported extension
(`.jpg`, `.jpeg`, or `.png`).