"""
Hospital Floor-Plan Object Counter — combined pipeline
========================================================
Runs all three detectors on one floor-plan image:

  1. bed_detect.py          -> mattress + pillow contour heuristic
  2. icu_bed_detect.py      -> ICU bed template matching
  3. chair_table_detect.py  -> chair/table template matching + ROI logic

Every result image (bed_detection_result.jpg, icu_detection_result.jpg,
result.jpg + debug_*.jpg) plus a summary.json get written into a single
output folder.

This file does NOT contain any detection logic itself — it only calls
the three modules. Keep bed_detect.py, icu_bed_detect.py and
chair_table_detect.py in the same folder as this file (or on PYTHONPATH).

Usage
-----
    python main.py --image data/8.jpg.jpeg

    python main.py ^
        --image data/11.jpg ^
        --templates templates ^
        --templates_aug templates_aug ^
        --output output

If you don't pass --templates / --templates_aug / --output, they default
to "templates", "templates_aug" and "output" folders next to this script
(matching the folder layout you already have).
"""

import os
import json
import argparse
from datetime import datetime

import bed_detect
import icu_bed_detect
import chair_table_detect


def run_pipeline(
    image_path,
    output_dir="output",
    templates_dir="templates",
    templates_aug_dir="templates_aug",
    chair_template_prefix=None,
    table_template_prefix=None,
    icu_template_glob=None,
    debug_prefix="debug",
    chair_threshold=0.70,
    table_threshold=0.75,
    icu_threshold=0.50,
):
    """
    Run bed / ICU-bed / chair-table detection on a single image and save
    every output image + a JSON summary into output_dir.

    Returns
    -------
    dict : counts + paths, also written to output_dir/summary.json
    """

    os.makedirs(output_dir, exist_ok=True)

    if chair_template_prefix is None:
        chair_template_prefix = os.path.join(templates_dir, "chair_")
    if table_template_prefix is None:
        table_template_prefix = os.path.join(templates_dir, "table_")
    if icu_template_glob is None:
        icu_template_glob = os.path.join(templates_aug_dir, "bed_*.jpeg")

    summary = {
        "image": image_path,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }

    # --------------------------------------------------
    # 1. Beds (mattress + pillow contour heuristic)
    # --------------------------------------------------
    print("=" * 60)
    print("STEP 1/3 - Bed detection")
    print("=" * 60)

    try:
        bed_count = bed_detect.detect_beds(
            image_path,
            output_dir=output_dir,
        )
    except Exception as e:
        print(f"  Bed detection failed: {e}")
        bed_count = None

    summary["beds"] = bed_count

    # --------------------------------------------------
    # 2. ICU beds (template matching)
    # --------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 2/3 - ICU bed detection")
    print("=" * 60)

    try:
        icu_count = icu_bed_detect.detect_icu_beds(
            image_path,
            template_glob=icu_template_glob,
            output_dir=output_dir,
            threshold=icu_threshold,
        )
    except Exception as e:
        print(f"  ICU bed detection failed: {e}")
        icu_count = None

    summary["icu_beds"] = icu_count

    # --------------------------------------------------
    # 3. Chairs + tables
    # --------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 3/3 - Chair / table detection")
    print("=" * 60)

    try:
        chairs, tables, groups = chair_table_detect.detect(
            image_path=image_path,
            chair_template_prefix=chair_template_prefix,
            table_template_prefix=table_template_prefix,
            output_dir=output_dir,
            debug_prefix=debug_prefix,
            chair_threshold=chair_threshold,
            table_threshold=table_threshold,
        )
        chair_count = len(chairs)
        table_count = len(tables)
        group_count = len(groups)
    except Exception as e:
        print(f"  Chair/table detection failed: {e}")
        chair_count = table_count = group_count = None

    summary["chairs"] = chair_count
    summary["tables"] = table_count
    summary["chair_table_groups"] = group_count

    # --------------------------------------------------
    # Write combined summary
    # --------------------------------------------------
    summary_path = os.path.join(output_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)
    for k, v in summary.items():
        print(f"  {k:>20}: {v}")
    print(f"\nAll result images + summary.json saved to: {output_dir}")

    return summary


def parse_args():
    p = argparse.ArgumentParser(
        description="Run bed / ICU-bed / chair-table detectors on one floor plan image."
    )
    p.add_argument("--image", required=True, help="Path to the floor plan image")
    p.add_argument("--output", default="output", help="Folder to save all result images + summary.json")
    p.add_argument("--templates", default="templates", help="Folder with chair_*/table_* template images")
    p.add_argument("--templates_aug", default="templates_aug", help="Folder with bed_* templates for ICU detection")
    p.add_argument("--debug_prefix", default="debug", help="Filename prefix for chair/table debug images")
    p.add_argument("--chair_threshold", type=float, default=0.70)
    p.add_argument("--table_threshold", type=float, default=0.75)
    p.add_argument("--icu_threshold", type=float, default=0.50)
    return p.parse_args()


if __name__ == "__main__":

    args = parse_args()

    run_pipeline(
        image_path=args.image,
        output_dir=args.output,
        templates_dir=args.templates,
        templates_aug_dir=args.templates_aug,
        debug_prefix=args.debug_prefix,
        chair_threshold=args.chair_threshold,
        table_threshold=args.table_threshold,
        icu_threshold=args.icu_threshold,
    )