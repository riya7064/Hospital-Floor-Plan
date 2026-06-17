import cv2
import numpy as np
import glob
import os


# -------------------------
# Rectangle Rejection Filter
# -------------------------
def is_simple_rectangle(roi):

    _, thresh = cv2.threshold(
        roi,
        200,
        255,
        cv2.THRESH_BINARY_INV
    )

    contours, hierarchy = cv2.findContours(
        thresh,
        cv2.RETR_TREE,
        cv2.CHAIN_APPROX_SIMPLE
    )

    large_contours = [
        c for c in contours
        if cv2.contourArea(c) > 20
    ]

    # Simple rectangles usually contain only
    # one outer contour and very little detail.
    if len(large_contours) <= 2:
        return True

    return False


# -------------------------
# Detector
# -------------------------
def detect_icu_beds(
    image_path,
    template_glob,
    output_dir,
    threshold=0.50,
    nms_threshold=0.3,
    scales=(0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3),
):
    """
    Detect ICU beds via multi-scale template matching.

    Parameters
    ----------
    image_path     : path to the floor plan image
    template_glob  : glob pattern for bed templates,
                      e.g. r"...\\templates_aug\\bed_*.jpeg"
    output_dir     : folder to save icu_detection_result.jpg into
                      (created if it doesn't exist)
    threshold      : TM_CCOEFF_NORMED score threshold (0-1)
    nms_threshold  : overlap threshold for NMS
    scales         : scale factors to resize each template by

    Returns
    -------
    int : number of ICU beds detected
    """

    os.makedirs(output_dir, exist_ok=True)

    # -------------------------
    # Load floor plan
    # -------------------------
    img = cv2.imread(image_path, 0)

    if img is None:
        raise FileNotFoundError(image_path)

    img_draw = cv2.cvtColor(
        img,
        cv2.COLOR_GRAY2BGR
    )

    boxes = []
    scores = []

    # -------------------------
    # Template Matching
    # -------------------------
    template_paths = glob.glob(template_glob)

    if not template_paths:
        print(f"WARNING: no templates matched: {template_glob}")

    for template_path in template_paths:

        template_original = cv2.imread(
            template_path,
            0
        )

        if template_original is None:
            print(f"  Could not load template: {template_path}")
            continue

        print(f"\nProcessing: {template_path}")

        for scale in scales:

            template = cv2.resize(
                template_original,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_AREA
            )

            h, w = template.shape

            if h >= img.shape[0] or w >= img.shape[1]:
                continue

            result = cv2.matchTemplate(
                img,
                template,
                cv2.TM_CCOEFF_NORMED
            )

            max_score = result.max()

            print(
                f"Scale={scale:.1f}  MaxScore={max_score:.3f}"
            )

            locations = np.where(
                result >= threshold
            )

            for pt in zip(*locations[::-1]):

                x, y = pt

                roi = img[
                    y:y+h,
                    x:x+w
                ]

                # Reject simple rectangles
                if is_simple_rectangle(roi):
                    continue

                score = float(
                    result[y, x]
                )

                boxes.append([
                    x,
                    y,
                    w,
                    h
                ])

                scores.append(score)

    print("\nRaw detections:", len(boxes))

    # -------------------------
    # Non-Max Suppression
    # -------------------------
    final_count = 0

    # NOTE - bugfix: cv2.dnn.NMSBoxes raises an error when given an empty
    # list rather than returning one, so this is now guarded with
    # `if boxes:` before calling it (original code called it unconditionally).
    if boxes:

        indices = cv2.dnn.NMSBoxes(
            boxes,
            scores,
            score_threshold=threshold,
            nms_threshold=nms_threshold
        )

        if len(indices) > 0:

            final_count = len(indices)

            for idx in np.array(indices).flatten():

                x, y, w, h = boxes[idx]

                cv2.rectangle(
                    img_draw,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    img_draw,
                    f"{scores[idx]:.2f}",
                    (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (0, 0, 255),
                    1
                )

    print("Final detections:", final_count)

    # -------------------------
    # Save Result
    # -------------------------
    output_path = os.path.join(output_dir, "icu_detection_result.jpg")

    cv2.imwrite(
        output_path,
        img_draw
    )

    print(f"\nSaved result to: {output_path}")

    return final_count


# -------------------------
# No __main__ block here on purpose — this module only exposes
# detect_icu_beds(). All file paths, folders, and run configuration
# live in main.py.
# -------------------------