import cv2
import numpy as np
import os


# --------------------------------------------------
# NON MAX SUPPRESSION
# --------------------------------------------------

def nms(boxes, overlap_thresh=0.3):

    if len(boxes) == 0:
        return []

    boxes = np.array(boxes)

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    area = (x2 - x1 + 1) * (y2 - y1 + 1)
    idxs = np.argsort(y2)

    pick = []

    while len(idxs) > 0:

        last = len(idxs) - 1
        i = idxs[last]

        pick.append(i)

        xx1 = np.maximum(x1[i], x1[idxs[:last]])
        yy1 = np.maximum(y1[i], y1[idxs[:last]])
        xx2 = np.minimum(x2[i], x2[idxs[:last]])
        yy2 = np.minimum(y2[i], y2[idxs[:last]])

        w = np.maximum(0, xx2 - xx1)
        h = np.maximum(0, yy2 - yy1)

        overlap = (w * h) / area[idxs[:last]]

        idxs = np.delete(
            idxs,
            np.concatenate(
                ([last], np.where(overlap > overlap_thresh)[0])
            )
        )

    return boxes[pick]


# --------------------------------------------------
# PILLOW CHECK
# --------------------------------------------------

def pillow_exists(thresh, x, y, w, h):

    regions = [

        # above mattress
        (
            max(0, x - 20),
            max(0, y - 50),
            min(thresh.shape[1], x + w + 20),
            min(thresh.shape[0], y + 20)
        ),

        # below mattress
        (
            max(0, x - 20),
            max(0, y + h - 20),
            min(thresh.shape[1], x + w + 20),
            min(thresh.shape[0], y + h + 60)
        )
    ]

    for rx1, ry1, rx2, ry2 in regions:

        roi = thresh[ry1:ry2, rx1:rx2]

        contours, _ = cv2.findContours(
            roi,
            cv2.RETR_LIST,
            cv2.CHAIN_APPROX_SIMPLE
        )

        for cnt in contours:

            area = cv2.contourArea(cnt)

            if area < 30:
                continue

            px, py, pw, ph = cv2.boundingRect(cnt)

            if (
                0.25*w <= pw <= 1.2*w and
                ph <= 0.35*h
            ):
                return True

    return False


# --------------------------------------------------
# DETECTOR
# --------------------------------------------------

def detect_beds(image_path, output_dir):
    """
    Detect beds (mattress + pillow contour heuristic) in a floor plan image.

    Parameters
    ----------
    image_path : path to the floor plan image
    output_dir : folder to save bed_detection_result.jpg into
                 (created if it doesn't exist)

    Returns
    -------
    int : number of beds detected
    """

    os.makedirs(output_dir, exist_ok=True)

    img = cv2.imread(image_path)

    if img is None:
        raise FileNotFoundError(image_path)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # --------------------------------------------------
    # BINARIZE
    # --------------------------------------------------

    thresh = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        5
    )

    # --------------------------------------------------
    # THICKEN THIN LINES
    # --------------------------------------------------

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (3, 3)
    )

    thresh = cv2.dilate(
        thresh,
        kernel,
        iterations=2
    )

    # --------------------------------------------------
    # CONTOURS
    # --------------------------------------------------

    contours, _ = cv2.findContours(
        thresh,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    mattresses = []

    # --------------------------------------------------
    # FIND BED CANDIDATES
    # --------------------------------------------------

    for cnt in contours:

        area = cv2.contourArea(cnt)

        if area < 300:
            continue

        peri = cv2.arcLength(cnt, True)

        approx = cv2.approxPolyDP(
            cnt,
            0.03 * peri,
            True
        )

        if len(approx) < 4:
            continue

        x, y, w, h = cv2.boundingRect(cnt)

        aspect = w / float(h)

        score = 0

        # width
        if 50 <= w <= 95:
            score += 4
        elif 35 <= w <= 110:
            score += 2

        # height
        if 120 <= h <= 190:
            score += 4
        elif 80 <= h <= 220:
            score += 2

        # aspect ratio
        if 0.35 <= aspect <= 0.75:
            score += 3
        elif 0.25 <= aspect <= 0.9:
            score += 1

        # reject skinny stair treads
        if w < 45:
            continue

        if score < 10:
            continue

        mattresses.append({
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "score": score
        })

    print("Mattress candidates:", len(mattresses))

    # --------------------------------------------------
    # PILLOW VERIFICATION
    # --------------------------------------------------

    beds = []

    for bed in mattresses:

        x = bed["x"]
        y = bed["y"]
        w = bed["w"]
        h = bed["h"]

        score = bed["score"]

        pillow_found = pillow_exists(
            thresh,
            x,
            y,
            w,
            h
        )

        if pillow_found:
            score += 6
        else:
            score -= 1

        if score >= 10:

            print(
                f"BED -> x={x} y={y} "
                f"w={w} h={h} "
                f"pillow={pillow_found}"
            )

            beds.append(
                (
                    x,
                    y,
                    x + w,
                    y + h
                )
            )

    # --------------------------------------------------
    # NMS
    # --------------------------------------------------

    beds = nms(beds, 0.3)

    # --------------------------------------------------
    # REMOVE STAIRCASE ROWS
    # --------------------------------------------------

    filtered_beds = []

    for i, box in enumerate(beds):

        x1, y1, x2, y2 = box

        cx = (x1+x2)//2
        cy = (y1+y2)//2

        neighbors_same_row = 0

        for j, other in enumerate(beds):

            if i == j:
                continue

            ox1, oy1, ox2, oy2 = other

            ocy = (oy1+oy2)//2

            if abs(cy-ocy) < 25:
                neighbors_same_row += 1

        # staircase usually creates 10-20 rectangles
        if neighbors_same_row > 5:
            continue

        filtered_beds.append(box)

    beds = filtered_beds

    print("Beds detected:", len(beds))

    # --------------------------------------------------
    # DRAW
    # --------------------------------------------------

    result = img.copy()

    for bed in mattresses:

        cv2.rectangle(
            result,
            (bed["x"], bed["y"]),
            (bed["x"] + bed["w"], bed["y"] + bed["h"]),
            (255, 0, 0),
            1
        )

    # NOTE - bugfix: the original code drew (x1, y1, x2, y2) here, but
    # those variables were leftovers from the LAST iteration of the
    # staircase-filter loop above, not the final accepted beds. This now
    # correctly draws every box in the final, filtered `beds` list.
    for box in beds:

        x1, y1, x2, y2 = box

        cv2.rectangle(
            result,
            (int(x1), int(y1)),
            (int(x2), int(y2)),
            (0, 255, 0),
            2
        )

    out_path = os.path.join(output_dir, "bed_detection_result.jpg")

    cv2.imwrite(out_path, result)

    print(f"Saved {out_path}")

    return len(beds)


# --------------------------------------------------
# No __main__ block here on purpose — this module only exposes
# detect_beds(). All file paths, folders, and run configuration live
# in main.py.
# --------------------------------------------------