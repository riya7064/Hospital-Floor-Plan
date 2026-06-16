import cv2
import numpy as np
import glob

# -------------------------
# Load floor plan
# -------------------------
img = cv2.imread(
    r"C:\Users\riyar\Desktop\hospital_floor_plans\floor_counter_v2\data\3.jpg.jpeg",
    0
)

img_draw = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

threshold = 0.50

boxes = []
scores = []

# -------------------------
# Template Matching
# -------------------------
for template_path in glob.glob(
    r"C:\Users\riyar\Desktop\hospital_floor_plans\floor_counter_v2\templates_aug\chair_*.jpeg"
):

    template_original = cv2.imread(template_path, 0)

    print(f"\nProcessing: {template_path}")

    # Multiple scales
    for scale in [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3]:

        template = cv2.resize(
            template_original,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA
        )

        h, w = template.shape

        # Skip if template becomes larger than image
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

        locations = np.where(result >= threshold)

        for pt in zip(*locations[::-1]):

            score = float(result[pt[1], pt[0]])

            boxes.append([
                pt[0],
                pt[1],
                w,
                h
            ])

            scores.append(score)

print("\nRaw detections:", len(boxes))

# -------------------------
# Non-Max Suppression
# -------------------------
indices = cv2.dnn.NMSBoxes(
    boxes,
    scores,
    score_threshold=threshold,
    nms_threshold=0.3
)

if len(indices) > 0:

    for idx in indices.flatten():

        x, y, w, h = boxes[idx]

        cv2.rectangle(
            img_draw,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

    print("Final detections:", len(indices))

else:
    print("Final detections: 0")

# -------------------------
# Save Result
# -------------------------
output_path = "icu_detection_result.jpg"

cv2.imwrite(
    output_path,
    img_draw
)

print(f"\nSaved result to: {output_path}")
print(result.max())
print(template.shape)