import cv2
import os
from pathlib import Path
import numpy as np

input_dir = r"C:\Users\riyar\Desktop\hospital_floor_plans\floor_counter_v2\templates"
output_dir = r"C:\Users\riyar\Desktop\hospital_floor_plans\floor_counter_v2\templates_aug"

os.makedirs(output_dir, exist_ok=True)

for file in Path(input_dir).glob("*.jpeg"):

    img = cv2.imread(str(file))

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Contrast enhancement (CLAHE)
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )
    enhanced = clahe.apply(gray)

    # Mild sharpening
    kernel = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ])

    enhanced = cv2.filter2D(
        enhanced,
        -1,
        kernel
    )

    name = file.stem

    rotations = {
        "rot0": img,
        "rot90": cv2.rotate(enhanced, cv2.ROTATE_90_CLOCKWISE),
        "rot180": cv2.rotate(enhanced, cv2.ROTATE_180),
        "rot270": cv2.rotate(enhanced, cv2.ROTATE_90_COUNTERCLOCKWISE)
    }

    for suffix, rotated in rotations.items():

        save_path = os.path.join(
            output_dir,
            f"{name}_{suffix}.jpeg"
        )

        cv2.imwrite(save_path, rotated)

print("Done!")