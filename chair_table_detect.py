"""
Floor Plan Object Detector  —  v4
==================================
Key fix over v3:
  v3's ROI step would sometimes MERGE the floor-plan blob with an adjacent
  title-block / joinery-table region during the morphological close+dilate
  step (their ink gets bridged across a small gap), so the "largest
  contour" selected for the ROI included the title block too — and then
  chairs/tables were (correctly, but pointlessly) searched for inside the
  joinery table grid, the doors/windows schedule, the client/project info
  block, etc.

  v4 fixes this at the SOURCE, before any closing/dilation happens:

  STEP 0 (NEW) — detect_frame_strips():
      Title blocks, schedules and drawing-info boxes are always drawn
      with a continuous, unbroken straight border line running the full
      height (or width) of the strip they occupy. Interior building walls
      are NEVER unbroken like this — they're interrupted by doors, window
      openings, room divisions, etc. So: scan inward from each of the 4
      image edges for the first column/row whose ink coverage is >= 80%
      of the full image height/width. That marks the boundary of a
      title-block strip. Mask out everything beyond it (toward that edge)
      from the binary ink image BEFORE doing the close/dilate.

  This means the building blob can never get fused to the title block in
  the first place, regardless of how aggressive the closing kernel is.

  Everything else (NMS, merge, template matching, association, drawing)
  is unchanged from v3 except for minor robustness tweaks noted inline.

NOTE: this module has no __main__ block — output_dir, debug_prefix, the
image path and template prefixes are no longer hardcoded anywhere in
this file. All of that configuration lives in main.py, which calls
detect() with everything supplied explicitly.
"""

import cv2
import numpy as np
import glob
import os


# ─────────────────────────────────────────────────────────────────────────────
# NMS
# ─────────────────────────────────────────────────────────────────────────────

def non_max_suppression(boxes, overlap_thresh=0.3):
    if len(boxes) == 0:
        return np.array([])

    boxes = np.array(boxes, dtype=np.float32)
    x1, y1, x2, y2, scores = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3], boxes[:, 4]
    area = (x2 - x1 + 1) * (y2 - y1 + 1)
    idxs = np.argsort(scores)
    pick = []

    while len(idxs):
        i = idxs[-1]
        pick.append(i)
        xx1 = np.maximum(x1[i], x1[idxs[:-1]])
        yy1 = np.maximum(y1[i], y1[idxs[:-1]])
        xx2 = np.minimum(x2[i], x2[idxs[:-1]])
        yy2 = np.minimum(y2[i], y2[idxs[:-1]])
        w = np.maximum(0, xx2 - xx1 + 1)
        h = np.maximum(0, yy2 - yy1 + 1)
        inter = w * h
        iou = inter / (area[i] + area[idxs[:-1]] - inter + 1e-6)
        idxs = np.delete(idxs, np.concatenate(([len(idxs) - 1], np.where(iou > overlap_thresh)[0])))

    return boxes[pick]


def merge_nearby(boxes, dist=20):
    if len(boxes) == 0:
        return np.array([])

    boxes = list(boxes)
    used, merged = set(), []

    for i, b1 in enumerate(boxes):
        if i in used:
            continue
        cluster = [b1]
        used.add(i)
        c1 = np.array([(b1[0] + b1[2]) / 2, (b1[1] + b1[3]) / 2])

        for j, b2 in enumerate(boxes):
            if j in used or j <= i:
                continue
            c2 = np.array([(b2[0] + b2[2]) / 2, (b2[1] + b2[3]) / 2])
            if np.hypot(*(c1 - c2)) < dist:
                cluster.append(b2)
                used.add(j)

        cluster = np.array(cluster)
        merged.append(cluster[np.argmax(cluster[:, 4])])

    return np.array(merged)


def center(box):
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])


# ─────────────────────────────────────────────────────────────────────────────
# STEP 0 (NEW)  —  title-block / schedule-strip detection & exclusion
# ─────────────────────────────────────────────────────────────────────────────

def detect_frame_strips(
    gray,
    solid_run_frac=0.80,
    min_strip_frac=0.06,
    edge_margin_frac=0.03,
    inner_search_frac=0.6,
):
    """
    Find title-block / schedule-table strips abutting the image edges and
    return a binary exclusion mask (255 = exclude) plus a list of the
    strips found, for debugging/logging.

    Why this works
    ---------------
    A drawing's title block, door/window schedule, or project-info box is
    always drafted with a continuous straight border line that runs the
    FULL height (if it's a side strip) or FULL width (if it's a top/bottom
    strip) of the region it occupies.

    Interior building walls never do this: they're broken by doors,
    window openings, and room-to-room transitions. Dimension/leader lines
    don't do this either: they're short, and even the long ones rarely
    sit perfectly parallel to an edge for 80%+ of the page extent.

    So: scanning inward from each edge, the first column (or row) whose
    ink coverage hits >= solid_run_frac of the image's full height (or
    width) is almost certainly that border line. Everything from there to
    the edge is the excluded strip.

    Parameters
    ----------
    solid_run_frac    : fraction of full height/width that must be inked
                         for a column/row to count as a "solid frame line"
                         (0.80 = the line must be unbroken for at least
                         80% of the page — tune down slightly, e.g. 0.70,
                         if your scans have light/dashed border lines)
    min_strip_frac     : minimum strip width/height (as a fraction of
                         image width/height) for it to be worth excluding
                         — guards against accidentally excluding a 2px
                         sliver triggered by noise
    edge_margin_frac   : ignore this fraction of pixels right at the edge
                         before starting the scan (skips page-border
                         frame lines that aren't a title block, if any)
    inner_search_frac  : how far inward (as a fraction of width/height) to
                         search before giving up on that edge — keeps a
                         legitimate floor-plan wall near the centre from
                         ever being mistaken for a title-block border
    """
    h, w = gray.shape
    _, binary = cv2.threshold(gray, 210, 255, cv2.THRESH_BINARY_INV)
    bw = binary > 0

    col_frac = bw.sum(axis=0) / h
    row_frac = bw.sum(axis=1) / w

    mask = np.zeros((h, w), dtype=np.uint8)
    strips = []

    margin_w = int(w * edge_margin_frac)
    margin_h = int(h * edge_margin_frac)

    # right edge inward
    for x in range(w - 1 - margin_w, int(w * (1 - inner_search_frac)), -1):
        if col_frac[x] >= solid_run_frac:
            if (w - x) > w * min_strip_frac:
                mask[:, x:] = 255
                strips.append({"side": "right", "coord": int(x), "frac": float(col_frac[x])})
            break

    # left edge inward
    for x in range(margin_w, int(w * inner_search_frac)):
        if col_frac[x] >= solid_run_frac:
            if x > w * min_strip_frac:
                mask[:, :x] = 255
                strips.append({"side": "left", "coord": int(x), "frac": float(col_frac[x])})
            break

    # bottom edge inward
    for y in range(h - 1 - margin_h, int(h * (1 - inner_search_frac)), -1):
        if row_frac[y] >= solid_run_frac:
            if (h - y) > h * min_strip_frac:
                mask[y:, :] = 255
                strips.append({"side": "bottom", "coord": int(y), "frac": float(row_frac[y])})
            break

    # top edge inward
    for y in range(margin_h, int(h * inner_search_frac)):
        if row_frac[y] >= solid_run_frac:
            if y > h * min_strip_frac:
                mask[:y, :] = 255
                strips.append({"side": "top", "coord": int(y), "frac": float(row_frac[y])})
            break

    return mask, strips


# ─────────────────────────────────────────────────────────────────────────────
# ROI  —  robust polygon-based approach (v3 logic, now strip-aware)
# ─────────────────────────────────────────────────────────────────────────────

def find_floor_plan_contour(gray, image, debug_prefix):
    """
    Find the floor plan boundary as a filled polygon mask.

    Strategy
    --------
    0. (NEW) Detect title-block / schedule strips touching the image
       edges and zero them out of the ink image immediately, so they can
       never get fused to the building blob by the morphological close.
    1. Binarise dark ink.
    2. Large morphological close to fill interior rooms → building blob.
    3. Find external contours, keep only those with area > 8% of image.
    4. Among those, prefer the one whose centroid is closest to image
       centre (handles any remaining edge-anchored junk that survived
       step 0, e.g. a legend with no solid border).
    5. Approximate the contour with a polygon and fill it to make the mask.
    6. Re-apply the strip exclusion (belt-and-suspenders — approxPolyDP
       or the fill step can occasionally bulge back into a stripped
       region) and erode slightly inward so border annotations are
       excluded.

    Returns
    -------
    mask    : np.uint8 binary mask, 255 inside floor plan
    contour : the raw approximated polygon contour (for drawing)
    strips  : list of detected title-block/schedule strips (for logging)
    """
    h, w = gray.shape

    # ── 0. NEW: detect & exclude title-block / schedule strips up front
    strip_mask, strips = detect_frame_strips(gray)
    if strips:
        print(f"  Excluded {len(strips)} title-block/schedule strip(s): {strips}")
    cv2.imwrite(f"{debug_prefix}_0_strip_mask.jpg", strip_mask)

    # ── 1. Binarise
    _, binary = cv2.threshold(gray, 210, 255, cv2.THRESH_BINARY_INV)
    binary[strip_mask > 0] = 0  # <-- the key fix: strips can't feed the close/dilate
    cv2.imwrite(f"{debug_prefix}_1_binary.jpg", binary)

    # ── 2. Close to fill rooms
    k1 = cv2.getStructuringElement(cv2.MORPH_RECT, (50, 50))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k1, iterations=2)
    k2 = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    closed = cv2.dilate(closed, k2, iterations=2)
    cv2.imwrite(f"{debug_prefix}_2_closed.jpg", closed)

    # ── 3. External contours
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    img_area = w * h
    min_area = img_area * 0.08          # must be > 8 % of image
    candidates = [c for c in contours if cv2.contourArea(c) > min_area]

    if not candidates:
        print("WARNING: no large contours found — using full image minus strips")
        mask = np.full((h, w), 255, dtype=np.uint8)
        mask[strip_mask > 0] = 0
        return mask, None, strips

    # ── 4. Score candidates: prefer centroid near image centre
    #       AND prefer larger area (floor plan > any remaining junk)
    img_cx, img_cy = w / 2, h / 2

    def score(c):
        M = cv2.moments(c)
        if M["m00"] == 0:
            return 0
        cx_ = M["m10"] / M["m00"]
        cy_ = M["m01"] / M["m00"]
        dist_to_centre = np.hypot(cx_ - img_cx, cy_ - img_cy)
        area_score = cv2.contourArea(c) / img_area
        centre_score = 1.0 - dist_to_centre / np.hypot(w, h)
        return area_score * 0.6 + centre_score * 0.4

    best = max(candidates, key=score)

    # ── 5. Approximate polygon to smooth jagged edges, then fill
    peri = cv2.arcLength(best, True)
    approx = cv2.approxPolyDP(best, 0.005 * peri, True)

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(mask, [approx], -1, 255, thickness=cv2.FILLED)

    # ── 6. Re-apply strip exclusion (belt-and-suspenders) + erode inward
    mask[strip_mask > 0] = 0
    k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 20))
    mask = cv2.erode(mask, k3, iterations=1)

    cv2.imwrite(f"{debug_prefix}_3_mask.jpg", mask)

    # ── Draw debug overlay (strips shown in red, kept candidates in cyan,
    #     final chosen boundary in orange)
    dbg = image.copy()
    for c in candidates:
        cv2.drawContours(dbg, [c], -1, (200, 200, 0), 1)
    cv2.drawContours(dbg, [approx], -1, (0, 200, 255), 3)
    if strip_mask.any():
        red_layer = dbg.copy()
        red_layer[strip_mask > 0] = (0, 0, 255)
        dbg = cv2.addWeighted(dbg, 0.7, red_layer, 0.3, 0)
    cv2.imwrite(f"{debug_prefix}_4_roi_overlay.jpg", dbg)

    # Bounding rect of mask (for cropping ROI in template search)
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return mask, approx, strips
    rx, ry = int(xs.min()), int(ys.min())
    rw, rh = int(xs.max()) - rx, int(ys.max()) - ry
    print(f"ROI bounding rect: x={rx} y={ry} w={rw} h={rh}")

    return mask, approx, strips


# ─────────────────────────────────────────────────────────────────────────────
# TEMPLATE MATCHING
# ─────────────────────────────────────────────────────────────────────────────

def detect_objects(
    gray,
    roi_mask,
    template_prefix,
    threshold,
    scales,
    label,
    min_size,
    max_size,
    debug_prefix,
    rotations_deg=(0, 90, 180, 270),
):
    """
    Match templates inside roi_mask only.
    Returns array of [x1, y1, x2, y2, score] in full-image coords.
    """
    h_img, w_img = gray.shape

    # Build a padded search image — only search inside mask
    # (speeds up matching and avoids false hits in the excluded strips)
    ys, xs = np.where(roi_mask > 0)
    if len(xs) == 0:
        print(f"WARNING: empty mask for {label}")
        return np.array([])

    rx, ry = int(xs.min()), int(ys.min())
    rw, rh = int(xs.max()) - rx, int(ys.max()) - ry
    search_gray = gray[ry:ry+rh, rx:rx+rw].copy()

    # Mask pixels outside floor plan to white (avoids border-crossing hits)
    mask_crop = roi_mask[ry:ry+rh, rx:rx+rw]
    search_gray[mask_crop == 0] = 255

    # Load templates
    template_files = []
    for ext in ["jpg", "jpeg", "png"]:
        template_files.extend(glob.glob(f"{template_prefix}*.{ext}"))

    if not template_files:
        print(f"WARNING: No templates matching {template_prefix}*.{{jpg,png}}")
        return np.array([])

    print(f"\n[{label}] {len(template_files)} template(s), "
          f"{len(rotations_deg)} rotation(s), {len(scales)} scale(s)")

    rot_map = {
        0: lambda t: t,
        90: lambda t: cv2.rotate(t, cv2.ROTATE_90_CLOCKWISE),
        180: lambda t: cv2.rotate(t, cv2.ROTATE_180),
        270: lambda t: cv2.rotate(t, cv2.ROTATE_90_COUNTERCLOCKWISE),
    }

    detections = []

    for tpath in template_files:
        tmpl = cv2.imread(tpath, cv2.IMREAD_GRAYSCALE)
        if tmpl is None:
            print(f"  Could not load: {tpath}")
            continue
        print(f"  Template: {os.path.basename(tpath)}")

        for angle in rotations_deg:
            rot_tmpl = rot_map[angle](tmpl)

            for scale in scales:
                rs = cv2.resize(rot_tmpl, None, fx=scale, fy=scale,
                                interpolation=cv2.INTER_AREA)
                th, tw = rs.shape

                if th >= search_gray.shape[0] or tw >= search_gray.shape[1]:
                    continue
                if tw < min_size[0] or th < min_size[1]:
                    continue
                if tw > max_size[0] or th > max_size[1]:
                    continue

                result = cv2.matchTemplate(search_gray, rs, cv2.TM_CCOEFF_NORMED)
                ys_, xs_ = np.where(result >= threshold)

                for x, y in zip(xs_, ys_):
                    detections.append([
                        x + rx, y + ry,
                        x + rx + tw, y + ry + th,
                        float(result[y, x])
                    ])

    print(f"  Raw hits: {len(detections)}")
    if not detections:
        return np.array([])

    detections = non_max_suppression(detections, overlap_thresh=0.3)
    detections = merge_nearby(detections, dist=20)

    # Final mask filter: centre must be inside roi_mask
    kept = []
    for d in detections:
        cx, cy = int((d[0]+d[2])/2), int((d[1]+d[3])/2)
        cy = min(cy, roi_mask.shape[0]-1)
        cx = min(cx, roi_mask.shape[1]-1)
        if roi_mask[cy, cx] > 0:
            kept.append(d)

    detections = np.array(kept) if kept else np.array([])
    print(f"  After NMS + merge + mask filter: {len(detections)}")

    # Debug: write match-score heatmap for first template at scale 1.0
    # (helps tune threshold)
    _write_score_debug(gray, roi_mask, template_files[0], threshold,
                       label, debug_prefix)

    return detections


def _write_score_debug(gray, roi_mask, tpath, threshold, label, prefix):
    """Write a heatmap of match scores at scale=1.0 for diagnosis."""
    tmpl = cv2.imread(tpath, cv2.IMREAD_GRAYSCALE)
    if tmpl is None or tmpl.shape[0] >= gray.shape[0] or tmpl.shape[1] >= gray.shape[1]:
        return
    result = cv2.matchTemplate(gray, tmpl, cv2.TM_CCOEFF_NORMED)
    heatmap = np.clip(result, 0, 1)
    heatmap = (heatmap * 255).astype(np.uint8)
    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    # Resize to gray size for overlay
    h, w = gray.shape
    heatmap_color = cv2.resize(heatmap_color, (w, h))
    gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    blend = cv2.addWeighted(gray_bgr, 0.5, heatmap_color, 0.5, 0)
    # Draw threshold contour
    thresh_map = (result >= threshold).astype(np.uint8) * 255
    thresh_map = cv2.resize(thresh_map, (w, h))
    cnts, _ = cv2.findContours(thresh_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(blend, cnts, -1, (255, 255, 255), 1)
    cv2.imwrite(f"{prefix}_heatmap_{label}.jpg", blend)


# ─────────────────────────────────────────────────────────────────────────────
# ASSOCIATE  chairs → tables
# ─────────────────────────────────────────────────────────────────────────────

def associate(chairs, tables, max_dist=150):
    groups, used = [], set()
    for table in tables:
        tc = center(table)
        nearby = []
        for i, chair in enumerate(chairs):
            if i not in used and np.linalg.norm(tc - center(chair)) < max_dist:
                nearby.append(chair)
                used.add(i)
        if nearby:
            groups.append({"table": table, "chairs": nearby})
    return groups


# ─────────────────────────────────────────────────────────────────────────────
# DRAW
# ─────────────────────────────────────────────────────────────────────────────

def draw_results(image, groups, chairs_all, tables_all, roi_contour=None):
    out = image.copy()

    if roi_contour is not None:
        cv2.drawContours(out, [roi_contour], -1, (0, 220, 220), 2)

    for t in tables_all:
        x1, y1, x2, y2 = map(int, t[:4])
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(out, f"{t[4]:.2f}", (x1, max(0, y1-4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 160, 0), 1)

    for c in chairs_all:
        x1, y1, x2, y2 = map(int, c[:4])
        cv2.rectangle(out, (x1, y1), (x2, y2), (200, 60, 0), 2)
        cv2.putText(out, f"{c[4]:.2f}", (x1, max(0, y1-4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 40, 0), 1)

    for g in groups:
        tc = center(g["table"]).astype(int)
        for ch in g["chairs"]:
            cv2.line(out, tuple(tc), tuple(center(ch).astype(int)), (0, 0, 200), 1)

    # Summary overlay
    summary = (f"Chairs: {len(chairs_all)}  Tables: {len(tables_all)}  "
               f"Groups: {len(groups)}")
    cv2.putText(out, summary, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 3)
    cv2.putText(out, summary, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    return out


# ─────────────────────────────────────────────────────────────────────────────
# ADAPTIVE THRESHOLD HELPER
# ─────────────────────────────────────────────────────────────────────────────

def suggest_threshold(gray, template_path, scales=(1.0,)):
    """
    Run matching at given scales and print the score distribution.
    Call this once to decide a good threshold for a new template set.
    Usage:
        suggest_threshold(gray, "templates/chair_01.png")
    """
    tmpl = cv2.imread(template_path, cv2.IMREAD_GRAYSCALE)
    if tmpl is None:
        print("Cannot load template")
        return

    all_scores = []
    for s in scales:
        rs = cv2.resize(tmpl, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        if rs.shape[0] >= gray.shape[0] or rs.shape[1] >= gray.shape[1]:
            continue
        result = cv2.matchTemplate(gray, rs, cv2.TM_CCOEFF_NORMED)
        all_scores.extend(result.flatten().tolist())

    if not all_scores:
        print("No scores computed")
        return

    arr = np.array(all_scores)
    print(f"\nScore distribution for {os.path.basename(template_path)}:")
    for pct in [50, 75, 90, 95, 99, 99.5, 99.9]:
        print(f"  p{pct:5.1f}: {np.percentile(arr, pct):.4f}")
    print(f"  max:    {arr.max():.4f}")
    print("  → Set threshold between p99 and max for low false-positive rate")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN DETECTION ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def detect(
    image_path,
    chair_template_prefix,
    table_template_prefix,
    output_dir,
    debug_prefix,
    chair_threshold=0.70,
    table_threshold=0.75,
    chair_scales=None,
    table_scales=None,
    chair_min_px=(32, 32),
    chair_max_px=(110, 110),
    table_min_px=(45, 45),
    table_max_px=(200, 200),
):
    """
    Parameters
    ----------
    image_path              : path to the floor plan image
    chair_template_prefix   : e.g. "templates/chair_"  (matches chair_01.png etc.)
    table_template_prefix   : e.g. "templates/table_"
    output_dir              : where to write result images (created if missing)
    debug_prefix             : filename prefix for debug output files
    chair_threshold         : TM_CCOEFF_NORMED threshold for chairs (0–1)
    table_threshold         : TM_CCOEFF_NORMED threshold for tables
    chair_scales            : list/array of scale factors (default 0.7–1.4)
    table_scales            : list/array of scale factors (default 0.7–1.3)
    chair_min_px / max_px   : (w, h) pixel bounds on matched chair size.
                              Raised from (22,22) to (32,32) by default to
                              filter out tiny false-positive blobs (stray
                              ink specks, dimension-line ticks, annotation
                              symbols) that aren't real chair-sized hits.
    table_min_px / max_px   : (w, h) pixel bounds on matched table size.
                              Raised from (30,30) to (45,45) by default —
                              small matches at this size were mostly noise
                              (door-swing arcs, small fixtures) rather
                              than actual tables.
    """
    if chair_scales is None:
        chair_scales = np.arange(0.70, 1.45, 0.05)
    if table_scales is None:
        table_scales = np.arange(0.70, 1.35, 0.05)

    os.makedirs(output_dir, exist_ok=True)
    debug_prefix = os.path.join(output_dir, debug_prefix)

    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Cannot load: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # ── 1. Find floor plan ROI mask (now strip-aware — see v4 docstring)
    print("=" * 60)
    print("Step 1: Finding floor plan boundary …")
    roi_mask, roi_contour, strips = find_floor_plan_contour(gray, image, debug_prefix)

    # ── 2. Detect chairs
    print("\nStep 2: Detecting chairs …")
    chairs = detect_objects(
        gray, roi_mask,
        template_prefix=chair_template_prefix,
        threshold=chair_threshold,
        scales=chair_scales,
        label="chairs",
        min_size=chair_min_px,
        max_size=chair_max_px,
        debug_prefix=debug_prefix,
    )
    print(f"  → {len(chairs)} chair(s)")

    # ── 3. Detect tables
    print("\nStep 3: Detecting tables …")
    tables = detect_objects(
        gray, roi_mask,
        template_prefix=table_template_prefix,
        threshold=table_threshold,
        scales=table_scales,
        label="tables",
        min_size=table_min_px,
        max_size=table_max_px,
        debug_prefix=debug_prefix,
    )
    print(f"  → {len(tables)} table(s)")

    # ── 4. Associate + draw
    groups = associate(chairs, tables, max_dist=150)
    print(f"\nStep 4: {len(groups)} chair–table group(s)")
    for i, g in enumerate(groups):
        print(f"  Table {i+1}: {len(g['chairs'])} chair(s)")

    output = draw_results(image, groups, chairs, tables, roi_contour)

    out_path = os.path.join(output_dir, "result.jpg")
    cv2.imwrite(out_path, output)
    print(f"\nSaved: {out_path}")
    if strips:
        print(f"Excluded strips: {strips}")
    print(f"Debug files in: {output_dir}/")

    return chairs, tables, groups

# ─────────────────────────────────────────────────────────────────────────────
# No __main__ block here on purpose — this module only exposes detect()
# (plus the suggest_threshold() utility). All file paths, folders, and
# run configuration live in main.py.
# ─────────────────────────────────────────────────────────────────────────────