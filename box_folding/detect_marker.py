import cv2
import numpy as np
import math
import argparse
import os
from typing import List, Tuple

# -------------------------------------------------------------------------- #
# 1.  Define colour ranges (HSV)                                              #
# -------------------------------------------------------------------------- #
# Each colour can have one or more disjoint HSV windows.
COLOUR_RANGES = {
    "pink": [  # hot-pink / neon-pink squares (two of them)
        ((160,  80,  80), (180, 255, 255)),  # high-hue reds
        # ((  0,  80,  80), ( 10, 255, 255)),  # low-hue reds
    ],
    "yellowgreen": [  # fluorescent lime-yellow squares (two of them)
        (( 25,  80,  80), ( 45, 255, 255)),
    ],
}

MIN_AREA = 150        # reject tiny blobs / noise (px²)
KERNEL    = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

# -------------------------------------------------------------------------- #
# 2. Helper functions                                                         #
# -------------------------------------------------------------------------- #
def largest_centroids(mask: np.ndarray,
                      max_n: int = 4,
                      min_area: int = MIN_AREA) -> List[Tuple[float, float]]:
    """Return up to *max_n* blob centroids (x, y) sorted by area ↓."""
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    blobs = []
    for c in cnts:
        a = cv2.contourArea(c)
        if a < min_area:
            continue
        m = cv2.moments(c)
        if m["m00"] == 0:
            continue
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
        blobs.append((a, cx, cy))
    blobs.sort(reverse=True)                 # biggest first
    return [(cx, cy) for a, cx, cy in blobs[:max_n]]

def build_mask(hsv: np.ndarray,
               ranges: List[Tuple[Tuple[int,int,int], Tuple[int,int,int]]]
               ) -> np.ndarray:
    """Logical OR of all inRange() masks for the given HSV windows."""
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi in ranges:
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lo, hi))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL, iterations=2)

def line_intersection(p1, p2, q1, q2):
    """Return intersection of infinite lines p1-p2 and q1-q2 (2-vector)."""
    r, s = p2 - p1, q2 - q1
    rxs = np.cross(r, s)
    if abs(rxs) < 1e-6:                # parallel
        return None
    t = np.cross((q1 - p1), s) / rxs
    return p1 + t * r                  # p1 + t·r is the intersection

def angle_between(v1: np.ndarray, v2: np.ndarray) -> float:
    """Angle in degrees between two vectors."""
    v1 = v1.astype(float)
    v2 = v2.astype(float)

    dot = float(np.dot(v1, v2))
    det = float(v1[0]*v2[1] - v1[1]*v2[0])   # == np.cross(v1, v2) for 2-D

    angle = math.degrees(math.atan2(det, dot))  # → (-180, 180]

    if angle < 0:
        angle += 360.0                          # map to [0, 360)

    return angle

# -------------------------------------------------------------------------- #
# 3. Main processing                                                          #
# -------------------------------------------------------------------------- #
def compute_fold_angle(img_path: str, debug: bool = False) \
            -> Tuple[float, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    if not os.path.isfile(img_path):
        raise FileNotFoundError(img_path)

    bgr = cv2.imread(img_path)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # --- Detect blobs for each colour ------------------------------------- #
    pink_mask   = build_mask(hsv, COLOUR_RANGES["pink"])
    lime_mask   = build_mask(hsv, COLOUR_RANGES["yellowgreen"])

    pink_pts    = largest_centroids(pink_mask, max_n=4)
    lime_pts    = largest_centroids(lime_mask, max_n=4)

    if len(pink_pts) < 2 or len(lime_pts) < 2:
        print("Could not find the required markers.\n"
            "Try adjusting HSV ranges or MIN_AREA.")
        theta = np.nan
        nan_pt = np.array([np.nan, np.nan], dtype=float)
        return theta, (nan_pt, nan_pt, nan_pt, nan_pt)

    pink_pts = [np.array(pt, dtype=float) for pt in pink_pts[:2]]
    lime_pts = [np.array(pt, dtype=float) for pt in lime_pts[:2]]
    
    # ---- find hinge via line intersection -------------------------------- #
    P = line_intersection(pink_pts[0], pink_pts[1], lime_pts[0], lime_pts[1])
    if P is None:
        raise RuntimeError("Pink line and lime line are parallel - "
                           "cannot locate hinge.")

    d0, d1 = np.linalg.norm(pink_pts[0]-P), np.linalg.norm(pink_pts[1]-P)
    hinge_pink, top_pink = (pink_pts[0], pink_pts[1]) if d0 < d1 else (pink_pts[1], pink_pts[0])

    hinge_pink = np.array(hinge_pink, dtype=float)
    top_pink   = np.array(top_pink, dtype=float)

    # pick the lime that is nearer to the hinge as the “upper-lime”
    d_l = [np.linalg.norm(lp - P) for lp in lime_pts]
    upper_lime = lime_pts[np.argmin(d_l)]
    hinge_lime = lime_pts[np.argmax(d_l)]  # the other lime

    v_upper = top_pink   - hinge_pink
    v_lower = hinge_lime - upper_lime

    theta = angle_between(v_upper, v_lower)

    # --- Optional visual check -------------------------------------------- #
    if debug:
        dbg = bgr.copy()
        # import ipdb; ipdb.set_trace()
        for (x, y) in pink_pts + lime_pts:
            cv2.circle(dbg, (int(x), int(y)), 12, (0, 255, 0), 2)
        # cv2.putText(dbg, f"angle ≈ {theta:.1f}°",
        #             (50, 70), cv2.FONT_HERSHEY_SIMPLEX,
        #             2.0, (0, 255, 255), 3, cv2.LINE_AA)
        cv2.imshow("Debug - markers & fold angle", dbg)
        cv2.waitKey(1)
        # cv2.destroyAllWindows()
    
    # save pink and lime points to a text file
    # with open("markers.txt", "w") as f:
    #     f.write(f"{top_pink[0]:.2f} {top_pink[1]:.2f}\n")
    #     f.write(f"{hinge_pink[0]:.2f} {hinge_pink[1]:.2f}\n")
    #     f.write(f"{upper_lime[0]:.2f} {upper_lime[1]:.2f}\n")
    #     f.write(f"{hinge_lime[0]:.2f} {hinge_lime[1]:.2f}\n")

    return theta, (top_pink, hinge_pink, upper_lime, hinge_lime)

# -------------------------------------------------------------------------- #
# 4. Command-line interface                                                  #
# -------------------------------------------------------------------------- #
if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Detect four coloured markers on a folding cardboard"
                    " and compute the hinge angle.")
    # ap.add_argument("image", help="Path to input photograph (.jpg, .png …)")
    ap.add_argument("-d", "--debug", action="store_true",
                    help="Show debug window with detected markers")
    args = ap.parse_args()

    ang_list = []
    markers_list = []
    prev_ang = None
    for i in range(2414):
        args.image = 'data/frames_v2/frame_{:06d}.jpg'.format(i)
        ang, markers = compute_fold_angle(args.image, debug=args.debug)
        print(f"Image {i}, fold angle: {ang:.2f}°")
        if ang != np.nan:
            if prev_ang is None:
                prev_ang = ang
            else:
                prev_ang = ang if abs(ang - prev_ang) < 100.0 else prev_ang
        assert prev_ang is not None, "prev_ang should not be None here"
        if len(ang_list) > 0 and ang - prev_ang > 100.0 or ang - prev_ang < -100.0:
            print("Omitting angle due to large jump.")
            ang = np.nan
        ang_list.append(ang)
        markers_list.append(
            " ".join([f"{x:.2f} {y:.2f}" for x, y in markers])
        )
    
    ang_list = np.array(ang_list)
    markers_list = np.array(markers_list)
    np.savetxt("result/fold_angles.txt", ang_list, fmt="%.2f", header="Fold angles (degrees)")
    np.savetxt("result/markers.txt", markers_list, fmt="%s", header="Markers (x y pairs)")
    print("Fold angles and markers saved to 'result/fold_angles.txt' and 'result/markers.txt'.")
    cv2.destroyAllWindows()
