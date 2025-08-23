from pathlib import Path
import cv2
import numpy as np

# ---------- helpers ----------
def read_gray(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img

def binarize(gray: np.ndarray) -> np.ndarray:
    # blur removes tiny noise; Otsu picks a good threshold automatically
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # ensure gear is white (255) and background black (0)
    if np.mean(binary) > 127:
        binary = cv2.bitwise_not(binary)
    return binary

def tips_mask_from_ideal(ideal_bin: np.ndarray, tip_thickness: int = 10) -> np.ndarray:
    """Return a thin ring that keeps only the outer 'tips' of the teeth."""
    kernel = np.ones((3, 3), np.uint8)
    eroded = cv2.erode(ideal_bin, kernel, iterations=tip_thickness)
    ring = cv2.subtract(ideal_bin, eroded)  # outer band (teeth tips)
    ring = cv2.morphologyEx(ring, cv2.MORPH_OPEN, kernel, iterations=1)
    return ring

def count_components(mask: np.ndarray, min_area: int = 30):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    good = [c for c in cnts if cv2.contourArea(c) >= min_area]
    return len(good), good

# ---------- main analysis ----------
def analyze_sample(ideal_path: Path, sample_path: Path, tip_thickness: int = 10,
                   min_area: int = 30, save_vis: bool = True):
    ideal_gray = read_gray(ideal_path)
    sample_gray = read_gray(sample_path)

    # make sizes match
    if sample_gray.shape != ideal_gray.shape:
        sample_gray = cv2.resize(sample_gray, (ideal_gray.shape[1], ideal_gray.shape[0]),
                                 interpolation=cv2.INTER_NEAREST)

    ideal_bin = binarize(ideal_gray)
    sample_bin = binarize(sample_gray)

    # where the teeth tips are in the ideal gear
    tips_mask = tips_mask_from_ideal(ideal_bin, tip_thickness=tip_thickness)

    # total number of teeth in the ideal gear
    total_teeth, tips_cnts = count_components(tips_mask, min_area=min_area)

    # parts that are present in ideal tips but missing in the sample = broken/worn
    missing = cv2.bitwise_and(tips_mask, cv2.bitwise_not(sample_bin))
    broken_count, broken_cnts = count_components(missing, min_area=min_area)

    ratio = broken_count / max(total_teeth, 1)
    if broken_count == 0:
        state = "normal"
    elif ratio >= 0.6:
        state = "worn out"
    else:
        state = "damaged (some teeth broken)"

    # optional: save a visualization with red overlays for missing tips
    if save_vis:
        vis = cv2.cvtColor(sample_gray, cv2.COLOR_GRAY2BGR)
        cv2.drawContours(vis, broken_cnts, -1, (0, 0, 255), 2)
        out_dir = sample_path.parent / "out"
        out_dir.mkdir(exist_ok=True)
        cv2.imwrite(str(out_dir / f"annotated_{sample_path.name}"), vis)
        cv2.imwrite(str(out_dir / f"missing_{sample_path.name}"), missing)

    return {
        "file": sample_path.name,
        "total_teeth": total_teeth,
        "broken_or_worn_teeth": broken_count,
        "ratio": round(ratio, 3),
        "classification": state
    }

def main():
    folder = Path(__file__).parent
    ideal = folder / "ideal.jpg"

    # add whichever samples you have
    sample_names = ["sample2.jpg", "sample3.jpg", "sample4.jpg", "sample5.jpg", "sample6.jpg"]
    samples = [folder / n for n in sample_names if (folder / n).exists()]

    if not ideal.exists():
        raise SystemExit("ideal.jpg not found next to the script.")
    if not samples:
        raise SystemExit("No sample images found. Put sample2.png ... sample6.png next to the script.")

    print("Gear Inspection Results")
    print("-" * 32)
    for s in samples:
        res = analyze_sample(ideal, s, tip_thickness=10, min_area=30, save_vis=True)
        print(f"{res['file']:>12}: {res['classification']:<28}  "
              f"broken/worn={res['broken_or_worn_teeth']:>2}/{res['total_teeth']}  "
              f"({res['ratio']*100:.1f}%)")
    print("\nAnnotated images saved in the 'out' folder.")

if __name__ == "__main__":
    main()
