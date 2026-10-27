"""vc_e02 step 3: visual check of the extra boxes ens_v1_tta adds over ens_v1.

"Extra" = an ens_v1_tta box with no ens_v1 box at IoU >= 0.5 in the same frame.
Samples 40 at random (fixed seed) for review, and summarises them by source,
class, bucket and box size.

Output: data/vehicle_counting/vc_e02_teacher_ensemble/review/tta_extra.png (+ _index.csv)
"""
import pandas as pd

from common import VC_DATA
from ensemble import BOX, greedy_match
from vc_e02_teacher_ensemble import crop_sheet

E01 = VC_DATA / "vc_e01_teacher_benchmark"
E02 = VC_DATA / "vc_e02_teacher_ensemble"


def main():
    frames = pd.read_csv(E01 / "benchmark_frames.csv")
    v1 = pd.read_parquet(E02 / "detections" / "ens_v1.parquet")
    tta = pd.read_parquet(E02 / "detections" / "ens_v1_tta.parquet")

    extra = []
    for fid in frames["frame_id"]:
        t = tta[tta["frame_id"] == fid].reset_index(drop=True)
        matched = {i for i, _ in greedy_match(t[BOX].values, v1[v1["frame_id"] == fid][BOX].values)}
        extra.append(t[~t.index.isin(matched)])
    extra = pd.concat(extra, ignore_index=True).merge(frames[["frame_id", "bucket"]], on="frame_id")
    extra["area"] = (extra["x2"] - extra["x1"]) * (extra["y2"] - extra["y1"])

    print(f"extra boxes in ens_v1_tta: {len(extra)} (ens_v1 {len(v1)}, ens_v1_tta {len(tta)})")
    print("by source:", extra["source"].value_counts().to_dict())
    print("by class:", extra["label"].value_counts().to_dict())
    print("by bucket:", extra["bucket"].value_counts().to_dict())
    print("median box area (px):", int(extra["area"].median()), "| ens_v1 median:",
          int(((v1["x2"] - v1["x1"]) * (v1["y2"] - v1["y1"])).median()))
    crop_sheet(extra, frames.set_index("frame_id")["file_path"], E02 / "review" / "tta_extra.png")


if __name__ == "__main__":
    main()
