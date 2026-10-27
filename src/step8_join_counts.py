"""Step 8: join vehicle counts (vehicle_counting/vc_e06) onto every slot -> the analysis table.

Counts come from the trained student RF-DETR-S (checkpoint rfdetr_s_ckpt, score >= 0.40),
see document/pipeline_info/VEHICLE_COUNTING.md.

Slots without a usable image (status missing / blank / glitch / test_pattern) get EMPTY
counts (NaN), never 0, so averages skip them instead of treating them as empty roads.

Added columns: car, motorcycle, bus, truck, total_vehicles, count_mean_score
Camera attributes from step 5 are joined too (district, road, camera_type, site_id,
nearest rail station, nearby places), so the table is self-contained for analysis.

Input:  data/processed/slot_features_weather.parquet, data/processed/cameras_clean.parquet,
        data/vehicle_counting/vc_e06_count_all/counts.parquet
Output: data/processed/slot_analysis.{parquet,csv}
"""
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
PROCESSED = PROJECT / "data" / "processed"
COUNTS = PROJECT / "data" / "vehicle_counting" / "vc_e06_count_all" / "counts.parquet"
CLASSES = ["car", "motorcycle", "bus", "truck"]
CAMERA_COLS = ["camera_id", "site_id", "location_en", "road", "district_en", "district_th", "camera_type",
               "latitude", "longitude", "nearest_rail_m", "nearest_rail_name", "n_rail_500m", "n_school_500m",
               "n_university_500m", "n_hospital_500m", "n_mall_500m", "n_market_500m", "n_ferry_pier_500m"]


def main():
    slots = pd.read_parquet(PROCESSED / "slot_features_weather.parquet")
    counts = pd.read_parquet(COUNTS).rename(columns={"total": "total_vehicles", "mean_score": "count_mean_score"})
    cams = pd.read_parquet(PROCESSED / "cameras_clean.parquet")[CAMERA_COLS]

    out = slots.merge(counts, on=["camera_id", "time_slot"], how="left", validate="one_to_one")
    ok = out["status"] == "ok"
    assert out.loc[ok, "total_vehicles"].notna().all(), "some usable frames have no count"
    assert out.loc[~ok, "total_vehicles"].isna().all(), "counts found for unusable slots"
    out = out.merge(cams, on="camera_id", how="left", validate="many_to_one")

    out.to_parquet(PROCESSED / "slot_analysis.parquet", index=False)
    out.to_csv(PROCESSED / "slot_analysis.csv", index=False, encoding="utf-8-sig")
    print(f"{len(out):,} slots, {ok.sum():,} with counts; {len(out.columns)} columns")
    print("vehicles counted:", {c: int(out[c].sum()) for c in CLASSES + ["total_vehicles"]})
    print(f"mean vehicles per usable frame: {out['total_vehicles'].mean():.2f}")
    print(f"saved to {PROCESSED}")


if __name__ == "__main__":
    main()
