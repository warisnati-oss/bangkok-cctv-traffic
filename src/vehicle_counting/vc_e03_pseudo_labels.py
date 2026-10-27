"""vc_e03: create automatic (pseudo) labels with the teacher and build the YOLO training dataset.

1. Camera split BY SITE (cameras at the same footbridge/intersection stay together),
   seeded: 20 test cameras, 10 validation cameras, the rest (70) train cameras.
2. Frame sampling (status == "ok", seeded):
       train  4,000 frames from train cameras, ~57 per camera:
              60% day (half from moderate/heavy-rain hours when the camera has them),
              10% dusk, 30% night
       val      500 frames from val cameras (50 per camera, same mix)
       test   1,000 frames from test cameras (50 per camera, same mix) -- evaluation only
3. Teacher (teacher.py = vc_e02 ens_v1) labels every frame.
4. Bus boost: extra train-camera frames are labelled in batches and those with >= 1 bus are
   added until the train set has >= 1,500 bus boxes (or the pool limit is reached).
5. YOLO dataset: images are symlinked (not copied), labels in YOLO txt format
   (class cx cy w h, normalised). Classes: 0 car, 1 motorcycle, 2 bus, 3 truck.

Progress is saved after every chunk, so an interrupted run resumes where it stopped.

Output: data/vehicle_counting/vc_e03_pseudo_labels/
    splits.csv, frames.csv, summary.csv
    pseudo_labels.parquet (sampled frames), bus_pool_labels.parquet (all labelled pool frames),
    pseudo_labels_final.parquet (sampled + pool frames with buses = the training labels)
    yolo_dataset/{images,labels}/{train,val,test}/, data.yaml
"""
import time

import numpy as np
import pandas as pd
from PIL import Image

from common import DATASET, PROCESSED, VC_DATA, VEHICLE_CLASSES

OUT = VC_DATA / "vc_e03_pseudo_labels"
YOLO_DIR = OUT / "yolo_dataset"
SEED = 531
N_TEST_CAMS, N_VAL_CAMS = 20, 10
N_FRAMES = {"train": 4000, "val": 500, "test": 1000}
MIX = {"day_rain": 0.3, "day": 0.3, "dusk": 0.1, "night": 0.3}
BUS_TARGET, BUS_BATCH, BUS_POOL_MAX = 1500, 500, 6000
CHUNK = 250


def split_cameras() -> pd.DataFrame:
    cams = pd.read_parquet(PROCESSED / "cameras_clean.parquet", columns=["camera_id", "site_id"])
    sites = cams["site_id"].drop_duplicates().sample(frac=1, random_state=SEED).tolist()
    split_of_site, counts = {}, {"test": 0, "val": 0}
    for s in sites:                                  # fill test, then val, by number of cameras
        n = int((cams["site_id"] == s).sum())
        if counts["test"] + n <= N_TEST_CAMS:
            split_of_site[s] = "test"; counts["test"] += n
        elif counts["val"] + n <= N_VAL_CAMS:
            split_of_site[s] = "val"; counts["val"] += n
        else:
            split_of_site[s] = "train"
    cams["split"] = cams["site_id"].map(split_of_site)
    return cams


def sample_frames(slots: pd.DataFrame, cams: list, n_total: int, exclude: set) -> pd.DataFrame:
    per_cam = int(np.ceil(n_total / len(cams)))
    picks = []
    for cam in cams:
        g = slots[(slots["camera_id"] == cam) & ~slots["file_path"].isin(exclude)]
        rainy = g[(g["light_period"] == "day") & g["rain_level"].isin(["moderate", "heavy"])]
        pools = {"day_rain": rainy if len(rainy) else g[g["light_period"] == "day"],
                 "day": g[(g["light_period"] == "day") & ~g.index.isin(rainy.index)],
                 "dusk": g[g["light_period"] == "dusk"], "night": g[g["light_period"] == "night"]}
        for bucket, share in MIX.items():
            pool = pools[bucket]
            k = min(len(pool), int(round(per_cam * share)))
            picks.append(pool.sample(k, random_state=SEED).assign(bucket=bucket))
    frames = pd.concat(picks).drop_duplicates("file_path")
    return frames.sample(min(n_total, len(frames)), random_state=SEED)


def label_frames(teacher, frames: pd.DataFrame, done: pd.DataFrame, save_path) -> pd.DataFrame:
    """Label frames not yet in `done`; saves all labels so far to save_path every CHUNK frames."""
    todo = frames[~frames["frame_id"].isin(done["frame_id"].unique() if len(done) else [])]
    rows, start = [done], time.time()
    for i, f in enumerate(todo.itertuples(), 1):
        img = Image.open(DATASET / f.file_path).convert("RGB")
        d = teacher(img, f.camera_id).assign(frame_id=f.frame_id)
        if len(d) == 0:                              # keep a marker row so empty frames count as done
            d = pd.DataFrame([{"frame_id": f.frame_id, "label": None}])
        rows.append(d)
        if i % CHUNK == 0 or i == len(todo):
            done = pd.concat(rows, ignore_index=True); rows = [done]
            done.to_parquet(save_path, index=False)
            rate = (time.time() - start) / i
            print(f"  labelled {i}/{len(todo)}  ({rate:.2f} s/frame, ~{rate * (len(todo) - i) / 60:.0f} min left)",
                  flush=True)
    return done


def write_yolo(frames: pd.DataFrame, labels: pd.DataFrame):
    cls_id = {c: i for i, c in enumerate(VEHICLE_CLASSES)}
    for split in ["train", "val", "test"]:
        (YOLO_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (YOLO_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)
    for f in frames.itertuples():
        img_link = YOLO_DIR / "images" / f.split / f"{f.frame_id}.jpg"
        if not img_link.exists():
            img_link.symlink_to(DATASET / f.file_path)
        w, h = f.width, f.height
        lines = []
        for b in labels[(labels["frame_id"] == f.frame_id) & labels["label"].notna()].itertuples():
            x1, y1, x2, y2 = max(b.x1, 0), max(b.y1, 0), min(b.x2, w), min(b.y2, h)
            if x2 > x1 and y2 > y1:
                lines.append(f"{cls_id[b.label]} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                             f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
        (YOLO_DIR / "labels" / f.split / f"{f.frame_id}.txt").write_text("\n".join(lines))
    (YOLO_DIR / "data.yaml").write_text(
        f"path: {YOLO_DIR}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(VEHICLE_CLASSES)))


def main():
    from teacher import Teacher
    OUT.mkdir(parents=True, exist_ok=True)
    slots = pd.read_parquet(PROCESSED / "slot_features_weather.parquet")
    slots = slots[slots["status"] == "ok"].copy()
    cams = split_cameras()
    cams.to_csv(OUT / "splits.csv", index=False)
    print(cams.groupby("split").agg(cameras=("camera_id", "size"), sites=("site_id", "nunique")).to_string())

    frames_path = OUT / "frames.csv"
    if frames_path.exists():
        frames = pd.read_csv(frames_path)
    else:
        parts, used = [], set()
        for split in ["test", "val", "train"]:
            f = sample_frames(slots, cams.loc[cams["split"] == split, "camera_id"].tolist(), N_FRAMES[split], used)
            used |= set(f["file_path"]); parts.append(f.assign(split=split, bus_boost=False))
        frames = pd.concat(parts, ignore_index=True)
        frames.insert(0, "frame_id", [f"f{i:05d}" for i in range(len(frames))])
        frames = frames[["frame_id", "split", "bus_boost", "bucket", "camera_id", "time_slot", "file_path",
                         "light_period", "rain_level", "width", "height"]]
        frames.to_csv(frames_path, index=False)
    print(frames.groupby(["split", "bucket"]).size().unstack().to_string())

    labels_path = OUT / "pseudo_labels.parquet"
    done = pd.read_parquet(labels_path) if labels_path.exists() else pd.DataFrame()
    teacher = Teacher()
    print(f"labelling {len(frames)} frames ...", flush=True)
    labels = label_frames(teacher, frames[~frames["bus_boost"]], done, labels_path)

    # bus boost: a fixed, shuffled pool of daytime train-camera frames, labelled in batches
    train_cams = cams.loc[cams["split"] == "train", "camera_id"].tolist()
    train_ids = frames.loc[frames["split"] == "train", "frame_id"]
    labels = labels[labels["frame_id"].isin(frames.loc[~frames["bus_boost"], "frame_id"])]
    pool = slots[slots["camera_id"].isin(train_cams) & (slots["light_period"] == "day")
                 & ~slots["file_path"].isin(frames.loc[~frames["bus_boost"], "file_path"])]
    pool = pool.sample(min(BUS_POOL_MAX, len(pool)), random_state=SEED).assign(split="train", bus_boost=True,
                                                                              bucket="bus_pool")
    pool.insert(0, "frame_id", [f"p{i:05d}" for i in range(len(pool))])
    pool_path = OUT / "bus_pool_labels.parquet"
    pool_labels = pd.read_parquet(pool_path) if pool_path.exists() else pd.DataFrame()
    n_bus_base = int(((labels["label"] == "bus") & labels["frame_id"].isin(train_ids)).sum())
    n_pool_bus = lambda pl: int((pl["label"] == "bus").sum()) if len(pl) else 0
    for k in range(0, len(pool), BUS_BATCH):
        if n_bus_base + n_pool_bus(pool_labels) >= BUS_TARGET:
            break
        print(f"bus boost: {n_bus_base + n_pool_bus(pool_labels)} bus boxes, labelling pool frames "
              f"{k}-{k + BUS_BATCH} ...", flush=True)
        pool_labels = label_frames(teacher, pool.iloc[k:k + BUS_BATCH], pool_labels, pool_path)
    with_bus = pool_labels.loc[pool_labels["label"] == "bus", "frame_id"].unique() if len(pool_labels) else []
    frames = pd.concat([frames[~frames["bus_boost"]], pool[pool["frame_id"].isin(with_bus)][frames.columns]],
                       ignore_index=True)
    labels = pd.concat([labels, pool_labels[pool_labels["frame_id"].isin(with_bus)]], ignore_index=True)
    frames.to_csv(frames_path, index=False)
    labels.to_parquet(OUT / "pseudo_labels_final.parquet", index=False)
    n_pool_done = pool_labels["frame_id"].nunique() if len(pool_labels) else 0
    print(f"bus boxes in train: {n_bus_base + n_pool_bus(pool_labels[pool_labels['frame_id'].isin(with_bus)]) if len(pool_labels) else n_bus_base}"
          f" (pool frames labelled: {n_pool_done}, added: {len(with_bus)})")

    write_yolo(frames, labels)
    boxes = labels[labels["label"].notna()].merge(frames[["frame_id", "split"]], on="frame_id")
    summary = boxes.groupby(["split", "label"]).size().unstack(fill_value=0)
    summary["frames"] = frames.groupby("split").size()
    summary["boxes_per_frame"] = (summary[VEHICLE_CLASSES].sum(axis=1) / summary["frames"]).round(2)
    summary.to_csv(OUT / "summary.csv")
    print(summary.to_string())
    print(f"saved to {OUT}")


if __name__ == "__main__":
    main()
