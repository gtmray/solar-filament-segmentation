"""
run.py  -  YOLO-seg + Attention-UNet pipeline for the Solar Filament Segmentation Challenge 2026

    python run.py prep          # masks, train/val split, YOLO dataset
    python run.py yolo-train
    python run.py unet-train
    python run.py infer --split val      # also: train, test   (cached to disk, run once)
    python run.py tune                   # fusion hyper-parameters + validation metrics table
    python run.py evaluate --split train # metrics on any split that has labels (incl. official PQ)
    python run.py official --split val   # runs the organisers' self-evaluation notebook on our predictions
    python run.py curves                 # training / validation graphs
    python run.py viz-triplets --split train --max 0     # original | model | residual  (0 = all)
    python run.py viz-small                              # small-detail evidence figures
    python run.py test                   # final masks + Kaggle submission files for test images
    python run.py all                    # everything, in order

Any Cfg field can be overridden:  --yolo_epochs 120 --yolo_imgsz 2048 --out /kaggle/working/out
"""
from __future__ import annotations
import argparse, json, shutil, itertools, sys, glob
from pathlib import Path
import numpy as np
import cv2

from common import *
import viz


# ----------------------------------------------------------------------------
# bookkeeping
# ----------------------------------------------------------------------------
def load_items(cfg, split=None):
    items = json.load(open(Path(cfg.out) / "items.json"))
    return [i for i in items if split in (None, "all") or i["split"] == split]


def cache_dir(cfg, split):
    return ensure(Path(cfg.out) / "cache" / split)


def load_cache(cfg, it):
    d = cache_dir(cfg, it["split"]); sc = json.load(open(d / "scores.json"))
    p8 = cv2.imread(str(d / f"{it['stem']}_p.png"), cv2.IMREAD_UNCHANGED)
    yi = cv2.imread(str(d / f"{it['stem']}_y.png"), cv2.IMREAD_UNCHANGED)
    return p8, yi, np.asarray(sc[it["stem"]], np.float32)


def have_cache(cfg, items):
    d = cache_dir(cfg, items[0]["split"]) if items else None
    return [it for it in items if d and (d / f"{it['stem']}_p.png").exists()
            and it["stem"] in json.load(open(d / "scores.json"))]


def load_fusion(cfg) -> FusionParams:
    f = Path(cfg.out) / "fusion.json"
    return FusionParams(**json.load(open(f))) if f.exists() else FusionParams()


def gt_inst_of(it):
    return cv2.imread(it["inst"], cv2.IMREAD_UNCHANGED)


# ----------------------------------------------------------------------------
# prep
# ----------------------------------------------------------------------------
def cmd_prep(cfg):
    P = locate_dataset(cfg.data_root); out = ensure(cfg.out)
    d = json.load(open(P["ann"]))
    imgs = {i["id"]: i for i in d["images"]}; by = {}
    for a in d["annotations"]:
        by.setdefault(a["image_id"], []).append(a)
    inst_dir = ensure(out / "inst")
    items, seen = [], {}
    for iid, im in imgs.items():
        path = P["train_dir"] / im["file_name"]
        if not path.exists():
            continue
        if im["file_name"] in seen:          # same image labelled by several annotators
            seen[im["file_name"]]["iids"].append(iid); continue
        anns = by.get(iid, []); stem = Path(im["file_name"]).stem
        inst = rasterize_instances(anns, im["height"], im["width"])
        cv2.imwrite(str(inst_dir / f"{stem}.png"), inst)
        centers = [[a["bbox"][0] + a["bbox"][2] / 2, a["bbox"][1] + a["bbox"][3] / 2] for a in anns]
        items.append(dict(iid=iid, iids=[iid], name=im["file_name"], stem=stem, path=str(path), inst=str(inst_dir / f"{stem}.png"),
                          h=im["height"], w=im["width"], centers=centers, n_gt=len(anns)))
        seen[im["file_name"]] = items[-1]
    split = make_split([i["stem"] for i in items], cfg.val_frac, cfg.seed)
    for i in items: i["split"] = split[i["stem"]]

    # YOLO dataset  (single class "filament"; chirality classes merged)
    yd = out / "yolo_data"
    for s in ("train", "val"):
        ensure(yd / "images" / s); ensure(yd / "labels" / s)
    for it in items:
        s = it["split"]; shutil.copy(it["path"], yd / "images" / s / it["name"])
        lines = []
        for a in by.get(it["iid"], []):
            for ring in a["segmentation"]:
                pts = np.asarray(ring, float).reshape(-1, 2)
                if len(pts) < 3: continue
                pts = pts / [it["w"], it["h"]]; pts = np.clip(pts, 0, 1)
                lines.append("0 " + " ".join(f"{v:.6f}" for v in pts.reshape(-1)))
        (yd / "labels" / s / f"{it['stem']}.txt").write_text("\n".join(lines))
    (yd / "data.yaml").write_text(f"path: {yd.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: filament\n")

    # test items (no labels)
    if P["test_dir"].exists():
        for p in sorted(P["test_dir"].glob("*.jp*g")):
            h, w = read_gray(p).shape
            items.append(dict(name=p.name, stem=p.stem, path=str(p), inst=None, h=h, w=w, centers=[], n_gt=0, split="test"))
    json.dump(items, open(out / "items.json", "w"))
    c = {s: sum(i["split"] == s for i in items) for s in ("train", "val", "test")}
    print("prepared:", c, "| filaments:", sum(i["n_gt"] for i in items))


# ----------------------------------------------------------------------------
# training / inference (torch side is imported lazily)
# ----------------------------------------------------------------------------
def cmd_infer(cfg, split, mx):
    import models
    items = load_items(cfg, split)
    if mx: items = items[:mx]
    yw = Path(cfg.out) / "yolo" / "run" / "weights" / "best.pt"; uw = Path(cfg.out) / "unet" / "unet_best.pt"
    pred = models.Predictor(cfg, yw, uw); d = cache_dir(cfg, split)
    sf = d / "scores.json"; sc = json.load(open(sf)) if sf.exists() else {}
    for k, it in enumerate(items, 1):
        if (d / f"{it['stem']}_p.png").exists() and it["stem"] in sc: continue
        p, yi, ys = pred(it["path"])
        cv2.imwrite(str(d / f"{it['stem']}_p.png"), np.round(p * 255).astype(np.uint8))
        cv2.imwrite(str(d / f"{it['stem']}_y.png"), yi.astype(np.uint16))
        sc[it["stem"]] = [float(s) for s in ys]
        if k % 10 == 0: json.dump(sc, open(sf, "w")); print(f"infer {split} {k}/{len(items)}", flush=True)
    json.dump(sc, open(sf, "w"))


# ----------------------------------------------------------------------------
# tune fusion on validation + metrics table
# ----------------------------------------------------------------------------
def _csv(rows: dict, path):
    import pandas as pd
    pd.DataFrame(rows).T.to_csv(path)


def evaluate(cfg, items, fp, light=False, names=("yolo", "unet", "fused")):
    ev = {n: Evaluator(light=light) for n in names}
    for it in items:
        p8, yi, ys = load_cache(cfg, it); p = p8.astype(np.float32) / 255
        v = variants(p, yi, ys, fp); gt = gt_inst_of(it)
        for n in names: ev[n].add(v[n][0], v[n][1], gt)
    return {n: e.summary() for n, e in ev.items()}


def cmd_tune(cfg):
    items = have_cache(cfg, load_items(cfg, "val"))
    assert items, "run `infer --split val` first"
    data = []
    for it in items:
        p8, yi, ys = load_cache(cfg, it); data.append((p8, yi, ys, gt_inst_of(it) > 0))
    cands = []
    print("stage 1: pixel thresholds (cheap pre-selection by pixel IoU)")
    for t_roi, t_hi, use_y, yc in itertools.product((0.25, 0.35, 0.45, 0.55), (0.5, 0.65, 0.8, 1.01), (0, 1), (0.25, 0.5)):
        fp = FusionParams(t_roi=t_roi, t_hi=t_hi, use_yolo=use_y, yolo_core_conf=yc)
        tp = fpx = fn = 0
        for p8, yi, ys, g in data:
            m = fuse(p8.astype(np.float32) / 255, yi, ys, fp)
            tp += (m & g).sum(); fpx += (m & ~g).sum(); fn += (~m & g).sum()
        cands.append((tp / max(tp + fpx + fn, 1), fp))
    cands = [fp for _, fp in sorted(cands, key=lambda t: -t[0])[:5]]
    print("stage 2: instance post-processing, selected directly on the OFFICIAL metric (PQ @ IoU>0.5)")
    bo, bp = -1, cands[0]
    for base, mr, ma in itertools.product(cands, (0, 6, 10, 16, 24), (10, 20, 40)):
        fp = FusionParams(**{**base.__dict__, "merge_r": mr, "min_area": ma})
        s = evaluate(cfg, items, fp, light=True, names=("fused",))["fused"]
        print(f"  t_roi={fp.t_roi} t_hi={fp.t_hi} yolo={fp.use_yolo}/{fp.yolo_core_conf} merge_r={mr:2d} min_area={ma:2d}  PQ={s['PQ']:.4f}  iou={s['iou']:.3f}")
        if s["PQ"] > bo: bo, bp = s["PQ"], fp
    json.dump(bp.__dict__, open(Path(cfg.out) / "fusion.json", "w"), indent=1)
    print(f"selected (val PQ {bo:.4f}):", bp)
    cmd_evaluate(cfg, "val")


def cmd_evaluate(cfg, split, mx=0):
    items = have_cache(cfg, load_items(cfg, split))
    if mx: items = items[:mx]
    assert items, f"no cached predictions for {split}; run `infer --split {split}`"
    res = evaluate(cfg, items, load_fusion(cfg))
    out = Path(cfg.out); json.dump(res, open(out / f"metrics_{split}.json", "w"), indent=1)
    _csv(res, out / f"metrics_{split}.csv")
    keys = ["PQ", "iou", "precision", "recall", "dice", "AP@0.5", "AP@0.75", "hit_rate@0.5", "miss_rate@0.5", "boundary_f1", "thin_pixel_recall", "clDice"]
    print(f"\n=== {split}: {len(items)} images ===")
    print(f"{'':8s}" + "".join(f"{k[:11]:>12s}" for k in keys))
    for n, s in res.items(): print(f"{n:8s}" + "".join(f"{s[k]:12.4f}" for k in keys))
    viz.bucket_fig({"YOLO": res["yolo"], "Attention U-Net": res["unet"], "Fused": res["fused"]}, out / f"detail_by_size_{split}.png")


# ----------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------
def cmd_triplets(cfg, split, mx):
    fp = load_fusion(cfg); items = have_cache(cfg, load_items(cfg, split))
    if mx: items = items[:mx]
    d = ensure(Path(cfg.out) / "viz" / "triplets" / split)
    for k, it in enumerate(items, 1):
        p8, yi, ys = load_cache(cfg, it); p = p8.astype(np.float32) / 255
        v = variants(p, yi, ys, fp); img = read_gray(it["path"])
        gt = gt_inst_of(it) if it["inst"] else None
        t = viz.triplet(img, v["fused"][0], gt, v["yolo"][0], title=it["name"])
        cv2.imwrite(str(d / f"{it['stem']}.png"), cv2.cvtColor(t, cv2.COLOR_RGB2BGR))
        if k % 25 == 0: print(f"triplets {split} {k}/{len(items)}", flush=True)
    print("saved ->", d)


def cmd_small(cfg, split="val", n=12):
    fp = load_fusion(cfg); out = Path(cfg.out)
    items = have_cache(cfg, load_items(cfg, split)); pool = []
    for it in items:
        p8, yi, ys = load_cache(cfg, it); gt = gt_inst_of(it)
        for k, a, w in viz.pick_small_instances(gt, 2, 2):
            pool.append((a, w, it, k))
    pool = sorted(pool, key=lambda r: (r[0] if r[1] > 4 else r[0] // 2))   # smallest first, thin ones favoured
    sel = pool[:n // 2] + sorted(pool, key=lambda r: r[1])[:n // 2]
    seen, samples = set(), []
    for a, w, it, k in sel:
        if (it["stem"], k) in seen: continue
        seen.add((it["stem"], k))
        p8, yi, ys = load_cache(cfg, it); p = p8.astype(np.float32) / 255; v = variants(p, yi, ys, fp)
        gt = gt_inst_of(it)
        samples.append(dict(img=read_gray(it["path"]), gt=gt == k, yolo=v["yolo"][0] > 0, unet=v["unet"][0] > 0,
                            fused=v["fused"][0] > 0, name=it["name"], area=a, width=w))
    if samples:
        viz.small_detail_fig(samples, out / f"small_details_{split}.png"); print("saved small_details_%s.png" % split)

    # same idea on the TEST images (no GT -> smallest predicted components)
    titems = have_cache(cfg, load_items(cfg, "test")); pool = []
    for it in titems:
        p8, yi, ys = load_cache(cfg, it); p = p8.astype(np.float32) / 255; v = variants(p, yi, ys, fp); inst = v["fused"][0]
        for k in range(1, int(inst.max()) + 1):
            a = int((inst == k).sum())
            if a >= 30: pool.append((a, it, k, inst, yi, p))
    pool = sorted(pool, key=lambda r: r[0])[:8]; ts = []
    for a, it, k, inst, yi, p in pool:
        ts.append(dict(img=read_gray(it["path"]), fused=inst == k, yolo=yi > 0, p=p, name=it["name"], area=a))
    if ts: viz.small_detail_fig_test(ts, out / "small_details_test.png"); print("saved small_details_test.png")


# ----------------------------------------------------------------------------
# test predictions + submission files
# ----------------------------------------------------------------------------
def cmd_test(cfg):
    fp = load_fusion(cfg); out = Path(cfg.out)
    items = have_cache(cfg, load_items(cfg, "test")); assert items, "run `infer --split test` first"
    md = ensure(out / "test_masks"); rows, coco, stats = [], [], []
    images = []; aid = 1
    for it in items:
        p8, yi, ys = load_cache(cfg, it); p = p8.astype(np.float32) / 255
        inst, sc = variants(p, yi, ys, fp)["fused"]
        cv2.imwrite(str(md / f"{it['stem']}_mask.png"), ((inst > 0) * 255).astype(np.uint8))
        cv2.imwrite(str(md / f"{it['stem']}_inst.png"), inst.astype(np.uint16))
        images.append(dict(id=it["stem"], file_name=it["name"], height=it["h"], width=it["w"]))
        areas = []
        for k in range(1, int(inst.max()) + 1):
            m = inst == k; a = int(m.sum()); areas.append(a)
            # OFFICIAL FORMAT (from the self-evaluation notebook): filament_id = "<image_id>_<n>",
            # segmentation_rle = compressed COCO RLE of that single filament (2048x2048)
            rows.append((f"{it['stem']}_{k}", coco_rle(m)))
            ys_, xs_ = np.where(m)
            coco.append(dict(id=aid, image_id=it["stem"], category_id=1, score=float(sc[k - 1]), area=a,
                             bbox=[int(xs_.min()), int(ys_.min()), int(xs_.max() - xs_.min() + 1), int(ys_.max() - ys_.min() + 1)],
                             segmentation=mask_to_polygons(m), iscrowd=0)); aid += 1
        stats.append((len(areas), areas))
    import pandas as pd
    pd.DataFrame(rows, columns=["filament_id", "segmentation_rle"]).to_csv(out / "submission.csv", index=False)
    json.dump(dict(images=images, categories=[{"id": 1, "name": "filament"}], annotations=coco), open(out / "test_predictions_coco.json", "w"))
    viz.test_summary_fig(stats, out / "test_prediction_summary.png")
    print(f"test: {len(items)} images, {aid - 1} filaments -> submission.csv (+ test_predictions_coco.json, test_masks/)")


# ----------------------------------------------------------------------------
# run the ORGANISERS' self-evaluation notebook on our own predictions
# ----------------------------------------------------------------------------
def cmd_official(cfg, split, notebook, first_only=0):
    """Builds gt_df / pred_df in the competition format and executes the helper cells of the
    official notebook (needs torch + pycocotools) -> exact PQ + IoU / Dice / many-to-one plots."""
    import pandas as pd
    import matplotlib.pyplot as plt
    from pycocotools import mask as mu
    nbp = notebook or next(iter(glob.glob("**/self-evaluation*.ipynb", recursive=True) + glob.glob("/mnt/user-data/uploads/self-evaluation*.ipynb")), None)
    assert nbp, "pass --notebook path/to/self-evaluation-notebook.ipynb"
    fp = load_fusion(cfg); items = have_cache(cfg, load_items(cfg, split)); assert items
    P = locate_dataset(cfg.data_root); d = json.load(open(P["ann"]))
    imgs = {i["id"]: i for i in d["images"]}; by = {}
    for a in d["annotations"]: by.setdefault(a["image_id"], []).append(a)
    stems = {it["stem"] for it in items}
    gt_rows = []
    for iid, im in imgs.items():                       # every annotator version of every image in this split
        if Path(im["file_name"]).stem not in stems: continue
        if first_only and iid not in {it["iid"] for it in items}: continue      # only the annotator used for training masks
        for a in by.get(iid, []):
            polys = [r for r in a["segmentation"] if len(r) >= 6]
            if polys:
                rle = mu.merge(mu.frPyObjects(polys, im["height"], im["width"]))
                gt_rows.append((f"{iid}_{a['id']}", rle["counts"].decode("ascii")))
    pr_rows = []
    for it in items:
        p8, yi, ys = load_cache(cfg, it); inst, _ = variants(p8.astype(np.float32) / 255, yi, ys, fp)["fused"]
        pr_rows += [(f"{it['stem']}_{k}", coco_rle(inst == k)) for k in range(1, int(inst.max()) + 1)]
    gt_df = pd.DataFrame(gt_rows, columns=["filament_id", "segmentation_rle"])
    pred_df = pd.DataFrame(pr_rows, columns=["filament_id", "segmentation_rle"])
    nb = json.load(open(nbp)); ns = {}
    for k in (1, 3, 4, 5): exec("".join(nb["cells"][k]["source"]), ns)       # imports + helper functions only
    ov = ns["get_overlap_df"](gt_df, pred_df); pq = ns["get_pq_score"](ov)
    print(f"OFFICIAL PQ ({split}, {len(items)} images, {len(gt_df)} GT filaments, {len(pred_df)} predicted): {pq:.4f}")
    out = Path(cfg.out)
    fig = plt.figure(figsize=(18, 4.5))
    plt.subplot(1, 3, 1); ns["plot_distribution"](ov["iou_matrix"], f"IoU distribution (PQ={pq:.3f})", "IoU")
    plt.subplot(1, 3, 2); ns["plot_distribution"](ov["dice_matrix"], "Dice distribution", "Dice")
    plt.subplot(1, 3, 3); ns["plot_m2n_counts"](ov, "Many-to-one / one-to-many")
    fig.tight_layout(); fig.savefig(out / f"official_eval_{split}.png", dpi=130)
    json.dump(dict(PQ=pq, split=split), open(out / f"official_pq_{split}.json", "w"))


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--split", default="val"); ap.add_argument("--max", type=int, default=0); ap.add_argument("--notebook", default=""); ap.add_argument("--first_only", type=int, default=0)
    cfg, ns = cfg_from_cli(ap); c = ns.cmd
    if c == "prep": cmd_prep(cfg)
    elif c == "yolo-train": import models; models.train_yolo(cfg)
    elif c == "unet-train": import models; models.train_unet(cfg, load_items(cfg))
    elif c == "infer": cmd_infer(cfg, ns.split, ns.max)
    elif c == "tune": cmd_tune(cfg)
    elif c == "evaluate": cmd_evaluate(cfg, ns.split, ns.max)
    elif c == "curves": print("saved", viz.plot_curves(cfg.out))
    elif c == "viz-triplets": cmd_triplets(cfg, ns.split, ns.max)
    elif c == "viz-small": cmd_small(cfg, ns.split)
    elif c == "test": cmd_test(cfg)
    elif c == "official": cmd_official(cfg, ns.split, ns.notebook, ns.first_only)
    elif c == "all":
        cmd_prep(cfg)
        import models; models.train_yolo(cfg); models.train_unet(cfg, load_items(cfg))
        for s in ("val", "train", "test"): cmd_infer(cfg, s, 0)
        cmd_tune(cfg); cmd_official(cfg, "val", ""); cmd_evaluate(cfg, "train", 300); viz.plot_curves(cfg.out)
        cmd_triplets(cfg, "train", 0); cmd_triplets(cfg, "val", 0); cmd_triplets(cfg, "test", 0)
        cmd_small(cfg, "val"); cmd_test(cfg)
    else: sys.exit(__doc__)


if __name__ == "__main__":
    main()