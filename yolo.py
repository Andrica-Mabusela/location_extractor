#!/usr/bin/env python3
"""
Weapon detection (gun / knife / phone) with torchvision Faster R-CNN.
Works with COCO-format folders: train/, val/, test/  (each has images + _annotations.coco.json)

Install:
    pip install torch torchvision torchmetrics pycocotools pillow

Modes:
    python detect_weapons.py overfit --train_dir train          # sanity check on 16 images
    python detect_weapons.py train   --train_dir train --val_dir val --test_dir test --epochs 30
    python detect_weapons.py test    --weights runs/best.pth --test_dir test    # metrics + threshold sweep
    python detect_weapons.py predict --weights runs/best.pth --source my_images --thresh 0.5
"""
import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler
from torchmetrics.detection import MeanAveragePrecision
from torchvision import tv_tensors
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import box_iou
from torchvision.transforms import v2 as T
from torchvision.transforms.v2 import functional as F

# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
train_tf = T.Compose([
    T.ToImage(),
    T.RandomHorizontalFlip(0.5),
    T.ColorJitter(0.3, 0.3, 0.3, 0.05),
    T.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.8, 1.2)),
    T.SanitizeBoundingBoxes(),  # drop boxes that became degenerate (and their labels)
    T.ToDtype(torch.float32, scale=True),
])
eval_tf = T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True)])


class CocoDet(Dataset):
    """COCO json -> (image tensor, {"boxes": XYXY pixels, "labels": int64})."""

    def __init__(self, split_dir, ann_name, transforms=None):
        x = f"{split_dir}/.."
        self.root = Path(x)
        ann_path = self.root / ann_name
        if not ann_path.exists():
            raise FileNotFoundError(f"Missing {ann_path}. Each split folder needs its images + {ann_name}")
        coco = json.load(open(ann_path))
        self.images = coco["images"]
        self.names = {c["id"]: c["name"] for c in coco["categories"]}
        self.anns = defaultdict(list)
        for a in coco["annotations"]:
            self.anns[a["image_id"]].append(a)
        self.transforms = transforms

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        info = self.images[i]
        img = Image.open(self.root / info["file_name"]).convert("RGB")
        W, H = img.size
        boxes, labels = [], []
        for a in self.anns[info["id"]]:
            x, y, w, h = a["bbox"]  # COCO format: x, y, width, height
            x1, y1, x2, y2 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            boxes.append([x1, y1, x2, y2])
            labels.append(a["category_id"])
        boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        target = {
            "boxes": tv_tensors.BoundingBoxes(boxes, format="XYXY", canvas_size=(H, W)),
            "labels": torch.tensor(labels, dtype=torch.int64),
        }
        if self.transforms:
            img, target = self.transforms(img, target)
        return img, target


def collate(batch):
    imgs, tgts = tuple(zip(*batch))
    for t in tgts:
        t["boxes"] = t["boxes"].as_subclass(torch.Tensor)  # plain tensors for the model
    return imgs, tgts


def make_sampler(ds):
    """Oversample images that contain rare classes."""
    counts = Counter(a["category_id"] for anns in ds.anns.values() for a in anns)
    bg_w = 1.0 / (sum(counts.values()) / max(1, len(counts)))
    weights = []
    for info in ds.images:
        cls = {a["category_id"] for a in ds.anns[info["id"]]}
        weights.append(max(1.0 / counts[c] for c in cls) if cls else bg_w)
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def real_class_ids(names):
    """Roboflow's id 0 ('objects') is only a placeholder parent, not a real class."""
    return [i for i in sorted(names) if i != 0]


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def build_model(num_classes, min_size=800, max_size=1333, pretrained=True):
    model = fasterrcnn_resnet50_fpn_v2(
        weights="DEFAULT" if pretrained else None,
        weights_backbone=None,
        min_size=min_size,
        max_size=max_size,
    )
    in_f = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_f, num_classes)
    return model


def load_checkpoint(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ck["num_classes"], ck["min_size"], ck["max_size"], pretrained=False)
    model.load_state_dict(ck["model"])
    return model.to(device), ck["names"]


# --------------------------------------------------------------------------- #
# Training / evaluation
# --------------------------------------------------------------------------- #
def set_lr(opt, lr):
    for g in opt.param_groups:
        g["lr"] = lr


def train_one_epoch(model, dl, opt, scaler, device, use_amp, base_lr, warmup_iters):
    model.train()
    total, n = 0.0, 0
    for it, (imgs, tgts) in enumerate(dl):
        if it < warmup_iters:  # linear warmup, first epoch only
            set_lr(opt, base_lr * (it + 1) / warmup_iters)
        imgs = [i.to(device) for i in imgs]
        tgts = [{k: v.to(device) for k, v in t.items()} for t in tgts]
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
            loss = sum(model(imgs, tgts).values())
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            print("  warning: non-finite loss, skipping batch")
            continue
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        total += loss.item()
        n += 1
    return total / max(1, n)


@torch.no_grad()
def collect_predictions(model, dl, device):
    model.eval()
    preds_all, gts_all = [], []
    for imgs, tgts in dl:
        preds = model([i.to(device) for i in imgs])
        preds_all += [{k: v.cpu() for k, v in p.items()} for p in preds]
        gts_all += [{"boxes": t["boxes"], "labels": t["labels"]} for t in tgts]
    return preds_all, gts_all


def compute_map(preds, gts):
    metric = MeanAveragePrecision(iou_type="bbox", class_metrics=True)
    metric.update(preds, gts)
    return metric.compute()


def per_class_report(m, names):
    ids = m["classes"].reshape(-1).tolist()
    aps = m["map_per_class"].reshape(-1).tolist()
    return "  ".join(f"{names.get(i, i)}={ap:.3f}" for i, ap in zip(ids, aps))


def fit(model, train_dl, val_dl, args, device, out, names, num_classes):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=5e-4)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ckpt_path = out / "best.pth"
    best, bad_epochs = -1.0, 0

    for epoch in range(args.epochs):
        lr = 0.5 * args.lr * (1 + math.cos(math.pi * epoch / args.epochs))  # cosine decay
        set_lr(opt, lr)
        warm = min(300, len(train_dl)) if epoch == 0 else 0
        loss = train_one_epoch(model, train_dl, opt, scaler, device, use_amp, lr, warm)

        preds, gts = collect_predictions(model, val_dl, device)
        m = compute_map(preds, gts)
        map50 = float(m["map_50"])
        print(f"epoch {epoch + 1:>3}/{args.epochs}  loss={loss:.4f}  mAP50={map50:.3f}  "
              f"mAP={float(m['map']):.3f}  recall@100={float(m['mar_100']):.3f}")

        if map50 > best:
            best, bad_epochs = map50, 0
            torch.save({"model": model.state_dict(), "num_classes": num_classes, "names": names,
                        "min_size": args.min_size, "max_size": args.max_size}, ckpt_path)
            print(f"    new best -> {ckpt_path}   per-class AP: {per_class_report(m, names)}")
        else:
            bad_epochs += 1
            if args.patience and bad_epochs >= args.patience:
                print(f"early stop: no improvement for {args.patience} epochs")
                break
    return ckpt_path


# --------------------------------------------------------------------------- #
# Precision / recall at different confidence thresholds
# --------------------------------------------------------------------------- #
def match_stats(preds, gts, thr, class_ids, iou_thr=0.5):
    """Per class [TP, FP, FN] at a given confidence threshold."""
    stats = {c: [0, 0, 0] for c in class_ids}
    for p, g in zip(preds, gts):
        keep = p["scores"] >= thr
        order = p["scores"][keep].argsort(descending=True)
        pb, pl = p["boxes"][keep][order], p["labels"][keep][order]
        for c in class_ids:
            pbc, gbc = pb[pl == c], g["boxes"][g["labels"] == c]
            if len(gbc) == 0:
                stats[c][1] += len(pbc)
                continue
            if len(pbc) == 0:
                stats[c][2] += len(gbc)
                continue
            iou, used, tp = box_iou(pbc, gbc), set(), 0
            for i in range(len(pbc)):
                row = iou[i].clone()
                for j in used:
                    row[j] = -1
                j = int(row.argmax())
                if row[j] >= iou_thr:
                    used.add(j)
                    tp += 1
            stats[c][0] += tp
            stats[c][1] += len(pbc) - tp
            stats[c][2] += len(gbc) - tp
    return stats


def threshold_sweep(preds, gts, names, thresholds=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)):
    ids = real_class_ids(names)
    print("\nPrecision / recall by confidence threshold (IoU >= 0.5)")
    print("thr   " + "".join(f"{names[c]:^22}" for c in ids))
    print("      " + "".join(f"{'prec':>10}{'recall':>12}" for _ in ids))
    for thr in thresholds:
        s = match_stats(preds, gts, thr, ids)
        row = f"{thr:<6.2f}"
        for c in ids:
            tp, fp, fn = s[c]
            prec = tp / (tp + fp) if tp + fp else float("nan")
            rec = tp / (tp + fn) if tp + fn else float("nan")
            row += f"{prec:>10.3f}{rec:>12.3f}"
        print(row)
    print("Pick the threshold that gives the recall you need on gun/knife with acceptable precision.\n")


# --------------------------------------------------------------------------- #
# Visualization / inference
# --------------------------------------------------------------------------- #
@torch.no_grad()
def detect(model, img, device, thresh):
    model.eval()
    out = model([img.to(device)])[0]
    keep = out["scores"] >= thresh
    return {k: v[keep].cpu() for k, v in out.items()}


def annotate(pil, boxes, texts, color):
    pil = pil.copy()
    d = ImageDraw.Draw(pil)
    for (x1, y1, x2, y2), t in zip(boxes.tolist(), texts):
        d.rectangle([x1, y1, x2, y2], outline=color, width=3)
        d.text((x1 + 3, y1 + 3), t, fill=color)
    return pil


def save_comparisons(model, ds, indices, out_dir, device, thresh, names):
    """Left half: ground truth (red). Right half: predictions (green)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for idx in indices:
        img, tgt = ds[idx]
        pil = F.to_pil_image(img)
        gt = annotate(pil, tgt["boxes"].as_subclass(torch.Tensor),
                      [names.get(int(l), str(int(l))) for l in tgt["labels"]], "red")
        p = detect(model, img, device, thresh)
        pr = annotate(pil, p["boxes"],
                      [f"{names.get(int(l), int(l))} {s:.2f}" for l, s in zip(p["labels"], p["scores"])],
                      "lime")
        canvas = Image.new("RGB", (pil.width * 2, pil.height))
        canvas.paste(gt, (0, 0))
        canvas.paste(pr, (pil.width, 0))
        canvas.save(out_dir / f"{idx}.jpg")
    print(f"saved {len(indices)} comparison images (red=truth, green=prediction) to {out_dir}")


def run_predict(args, device, out):
    model, names = load_checkpoint(args.weights, device)
    dest = out / "predictions"
    dest.mkdir(parents=True, exist_ok=True)
    paths = [p for p in Path(args.source).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    for p in sorted(paths):
        pil = Image.open(p).convert("RGB")
        res = detect(model, eval_tf(pil), device, args.thresh)
        texts = [f"{names.get(int(l), int(l))} {s:.2f}" for l, s in zip(res["labels"], res["scores"])]
        annotate(pil, res["boxes"], texts, "lime").save(dest / p.name)
        print(f"{p.name}: {texts if texts else 'nothing detected'}")
    print(f"annotated images saved to {dest}")


def run_test(args, device, out, dl_kw):
    model, names = load_checkpoint(args.weights, device)
    test_ds = CocoDet(args.test_dir, "test_annotations.coco.json", eval_tf)
    dl = DataLoader(test_ds, batch_size=args.batch, **dl_kw)
    preds, gts = collect_predictions(model, dl, device)
    m = compute_map(preds, gts)
    print(f"TEST ({len(test_ds)} images)  mAP50={float(m['map_50']):.3f}  mAP={float(m['map']):.3f}  "
          f"recall@100={float(m['mar_100']):.3f}")
    print("per-class AP:", per_class_report(m, names))
    threshold_sweep(preds, gts, names)
    save_comparisons(model, test_ds, list(range(min(20, len(test_ds)))), out / "test_preds",
                     device, args.thresh, names)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["overfit", "train", "test", "predict"])
    ap.add_argument("--train_dir", default="train")
    ap.add_argument("--val_dir", default="val")
    ap.add_argument("--test_dir", default="test")
    ap.add_argument("--ann_name", default="train_annotations.coco.json")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--epochs", type=int, default=None, help="default: 40 for overfit, 30 for train")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--workers", type=int, default=4, help="use 0 on Windows if you get dataloader errors")
    ap.add_argument("--min_size", type=int, default=800, help="lower to save memory, raise for small objects")
    ap.add_argument("--max_size", type=int, default=1333)
    ap.add_argument("--patience", type=int, default=10, help="early-stop after N epochs without improvement (0=off)")
    ap.add_argument("--thresh", type=float, default=0.5, help="confidence threshold used when drawing boxes")
    ap.add_argument("--balance", action="store_true", help="oversample images with rare classes")
    ap.add_argument("--weights", default="runs/best.pth", help="checkpoint for test / predict")
    ap.add_argument("--source", default=None, help="image folder for predict mode")
    args = ap.parse_args()
    if args.epochs is None:
        args.epochs = 40 if args.mode == "overfit" else 30

    random.seed(0)
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"device: {device}")
    dl_kw = dict(num_workers=args.workers, collate_fn=collate, persistent_workers=args.workers > 0)

    if args.mode == "predict":
        assert args.source, "--source <image folder> is required for predict mode"
        return run_predict(args, device, out)
    if args.mode == "test":
        return run_test(args, device, out, dl_kw)

    if args.mode == "overfit":
        base = CocoDet(args.train_dir, "train_annotations.coco.json", eval_tf)  # no augmentation on purpose
        names = base.names
        subset = Subset(base, list(range(min(16, len(base)))))
        train_dl = DataLoader(subset, batch_size=4, shuffle=True, **dl_kw)
        val_dl = DataLoader(subset, batch_size=4, **dl_kw)
        val_ds = subset
    else:
        train_ds = CocoDet(args.train_dir, "train_annotations.coco.json", train_tf)
        val_ds = CocoDet(args.val_dir, "val_annotations.coco.json", eval_tf)
        names = train_ds.names
        print(f"train: {len(train_ds)} images | val: {len(val_ds)} images | classes: {names}")
        for split, ds in (("train", train_ds), ("val", val_ds)):
            c = Counter(names[a["category_id"]] for anns in ds.anns.values() for a in anns)
            print(f"  {split} boxes per class: {dict(c)}")
        if args.balance:
            train_dl = DataLoader(train_ds, batch_size=args.batch, sampler=make_sampler(train_ds), **dl_kw)
        else:
            train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, **dl_kw)
        val_dl = DataLoader(val_ds, batch_size=args.batch, **dl_kw)

    num_classes = max(names) + 1  # index 0 acts as background in torchvision
    model = build_model(num_classes, args.min_size, args.max_size).to(device)
    ckpt = fit(model, train_dl, val_dl, args, device, out, names, num_classes)

    # reload the best weights, save validation visualizations
    model, names = load_checkpoint(ckpt, device)
    save_comparisons(model, val_ds, list(range(min(20, len(val_ds)))), out / f"{args.mode}_preds",
                     device, args.thresh, names)

    # final honest evaluation on the test set (only after training is finished)
    if args.mode == "train" and Path(args.test_dir, "test_annotations.coco.json").exists():
        print("\n=== Final evaluation on test set ===")
        args.weights = str(ckpt)
        run_test(args, device, out, dl_kw)


if __name__ == "__main__":
    main()
