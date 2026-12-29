"""P0 Diagnostic Suite for DEIM-D-FINE-S on GYMNSA.

Outputs (standard COCO AP/AR are reported separately by DEIM's own validator):
1. GT size counts (<32^2, [32^2, 96^2], >96^2 native px)
2. TIDE-style error decomposition (TP, Bkg_FP, Loc_FP, Dupe_FP, FN)
3. Out-of-fold pure-background FPPI@BG at Recall=0.60 and Recall=0.70 thresholds
4. Encoder Top-300 initial reference point recall on <32px small GT lesions (Enc-Recall@300)
5. Top-20 highest-confidence False Positive visualization montage
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps

DEIM_ROOT = Path(__file__).resolve().parents[1]
if str(DEIM_ROOT) not in sys.path:
    sys.path.insert(0, str(DEIM_ROOT))

from engine.core import YAMLConfig


def box_iou_xyxy(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0.0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def match_prediction_to_gt(box: np.ndarray, gts: np.ndarray, matched: np.ndarray) -> tuple[str, float]:
    """Match a single prediction box against GTs, preferring unmatched GTs with IoU >= 0.5."""
    if len(gts) == 0:
        return "Bkg_FP(EmptyImg)", 0.0
    ious = box_iou_xyxy(box[None, :], gts)[0]
    available = np.where(~matched, ious, -1.0)
    j = int(np.argmax(available))
    if available[j] >= 0.5:
        matched[j] = True
        return "TP", float(available[j])
    best_iou = float(ious.max())
    if best_iou >= 0.5:
        return "Dupe_FP", best_iou
    if best_iou >= 0.1:
        return "Loc_FP", best_iou
    return "Bkg_FP", best_iou


def positive_image_background_fppi(preds_by_img, gts_by_img, image_ids, threshold):
    positive = [i for i in image_ids if len(gts_by_img[i]) > 0]
    if threshold is None:
        return len(positive), None, None
    total = 0
    for img_id in positive:
        gts = gts_by_img[img_id]
        matched = np.zeros(len(gts), dtype=bool)
        for score, box in sorted(preds_by_img.get(img_id, []), key=lambda x: x[0], reverse=True):
            if score < threshold:
                continue
            status, _ = match_prediction_to_gt(box, gts, matched)
            total += status == "Bkg_FP"
    return len(positive), int(total), total / len(positive) if positive else None


def find_threshold_for_recall(preds_by_img, gts_by_img, target_recall: float) -> tuple[float | None, float | None, bool]:
    """Group ties by score so achieved recall matches the exact (s >= threshold) operating point."""
    if not 0.0 < target_recall <= 1.0:
        raise ValueError(f"target_recall must be in (0, 1], got {target_recall}")
    total_gt = sum(len(v) for v in gts_by_img.values())
    if total_gt == 0:
        return None, None, False

    all_preds = []
    for img_id, preds in preds_by_img.items():
        for score, box in preds:
            all_preds.append((score, img_id, box))
    all_preds.sort(key=lambda x: x[0], reverse=True)

    matched_gt = {img_id: np.zeros(len(gts), dtype=bool) for img_id, gts in gts_by_img.items()}
    tp_cum = 0
    for score, group in itertools.groupby(all_preds, key=lambda x: x[0]):
        for _, img_id, box in group:
            gts = gts_by_img.get(img_id, np.zeros((0, 4), dtype=np.float32))
            if len(gts) > 0:
                status, _ = match_prediction_to_gt(box, gts, matched_gt[img_id])
                if status == "TP":
                    tp_cum += 1
        rec = tp_cum / total_gt
        if rec >= target_recall:
            return float(score), float(rec), True

    return None, float(tp_cum / total_gt), False


def run_diagnostics(cfg_path: str, ckpt_path: str, out_dir: str, ann_override: str | None = None,
                    img_override: str | None = None, score_thresh: float = 0.30, device_str: str = "cuda"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    overrides = {}
    if ann_override:
        overrides.setdefault("val_dataloader", {}).setdefault("dataset", {})["ann_file"] = ann_override
    if img_override:
        overrides.setdefault("val_dataloader", {}).setdefault("dataset", {})["img_folder"] = img_override

    cfg = YAMLConfig(cfg_path, **overrides)
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    model = cfg.model.to(device).eval()
    postprocessor = cfg.postprocessor.to(device).eval()

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["ema"]["module"] if "ema" in ckpt and "module" in ckpt["ema"] else ckpt["model"]
    model.load_state_dict(state, strict=True)

    ann_file = cfg.yaml_cfg["val_dataloader"]["dataset"]["ann_file"]
    img_folder = Path(cfg.yaml_cfg["val_dataloader"]["dataset"]["img_folder"])
    coco_gt = json.loads(Path(ann_file).read_text(encoding="utf-8"))

    gts_by_img: dict[int, np.ndarray] = defaultdict(lambda: np.zeros((0, 4), dtype=np.float32))
    gt_areas_by_img: dict[int, list[float]] = defaultdict(list)
    for ann in coco_gt["annotations"]:
        if ann.get("iscrowd", 0):
            continue
        img_id = ann["image_id"]
        x, y, w, h = ann["bbox"]
        box = np.array([[x, y, x + w, y + h]], dtype=np.float32)
        gts_by_img[img_id] = np.vstack([gts_by_img[img_id], box])
        gt_areas_by_img[img_id].append(float(ann.get("area", w * h)))

    n_small_gt = sum(1 for a_list in gt_areas_by_img.values() for a in a_list if a < 32 * 32)
    n_med_gt = sum(1 for a_list in gt_areas_by_img.values() for a in a_list if 32 * 32 <= a <= 96 * 96)
    n_large_gt = sum(1 for a_list in gt_areas_by_img.values() for a in a_list if a > 96 * 96)

    if not hasattr(model.decoder, "_get_decoder_input"):
        raise RuntimeError("model.decoder._get_decoder_input not found; cannot measure Enc-Recall@300")

    expected_queries = int(cfg.yaml_cfg.get("DFINETransformer", {}).get("num_queries", 300))
    enc_ref_cache: list[torch.Tensor] = []
    orig_get_dec = model.decoder._get_decoder_input

    def wrapped_get_dec(*args, **kwargs):
        res = orig_get_dec(*args, **kwargs)
        enc_ref_cache.append(torch.sigmoid(res[1]).detach().cpu())
        return res

    model.decoder._get_decoder_input = wrapped_get_dec

    eval_h, eval_w = cfg.yaml_cfg.get("eval_spatial_size", [768, 768])
    preds_by_img: dict[int, list[tuple[float, np.ndarray]]] = defaultdict(list)
    img_meta = {im["id"]: im for im in coco_gt["images"]}
    bg_img_ids = [im["id"] for im in coco_gt["images"] if len(gts_by_img[im["id"]]) == 0]

    enc_small_total = 0
    enc_small_hit_center = 0
    enc_small_hit_iou20 = 0

    with torch.no_grad():
        for im in coco_gt["images"]:
            img_id = im["id"]
            p = img_folder / im["file_name"]
            with Image.open(p) as pil_raw:
                pil = pil_raw.convert("RGB")
            w_orig, h_orig = pil.size
            pil_rs = pil.resize((eval_w, eval_h), Image.BILINEAR)
            arr = torch.from_numpy(np.array(pil_rs)).permute(2, 0, 1).float() / 255.0
            inp = arr.unsqueeze(0).to(device)
            enc_ref_cache.clear()
            outputs = model(inp, targets=[{"image_id": torch.tensor([img_id], device=device)}])
            orig_sizes = torch.tensor([[w_orig, h_orig]], device=device)
            res = postprocessor(outputs, orig_sizes)[0]

            if len(enc_ref_cache) != 1:
                raise RuntimeError(f"Expected 1 encoder reference capture per image, got {len(enc_ref_cache)}")
            refs_tensor = enc_ref_cache[0]
            if refs_tensor.ndim != 3 or refs_tensor.shape[1:] != (expected_queries, 4):
                raise RuntimeError(f"Unexpected encoder reference shape: {tuple(refs_tensor.shape)}")

            scores = res["scores"].cpu().numpy()
            boxes = res["boxes"].cpu().numpy()
            for s, b in zip(scores, boxes):
                preds_by_img[img_id].append((float(s), b.astype(np.float32)))

            # Enc-Recall@Q on <32^2 native-pixel GT
            if len(gts_by_img[img_id]) > 0:
                refs = refs_tensor[0].numpy()  # [Q, 4] cx,cy,w,h in [0,1]
                rx = refs[:, 0] * w_orig
                ry = refs[:, 1] * h_orig
                rw = refs[:, 2] * w_orig
                rh = refs[:, 3] * h_orig
                ref_xyxy = np.stack([rx - rw / 2, ry - rh / 2, rx + rw / 2, ry + rh / 2], axis=-1)
                gts = gts_by_img[img_id]
                ious = box_iou_xyxy(ref_xyxy, gts)
                for j, (gx1, gy1, gx2, gy2) in enumerate(gts):
                    if gt_areas_by_img[img_id][j] < 32 * 32:
                        enc_small_total += 1
                        in_box = (rx >= gx1) & (rx <= gx2) & (ry >= gy1) & (ry <= gy2)
                        if np.any(in_box):
                            enc_small_hit_center += 1
                        if ious[:, j].max() >= 0.2:
                            enc_small_hit_iou20 += 1

    if enc_small_total != n_small_gt:
        raise RuntimeError(f"Enc-Recall small GT count mismatch: {enc_small_total} != {n_small_gt}")

    # TIDE-style breakdown at fixed score_thresh
    tp_cnt = bkg_fp_cnt = loc_fp_cnt = dupe_fp_cnt = fn_cnt = 0
    fp_gallery = []
    for img_id in img_meta:
        gts = gts_by_img[img_id]
        matched = np.zeros(len(gts), dtype=bool)
        preds = sorted([p for p in preds_by_img[img_id] if p[0] >= score_thresh], key=lambda x: x[0], reverse=True)
        for s, b in preds:
            status, best_iou = match_prediction_to_gt(b, gts, matched)
            if status == "TP":
                tp_cnt += 1
            elif status == "Dupe_FP":
                dupe_fp_cnt += 1
                fp_gallery.append((s, img_id, b, "Dupe_FP"))
            elif status == "Loc_FP":
                loc_fp_cnt += 1
                fp_gallery.append((s, img_id, b, f"Loc_FP(IoU={best_iou:.2f})"))
            else:
                bkg_fp_cnt += 1
                fp_gallery.append((s, img_id, b, status))
        fn_cnt += int((~matched).sum())

    # FPPI@BG at Recall=0.60 and Recall=0.70
    fppi_report = {}
    for rec_t in [0.60, 0.70]:
        th, rec_ach, reachable = find_threshold_for_recall(preds_by_img, gts_by_img, rec_t)
        if reachable:
            bg_fps = sum(sum(1 for s, _ in preds_by_img[bid] if s >= th) for bid in bg_img_ids)
            fppi_val = round(bg_fps / len(bg_img_ids), 4) if bg_img_ids else None
        else:
            bg_fps = None
            fppi_val = None
        n_positive, positive_fp, positive_fppi = positive_image_background_fppi(preds_by_img, gts_by_img, img_meta, th if reachable else None)
        fppi_report[f"recall_{rec_t:.2f}"] = {
            "target_recall": rec_t,
            "reachable": reachable,
            "threshold": th,
            "achieved_recall_50": round(rec_ach, 4) if rec_ach is not None else None,
            "bg_images": len(bg_img_ids),
            "bg_false_positives": int(bg_fps) if bg_fps is not None else None,
            "fppi_at_bg": fppi_val,
            "positive_images": n_positive,
            "positive_image_background_fp": positive_fp,
            "positive_image_background_fppi": positive_fppi,
        }

    summary = {
        "checkpoint": str(ckpt_path),
        "eval_spatial_size": [eval_h, eval_w],
        "num_queries": expected_queries,
        "val_images": len(coco_gt["images"]),
        "bg_images": len(bg_img_ids),
        "gt_counts": {"small_lt32": n_small_gt, "medium": n_med_gt, "large_gt96": n_large_gt, "total": n_small_gt + n_med_gt + n_large_gt},
        "enc_recall_small": {
            "small_gt_total": enc_small_total,
            "center_inside_recall": round(enc_small_hit_center / enc_small_total, 4) if enc_small_total else None,
            "iou20_recall": round(enc_small_hit_iou20 / enc_small_total, 4) if enc_small_total else None,
        },
        "tide_at_thresh": {
            "score_thresh": score_thresh,
            "TP": tp_cnt,
            "Bkg_FP": bkg_fp_cnt,
            "Loc_FP": loc_fp_cnt,
            "Dupe_FP": dupe_fp_cnt,
            "FN": fn_cnt,
        },
        "fppi_bg": fppi_report,
    }
    (out / "diagnose_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    # Save Top-20 FP montage (non-fatal if rendering fails)
    fp_gallery.sort(key=lambda x: x[0], reverse=True)
    top20 = fp_gallery[:20]
    if top20:
        try:
            cols, rows = 5, 4
            tile = 224
            canvas = Image.new("RGB", (cols * tile, rows * tile), (20, 20, 20))
            pasted = 0
            for s, img_id, b, tag in top20:
                if not np.isfinite(b).all():
                    continue
                with Image.open(img_folder / img_meta[img_id]["file_name"]) as im_raw:
                    im = im_raw.convert("RGB")
                draw = ImageDraw.Draw(im)
                draw.rectangle(b.tolist(), outline=(255, 60, 60), width=3)
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                half = max(b[2] - b[0], b[3] - b[1], 64) * 1.4
                x1 = max(0, min(im.width, int(cx - half)))
                y1 = max(0, min(im.height, int(cy - half)))
                x2 = max(0, min(im.width, int(cx + half)))
                y2 = max(0, min(im.height, int(cy + half)))
                if x2 <= x1 or y2 <= y1:
                    continue
                crop = ImageOps.pad(im.crop((x1, y1, x2, y2)), (tile, tile), color=(20, 20, 20))
                d2 = ImageDraw.Draw(crop)
                label = f"{tag} {s:.2f}"
                d2.rectangle([2, 2, 2 + len(label) * 6 + 6, 18], fill=(0, 0, 0))
                d2.text((5, 5), label, fill=(255, 255, 0))
                canvas.paste(crop, ((pasted % cols) * tile, (pasted // cols) * tile))
                pasted += 1
            if pasted > 0:
                canvas.save(out / "top20_fp_montage.png")
        except (OSError, ValueError) as exc:
            print(f"[WARN] Failed to save top20_fp_montage.png: {exc}", file=sys.stderr)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("-r", "--ckpt", required=True)
    ap.add_argument("-o", "--out-dir", required=True)
    ap.add_argument("--ann-file", default=None)
    ap.add_argument("--img-folder", default=None)
    ap.add_argument("--score-thresh", type=float, default=0.30)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    run_diagnostics(args.config, args.ckpt, args.out_dir, args.ann_file, args.img_folder, args.score_thresh, args.device)

