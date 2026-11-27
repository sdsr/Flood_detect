from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

VAL = ROOT / "datasets" / "yeongildae_manual_5s_labeled30_bg30" / "val"
FRAMES = [
    "yeongildae_00024_00121000ms",
    "yeongildae_00064_00321000ms",
    "yeongildae_00176_00881000ms",
]
GT_COLOR = (80, 230, 80)
OUR_COLOR = (0, 170, 255)
YOLOE_COLOR = (0, 215, 255)
SAM_COLOR = (255, 90, 60)
SAM3_COLOR = (200, 90, 255)


def draw_polys(image, polygons, color, alpha=0.4, thickness=2):
    valid = [np.asarray(p, dtype=np.int32) for p in polygons if len(np.asarray(p)) >= 3]
    if not valid:
        return 0
    overlay = image.copy()
    for points in valid:
        cv2.fillPoly(overlay, [points], color)
    cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)
    for points in valid:
        cv2.polylines(image, [points], True, color, thickness, cv2.LINE_AA)
    return len(valid)


def overlay_masks(image, masks, color, alpha=0.45):
    count = 0
    for mask in masks:
        binary = np.asarray(mask).astype(bool)
        if binary.ndim != 2 or binary.sum() == 0:
            continue
        colored = image.copy()
        colored[binary] = color
        cv2.addWeighted(colored, alpha, image, 1 - alpha, 0, image)
        contours, _ = cv2.findContours((binary * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image, contours, -1, color, 2, cv2.LINE_AA)
        count += 1
    return count


def load_gt_polys(label_path: Path, width: int, height: int):
    polys = []
    if not label_path.exists():
        return polys
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw.split()
        if len(parts) < 7 or parts[0] != "1":
            continue
        coords = [float(v) for v in parts[1:]]
        pts = [[int(coords[i] * width), int(coords[i + 1] * height)] for i in range(0, len(coords) - 1, 2)]
        if len(pts) >= 3:
            polys.append(pts)
    return polys


def label_bar(image, text, color=(255, 255, 255)):
    barred = cv2.copyMakeBorder(image, 36, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(barred, text[:74], (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)
    return barred


def resize_w(image, width):
    return cv2.resize(image, (width, int(image.shape[0] * width / image.shape[1])), interpolation=cv2.INTER_AREA)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare all muddy-water methods (OUR / YOLOE / SAM2 / GDINO+SAM2 / SAM3) on representative frames.")
    parser.add_argument("--our-model", default="models/flood_seg/yeongildae_manual_bg30_yolo11n_aug_e120_best.pt")
    parser.add_argument("--yoloe-model", default="yoloe-11s-seg.pt")
    parser.add_argument("--sam-model", default="sam2_b.pt")
    parser.add_argument("--gdino", default="IDEA-Research/grounding-dino-tiny")
    parser.add_argument("--sam3-model", default="facebook/sam3")
    parser.add_argument("--our-conf", type=float, default=0.25)
    parser.add_argument("--yoloe-conf", type=float, default=0.01)
    parser.add_argument("--yoloe-prompts", default="water,flood,puddle,brown muddy water,flooded road")
    parser.add_argument("--gdino-text", default="muddy water. flood water. puddle. flooded road.")
    parser.add_argument("--sam3-text", default="muddy water")
    parser.add_argument("--box-thr", type=float, default=0.2)
    parser.add_argument("--text-thr", type=float, default=0.2)
    parser.add_argument("--sam3-threshold", type=float, default=0.4)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--class-id", type=int, default=1)
    parser.add_argument("--panel-width", type=int, default=470)
    parser.add_argument("--skip-sam3", action="store_true")
    parser.add_argument("--out", default="outputs/zeroshot/all_methods_compare.jpg")
    args = parser.parse_args()

    frames = {}
    for stem in FRAMES:
        img = cv2.imread(str(VAL / "images" / f"{stem}.jpg"))
        if img is not None:
            frames[stem] = img
        else:
            print(f"skip missing {stem}", file=sys.stderr)
    if not frames:
        raise SystemExit("no frames found")

    gt = {s: load_gt_polys(VAL / "labels" / f"{s}.txt", img.shape[1], img.shape[0]) for s, img in frames.items()}

    # 1) our fine-tuned model
    from ultralytics import YOLO

    print("[1/5] our yolo11n ...", flush=True)
    det = YOLO(str(ROOT / args.our_model))
    our_polys, our_boxes = {}, {}
    for s, img in frames.items():
        r = det.predict(img, conf=args.our_conf, imgsz=args.imgsz, classes=[args.class_id], verbose=False)[0]
        our_polys[s] = list(r.masks.xy) if r.masks is not None else []
        our_boxes[s] = r.boxes.xyxy.cpu().numpy() if (r.boxes is not None and len(r.boxes)) else np.empty((0, 4))
    del det
    gc.collect()

    # 2) YOLOE zero-shot
    yoloe_polys = {s: [] for s in frames}
    try:
        from ultralytics import YOLOE

        print("[2/5] YOLOE ...", flush=True)
        ye = YOLOE(args.yoloe_model)
        prompts = [p.strip() for p in args.yoloe_prompts.split(",") if p.strip()]
        ye.set_classes(prompts, ye.get_text_pe(prompts))
        for s, img in frames.items():
            r = ye.predict(img, conf=args.yoloe_conf, imgsz=args.imgsz, verbose=False)[0]
            yoloe_polys[s] = list(r.masks.xy) if r.masks is not None else []
        del ye
        gc.collect()
    except Exception as exc:  # noqa: BLE001
        print(f"YOLOE failed: {exc}", file=sys.stderr)

    # 3) SAM2 boundary refinement from our boxes (SAM kept for stage 4)
    from ultralytics import SAM

    print("[3/5] SAM2 (our box -> mask) ...", flush=True)
    sam = SAM(args.sam_model)
    sam2_polys = {}
    for s, img in frames.items():
        boxes = our_boxes[s]
        if len(boxes):
            r = sam.predict(img, bboxes=boxes, verbose=False)[0]
            sam2_polys[s] = list(r.masks.xy) if r.masks is not None else []
        else:
            sam2_polys[s] = []

    # 4) Grounding DINO (text -> box) + SAM2 (box -> mask)
    gdino_polys = {s: [] for s in frames}
    gdino_boxn = {s: 0 for s in frames}
    try:
        import torch
        from PIL import Image
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        print("[4/5] Grounding DINO + SAM2 ...", flush=True)
        proc = AutoProcessor.from_pretrained(args.gdino)
        gdino = AutoModelForZeroShotObjectDetection.from_pretrained(args.gdino)
        gdino.eval()
        for s, img in frames.items():
            h, w = img.shape[:2]
            pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            inputs = proc(images=pil, text=args.gdino_text.lower(), return_tensors="pt")
            with torch.no_grad():
                outputs = gdino(**inputs)
            try:
                res = proc.post_process_grounded_object_detection(
                    outputs, inputs.input_ids, box_threshold=args.box_thr, text_threshold=args.text_thr, target_sizes=[(h, w)]
                )[0]
            except TypeError:
                res = proc.post_process_grounded_object_detection(
                    outputs, inputs.input_ids, threshold=args.box_thr, text_threshold=args.text_thr, target_sizes=[(h, w)]
                )[0]
            boxes = res["boxes"].cpu().numpy() if len(res["boxes"]) else np.empty((0, 4))
            gdino_boxn[s] = len(boxes)
            if len(boxes):
                r = sam.predict(img, bboxes=boxes, verbose=False)[0]
                gdino_polys[s] = list(r.masks.xy) if r.masks is not None else []
        del gdino
        gc.collect()
    except Exception as exc:  # noqa: BLE001
        print(f"GDINO failed: {exc}", file=sys.stderr)
    del sam
    gc.collect()

    # 5) SAM3 concept segmentation
    sam3_masks = {s: [] for s in frames}
    sam3_status = "skipped"
    if not args.skip_sam3:
        try:
            import torch
            from PIL import Image
            from transformers import Sam3Model, Sam3Processor

            print("[5/5] SAM3 ...", flush=True)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            t0 = time.time()
            model = Sam3Model.from_pretrained(args.sam3_model).to(device)
            model.eval()
            processor = Sam3Processor.from_pretrained(args.sam3_model)
            print(f"  SAM3 loaded in {time.time() - t0:.1f}s", flush=True)
            for s, img in frames.items():
                pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                inputs = processor(images=pil, text=args.sam3_text, return_tensors="pt").to(device)
                t1 = time.time()
                with torch.no_grad():
                    outputs = model(**inputs)
                results = processor.post_process_instance_segmentation(
                    outputs,
                    threshold=args.sam3_threshold,
                    mask_threshold=0.5,
                    target_sizes=inputs.get("original_sizes").tolist(),
                )[0]
                sam3_masks[s] = [m.cpu().numpy() for m in results.get("masks", [])]
                print(f"  {s}: SAM3_masks={len(sam3_masks[s])} infer={time.time() - t1:.1f}s", flush=True)
            del model
            gc.collect()
            sam3_status = "ok"
        except Exception as exc:  # noqa: BLE001
            sam3_status = f"unavailable ({type(exc).__name__})"
            print(f"SAM3 failed: {exc}", file=sys.stderr)

    # render one big grid: rows = frames, columns = methods
    pw = args.panel_width
    rows = []
    for s in FRAMES:
        if s not in frames:
            continue
        img = frames[s]
        p_gt = img.copy(); n_gt = draw_polys(p_gt, gt[s], GT_COLOR, 0.35, 3)
        p_our = img.copy(); n_our = draw_polys(p_our, our_polys[s], OUR_COLOR)
        p_ye = img.copy(); n_ye = draw_polys(p_ye, yoloe_polys[s], YOLOE_COLOR)
        p_s2 = img.copy(); n_s2 = draw_polys(p_s2, sam2_polys[s], SAM_COLOR)
        p_gd = img.copy(); n_gd = draw_polys(p_gd, gdino_polys[s], SAM_COLOR)
        p_s3 = img.copy(); n_s3 = overlay_masks(p_s3, sam3_masks[s], SAM3_COLOR)

        sam3_label = f"D SAM3 x{n_s3}" if sam3_status == "ok" else f"D SAM3: {sam3_status}"
        bars = [
            label_bar(resize_w(p_gt, pw), f"{s[-9:]} GT x{n_gt}", GT_COLOR),
            label_bar(resize_w(p_our, pw), f"OUR yolo11n x{n_our}", OUR_COLOR),
            label_bar(resize_w(p_ye, pw), f"A YOLOE c{args.yoloe_conf} x{n_ye}", YOLOE_COLOR),
            label_bar(resize_w(p_s2, pw), f"B OURbox+SAM2 x{n_s2}", SAM_COLOR),
            label_bar(resize_w(p_gd, pw), f"C GDINO({gdino_boxn[s]})+SAM2 x{n_gd}", SAM_COLOR),
            label_bar(resize_w(p_s3, pw), sam3_label, SAM3_COLOR),
        ]
        h0 = bars[0].shape[0]
        sep = np.full((h0, 4, 3), 60, dtype=np.uint8)
        row = bars[0]
        for bar in bars[1:]:
            row = cv2.hconcat([row, sep, bar])
        rows.append(row)
        print(f"{s}: GT={n_gt} OUR={n_our} YOLOE={n_ye} SAM2={n_s2} GDINO+SAM2={n_gd} SAM3={n_s3}", flush=True)

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.vconcat(rows))
    print(f"sam3_status: {sam3_status}", flush=True)
    print(f"saved: {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
