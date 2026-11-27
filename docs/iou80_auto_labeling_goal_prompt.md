# Auto Labeling IoU 0.80 Goal Prompt

Work only in `D:\My_backup\workspace\flood_test`. Do not modify `Flood_detector-main` or any other project folder. Use only the project `.venv` for dependencies.

Goal: improve automatic labeling or model prediction for road flood water, especially `muddy_water`, until it reaches `mean_iou_positive >= 0.80` against the current human-edited YOLO-seg labels.

Evaluation rules:

- Reference labels are the current manually edited YOLO segmentation labels.
- Primary metric is positive-frame `mean_iou_positive`.
- Secondary metrics are precision, recall, dice, missed positives, and false positives on empty/background frames.
- Do not count manual boxes, manual masks, or ground-truth-derived prompts as real automation. Those may be recorded only as oracle upper-bound experiments.
- Every method must save `best.json`, `results.csv`, overlay images, and a contact sheet so the result can be visually reviewed.

Try these methods, but do not stop at this list:

- YOLO segmentation retraining/fine-tuning with empty/background frames included.
- YOLO11 n/s/m segmentation and any other locally runnable YOLO segmentation version.
- SAM/SAM2/SAM3/SAM3.1, GroundingDINO + SAM, Florence-2, OWL-ViT/OWLv2, Mask2Former, SegFormer, DeepLabV3+, UperNet, or other foundation/semantic segmentation models.
- HSV/Lab/color, reflection, brightness, temporal consistency, optical flow, and previous/next-frame propagation.
- Ensembles such as YOLO + color, YOLO + foundation model, foundation model + temporal smoothing, union/intersection/weighted voting.
- Camera-specific ROI to exclude buildings, sidewalks, sky, signs, and other non-road areas.
- Any other promising local method, model, post-processing, training strategy, or ensemble may be used if it can plausibly improve `mean_iou_positive` to 0.80 or higher.

Workflow:

1. Check dataset size, positive/empty frame count, and class distribution.
2. Run fast sanity checks on 10-20 representative frames.
3. Expand only promising methods to the full manual-label validation set.
4. If `mean_iou_positive >= 0.80`, save the model or inference pipeline plus the exact preview command.
5. If no method reaches 0.80, report the best result, why it failed, and generate additional labeling candidates.
