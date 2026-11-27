# Flood Water Auto-Labeling Research Notes

## Current Direction

The best practical route is not to replace the realtime YOLO model with SAM/SAM3. Use foundation models and color/geometry rules to create better labels, then train a compact YOLO segmentation model for realtime preview.

Recommended loop:

1. Use the current YOLO11-seg model as the high-precision anchor.
2. Add missed muddy-water candidates with road ROI plus color/texture/reflection rules.
3. Refine candidate boxes/masks with SAM2 where it helps the boundary.
4. Export YOLO segmentation labels and large overlay previews.
5. Manually reject bad labels and add hard negatives.
6. Retrain YOLO11-seg and repeat.

## Local Findings

Generated comparison:

- `D:\My_backup\workspace\flood_test\outputs\research\all_methods_compare_skip_sam3.jpg`
- `D:\My_backup\workspace\flood_test\outputs\research\sam3_muddy_water_threshold_sweep.jpg`
- `D:\My_backup\workspace\flood_test\outputs\research\hakpa_auto_label_candidates_smoke_contact.jpg`
- `D:\My_backup\workspace\flood_test\outputs\research\hakpa_auto_label_candidates_yolo_color_smoke_contact.jpg`
- `D:\My_backup\workspace\flood_test\outputs\research\sam3_selective_yeongildae_smoke\contact_sheet.jpg`
- `D:\My_backup\workspace\flood_test\outputs\research\sam3_selective_hakpa_smoke\contact_sheet.jpg`
- `D:\My_backup\workspace\flood_test\outputs\research\sam3_selective_hakpa_probe_low\contact_sheet.jpg`

Observations:

- Current YOLO11 is conservative but comparatively stable.
- YOLOE and GroundingDINO+SAM2 produce many candidates, but they over-segment road, crosswalk, and broad wet surfaces.
- SAM2 is useful as a mask refiner when the candidate box is already good; it is not a good detector by itself.
- SAM3 text prompt `muddy water` did not detect ambiguous early frames on CPU. On a clear flooded frame it worked, but low thresholds quickly produced too many masks. Use it as a supplemental candidate source, not as the main labeler.
- The first Hakpa Harbor auto-label smoke test shows that YOLO+color can recover the right-side flooded road, but it still leaks into left sidewalk/edge areas. SAM2 refinement increased the mask area and is not safe as a default until candidate boxes are cleaner.
- `tools/build_sam3_selective_labels.py` successfully created accepted SAM3 labels on Yeongildae flood frames. This confirms the "use only good SAM3 frames" workflow.
- Hakpa Harbor with strict `muddy water` style prompts produced no SAM3 candidates at 60s/120s. A lower-threshold prompt probe did produce a mask, but it was too broad and included crosswalk/road surface. Treat low-threshold SAM3 as discovery only, not training labels.

New tool:

- `tools/build_auto_label_candidates.py`
- It creates images, YOLO segmentation labels, overlays, and metadata from YOLO candidates, muddy-color candidates, optional SAM2 refinement, road surface polygons, and forbidden polygons.
- Current recommendation: start with YOLO+color only, review overlays, then enable SAM2 only for selected clean candidate regions.
- `tools/build_sam3_selective_labels.py`
- It samples video frames, runs SAM3 with multiple prompts, clips masks to valid road/surface polygons, rejects low-score/out-of-ROI/too-large masks, and saves only accepted masks as YOLO segmentation labels.
- Default `--max-surface-area-frac` is intentionally conservative. Raise it only for frames where the true flood covers most of the road.
- Current recommendation: use high-confidence settings for training candidates, and use low-threshold settings only to discover useful prompts or time ranges.

## Candidate Methods

### 1. YOLO11 Anchor + SAM2 Refinement

Use the latest trained model to propose masks, convert each mask or box into a SAM2 prompt, and keep the refined mask only when it overlaps the original detection enough.

Pros:

- Uses the model that already works best in this CCTV domain.
- Fewer false positives than zero-shot text methods.
- Easy to convert back into YOLO labels.

Cons:

- Cannot recover areas YOLO completely misses unless combined with another candidate generator.
- SAM2 can change boundaries in undesirable ways if the prompt box includes sidewalk, car, or crosswalk.

Priority: highest.

### 2. Road ROI + Muddy Color Candidate + SAM2

For fixed CCTV, use a road-surface polygon and muddy-water color ranges to propose missing regions. Then use SAM2 or morphological smoothing to clean the edges.

Pros:

- Good fit for this specific muddy-water color.
- Can recover top/right flooded-road areas that YOLO misses.
- Cheap and fast on CPU.

Cons:

- Must prevent sidewalk/building/awning leakage with per-camera ROI.
- Color changes with rain, night, exposure, and headlights.

Priority: highest for Hakpa Harbor and Yeongildae.

### 3. SAM3 Text/Concept Segmentation

Use prompts like `muddy water`, `flooded road`, `brown flood water`, or example-guided prompts to produce supplemental masks.

Pros:

- Can find concept-level regions without training.
- Potentially useful for bootstrapping difficult frames.

Cons:

- Text-only prompt was unreliable in the local sweep.
- CPU inference is slow.
- Needs strict ROI and confidence filtering to avoid label noise.

Priority: medium, only as an optional candidate source.

### 4. GroundingDINO + SAM2

Use text prompts to get boxes, then pass boxes to SAM2.

Pros:

- Good general-purpose open-vocabulary label proposal pipeline.
- Useful for finding broad candidate areas before filtering.

Cons:

- Local comparison over-segmented broad wet road/crosswalk areas.
- Bounding boxes are coarse; SAM2 then segments whatever is inside.

Priority: medium-low.

### 5. YOLOE / YOLOE-26 Open-Vocabulary Segmentation

Use open-vocabulary prompts such as `flooded road`, `muddy water`, `puddle`.

Pros:

- Realtime-style model family and compatible with Ultralytics workflow.
- Good candidate generator if tuned carefully.

Cons:

- Local comparison was too broad at low confidence.
- Not reliable enough to write labels directly.

Priority: medium-low for labeling, interesting for later realtime experiments.

### 6. Semantic Segmentation Models

Train or fine-tune SegFormer, DeepLabV3+, U-Net, Mask2Former, or similar semantic segmentation models on corrected masks.

Pros:

- Better suited to continuous surfaces than instance segmentation.
- Can produce a single coherent flooded-road region.

Cons:

- Needs pixel masks, not only polygon instances.
- More integration work for realtime preview.

Priority: medium after we have a cleaner validation set.

### 7. Video Propagation

Label keyframes and propagate masks through neighboring frames using SAM2 video propagation, optical flow, or mask tracking.

Pros:

- Best way to reduce manual labeling for a 20-minute fixed-camera video.
- Keeps edges temporally smooth.

Cons:

- Moving vehicles occlude water and can drag masks.
- Needs periodic correction keyframes.

Priority: high after the seed labels are cleaner.

## Data Strategy

Do not train on every pseudo-label blindly. The main risk is bad labels teaching the model that sidewalks, buildings, crosswalks, and wet asphalt are muddy water.

Recommended dataset buckets:

- Positive flooded-road frames: manually verified.
- Missed muddy-water frames: generated by color/ROI and reviewed.
- Hard negatives: wet road, crosswalk, sidewalk, building front, headlight reflection, no flooding.
- Empty frames: labels intentionally empty.

Validation must be a manually reviewed holdout set. Current train-equals-val metrics are useful only for sanity checks.

## Next Experiment

Build a reviewed auto-label batch for Hakpa Harbor:

1. Sample 150-300 frames across the video.
2. Generate candidates using current YOLO11 at conservative confidence.
3. Add road-ROI muddy-color candidates only inside camera-specific road polygons.
4. Subtract forbidden sidewalk/building polygons before writing labels.
5. Refine selected candidate regions with SAM2 only after candidate leakage is controlled.
6. Reject masks that touch forbidden sidewalk/building zones too much.
7. Render full-size overlay previews.
8. Train YOLO11n/YOLO11s with hard negatives and compare on a fixed validation set.

## References

- SAM2 repository: https://github.com/facebookresearch/sam2
- Ultralytics SAM2 docs: https://docs.ultralytics.com/models/sam-2/
- Transformers SAM3 docs: https://huggingface.co/docs/transformers/model_doc/sam3
- Transformers Grounding DINO docs: https://huggingface.co/docs/transformers/model_doc/grounding-dino
- Transformers CLIPSeg docs: https://huggingface.co/docs/transformers/model_doc/clipseg
- Ultralytics YOLOE docs: https://docs.ultralytics.com/models/yoloe/
- FloodNet paper: https://arxiv.org/abs/2012.02951
- TorchGeo FloodNet dataset: https://huggingface.co/datasets/torchgeo/floodnet
