# YOLOv5 detector assets

The current application loads `yolov5_master/weights/best.pt` through the local YOLOv5 `models.common.AutoShape` and `models.experimental.attempt_load` modules. A checkpoint by itself is therefore **not sufficient for this implementation**: the compatible YOLOv5 model code and its runtime dependencies must also be available. The detector supplies candidate well boxes; physical numbering and 16 color features are computed by this project's own code.

The local YOLOv5 checkout is excluded from Git. The author has backed up the project. Historical training runs, VOC2007 originals, split lists and inference previews were removed from this application copy; preserve them in that research backup. Its location has not been independently verified. The paths below identify the retained runtime assets and the historical evidence:

| Local path | Purpose |
| --- | --- |
| `weights/best.pt` | Current inference checkpoint; SHA-256 `c0e0a38c97d7b620d9ea9f961100d0a256c72de2b0513ca50c542bed7a81c480` |
| `runs/train/exp/`, `runs/train/exp2/` (research backup) | Two training runs with `opt.yaml`, `hyp.yaml`, epoch metrics, curves, visualizations, and `best.pt`/`last.pt` |
| `runs/train/exp2/weights/best.pt` (research backup) | Byte-identical to the current inference checkpoint |
| External `training_image_datasets/detector/images/{train,val}/` and `labels/{train,val}/` | 113 training and 32 validation image/label pairs; removed from this application after hash-verified copying |
| `VOCdevkit/VOC2007/` (research backup) | 145 original JPEGs and corresponding annotation/label files, plus smaller auxiliary folders |
| `data/circle.yaml` | Dataset pointer to the external package; update its path after relocating the dataset |
| `runs/detect/` (removed from application copy) | Historical inference examples, not needed to load the current model |

The `exp2` configuration records a YOLOv5s starting checkpoint, 100 epochs, batch size 10, and 640-pixel images. Its final `results.csv` row reports validation mAP@0.5 of 0.995. The current 113/32 image and label counts match, and there are no exact SHA-256 or filename matches between the two image folders. The former `circle.yaml` contained stale 78/22 comments and an unrelated VOC download template; its exact original was archived before replacing it with the current local paths and counts. The original YAML SHA-256 is `412f207ba4b8fbb52722a61935a96ac00d128381366a1569b53c1888b5fc017d`. The mAP is a run-internal validation value, not an independently audited 36-well detection rate. The original experimental grouping and possible related photographs across detector splits still need review before making generalization claims.

For a future public source repository, keep the YOLOv5 checkout and raw detector training images out of Git by default. Provide a verified source/version for the compatible runtime, a separately distributed checkpoint if rights permit, and a checksum/provenance record. Preserve the `runs/train` files, configuration, labels, and source images as a separate research archive; do not reduce the sole training record to `best.pt`. The vendored checkout carries its own license file, which requires author review before redistributing that code.


