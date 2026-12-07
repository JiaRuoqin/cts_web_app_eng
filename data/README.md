# Data layout

`processed/water_36level_16features.csv` and `processed/serum_36level_16features.csv` are local, nontracked full-feature tables. Each contains 45 photographs × 36 fluorescent wells, ordered by photograph ID and then well 1–36. Columns are exactly:

`Con,R,G,B,R/G,R/B,G/B,H,S,B.1,L,A,B.2,C,M,Y,K`

The `Con` field has two decimal places in the CSV. `B.1` is HSV value and `B.2` is CIELAB b. Feature calculations follow the current audit-v1 extractor; the historical 16-feature extraction program has not been recovered.

`manifests/photo_index.csv` maps the 90 retained, shortened photo filenames to provisional experiment IDs, split assignments, and SHA-256 hashes. Water photos are `uploads/36water/36water001.jpg`–`36water045.jpg`; serum photos are `uploads/36bovine serum/36serum001.jpg`–`36serum045.jpg`. `manifests/split_assignments.csv` contains the photograph-level train/validation/test partition without adding columns to the modeling tables. The original timestamped names remain only in a private audit map outside this project. Raw photos, the full provenance manifest, and generated results remain local. Review data rights and provenance before deciding what to release publicly.

## External training-image package

The source photographs and detector image/label pairs have been moved outside the application. For this local installation, the package root is `E:/桌面/Codex Workspace/论文5机器学习部分核验优化/training_image_datasets`. `photo_index.csv` paths are relative to `<package>/regression/uploads/`. The external package contains 45 water and 45 serum photographs, plus 113 training and 32 validation detector image/label pairs. Copies of the photo/split manifests and both full feature tables are included for provenance. The original manifests and feature tables remain in this application; their hashes and contents are unchanged.

The original `uploads/...` paths above describe the former layout and restoration targets, not current in-project files. Use `<package>/detector/data.yaml` for detector training; update its `path` when relocating the package. The image package is a local dataset handoff, not an already published data repository.


The original image and label directory structure is retained as empty local folders (including `uploads/36water`, `uploads/36bovine serum` and `yolov5_master/VOCdevkit/images,labels/train,val`). Source data stays in the external package. Its adjacent restoration guide gives the exact folder mappings; no images need to be copied back for web inference.
