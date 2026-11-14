# Bearing-UAV LoMa-B fine-tuning

This branch contains runnable iMatch/LoMa fine-tuning code, fixed spatial splits, prior paired diagnostics, and the full-data run's actual results. It adds this directory without replacing the repository's earlier research.

Run state at export: **completed and validation-selected**. Full run: `full_train_24k_v1`. New full-run models are selected using Tokyo/Taipei validation only; no new test results are claimed.

## Reproduce

```bash
cd bearing_uav_finetune
python scripts/restore_artifacts.py
python scripts/setup_loma.py
# Use Python 3.11 and install finetune/bearing_loma/followup/requirements.txt
# Configure archive and weights_dir in a NEW config for your local asset paths.
python -m finetune.bearing_loma.train --help
```

Official source commit and weight checksums are pinned in the code and audit files. Original server paths in frozen logs/configs are provenance, not portable defaults. Source data and weights are obtained separately from the official URLs in the experiment README. The full matcher remains compatible with the public frozen backbone.

- [Full run report](FULL_RUN_REPORT.md)
- [Experiment README and commands](finetune/bearing_loma/README.md)
- [Initial experiment](finetune/bearing_loma/REPORT.md)
- [Paired diagnosis and balanced-sampling follow-up](finetune/bearing_loma/artifacts/followup_v1/REPORT.md)
- [File inventory and checksums](EXPORT_INVENTORY.json)

Datasets, pretrained weights, fine-tuned checkpoint tensors, pseudo-label tensors, raw images and overlays stay on the server. Large text manifests/logs are stored as `.gz` and restored by the script. Plot/overlay code is provided; imagery follows this repository's existing exclusion policy. No PR, merge or main-branch update is performed.
