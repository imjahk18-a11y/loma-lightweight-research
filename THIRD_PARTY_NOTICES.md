# Provenance and rights

This archive is prepared for the user's **personal Private GitHub storage**. No general public-release license is granted to the research records. The user confirmed permission for the derived manifests, GT coordinates and matching-coordinate results on2026-11-05. That confirmation does not license raw satellite/UAV imagery or team source code.

| Component | Evidence | Treatment |
|---|---|---|
| LoMa API / adapted matching-forward interface | [MIT license](https://github.com/davnords/LoMa/blob/main/LICENSE) | Preserve `LICENSES/LoMa-MIT.txt` with adapters; no upstream model tree bundled |
| VisMatch wrapper integration | [BSD-3-Clause](https://github.com/gmberton/vismatch/blob/main/LICENSE) | Preserve `LICENSES/VisMatch-BSD-3-Clause.txt`; package is external |
| DaD, DeDoDe, DINOv2 | External model dependencies with their own terms | No source trees or weights copied; use official model sources and inspect their terms |
| Bearing-UAV-90K | [Official dataset card](https://huggingface.co/datasets/HaoyZhou/bearinguav), [source](https://github.com/liukejia121/bearinguav) | Dataset-card redistribution terms not established by this audit. Raw data/images excluded; derived research metadata included under user's explicit Private-storage authorization |
| Team `imatch` and E3/E4 project | No standalone license located in the local team checkout | No team source or Git history copied. Authorized external checkout required for full GPU pipeline |
| Review/contact-sheet/crop images | May contain original imagery | All raster/vector/PDF image outputs omitted, including small images; local regeneration only |
| New experiment/tooling code | User-requested research work | Archived for this Private project; no blanket relicensing of co-owned or third-party material |

The MIT/BSD license texts apply to their corresponding source portions, not automatically to model weights, data, research results, or excluded team code. Private storage is not a public redistribution clearance. No Bearing-UAV model source/license from the later three-model comparison is bundled: that entire experiment is outside scope.
