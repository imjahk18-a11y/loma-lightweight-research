# Full train-data run: measured results

Completed UTC: 2026-11-13T21:55:09.853093+00:00

Candidates 24000; approved pairs 11060; city counts {'Taipei': 10589, 'Tokyo': 471}; unique groups {'Taipei': 111, 'Tokyo': 45}.

Validation-selected model: **public**. Test evaluated: **false**. Public baseline remained eligible.

| City | n | Success <10m | Raw mean m | Heading mean degrees | Heading valid |
|---|---:|---:|---:|---:|---:|
| ALL | 256 | 0.5625 | 39.128005884983764 | 33.318665933072936 | 1.0 |
| Tokyo | 142 | 0.3169 | 64.95697801965142 | 53.31557663870898 | 1.0 |
| Taipei | 114 | 0.8684 | 6.955075682152101 | 8.410233299736802 | 1.0 |

Checkpoints are not Git blobs. Server paths and SHA256 are recorded below and in the full run selection JSON.

Selected checkpoint: `None`
SHA256: `public pretrained baseline`

Training/validation CSVs, step logs, strict-load evidence, configuration, label generation settings and fixed manifests are included under the full run artifact directory. This report contains no substituted historical metrics.
