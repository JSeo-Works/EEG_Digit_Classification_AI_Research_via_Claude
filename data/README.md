# data/

The raw data is not stored in this repository. `scripts/bootstrap.sh` downloads it into `data/raw/`, verifies the checksums and builds the per-trial arrays.

## raw/ — MindBigData Open DB "MNIST of Brain Digits"

| File | Device | Size | SHA-256 |
|---|---|---|---|
| `MindBigData-EP-v1.0.zip` | Emotiv EPOC | 427,958,689 B | `c7945dc9720b89da0c664082738b8c5237f1c37b3471ee1adb791aab4e41aeb8` |
| `MindBigData-IN-v1.06.zip` | Emotiv Insight | 26,610,979 B | `63a86daa6b8556a86811bd8bb328ab8d94b10f0df76fd5cb45b8878b8246d2d2` |
| `MindBigData-MU-v1.0.zip` | Interaxon Muse | 65,663,303 B | `13a384df387fd4de6b26c51d84dee65e917df4e6877d8e71df89084b49e1be0b` |
| `MindBigData-MW-v1.0.zip` | NeuroSky MindWave | 67,584,118 B | `f8ebd78969c5b75cbdcc171ecf70bbc05bca67511c50893a3fe4b5b0e4724daa` |

- Source: <https://www.mindbigdata.com/opendb/> (files as downloaded on 2026-11-27).
- Author: David Vivancos. Paper: Vivancos & Cuesta, "MindBigData 2022: A Large Dataset of Brain Signals", arXiv:2212.14746.
- Licence: the database is made available under the Open Database License (ODbL) 1.0 (<http://opendatacommons.org/licenses/odbl/1.0/>); rights in individual contents are licensed under the Database Contents License (DbCL) 1.0 (<http://opendatacommons.org/licenses/dbcl/1.0/>).

## processed/ — per-trial arrays

Built from `raw/` by `src/prepare_data.py` in about a minute.

## features/ and cache/ — derived data

Feature matrices (`src/pool.py`, about 20 minutes for EPOC) and the deep-learning cache (`src/dl_data.py`) are rebuilt by the code. They are not stored in this repository.
