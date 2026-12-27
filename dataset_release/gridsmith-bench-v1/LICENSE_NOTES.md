# Licensing Notes (`GridSmith-Bench v1`)

## Recommended Dataset Licence: **Open Database License (`ODbL-1.0`)**
- **Why:** The network coordinate geometry, junction layouts, and roundabout radii in `networks/` derive from **OpenStreetMap** data, which is licensed under **ODbL 1.0** (`© OpenStreetMap contributors`, https://opendatacommons.org/licenses/odbl/). ODbL requires attribution and ShareAlike for derivative databases.
- **What to select on Kaggle:** Pick **Open Data Commons Open Database License (ODbL)** if shown in Kaggle's dropdown, or **Other (specified in description)** if Kaggle's UI only offers `ODC-By` / `CC` options — **do not** pick `CC0` or `CC-BY` without first confirming ODbL ShareAlike compatibility. *(Owner should verify the exact dropdown option during web upload.)*

## Component Licences
- **Derived road networks (`networks/`):** ODbL-1.0 (`© OpenStreetMap contributors`).
- **GridSmith Python code (`loader/`, `demand/generate_*.py`, GitHub repo):** **MIT License** (https://github.com/CognitoServe/GridSmith).
- **Traffic simulator (external tool used to generate data):** **Eclipse SUMO 1.29.0** (**EPL-2.0**).
- **3D visualiser (in GitHub repo; not bundled in dataset):** **Three.js** (**MIT License**). No third-party 3D vehicle models are bundled in this dataset (all web-demo vehicle meshes are original procedural geometry).
