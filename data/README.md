# Data policy

`raw/` contains immutable local CDC source snapshots and matching provenance manifests. They are deliberately excluded from Git because source data can be revised.

`processed/` contains derived local analysis tables. These are regenerated from a named raw snapshot and are also excluded from Git.

To create a source snapshot:

```bash
python scripts/refresh_data.py
python scripts/build_processed_data.py
```

The Streamlit app fetches the public CDC source directly at runtime and displays its retrieval time. It does not collect or transmit patient data.
