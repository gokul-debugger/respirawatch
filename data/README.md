# Data policy

`raw/` contains immutable local CDC source snapshots and matching provenance manifests. They are deliberately excluded from Git because source data can be revised.

`processed/` contains derived local analysis tables. These are regenerated from a named raw snapshot and are also excluded from Git.

To create a source snapshot:

```bash
python scripts/refresh_data.py
python scripts/build_processed_data.py
```

`app/` contains the versioned national CSV and provenance manifest loaded by the
dashboard. The scheduled refresh workflow updates this snapshot when the source
changes; app sessions do not fetch the CDC source directly. Frozen evaluation
snapshots and their recorded results remain separate from dashboard refreshes.

The source contains aggregate laboratory surveillance observations, not patient
records. RespiraWatch does not collect or transmit patient data.

## Attribution and Rights

Source: [CDC NREVSS](https://data.cdc.gov/Laboratory-Surveillance/Percent-positivity-of-respiratory-viruses-by-nucle/rgnm-fkqb).
The MIT licence covers this project's software, not a relicensing of source data.
Retain source attribution and applicable notices when reusing or redistributing
CDC materials; see the [CDC agency-materials policy](https://www.cdc.gov/other/agencymaterials.html).
This independent project is not affiliated with or endorsed by CDC, HHS, or the
U.S. Government.
