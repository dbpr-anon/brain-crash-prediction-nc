# Data Availability

## Input Data

The analysis requires `neuro_crash_features.xlsx`, which contains:
- Grey-matter volumes for 100 brain regions (neuromorphometric atlas parcellation via VBM8/SPM12)
- Demographic variables (Age, Sex, average weekly driving distance)
- Binary crash outcome variables for 7 crash types (6 specific + combined)
- Data from 8,166 cognitively healthy adults aged 30-69 years

## Access

The dataset contains participant-level neuroimaging and medical interview data collected under institutional ethics approval. Due to participant privacy protections, the data are not publicly deposited.

**To request access**, contact the corresponding author (details available upon publication).

Requests will be reviewed on a case-by-case basis in accordance with the data sharing agreement and institutional ethics board requirements.

## Data Format

Place the Excel file in this directory before running any pipeline scripts:

```
data/
└── neuro_crash_features.xlsx
```

The file contains one sheet with columns:
- `Age`: participant age (years)
- `Sex`: 1 = male, 2 = female
- `AvgDriveKM`: average weekly driving distance (km)
- 100 regional grey-matter volume columns (neuromorphometric atlas region names)
- `Accident01` through `Accident06`: binary indicators for specific crash types
- `AccidentAll`: binary indicator for any crash involvement (combined)
- `TotalGM`: total grey-matter volume (ICV-normalised)
