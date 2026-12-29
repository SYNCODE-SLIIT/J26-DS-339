# Paired Datasets Acquisition Guide (`NHSS` & `NUS-48E`)

To train and evaluate **BPDR-STS** on real paired spoken/sung recordings without synthetic shortcuts, place the two public academic corpora in the directories below.

## 1. NUS-48E (Publicly Downloadable via Zenodo)
- **Citation:** Duan et al. (2013), *The NUS Sung and Spoken Lyrics Corpus: A Quantitative Comparison of Singing and Speech*, APSIPA ASC.
- **Contents:** 48 songs across 12 singers, paired read speech and sung audio + phoneme alignments.
- **Official Zenodo Record:** `https://zenodo.org/records/19595152/files/nus-smc-corpus_48.zip?download=1` (`DOI: 10.5281/zenodo.19595152`)
- **Target Path:** `bpdr_sts/datasets/nus48e/`
  - Expected layout: `bpdr_sts/datasets/nus48e/<singer>/read/*.wav` and `<singer>/sing/*.wav` (or nested under `nus-smc-corpus_48/`).

## 2. NHSS (Academic EULA Request via NUS-HLT)
- **Citation:** Sharma et al. (2021), *NHSS: A Speech and Singing Parallel Database*, Speech Communication (`arXiv:2012.00337`).
- **Contents:** 100 pop songs across 10 singers (5M, 5F), paired spoken and sung recordings + phoneme/word alignments.
- **Official Project & EULA Page:** `https://hltnus.github.io/NHSSDatabase/index.html` (requires accepting the NUS-HLT non-commercial academic EULA).
- **Target Path:** `bpdr_sts/datasets/nhss/`
  - Expected layout: `bpdr_sts/datasets/nhss/Data/<singer>/<song>/Read/*.wav` and `Sing/*.wav` (or `read/` and `sing/`).

## 3. Generate Verified Manifest
Once extracted, run from `BPDR_Workspace`:

```powershell
$env:PYTHONPATH = "bpdr_sts/src"
..\.venv\Scripts\python.exe -X utf8 -B bpdr_sts/tools/prepare_paired_corpora.py
```

This creates `bpdr_sts/results/phase1/paired_corpora_manifest.json` with SHA-256 audio checksums and asserts zero singer overlap across `train`, `val`, `test`, and `cross_dataset_test`.
