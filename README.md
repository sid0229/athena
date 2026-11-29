<p align="center"><img src="app/static/athena-full.png" alt="Athena — Medication Safety" width="220"></p>

<h1 align="center">Athena</h1>

<p align="center"><b>Neuro-Symbolic Medication Safety: Fusing Local LLM Extraction with Verified Drug-Interaction Reasoning</b></p>

<p align="center">
Minor Project [ARP 455] · B.Tech AIML, 7th Semester · USAR, GGSIPU East Delhi Campus<br>
Siddhant Gahlot and Rupesh Arya Bhatt
</p>

---

## Overview

Athena is a clinical decision-support prototype for **medication reconciliation**. Given a hospital discharge summary, it

1. **extracts** every medication with its dose, route, frequency and status, using a local language model plus deterministic rules;
2. **reconciles** the admission and discharge medication lists (omissions, new medications, dose changes);
3. **verifies** every pair of active medications against curated drug-interaction databases;
4. **fuses** extraction confidence and interaction evidence into a tiered, explainable report; and
5. lets a **pharmacist confirm or override** each finding, with every decision written to a tamper-evident audit log.

It runs **entirely on a laptop** (Apple M2, 8 GB, no GPU). No patient text leaves the device.

### Key results

| What | Result |
|---|---|
| Medication extraction — n2c2 2018 Track 2, all 202 held-out test notes | **micro F1 0.817 strict (95% CI 0.806–0.827) / 0.880 lenient** (Drug F1 0.870); beats rules-only by +0.011 (paired 95% CI +0.003 to +0.018) — scispaCy baseline 0.348 |
| Best local model (llama3.1:8b, 5.8 GB) | **0.830 strict / 0.889 lenient** hybrid F1; qwen2.5:3b keeps 0.811 at 2.5× the speed of the default |
| Interaction alerts vs alerts from the gold medication lists (202 notes) | **91.6% of Major pairs found, all in an actionable tier** · actionable-alert precision 99.6% · pair recall 92.1% |
| ML interaction predictor (XGBoost, graph + chemical structure) — DrugBank benchmark | **ROC-AUC 0.981 ± 0.000 (3 folds)** · PR-AUC 0.985 — graph-only 0.932, drug-popularity baseline 0.80 |
| Unseen drugs (cold start) | **ROC-AUC 0.81 ± 0.01** (one drug new) · 0.71 ± 0.02 (both new) with the cold-aware chemical model |
| Interaction knowledge base | 2,438 drugs · 353,186 interacting pairs (DrugBank + all 14 DDInter ATC classes), with severity, plus 11 cited high-alert rules |
| Speed / memory | Interaction check 7 ms per patient · ~3.8 GB peak RAM |
| Quality | 162 offline unit/integration tests (+ 1 live-Ollama schema test) |

---

## The problem

Medication errors at transitions of care (admission, transfer, discharge) are among the most common preventable causes of patient harm. Existing automation falls into two camps, each with a failure mode:

| Approach | Strength | Failure mode |
|---|---|---|
| Rule / database lookup | Precise, auditable | Cannot read free-text clinical notes (brand names, abbreviations, "held") |
| LLM only | Reads free text fluently | Hallucinates drugs and interactions, over-flags, not auditable |
| **Athena (neuro-symbolic)** | **The LLM reads; verified databases decide; a human confirms** | Each component is used only for what it is good at |

**Core rule:** the language model is used **only for extraction**. It never decides whether an interaction exists or how dangerous it is. Every interaction flag is traceable to a database record.

---

## How Athena works

```mermaid
flowchart LR
    T[Discharge summary<br/>free text] --> A

    subgraph A[Branch A — Extraction · neural + rules]
        A1[Chunking] --> A2[Local LLM<br/>Llama 3.2 3B · 4-bit · Ollama]
        A1 --> A3[scispaCy NER +<br/>drug dictionary + rules]
        A2 --> A4[Grounding guard<br/>+ ensemble]
        A3 --> A4
    end

    A4 --> N[Drug normalisation<br/>brands · salts · abbreviations<br/>→ canonical drug]

    subgraph B[Branch B — Verification · symbolic]
        N --> B1[Pairwise check of<br/>all active drugs]
        KB[(Interaction KB<br/>DrugBank + DDInter)] --> B1
        ML[XGBoost predictor<br/>research component] -.-> B1
    end

    A4 --> R[Reconciliation<br/>admission vs discharge]
    B1 --> F[Fusion<br/>risk = severity × evidence × confidence<br/>→ Critical / Review / Info]
    R --> F
    F --> UI[Review dashboard<br/>confirm / override]
    UI --> LOG[(Audit log<br/>append-only, hash-chained)]
```

---

## Components and files

### Branch A — Medication extraction

Extraction is a **span-classification (NER) task**: each span of text is labelled Drug, Strength, Dosage, Route, Frequency, Duration or Form, and every attribute is linked to its drug. Athena uses an **ensemble of three classifiers** combined by per-field rules chosen on the validation set:

| Component | Role |
|---|---|
| **Llama 3.2 3B Instruct** (4-bit, local via Ollama) | Prompted extraction into fixed 8-field rows (JSON-schema-constrained, temperature 0) |
| **scispaCy** `en_ner_bc5cdr_md` | Pre-trained biomedical NER — drug mentions and cross-check |
| **Rule-based classifier** | Drug dictionary (KB + RxNorm names, abbreviations) and regex patterns for dose, route, frequency |
| **Grounding guard** | Every value must be found verbatim in the note; anything the LLM invents is discarded |

| File | Purpose |
|---|---|
| `athena/extraction/llm_extractor.py` | Local LLM client, compact JSON schema, on-disk cache |
| `athena/extraction/prompts/extract_v1.txt` | Extraction prompt |
| `athena/extraction/chunking.py` | Splits long notes into overlapping chunks |
| `athena/extraction/align.py` | Grounding guard: locates every value in the note text |
| `athena/extraction/slot_repair.py` | Fixes column-shifted LLM rows |
| `athena/extraction/rules.py` | Drug dictionary, lab-section mask, attribute patterns |
| `athena/extraction/scispacy_extractor.py` | scispaCy drug mentions |
| `athena/extraction/pipeline.py` | Ensemble; modes `hybrid` · `llm` · `rules` · `scispacy`; automatic rules-only fallback |
| `athena/eval/n2c2_metrics.py` | n2c2 scorer: strict / lenient precision, recall, F1 per type; relation F1 |

### Drug normalisation

Maps what clinicians write (`"ASA 81"`, `"Lasix"`, `"metoprolol tartrate"`, `"Percocet"`) to canonical drugs: abbreviation and brand dictionary → salt / formulation stripping → combination splitting → strict fuzzy matching. Drug classes ("antibiotics") and non-drugs (fluids, blood products) are recognised and shown as *not checked*, never silently dropped. Coverage: **87%** of specific drug mentions in n2c2, **91%** of MIMIC-III prescription rows.

| File | Purpose |
|---|---|
| `athena/normalize/lexicon.py` | ~20k-string lexicon from DrugBank, DDInter, Wikidata (linked by DrugBank ID) and RxNorm |
| `athena/normalize/normalizer.py` | Ordered deterministic matcher with match stage and score |

### Branch B — Interaction verification

**Knowledge base (symbolic).** DrugBank and DDInter (all 14 ATC class files) merged into one SQLite database: 2,438 drug concepts, 353,186 interacting pairs. DDInter supplies severity grades (Major / Moderate / Minor); for DrugBank-only pairs, severity is **derived from data** per mechanism template (e.g. QTc-prolongation pairs are graded Major by DDInter 93% of the time) and labelled *derived*. Every active pair gets exactly one result: **interaction**, **no known interaction**, or **not covered** — "not covered" is never reported as "safe". Duplicate therapy (e.g. Percocet + Tylenol) is also detected. A small table of cited **high-alert rules** (`athena/verification/high_alert.py`: MAOI + serotonergic drug, nitrate + PDE5 inhibitor, opioid + benzodiazepine, lithium + diuretic/ACE inhibitor/NSAID, …) always grades those combinations Major and shows the rule and its source.

**ML interaction predictor (research component).** Following Shtar et al. (2019), an **XGBoost** classifier predicts whether a drug pair interacts from graph-similarity features (common neighbours, Jaccard, Adamic–Adar, resource allocation, degrees) computed on the training interaction graph only. It is evaluated on the standard DrugBank benchmark split and is **not** used to raise flags in the dashboard — predictions are never presented as verified.

| File | Purpose |
|---|---|
| `athena/verification/kb_build.py` | Builds the interaction KB, merges drug variants, derives severity |
| `athena/verification/checker.py` | Pairwise checker with evidence |
| `athena/verification/ddi_predictor.py` | Graph-similarity features for the XGBoost predictor (leakage-safe) |
| `scripts/train_ddi_xgboost.py` | Trains and evaluates the predictor; classification report + confusion matrix |

### Fusion and reconciliation

| File | Purpose |
|---|---|
| `athena/fusion/sections.py` | Finds the admission and discharge medication lists |
| `athena/fusion/report.py` | Medication list and status, reconciliation, risk scoring, tiers, explanations, report hash |

```
risk       = severity × evidence × min(extraction confidence of the two drugs)
tiers      : Critical ≥ 0.7 · Review ≥ 0.5 · Info < 0.5
safety     : a Major interaction is never placed below Review
```

### Human review

| File | Purpose |
|---|---|
| `app/streamlit_app.py` | Review dashboard: input, findings, reconciliation, medication record, audit log |
| `app/ui/theme.py` | Design system (tokens, typography, components) |
| `athena/review/audit.py` | Append-only, hash-chained audit log (edits and deletions are rejected) |

The dashboard follows progressive disclosure: each finding shows *what, why, how serious* and the actions; evidence (sources, mechanism, confidence, risk arithmetic) is one click away.

### Data loaders and configuration

| File | Purpose |
|---|---|
| `athena/data/n2c2.py`, `mimic.py`, `drugbank.py`, `ddinter.py` | Dataset loaders |
| `configs/default.yaml` | Model, chunking, fusion weights and thresholds |

---

## Results

### 1. Medication extraction — n2c2 2018 Track 2

**All 202 held-out test notes** (scored once after all tuning on a separate validation split; every mode on the same notes; 95% bootstrap CIs over notes). Micro-averaged over 7 entity types.

| Mode | Strict F1 (95% CI) | Lenient F1 (95% CI) | Drug F1 |
|---|---|---|---|
| scispaCy (baseline) | .348 (.335–.362) | .366 (.353–.379) | .732 |
| LLM only | .666 (.649–.682) | .734 (.718–.749) | .774 |
| Rules only | .806 (.796–.816) | .873 (.866–.881) | .847 |
| **Athena hybrid** | **.817 (.806–.827)** | **.880 (.872–.888)** | **.870** |

Per type (hybrid, strict F1): Route .892 · Drug .870 · Strength .844 · Form .815 · Dosage .718 · Frequency .670 · Duration .495.

**Hybrid − rules: +0.011 strict (paired 95% CI +0.003 to +0.018)** — small but statistically significant; lenient +0.007 (CI −0.000 to +0.013) is borderline. The LLM's clearest benefit is drug names (Drug F1 .870 vs .847). These numbers include the extraction rule fixes from the [code review](docs/code_review.md); before them the full test set scored .796 (hybrid) and .782 (rules).

<p><img src="docs/results/f1_extraction.png" alt="Extraction F1 by mode on all 202 test notes" width="620"></p>

35-note subset with the code-review fixes (first 35 test notes):

| Mode | Strict P / R / F1 | Lenient P / R / F1 | Drug F1 | Relation F1 |
|---|---|---|---|---|
| scispaCy (baseline) | .930 / .211 / .344 | .983 / .223 / .363 | .705 | — |
| LLM only | .835 / .552 / .665 | .922 / .610 / .734 | .768 | .552 |
| Rules only | .862 / .744 / .799 | .938 / .809 / .869 | .838 | .694 |
| **Athena hybrid** | **.853 / .778 / .814** | **.921 / .841 / .879** | **.865** | **.728** |

Per type (hybrid, strict F1): Drug .865 · Route .884 · Strength .848 · Form .775 · Frequency .712 · Dosage .694 · Duration .485.
On 35 notes the hybrid − rules gap (+0.015) is not significant (CI −0.005 to +0.035); the 202-note run above settles it. Validation (.809) matches test (.814). Full tables: `docs/results/extraction_test_202notes.json`, `docs/results/extraction_test_35notes.json`, `docs/results/extraction_val_38notes.json`.

### 1b. Local model comparison

Same pipeline, prompt and settings; only the local Ollama model changes (all 202 test notes, strict / lenient micro F1 with 95% bootstrap CIs; Apple M2, 8 GB).

| Model | Hybrid strict F1 | Hybrid lenient F1 | LLM-only strict F1 | Sec / note | Peak RAM |
|---|---|---|---|---|---|
| **llama3.1:8b** | **0.830** (0.821–0.839) | **0.889** | **0.745** | 113 s | 5.8 GB |
| qwen2.5:7b | 0.820 (0.809–0.830) | 0.887 | 0.634 | 74 s | 5.5 GB |
| llama3.2:3b (default) | 0.817 (0.806–0.827) | 0.880 | 0.666 | 71 s | 3.8 GB |
| qwen2.5:3b | 0.811 (0.801–0.821) | 0.877 | 0.594 | **28 s** | 3.2 GB |
| phi3.5:3.8b | 0.795 (0.784–0.806) | 0.863 | 0.597 | 56 s | 3.6 GB |
| gemma2:2b | 0.783 (0.769–0.795) | 0.852 | 0.590 | 43 s | 2.8 GB |

The architecture holds across models: every hybrid scores 0.78–0.83, far above any LLM alone (0.59–0.75), because rules and grounding carry the structured fields. llama3.2:3b stays the default (it leaves room on an 8 GB laptop); llama3.1:8b is the most accurate, qwen2.5:3b the fastest. Details: [`docs/results/model_comparison.md`](docs/results/model_comparison.md).

### 1c. Component ablation

Each component switched off in turn (all 202 test notes, llama3.2:3b; alerts compared with alerts from the gold medication lists).

| Switched off | Strict F1 | Major pairs found | Actionable-alert precision | Alerts / note |
|---|---|---|---|---|
| — (full system) | 0.817 | 91.6% | 99.6% | 9.9 |
| Grounding guard | 0.800 | 92.0% | 99.8% | 9.9 |
| Section parser | 0.817 | 81.4% | **35.5%** | **17.4** |
| All normaliser stages | 0.817 | **78.8%** | 99.6% | 8.7 |
| Route awareness | 0.817 | 89.8% | 96.3% | 10.0 |
| Confidence in the risk score | 0.817 | 91.6% | 99.3% | **12.1** |
| High-alert rules | 0.817 | 91.6% | 99.6% | 9.9 |

The section parser keeps the alert list clean, the normaliser finds the Major pairs, the grounding guard protects extraction, and confidence weighting cuts alert volume by about a fifth. High-alert rules change no counts here: in this cohort they move pairs from Review to Critical rather than adding new ones. Details: [`docs/results/ablation.md`](docs/results/ablation.md).

### 2. ML interaction predictor — XGBoost

Binary classification (interaction / no interaction), DrugBank DDI benchmark (DeepDDI), warm-start folds 0–2; fold 0: 280,347 training and 69,960 test pairs (benchmark negatives; after dropping negatives that are real interactions the test set is 55% positive). Features: 12 interaction-graph similarity features plus chemical structure (RDKit Morgan fingerprints, similarity to each drug's known interaction partners). Early stopping and the decision threshold use validation data only.

```
                precision    recall  f1-score   support          (fold 0, threshold 0.5)
no interaction      0.854     0.968     0.907     31731
   interaction      0.970     0.863     0.913     38229
      accuracy                          0.910     69960

ROC-AUC 0.981 (95% CI 0.980–0.982) · PR-AUC 0.985 · 3 folds: 0.981 ± 0.000
graph-only XGBoost 0.932 · logistic regression 0.911 · drug-popularity baseline (degree product) 0.80
```

| Harder settings | Graph only | Graph + chemistry |
|---|---|---|
| Realistic imbalance, 1 : 7 (benchmark density), PR-AUC | 0.779 | **0.914** |
| Stress test, 1 : 50, PR-AUC | 0.532 | **0.734** |
| Cold start, one drug unseen (S2), ROC-AUC, 3 folds | 0.38 | **0.81 ± 0.01** (cold-aware chemical model) |
| Cold start, both drugs unseen (S1), ROC-AUC, 3 folds | 0.50 | **0.71 ± 0.02** (cold-aware chemical model) |

Precision necessarily falls as true interactions get rarer (at 1 : 50, F1 0.49 at the validation-chosen threshold), which is one reason predictions are never shown as verified flags. The graph-only model scoring below chance on unseen drugs reflects how the benchmark's negatives are built (it learns that well-connected drugs interact), not a learned signal.

<p><img src="docs/results/ddi_xgboost_confusion.png" alt="Confusion matrix of the XGBoost interaction predictor" width="380"></p>

Full results: `docs/results/ddi_xgboost.json`; how these upgrades were chosen: [`docs/upgrade_experiments.md`](docs/upgrade_experiments.md).

### 3. System-level

| Measure | Result |
|---|---|
| Drug-name coverage | 87% of specific n2c2 drug mentions; 91% of MIMIC-III prescription rows |
| Interaction check speed | 7 ms per patient (122 MIMIC-III admissions in 0.8 s) |
| Alert volume (MIMIC-III) | median 49 recorded interacting pairs per patient, ~1 Major — tiering keeps the reviewer's list short |
| Grounding guard | 48% of LLM attribute values rejected as unsupported by the note text |
| Memory | ~3.8 GB peak (model 2.3 GB on Metal + pipeline) |

---

## Synopsis objectives

| Objective | Status | Evidence |
|---|---|---|
| Two-branch architecture separating LLM extraction from deterministic verification | ✅ | Branch A (`athena/extraction/`) · Branch B (`athena/verification/`) |
| Confidence-weighted fusion into a single, explainable risk output | ✅ | `athena/fusion/report.py`; every finding shows its evidence and risk arithmetic |
| Runs locally on consumer hardware (8 GB) without cloud dependency | ✅ | Local Ollama model; ~3.8 GB peak; no network calls |
| Human-in-the-loop review with auditable confirm / override | ✅ | Dashboard + hash-chained audit log |
| Evaluate against extraction benchmarks and document limitations | ✅ (subset) | n2c2 held-out test (35 notes; full set in progress); `docs/limitations.md` |

---

## Design principles

- **The LLM reads, databases decide.** No interaction claim comes from the language model.
- **Grounded output.** Extracted values must exist in the note; invented values are dropped.
- **Unknown is not safe.** Drugs or pairs outside the knowledge base are shown as *not checked / not covered*.
- **Major is never hidden.** Low extraction confidence changes how a Major interaction is presented, not whether it is shown.
- **Human decides, everything is logged.** Overrides require a reason; the audit log is append-only and tamper-evident.
- **Private by construction.** Local model, local databases, no telemetry; demo notes are synthetic.

---

## Data

| Dataset | Use |
|---|---|
| **n2c2 2018 Track 2** (303 train / 202 test discharge summaries) | Extraction training and gold-standard evaluation — obtained via a research mirror; official DBMI access in progress |
| **MIMIC-III Clinical Database Demo** (100 patients) | Real medication lists for interaction-check testing |
| **DrugBank** DDI extract + DeepDDI benchmark | Interaction knowledge base; XGBoost predictor benchmark |
| **DDInter** | Interaction severity grades; biologics coverage |
| **RxNorm** (NLM) and **Wikidata** | Drug synonyms, brands, salt forms, DrugBank IDs |
| **FDA FAERS** (2026 Q2) | Reserved for a supporting real-world signal |

The openly redistributable datasets, the built knowledge base and the trained models are included under `data/`; n2c2 notes are **not** (Data Use Agreement), nor are two files over GitHub's size limit. Sources, licences and how to obtain the rest: [`data/SOURCES.md`](data/SOURCES.md). The dashboard's demo patients (`data/demo/`) are fictional.

---

## Running Athena

```bash
# one-time setup (macOS)
brew install ollama libomp
ollama pull llama3.2:3b
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -r requirements.txt

# build the drug lexicon and interaction knowledge base (needs data/raw/)
python scripts/build_lexicon.py
python scripts/build_kb.py

# run
brew services start ollama
(cd web && npm install && npm run build)         # one-time: build the web dashboard (needs Node 20+)
python app/server.py                             # dashboard → http://localhost:8000
streamlit run app/streamlit_app.py               # previous dashboard → http://localhost:8501
python scripts/run_pipeline.py data/demo/01_af_pneumonia.txt --mode rules   # report in the terminal
python scripts/check_meds.py "coumadin 5 mg" "ASA 81" "Lasix 40"            # interaction check only

# reproduce results
python scripts/eval_extraction.py test --limit 40   # n2c2 extraction F1 (uses cached LLM output)
python scripts/train_ddi_xgboost.py                 # XGBoost predictor: 3 folds, CIs, baselines (~25 min)
python scripts/eval_alerts.py                       # alerts vs alerts from the gold medication lists
python scripts/eval_specificity.py --part b --llm   # LLM vs predictor on 200 frozen pairs (needs Ollama)
python scripts/make_figures.py                      # redraw the result figures
pytest                                              # automated test suite
```

---

## Repository structure

```
athena/                 core package
├── data/               dataset loaders (n2c2, MIMIC-III, DrugBank, DDInter)
├── normalize/          drug lexicon + normaliser
├── extraction/         Branch A: LLM, rules, scispaCy, grounding, ensemble
├── verification/       Branch B: knowledge base, checker, XGBoost predictor
├── fusion/             sections, reconciliation, risk and tiers, report
├── review/             audit log and reviewer corrections store
└── eval/               n2c2 scorer
app/                    FastAPI API server (`server.py`) + Streamlit dashboard
web/                    React + TypeScript workstation UI
scripts/                build, evaluate, train and command-line tools
configs/default.yaml    all tunable settings
tests/                  automated unit, API, and data tests
docs/                   results and limitations
data/demo/              synthetic demo patients
```

---

## Limitations and next steps

Key limitations (full list in [`docs/limitations.md`](docs/limitations.md)):

- Severity for DrugBank-only pairs is derived from sentence templates and is nearly always "Moderate"; 11 cited high-alert rules now cover the classic dangerous combinations, but other under-rated pairs may remain.
- On n2c2's highly regular medication lists, the rules alone nearly match the hybrid; the LLM's gain is in narrative text — fine-tuning is planned.
- All 14 ATC class files from DDInter are downloaded and integrated (classes A, B, C, D, G, H, J, L, M, N, P, R, S, V), covering 234,981 DDInter pairs alongside DrugBank.
- Route awareness covers local routes that DDInter models separately (topical, ophthalmic, otic, nasal); other route and dose effects are not modelled.
- The XGBoost predictor is weaker on unseen drugs (ROC-AUC 0.68–0.80) and is not surfaced as verified evidence.
- Athena does not learn automatically from overrides — by design; a governed, offline improvement loop is planned.

Planned work: synthetic training data · LoRA fine-tuning of the local model · fusion calibration · full evaluation and report.

---

## References

1. Henry et al. (2020). 2018 n2c2 shared task on ADEs and medication extraction in EHRs. *JAMIA* 27(1).
2. Ju et al. (2020). An ensemble of neural models for nested ADE and medication extraction with subwords. *JAMIA* 27(1).
3. Christopoulou et al. (2020). ADE and medication relation extraction with ensemble deep learning. *JAMIA* 27(1).
4. Kim, Oh & Jeong (2026). LLMs in ADR detection and pharmacovigilance: a systematic review. *Diagnostics* 16(15).
5. Yao, Rao & Padman (2025). Analytical approaches for medication reconciliation: a scoping review. *medRxiv*.
6. Ong et al. (2025). Generative AI and LLMs in mitigating medication-related harm: a scoping review. *npj Digit. Med.* 8.
7. Wiest et al. (2024). Privacy-preserving LLMs for structured medical information retrieval. *npj Digit. Med.* 7.
8. Kim, Kim & Choi (2026). Local small language models and ML for extraction and outcome prediction. *CSBJ* 35(2).
9. Shtar, Rokach & Shapira (2019). Detecting drug-drug interactions using ANNs and classic graph similarity measures. *PLOS ONE* 14(8).
10. Gupta, Laghuvarapu & Priyakumar (2024). GraphDDI: graph neural network for DDI prediction. *AIiH 2024, LNCS* 14975.

Data: DDInter (Xiong et al., *Nucleic Acids Res.* 2022) · MIMIC-III Demo (Johnson et al., PhysioNet) · DeepDDI DrugBank benchmark (Ryu et al., *PNAS* 2018) · RxNorm (U.S. National Library of Medicine) · Wikidata (CC0).

*Built with Llama (Llama 3.2 Community License). Research prototype for decision support — not a medical device.*
