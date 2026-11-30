# ViGoEmotions | ATI Project 02 | Group 07

**Class:** 62FIT4ATI-CLC03  
**Group GitHub repository:** [yen-gif/ViGoEmotions-ATI-G07](https://github.com/yen-gif/ViGoEmotions-ATI-G07)

This directory contains the runnable source, recorded configurations, split IDs, predictions and evidence for the English report. The compulsory RQ1 compares three thresholds on one independently fitted BiLSTM checkpoint. RQ2–RQ5 are follow-ups on the same supplied split. Sample IDs allow local review against the licensed dataset. The authors' dataset and repository below are external sources.

## Project files

| Location | Contents |
|---|---|
| [notebooks/](https://github.com/yen-gif/ViGoEmotions-ATI-G07/tree/main/notebooks) | Four notebooks in reading order, from preprocessing to the extension results. |
| [src/](https://github.com/yen-gif/ViGoEmotions-ATI-G07/tree/main/src) and [requirements.txt](https://github.com/yen-gif/ViGoEmotions-ATI-G07/blob/main/requirements.txt) | Training, scoring and replay scripts, with dependencies for the CPU workflow. |
| [configs/](https://github.com/yen-gif/ViGoEmotions-ATI-G07/tree/main/configs) and [splits/](https://github.com/yen-gif/ViGoEmotions-ATI-G07/tree/main/splits) | Evaluation protocols, label mapping and sample IDs for reproducing the splits. |
| [results/](https://github.com/yen-gif/ViGoEmotions-ATI-G07/tree/main/results) | Saved predictions, metrics, figures and environment records. |
| [midterm/](https://github.com/yen-gif/ViGoEmotions-ATI-G07/tree/main/midterm) | Archived preprocessing and validation evidence. |
| [extensions/](https://github.com/yen-gif/ViGoEmotions-ATI-G07/tree/main/extensions) | Extension code, configurations and results. |

### Browse the archived results

- [Midterm results (80 files)](https://github.com/yen-gif/ViGoEmotions-ATI-G07/tree/main/midterm/ViGoEmotions_KetQua_Midterm) include the data audit, exploratory analysis, split protocol and validation results.
- [ViSoBERT three-seed results (32 files)](https://github.com/yen-gif/ViGoEmotions-ATI-G07/tree/main/extensions/metadata/ViGoEmotions_3Seeds_Results) include the [per-seed comparison](https://github.com/yen-gif/ViGoEmotions-ATI-G07/blob/main/extensions/metadata/ViGoEmotions_3Seeds_Results/per_seed.csv) and the [run summary](https://github.com/yen-gif/ViGoEmotions-ATI-G07/blob/main/extensions/metadata/ViGoEmotions_3Seeds_Results/summary.json).

Both original ZIP files are included for scripts that read the archives directly.

## Verify the results on CPU

Use Python 3.12. To start from GitHub, clone the repository and enter its root directory. If you already have the submission folder, open `code/` and skip the clone step.

```sh
git clone https://github.com/yen-gif/ViGoEmotions-ATI-G07.git
cd ViGoEmotions-ATI-G07
```

On macOS or Linux, run the following commands from the directory containing `requirements.txt`.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/replay.py verify
python extensions/code/verify_tables.py
python src/extension_summary.py
```

The first command after installation checks the recurrent and lexical results and all 40 reviewed RQ1 errors. The second checks 112 aggregate rows across the extension archive and its controls. The third checks 18 GPU loss/decoding rows and all 90 published-comparison entries, and writes three CSV summaries under results/tables/. These commands use the saved probabilities and need neither raw comments nor a GPU. The 112 and 18 counts describe checks in different archives, not a count of independent experiments.

## Data and fresh runs

Obtain the original train.csv, val.csv and test.csv from the course or the [authors' dataset](https://huggingface.co/datasets/uitnlp/vigoemotions). Follow the non-commercial academic research/education terms in the project brief. Use a private directory for raw and prepared comments. See the [ViGoEmotions paper](https://aclanthology.org/2026.eacl-long.129/) and [authors' reference implementation](https://github.com/ricardo-tran/ViGoEmotions). The group retained all 28 verified labels including neutral and removed two duplicate training comments. The frozen IDs are in splits/ and source hashes and label order are in configs/.

For a fresh CPU fit and extension run, substitute your local paths. Use an empty output directory for each new run. The first command creates the recurrent checkpoint used by the second.

```sh
python src/replay.py train /path/to/raw_csvs /path/to/cpu_run
python extensions/code/reproduce.py --raw-dir /path/to/raw_csvs --bilstm /path/to/cpu_run/recovery/best.npz --output /path/to/extensions_run
```

The full run uses archived ViSoBERT encoder probabilities for the graph comparisons. Source scripts for fitting the midterm models and fine-tuning the encoder are supplied separately. For the midterm GPU workflow, set VIGO_PROJECT_DIR to a writable private project folder and VIGO_DATA_DIR to the directory holding the three original CSV files. Run src/preprocess.py then src/train_evaluate.py on Colab T4 using the packages recorded in the midterm archive. For the later GPU experiments run src/colab_visobert_loss.py followed by src/colab_visobert_seeds.py in a Colab notebook using the IPython %run command. Set VIGO_TEAM_DIR to a private Drive workspace before running. Both scripts use the Colab file picker for authorized data if download is unavailable. They are training sources for existing experiments. The PDF report is not a dependency. The code does not ship model weights or raw comment text.

## Notebook order and report evidence

Open the notebooks from notebooks/, or set VIGO_CODE_DIR to the absolute path of this code directory for the result notebooks.

| Notebook or script | Report output | Evidence |
|---|---|---|
| 01_ViGoEmotions_TienXuLy_EDA.ipynb and src/preprocess.py | Section 3, Tables 2–3, Figure 1 | Split sizes, 28-label order, label frequencies, cardinality, text lengths, duplicates and train-only co-occurrence. Archived outputs under audit/, eda/ and protocol/ inside midterm/ViGoEmotions_KetQua_Midterm.zip. |
| 02b_Midterm_Validation_Replay_Executed.ipynb and src/train_evaluate.py | Tables 4, 6–7 and baseline recap | Recomputed validation results from three model probability files. Original hyperparameters, training times, LRAP, per-label F1 and style breakdowns are in the midterm archive. |
| 03_RQ1_RQ3_CPU_Executed.ipynb and src/replay.py | Table 5, Tables 8–12, Figures 2–5, Section 6 | Decoding protocol, RQ1 comparisons, rare-label loss contrast, bootstrap and the review of 20 missed and 20 extra labels. See results/rq1/ and results/rq3_cpu/. |
| 04_Extension_Results_Executed.ipynb and src/extension_summary.py | Tables 13–14 and Section 5.7 | Seed-level graph and independent results, paired text corruption, GPU loss-arm comparisons and the external benchmark. See extensions/results/graph/, joint/, rq4/ and visobert_seed42/. |
| src/report_figures.py and src/score_final.py | Figures 1–5 | CPU reproduction generates these figures automatically. Figure 3 is generated when evaluating the RQ1 checkpoint. Images are in results/figures/ and results/rq1/figures/. |

Table 1 describes the research design. The contributions table records the division of work. Sections 1–7 occupy the main report, followed by references and Appendices A–C.

## Predictions, environments and audit

- results/predictions/ contains per-sample probability and decision vectors. The RQ1 validation and test CSVs include sample ID, true labels, probabilities, three binary predictions and true cardinality. The corresponding .npz archives retain exact thresholds, label order and provenance.
- results/rq1/tables/ contains per-label F1, frequency tiers, true-cardinality groups, validation–test gaps, paired intervals, reviewed errors, and co-occurring/confused pairs. results/rq3_cpu/ uses the same split and matched training budget.
- extensions/metadata/ViGoEmotions_3Seeds_Results.zip contains the original seed probabilities, configuration and available environment and timing records. extensions/results/graph/ separates the ordinary F1-selected decoder from an ensemble selected against a published comparison target. The 90 entries use one ensemble and one operating rule.
- results/environment.md distinguishes original training, CPU recovery and later GPU runs. Hardware-dependent durations are recorded measurements. Published scores are external aggregates. Extension comparisons on the reused test set are descriptive.
