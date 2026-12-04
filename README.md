# What Does LoRA Cost Inside Knowledge Distillation? A Same-Student Evaluation of KD-LoRA

Code, results and paper for the final project of **Advanced LLMs** (Dr. Samer Saab Jr., Lebanese American University) by **Yasser Zebian**.

The project compares **full-parameter knowledge distillation (full KD)** with **KD-LoRA** on the *same* DistilBERT student, distilled from the *same* BERT-base teacher on SST-2. The data, the loss and the cached teacher outputs are fixed, so the only change is which student parameters are trained. It is a small-scale, controlled evaluation extension of KD-LoRA (Azimi et al., 2024), motivated by LLM-NEO's same-student comparison. It does not propose a new method.

📄 **Paper:** [`paper/KD_LoRA_Final_Paper.pdf`](paper/KD_LoRA_Final_Paper.pdf)

## Main results

| | Full KD | KD-LoRA |
|---|---|---|
| Trainable parameters | 66,955,010 | 739,586 (−98.9%) |
| Peak GPU memory | 1.41–1.43 GB | 0.54–0.56 GB (−61%) |
| Training time, 40k examples | 929 s | 295 s (−68%) |

KD-LoRA − full KD accuracy on the 4,000-sentence held-out set (test2), learning rate selected for each size, 10 seeds, 95% paired bootstrap interval over seeds and sentences:

| Student examples | Δ (pp) | 95% CI | Verdict (margin 1.0 pp) |
|---|---|---|---|
| 5,000 | −1.13 | [−1.60, −0.66] | inconclusive |
| 20,000 | −1.21 | [−1.68, −0.75] | inconclusive |
| 40,000 | −1.16 | [−1.63, −0.73] | inconclusive |

- KD-LoRA costs about **1.1–1.2 accuracy points**, and the cost stays the same across data sizes. Non-inferiority within 1.0 pp is **not** established, but losses above about 1.7 pp are ruled out.
- An apparent collapse at 40k examples in Study 2 (−8.4 pp) came from a learning rate selected at 5k. Selecting it again at each size (Study 3) removed it.
- **Ablations:** the adapters add 4.2–4.5 pp over a head-only student. The teacher adds 0.8–1.0 pp over label-only LoRA, recovering about half of LoRA's deficit. Rank 16 or 32 does not help.

## Repository layout

```
notebooks/
  01_study1_pilot.ipynb        Study 1: pilot, 5k examples, 3 seeds
  02_study2_main.ipynb         Study 2: dev-set selection, rank sweep, head-only, 10 seeds, 5k-40k
  03_study3_ablations.ipynb    Study 3: label-only LoRA (E1), learning rate per size (E2), rank at 20k (E3)
  (all three are the executed Kaggle runs, saved with their outputs)
results/
  study1/   results.csv, lr_search.csv, summary.json, config.json, best_lr.json, predictions/*.npy
  study2/   results2.csv, comparisons2.csv, selection_dev.csv, selected.json, summary2.json, config2.json,
            splits2.json, predictions2.npz
  study3/   results3.csv, comparisons3.csv, selection3_dev.csv, selected3.json, tuning_budget3.csv,
            rank_fixed_lr3.csv, summary3.json, config3.json, splits3.json, predictions3.npz
scripts/
  recompute_study2.py          recomputes every Study 2 comparison (paper Table III) from the saved predictions
  recompute_study3.py          recomputes every Study 3 comparison (paper Table IV) from the saved predictions
paper/
  KD_LoRA_Final_Paper.tex, KD_LoRA_Final_Paper.pdf, figs/ (the two figures produced by the Study 2 notebook)
```

### Where each table and figure comes from

| Paper | Source |
|---|---|
| Table I (tuning budget) | notebook configs; `results/study3/tuning_budget3.csv` |
| Table II (dev selection) | `results/study2/selection_dev.csv` |
| Table III (Study 2 comparisons) | `results/study2/comparisons2.csv` (reproduce with `scripts/recompute_study2.py`) |
| Table IV (Study 3 comparisons) | `results/study3/comparisons3.csv` (reproduce with `scripts/recompute_study3.py`) |
| Table V (training cost) | `results/study2/results2.csv`, `results/study3/results3.csv`, `results/study1/results.csv` |
| Fig. 1 (pipeline) | drawn in LaTeX (TikZ) in `paper/KD_LoRA_Final_Paper.tex`; a diagram of the method, not data |
| Fig. 2 (gap, time and memory by size) | output of the Study 2 notebook (`gap_vs_data.png`, analysis cell), saved as `paper/figs/study2_gap_time_memory.png` |
| Fig. 3 (rank sweep) | output of the Study 2 notebook (`rank_sweep_dev.png`), saved as `paper/figs/study2_rank_sweep.png` |
| Study 1 numbers (Section IV-A) | `results/study1/summary.json` |

Per-sentence predictions of Studies 2 and 3 are stored as one `.npz` archive per study; each entry is named like the notebook's prediction file (for example `tuned_kd_lora_N5000_s1_test2`), and `labels_val` / `labels_test2` hold the gold labels.

## Setup

- **Data:** GLUE SST-2 from the Hugging Face Hub (`nyu-mll/glue`, `sst2`), downloaded by the notebooks. Duplicates are removed case-insensitively (67,349 → 66,978 sentences), the data are shuffled with seed 0, and they are split into disjoint teacher / student / dev / test2 sets. The official validation set (872) is used only as a test set.
- **Models:** `bert-base-uncased` (teacher), `distilbert-base-uncased` (student).
- **Software:** the first notebook cell installs `transformers>=4.46`, `peft>=0.13`, `datasets>=3.1`, `accelerate`, `scikit-learn`, and removes `torchao`, which breaks PEFT on Kaggle. Each notebook prints the exact versions it ran with. All studies ran with Python 3.13 and PyTorch 2.11 (CUDA 13.0); Transformers 5.22 / 5.23 / 5.24, PEFT 0.21.2 / 0.21.3 / 0.22.0 and Datasets 5.1 / 5.2 / 5.2 in Studies 1 / 2 / 3.
- **Hardware:** one NVIDIA T4 (16 GB) on Kaggle. Runtime: Study 1 under 10 min of training, Study 2 8.0 h, Study 3 5.5 h.

For the analysis scripts only:

```bash
pip install -r requirements.txt
python scripts/recompute_study2.py   # Table III
python scripts/recompute_study3.py   # Table IV
```

## Reproducing the experiments (Kaggle)

Each notebook is self-contained and is run top to bottom.

1. Create a Kaggle notebook and choose **File → Import Notebook** with the notebook to run.
2. In **Session options** set **Accelerator: GPU T4** and **Internet: On**.
3. **Study 3 only:** add the Study 2 notebook's output as an input (**Add Input → Your Work**). Study 3 reuses the teacher, its cached outputs and the identical Study 2 runs, and checks that the data splits match. Without it, everything is recomputed, which takes several hours longer.
4. Click **Save Version → Save & Run All (Commit)**. Don't run cells by hand: an interactive session deletes `/kaggle/working` when it ends. A commit saves all outputs.
5. Download the results from the version's **Output** tab.

The notebooks run pre-flight checks (parameter counts, KD loss against a hand computation, teacher-output alignment and, in Study 3, identical splits) and stop if one fails. Studies 2 and 3 save results after every run and resume from earlier outputs, so a stopped session can be continued by attaching its output and running again. In Studies 2 and 3, setting `SMOKE = True` in the setup cell gives a few-minute dry run on tiny subsets.

The hyperparameter grids, the 1.0 pp margin and the selection rule are set in the configuration cell of each notebook and were fixed before the final runs.

## Citation of the original work

- R. Azimi, R. Rishav, M. Teichmann, S. Ebrahimi Kahou. *KD-LoRA: A hybrid approach to efficient fine-tuning with LoRA and knowledge distillation.* NeurIPS ENLSP Workshop, PMLR 262, 2024.
- R. Yang et al. *LLM-NEO: Parameter efficient knowledge distillation for large language models.* arXiv:2411.06839, 2024.

## License

MIT, see [LICENSE](LICENSE).
