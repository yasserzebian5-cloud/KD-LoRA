# What Does LoRA Cost Inside Knowledge Distillation? A Same-Student Evaluation of KD-LoRA

Notebooks for the final project of **Advanced LLMs** (Dr. Samer Saab Jr., Lebanese American University) by **Yasser Zebian**.

The project compares **full-parameter knowledge distillation (full KD)** with **KD-LoRA** on the *same* DistilBERT student, distilled from the *same* BERT-base teacher on SST-2. The data, the loss and the cached teacher outputs are fixed, so the only change is which student parameters are trained.

Notebooks 1–3 are the **executed Kaggle runs**, saved with their outputs. They contain all the code and print every result and table value used in the paper. Notebook 4 trains nothing: it reads the two comparison files saved by notebooks 2 and 3 (in `results/`) and draws the paper's figure comparing Study 2 and Study 3.

| Notebook | Study | What it does | GPU time (T4) |
|---|---|---|---|
| `notebooks/01_study1_pilot.ipynb` | Study 1: pilot | Teacher fine-tuning, learning-rate search, full KD vs KD-LoRA at 5,000 examples, 3 seeds | about 15 min |
| `notebooks/02_study2_main.ipynb` | Study 2: main study | Selection on a 2,000-example dev split (learning rate × epochs, rank sweep), head-only baseline, 10 seeds, 5,000–40,000 examples, held-out test set (4,000) | about 8 h |
| `notebooks/03_study3_ablations.ipynb` | Study 3: follow-up ablations | E1 label-only LoRA (no teacher), E2 learning rate selected again at 20k and 40k, E3 rank 16/32 at 20k | about 5.5 h |
| `notebooks/04_figure_study2_vs_study3.ipynb` | Figure | Reads `results/study2/comparisons2.csv` and `results/study3/comparisons3.csv` (saved by notebooks 2 and 3), prints the values and draws the Study 2 vs Study 3 figure | seconds, CPU only |

## Main results

| | Full KD | KD-LoRA |
|---|---|---|
| Trainable parameters | 66,955,010 | 739,586 (−98.9%) |
| Peak GPU memory | 1.41–1.43 GB | 0.54–0.56 GB (−61%) |
| Training time, 40k examples | 929 s | 295 s (−68%) |

The table below shows KD-LoRA − full KD accuracy on the 4,000-sentence held-out set, with the learning rate selected for each size, 10 seeds, and a 95% paired bootstrap interval over seeds and sentences:

| Student examples | Δ (pp) | 95% CI | Verdict (margin 1.0 pp) |
|---|---|---|---|
| 5,000 | −1.13 | [−1.60, −0.66] | inconclusive |
| 20,000 | −1.21 | [−1.68, −0.75] | inconclusive |
| 40,000 | −1.16 | [−1.63, −0.73] | inconclusive |

## How to run (Kaggle)

1. Go to kaggle.com → **Create → New Notebook**, then **File → Import Notebook** and choose the notebook to run.
2. In **Session options** (right panel), set **Accelerator: GPU T4** and **Internet: On**.
3. **Study 3 only:** attach the Study 2 notebook's output (**Add Input → Your Work** → the Study 2 notebook). Study 3 reuses the teacher, its cached outputs and the identical Study 2 runs, and it checks that the data splits match. Without it, Study 3 recomputes everything, which takes several hours longer.
4. Click **Save Version → Save & Run All (Commit)**. Don't run cells by hand: an interactive session deletes `/kaggle/working` when it ends. A commit saves all outputs.
5. Download the results from the version's **Output** tab.

Run the notebooks in order: Study 1, then Study 2, then Study 3. Notebook 4 runs anywhere with `pandas` and `matplotlib` (for example `jupyter nbconvert --to notebook --execute notebooks/04_figure_study2_vs_study3.ipynb`). Notebooks 1–3:

- downloads SST-2 (`nyu-mll/glue`, `sst2`) and the models (`bert-base-uncased`, `distilbert-base-uncased`) from the Hugging Face Hub;
- installs its packages in the first cell (`transformers>=4.46`, `peft>=0.13`, `datasets>=3.1`, `accelerate`, `scikit-learn`; it also removes `torchao`, which breaks PEFT on Kaggle);
- prints the exact library versions it used;
- runs pre-flight checks (parameter counts, KD loss against a hand computation, teacher-output alignment) and stops if one fails.

**Quick check:** in Studies 2 and 3, setting `SMOKE = True` in the setup cell runs the whole pipeline on tiny subsets in a few minutes. The numbers from that run are not meaningful, but every step and check is executed.

The hyperparameter grids, the 1.0 pp margin and the selection rule are set in each notebook's configuration cell and were fixed before the final runs. All choices use the development split only. The SST-2 validation set (872) and the held-out test2 set (4,000) are used only for the final evaluation.
