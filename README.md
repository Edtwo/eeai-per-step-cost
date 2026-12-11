# SST: Sparse-Token State-Space Policies (CoRL 2026 Workshop on EEAI)

This workspace contains the complete implementation, benchmarks, evaluation pipelines, and manuscript sources for:
**Sparse-Token State-Space Policies: Constant-Latency Closed-Loop Control for Vision-Language-Action Models**

### Submission Artifacts
- **Workshop Submission (Compliant 4-Page Extended Abstract):**
  - [`paper/paper_eeai_4page.pdf`](paper/paper_eeai_4page.pdf): 4 pages of main text + references, strictly matching the **CoRL 2026 EEAI Call for Papers** ("four pages plus unlimited references, reviewed double-blind").
  - Source: [`paper/extended_abstract.tex`](paper/extended_abstract.tex)
- **Full Archival Draft:**
  - [`paper/paper_full.pdf`](paper/paper_full.pdf): 9-page full-length manuscript including extended analysis.
  - Source: [`paper/main.tex`](paper/main.tex)

### Repository Structure
- `code/`:
  - `models.py`: PyTorch implementation of SST (spatial selector, pooling, diagonal selective SSM) and Transformer VLA baselines.
  - `env.py`: TablePix multi-task manipulation benchmark.
  - `train.py`: Policy training with BC loss and keep-ratio annealing curriculum.
  - `evaluate.py`: Closed-loop policy evaluation.
  - `bench.py`: Batch-1 per-step latency and GPU/CPU memory benchmark.
  - `figures.py`: Generates LaTeX tables, macro numbers (`numbers.tex`), Pareto frontier, and token retention plots.
  - `reproduce.sh`: End-to-end reproduction script.
- `results/`: Evaluation checkpoints, logs, and benchmark timing measurements.
- `paper/`: LaTeX sources, figures, tables, and bibliography.

### Reproduction
```bash
cd code
bash reproduce.sh
```
All numbers are generated programmatically and pulled into LaTeX via macros in `paper/numbers.tex`.
