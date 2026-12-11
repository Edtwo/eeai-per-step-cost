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
- `code/` (full file table in [`code/README.md`](code/README.md)):
  - `models.py`: PyTorch implementation of SST (spatial selector, pooling, diagonal selective SSM) and Transformer VLA baselines.
  - `env.py`: TablePix / TablePix-Mem multi-task manipulation benchmark.
  - `pretrain_tokenizer.py`: Stage 1 pretraining of the shared tokenizer.
  - `train.py`: Stage 2 policy training with BC loss and keep-ratio annealing curriculum.
  - `evaluate.py`: Closed-loop policy evaluation (FP32/FP16, simulated INT8/INT4).
  - `bench.py`, `bench_sessions.py`: Batch-1 per-step latency and memory benchmarks (repeated-session timing is what the paper reports).
  - `analyze_tokens.py`, `analyze_mem.py`: Token-retention and memory-suite analysis.
  - `figures.py`: Generates LaTeX tables, macro numbers (`numbers.tex`), Pareto frontier, and token retention plots.
  - `reproduce.sh`: End-to-end reproduction script.
  - `requirements.txt`: Python dependencies.
- `data/`: Scripted-expert demonstration datasets (`.npz`).
- `results/`: Evaluation checkpoints, logs, and benchmark timing measurements.
- `logs/`: Raw training, evaluation, and benchmark logs.
- `paper/`: LaTeX sources, figures, tables, and bibliography.
- `foundations_guide/`: Background guide covering the concepts the paper builds on.

### Reproduction
Requires Apple silicon (PyTorch MPS backend); a full sequential run takes roughly 12-14 h on an M4.
```bash
cd code
pip install -r requirements.txt
zsh reproduce.sh   # the script uses zsh syntax (${0:A:h}, array expansion), so `bash` will fail
```
All numbers are generated programmatically and pulled into LaTeX via macros in `paper/numbers.tex`.
