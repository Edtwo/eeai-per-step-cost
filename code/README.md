# Sparse-token policies: code for the submission

Self-contained PyTorch code for every number, table and figure in the paper.

| file | purpose |
|---|---|
| `env.py` | TablePix / TablePix-Mem: vectorised 64x64 pick-and-place suites and scripted expert |
| `models.py` | shared FiLM tokenizer, transformer VLA head (recompute / KV cache), sparse-token policies (SST, ST-Attn), attention-based token selector |
| `pretrain_tokenizer.py` | stage 1: single-frame BC pretraining of the shared tokenizer (+ single-frame reference) |
| `train.py` | stage 2: BC training of all policy heads on frozen tokens (`SUITE=std` or `SUITE=mem`) |
| `evaluate.py` | closed-loop evaluation (300 episodes), FP32/FP16 and simulated INT8/INT4 weights |
| `bench_sessions.py` | repeated-session timing (3 interleaved sessions x 300 steps) used for every reported latency |
| `bench.py` | per-step latency (median, p25/p75/p99) and rollout memory, trained scale and deployment-scale proxy |
| `analyze_mem.py` | memory suite: pad-choice accuracy vs. guessing for every policy and seed |
| `analyze_tokens.py` | token-retention analysis (Fig. 3) |
| `figures.py` | builds all figures, tables and the `numbers.tex` macro file used by the paper |
| `reproduce.sh` | runs everything in order |

Requirements: Python 3.11+, PyTorch with the MPS backend (tested with 2.14.1 on macOS 26.5), numpy, matplotlib, a LaTeX distribution.
