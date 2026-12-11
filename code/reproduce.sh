#!/bin/zsh
# End-to-end reproduction: data -> tokenizers -> policies -> closed-loop evals -> latency bench
# -> token analysis -> figures/tables/numbers -> paper PDF. Requires PyTorch with MPS (Apple
# silicon). Sequential runtime on an M4: roughly 12-14 h. Run bench.py on an otherwise idle machine.
set -e
cd "${0:A:h}"
mkdir -p ../logs/mem
TF=(fp32:recompute fp32:kv fp16:kv int8:kv int4:kv)
SST=(fp32:recompute fp16:recompute int8:recompute int4:recompute)
run() {  # suite name seed evals...
  local suite=$1 name=$2 seed=$3; shift 3
  SUITE=$suite python3 train.py --name $name --seed $seed --steps 2000 $EXTRA
  for pm in "$@"; do SUITE=$suite python3 evaluate.py --name $name --seed $seed --precision ${pm%%:*} --mode ${pm##*:}; done
}
# standard suite
SUITE=std python3 pretrain_tokenizer.py
for s in 0 1 2; do run std tf $s $TF; run std sst_k16 $s $SST; run std sst_k16_random $s fp32:recompute; done
run std tf_prune16 0 fp32:kv; run std sst_k16_tempattn 0 fp32:kv; run std sst_k64 0 fp32:recompute; run std frame_k64 0 fp32:recompute
for n in sst_k4 sst_k8 sst_k32 sst_k16_mlp sst_k16_norm; do run std $n 0 fp32:recompute; done
# memory suite
SUITE=mem python3 pretrain_tokenizer.py
for s in 0 1 2; do run mem sst_k16 $s fp32:recompute; done
run mem tf 0 fp32:kv; run mem sst_k16_tempattn 0 fp32:kv; run mem frame_k64 0 fp32:recompute
for s in 0 1 2; do EXTRA="--ep 4" run mem tf_full $s fp32:kv; run mem sst_k16_tempattn_full $s fp32:kv; done
EXTRA="--ep 4" run mem tf_prune16_full 0 fp32:kv
# selection controls after the shared full-token block
for s in 0 1 2; do for n in sst_k0 sst_k16_post_random sst_k16_post_norm sst_k16_post_mlp; do run std $n $s fp32:recompute; done; done
# timing, analysis, paper
python3 bench.py
python3 bench_sessions.py 3   # the paper reports these repeated-session timings
python3 bench_sessions.py 3 extra   # remaining Table-4 cells (run on an idle host)
python3 analyze_tokens.py 0 1 2
SUITE=mem python3 analyze_mem.py
python3 figures.py
cd ../paper && latexmk -pdf -interaction=nonstopmode main.tex
