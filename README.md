# ProFovea
A Foveated Foundation Model for Prostate MRI with Sequence Balancing

## Setup

Replace the `/path/to/...` placeholders in `mpmri/conf/` and `mpmri/configs/` with your data, cache and output locations.

## Pretraining

```bash
torchrun --nproc_per_node=<gpus> -m mpmri.training.train_lejepa experiment=paper/seq_stem/default
torchrun --nproc_per_node=<gpus> -m mpmri.training.train_mae experiment=paper/seq_stem/mae
```

Paper configs live in `mpmri/conf/experiment/paper/`.

## Evaluation

Frozen-encoder probes:

```bash
python -m mpmri.eval.run_eval --config mpmri/conf/experiment/paper/seq_stem/default.yaml \
  --checkpoint <run>/checkpoints/last.ckpt --labels-csv <cohort.csv> --task cspca
```
