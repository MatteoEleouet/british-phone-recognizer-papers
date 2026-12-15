# Training and evaluation recipes

The queue scripts that ran every training and reading reported in the lab record (`METHODOLOGY.md`, `RESULTS.md`), as they were
when the runs were made. They were written for the repository's earlier flat layout: a script named here (`finetune.py`,
`logits.py`, …) now lives under `src/`. Each run's exact settings are also recorded in its `config.json` beside its checkpoint
on the Hugging Face hub where the weights are released. `grid_*.sh` are the first rounds' grids, reported as such in the record.
