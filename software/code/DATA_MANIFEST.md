# Data and checkpoint manifest

The anonymous archive intentionally excludes the multi-gigabyte raw-data,
checkpoint, and embedding caches. The compact JSON files in `results/` are enough
to rebuild every paper table and figure.

For a full rerun, obtain the public sources named below and follow the corresponding
scripts. Do not redistribute them unless their licenses permit it.

| Asset | Expected local destination | Build or source route |
|---|---|---|
| GDSCv2 and GDSC1 fitted dose response, release 8.5 | `data/raw/gdsc/` | `scripts/build_gdsc2.py`, `scripts/build_gdsc1.py` |
| Sanger RMA expression archive | `data/raw/sanger1018_rma.txt.gz` | `scripts/build_expression_full.py` |
| L1000 landmark-gene metadata | `data/raw/` | `scripts/build_expression.py` |
| scGPT whole-human checkpoint | `embeddings/scgpt_human/` | upstream scGPT checkpoint, then `scripts/embed_cells_scgpt.py` |
| ChemBERTa-2 checkpoint | `embeddings/chemberta2/` | upstream Hugging Face checkpoint, then `scripts/embed_drugs_chemberta.py` |

The primary aligned shapes are 941 cells by 295 drugs for GDSCv2 and 958 cells by
367 drugs for GDSC1. Scripts fail on incompatible embedding dimensions rather than
silently truncating entities. Checksums should be recorded locally after download;
upstream providers may revise hosted archives.
