"""Extract frozen scGPT CLS embeddings for bulk transcriptomes.

Usage:
    python scripts/embed_cells_scgpt.py \
        --checkpoint embeddings/scgpt_human \
        --expr data/processed/... (npz or csv of rank-normalized 978-gene expr)
        --genes data/raw/l1000_landmark_genes.txt \
        --out embeddings/cell_scgpt.npy
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kprs.torchtext_compat import install_torchtext_shim  # noqa: E402

install_torchtext_shim()
from kprs.torchtext_compat import install_flash_attn_shim  # noqa: E402
install_flash_attn_shim()
from scgpt.model import TransformerModel  # noqa: E402
from scgpt.tokenizer.gene_tokenizer import GeneVocab  # noqa: E402


def load_checkpoint(ckpt_dir: Path):
    args = json.loads((ckpt_dir / "args.json").read_text())
    vocab = GeneVocab.from_file(ckpt_dir / "vocab.json")
    model = TransformerModel(
        ntoken=len(vocab),
        d_model=args["embsize"],
        nhead=args["nheads"],
        d_hid=args["d_hid"],
        nlayers=args["nlayers"],
        nlayers_cls=args.get("n_layers_cls", 3),
        n_cls=args.get("n_cls", 1),
        vocab=vocab,
        dropout=args.get("dropout", 0.0),
        pad_token=args.get("pad_token", "<pad>"),
        pad_value=args.get("pad_value", 0),
        do_mvc=args.get("MVC", False),
        do_dab=args.get("do_dab", False),
        use_batch_labels=args.get("use_batch_labels", False),
        domain_spec_batchnorm=args.get("DSBN", False),
        input_emb_style=args.get("input_emb_style", "continuous"),
        n_input_bins=args.get("n_bins", 51),
        cell_emb_style=args.get("cell_emb_style", "cls"),
        use_fast_transformer=args.get("fast_transformer", False),
        fast_transformer_backend="flash",
        pre_norm=args.get("pre_norm", False),
    )
    # whole-human checkpoint was trained without a CLS objective; its CLS
    # embedding collapses on bulk input. Use avg-pool unless overridden.
    if args.get("USE_CLS", False) is False:
        model.cell_emb_style = "avg-pool"
    state = torch.load(ckpt_dir / "best_model.pt", map_location="cpu",
                       weights_only=False)
    sd = state.get("model_state_dict", state)
    # strip "module." prefix if present
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    model.eval()
    return model, vocab, args


def embed_cells(model, vocab, gene_symbols, expr, batch_size=32, device="cpu"):
    """expr: (n_cells, n_genes) rank-normalized values aligned with gene_symbols."""
    cls_id = vocab["<cls>"]
    gene_ids = []
    mask = []
    for g in gene_symbols:
        if g in vocab:
            gene_ids.append(vocab[g])
            mask.append(True)
        else:
            gene_ids.append(-1)
            mask.append(False)
    gene_ids = np.array(gene_ids)
    mask = np.array(mask)

    model = model.to(device)
    embs = np.zeros((expr.shape[0], model.d_model), dtype=np.float32)
    for start in range(0, expr.shape[0], batch_size):
        batch = expr[start:start + batch_size]
        srcs, vals = [], []
        for row in batch:
            keep = mask & (row > 0)
            genes = np.concatenate([[cls_id], gene_ids[keep]])
            values = np.concatenate([[0.0], row[keep]])
            srcs.append(torch.from_numpy(genes).long())
            vals.append(torch.from_numpy(values).float())
        # pad to max length in batch
        max_len = max(s.shape[0] for s in srcs)
        pad_id = vocab["<pad>"]
        src_t = torch.full((len(srcs), max_len), pad_id, dtype=torch.long)
        val_t = torch.zeros((len(srcs), max_len), dtype=torch.float)
        key_mask = torch.zeros((len(srcs), max_len), dtype=torch.bool)
        for b, (s, v) in enumerate(zip(srcs, vals)):
            src_t[b, :s.shape[0]] = s
            val_t[b, :s.shape[0]] = v
            key_mask[b, s.shape[0]:] = True
        src_t, val_t, key_mask = (t.to(device) for t in (src_t, val_t, key_mask))
        with torch.no_grad():
            h = model._encode(src_t, val_t, key_mask, None)
            cell_emb = model._get_cell_emb_from_layer(h, val_t)
        embs[start:start + batch_size] = cell_emb.cpu().numpy()
    # L2-normalize
    embs = embs / np.maximum(np.linalg.norm(embs, axis=1, keepdims=True), 1e-12)
    return embs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--expr", required=True,
                    help="npz with 'Zexpr' or csv (cells x genes)")
    ap.add_argument("--genes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    model, vocab, ckpt_args = load_checkpoint(Path(args.checkpoint))
    print(f"scGPT loaded: d_model={model.d_model}, nlayers={ckpt_args['nlayers']}")

    genes = [g.strip() for g in open(args.genes) if g.strip()]
    expr_path = Path(args.expr)
    if expr_path.suffix == ".npz":
        data = np.load(expr_path)
        Zexpr = data["Zexpr"]
    else:
        import pandas as pd
        Zexpr = pd.read_csv(expr_path, index_col=0).values
    print("expr", Zexpr.shape, "genes", len(genes))
    embs = embed_cells(model, vocab, genes, Zexpr,
                       batch_size=args.batch_size, device=args.device)
    np.save(args.out, embs)
    print("saved", args.out, embs.shape)


if __name__ == "__main__":
    main()
