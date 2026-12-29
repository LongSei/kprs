"""Extract scGPT cell embeddings with a chosen cell_emb_style on MPS/CPU."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kprs.torchtext_compat import (install_torchtext_shim,  # noqa: E402
                                   install_flash_attn_shim)
install_torchtext_shim()
install_flash_attn_shim()
from scgpt.model import TransformerModel  # noqa: E402
from scgpt.tokenizer.gene_tokenizer import GeneVocab  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="embeddings/scgpt_human")
    ap.add_argument("--expr", default="data/processed/gdsc2_expr.npz")
    ap.add_argument("--genes", default="data/raw/l1000_landmark_genes.txt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--style", default="cls", choices=["cls", "avg-pool", "w-pool"])
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    ckpt = Path(args.checkpoint)
    cfg = json.loads((ckpt / "args.json").read_text())
    vocab = GeneVocab.from_file(ckpt / "vocab.json")
    state_raw = torch.load(ckpt / "best_model.pt", map_location="cpu",
                           weights_only=False)
    sd = state_raw.get("model_state_dict", state_raw)
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    n_cls = 1
    for k in ("cls_decoder.out_layer.weight", "cls_decoder._decoder.3.weight"):
        if k in sd:
            n_cls = sd[k].shape[0]
            break
    model = TransformerModel(
        ntoken=len(vocab), d_model=cfg["embsize"], nhead=cfg["nheads"],
        d_hid=cfg["d_hid"], nlayers=cfg["nlayers"],
        nlayers_cls=cfg.get("n_layers_cls", 3), n_cls=n_cls, vocab=vocab,
        dropout=cfg.get("dropout", 0.0), pad_token=cfg.get("pad_token", "<pad>"),
        pad_value=cfg.get("pad_value", 0), do_mvc=cfg.get("MVC", False),
        use_batch_labels=False, domain_spec_batchnorm=False,
        input_emb_style="continuous", n_input_bins=cfg.get("n_bins", 51),
        cell_emb_style=args.style,
        use_fast_transformer=cfg.get("fast_transformer", False),
        fast_transformer_backend="flash", pre_norm=cfg.get("pre_norm", False))
    model.load_state_dict(sd, strict=False)
    model = model.to(args.device)
    model.eval()

    Z = np.load(args.expr)["Zexpr"].astype(np.float64)
    genes = [g.strip() for g in open(args.genes) if g.strip()]
    cls_id = vocab["<cls>"]
    gids = [cls_id] + [vocab[g] for g in genes if g in vocab]
    n_genes = len(gids) - 1

    out = np.zeros((Z.shape[0], model.d_model), dtype=np.float32)
    for s in range(0, Z.shape[0], args.batch_size):
        rows = Z[s:s + args.batch_size]
        src = torch.tensor(np.tile(gids, (len(rows), 1))).long().to(args.device)
        val = torch.tensor(np.hstack([np.zeros((len(rows), 1)),
                                      rows[:, :n_genes]])).float().to(args.device)
        km = torch.zeros_like(src, dtype=torch.bool).to(args.device)
        with torch.no_grad():
            h = model._encode(src, val, km, None)
            emb = model._get_cell_emb_from_layer(h, val)
        out[s:s + len(rows)] = emb.cpu().numpy()
    out = out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
    np.save(args.out, out)
    from kprs.kernels import median_bandwidth
    print(f"saved {args.out} {out.shape} style={args.style} "
          f"sigma_c={median_bandwidth(out):.5f}")


if __name__ == "__main__":
    main()
