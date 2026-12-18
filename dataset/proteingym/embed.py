#!/usr/bin/env python3
"""ESM-2 embeddings of protein sequences into an fvecs file.

Model: biohub/esm2_t12_35M_UR50D (MIT; formerly facebook/esm2_t12_35M_UR50D), fixed
--revision. Vector = mean of the last hidden layer over the residue tokens (BOS/EOS and
padding excluded), L2-normalized, 480-d; use --metric cosine. Sequences longer than
--max-residues (1022 = the model's 1026 positions minus BOS/EOS) are truncated to their first
--max-residues residues for the embedding only (the object string stays the full sequence);
the count is recorded. NOTE: the vector is computed from the filter string itself
("correlated vectors", allowed by the paper; reported as such).

Batches are formed from length-sorted sequences with a token budget; work is split over
--procs processes with --threads torch threads each. Output keeps the input order.
Usage: embed.py --in strings.txt --out vectors.fvecs [--procs 4] [--threads 8]
Writes OUT and OUT.json.
"""
import argparse
import json
import multiprocessing as mp
import os
import struct
import sys
import time

MODEL = "biohub/esm2_t12_35M_UR50D"
REVISION = "6fbf070e65b0b7291e7bbcd451118c216cff79d8"


def worker(args):
    seqs, model, revision, threads, tokens = args
    import numpy as np
    import torch
    from transformers import AutoTokenizer, EsmModel
    torch.set_num_threads(threads)
    tok = AutoTokenizer.from_pretrained(model, revision=revision)
    m = EsmModel.from_pretrained(model, revision=revision, add_pooling_layer=False).eval()
    out = np.empty((len(seqs), m.config.hidden_size), dtype=np.float32)
    i = 0
    with torch.inference_mode():
        while i < len(seqs):
            L = len(seqs[i]) + 2
            j = i + max(1, tokens // L)
            batch = seqs[i:j]
            enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=True)
            h = m(**enc).last_hidden_state
            mask = enc["attention_mask"].clone()
            mask[:, 0] = 0  # BOS
            lens = enc["attention_mask"].sum(1)
            mask[torch.arange(len(batch)), lens - 1] = 0  # EOS
            mask = mask.unsqueeze(-1).to(h.dtype)
            v = (h * mask).sum(1) / mask.sum(1)
            v = torch.nn.functional.normalize(v, dim=1)
            out[i:i + len(batch)] = v.float().numpy()
            i = j
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--revision", default=REVISION)
    p.add_argument("--max-residues", type=int, default=1022)
    p.add_argument("--tokens", type=int, default=8192, help="token budget per batch")
    p.add_argument("--procs", type=int, default=4)
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args()
    import numpy as np
    import torch
    import transformers
    t0 = time.time()
    with open(a.inp, encoding="utf-8", newline="") as f:
        seqs = [l.rstrip("\n") for l in f]
    trunc = sum(1 for s in seqs if len(s) > a.max_residues)
    cut = [s[:a.max_residues] for s in seqs]
    order = sorted(range(len(cut)), key=lambda i: (len(cut[i]), i))
    sorted_seqs = [cut[i] for i in order]
    # interleave chunks so every process gets a similar length mix
    nchunks = a.procs * 16
    bounds = [len(order) * c // nchunks for c in range(nchunks + 1)]
    chunks = [list(range(bounds[c], bounds[c + 1])) for c in range(nchunks)]
    jobs = [[] for _ in range(a.procs)]
    for c, ch in enumerate(chunks):
        jobs[c % a.procs].extend(ch)
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.procs) as pool:
        res = pool.map(worker, [([sorted_seqs[k] for k in job], a.model, a.revision, a.threads, a.tokens)
                                for job in jobs])
    dim = res[0].shape[1]
    emb = np.empty((len(seqs), dim), dtype=np.float32)
    for job, r in zip(jobs, res):
        for k, row in zip(job, r):
            emb[order[k]] = row
    with open(a.out, "wb") as f:
        hdr = struct.pack("<i", dim)
        for row in emb:
            f.write(hdr)
            f.write(row.tobytes())
    from huggingface_hub import model_info
    try:
        sha = model_info(a.model, revision=a.revision).sha
    except Exception as e:  # offline: the requested revision is what was loaded
        sha = a.revision
    meta = {"input": a.inp, "output": a.out, "model": a.model, "revision": sha,
            "pooling": "mean of last hidden layer over residue tokens (BOS/EOS/padding excluded)",
            "normalize": True, "max_residues": a.max_residues, "truncated_sequences": trunc,
            "tokens_per_batch": a.tokens, "procs": a.procs, "threads": a.threads, "texts": len(seqs),
            "dim": dim, "seconds": round(time.time() - t0, 1), "torch": torch.__version__,
            "transformers": transformers.__version__}
    json.dump(meta, open(a.out + ".json", "w"), indent=1)
    print(json.dumps(meta), file=sys.stderr)


if __name__ == "__main__":
    main()
