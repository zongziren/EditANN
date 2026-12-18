#!/usr/bin/env python3
"""Embed one text per line into an fvecs file.

Model: a public sentence encoder from the Hugging Face hub (default
sentence-transformers/all-MiniLM-L6-v2, 384-d, mean pooling as configured by the model,
max_seq_length --max-len tokens, L2-normalized output -> use --metric cosine).
Identical texts are embedded once (logs repeat a lot); the output keeps the input order.
Work is split over --procs processes with --threads torch threads each; each process
encodes a contiguous slice of the distinct texts, so the result does not depend on the
split except for floating-point effects of batching.

Usage:
  embed_texts.py --in context.txt --out vectors.fvecs [--model M] [--revision R]
                 [--max-len 128] [--batch 256] [--procs 4] [--threads 8]
Writes OUT and OUT.json (model, revision actually loaded, settings, counts, seconds).
"""
import argparse
import json
import multiprocessing as mp
import os
import struct
import sys
import time


def worker(args):
    texts, model, revision, max_len, batch, threads = args
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(threads)
    m = SentenceTransformer(model, device="cpu", revision=revision)
    m.max_seq_length = max_len
    e = m.encode(texts, batch_size=batch, normalize_embeddings=True, convert_to_numpy=True,
                 show_progress_bar=False)
    return e.astype("float32")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--revision", default=None)
    p.add_argument("--max-len", type=int, default=128)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--procs", type=int, default=4)
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args()
    import numpy as np
    t0 = time.time()
    with open(a.inp, encoding="utf-8", newline="") as f:
        texts = [l.rstrip("\n") for l in f]
    index, distinct = {}, []
    ids = np.empty(len(texts), dtype=np.int64)
    for i, t in enumerate(texts):
        j = index.get(t)
        if j is None:
            j = index[t] = len(distinct)
            distinct.append(t)
        ids[i] = j
    print(f"{len(texts)} texts, {len(distinct)} distinct", file=sys.stderr)
    # resolve the model revision once (recorded in the manifest)
    from huggingface_hub import model_info
    rev = a.revision or model_info(a.model).sha
    chunks = max(1, a.procs * 4)
    step = (len(distinct) + chunks - 1) // chunks if distinct else 0
    parts = [distinct[i:i + step] for i in range(0, len(distinct), step)] if distinct else []
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.procs) as pool:
        embs = pool.map(worker, [(pt, a.model, rev, a.max_len, a.batch, a.threads) for pt in parts], chunksize=1)
    E = np.concatenate(embs, axis=0) if embs else np.zeros((0, 0), dtype="float32")
    dim = E.shape[1] if len(E) else 0
    with open(a.out, "wb") as f:
        hdr = struct.pack("<i", dim)
        for i in range(len(texts)):
            f.write(hdr)
            f.write(E[ids[i]].tobytes())
    meta = dict(input=a.inp, output=a.out, model=a.model, revision=rev, pooling="mean (model config)",
                normalize=True, max_seq_length=a.max_len, batch=a.batch, procs=a.procs, threads=a.threads,
                texts=len(texts), distinct=len(distinct), dim=dim, seconds=round(time.time() - t0, 1),
                torch=__import__("torch").__version__,
                sentence_transformers=__import__("sentence_transformers").__version__)
    with open(a.out + ".json", "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta), file=sys.stderr)


if __name__ == "__main__":
    main()
