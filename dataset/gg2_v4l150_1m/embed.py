#!/usr/bin/env python3
"""DNABERT-2 embeddings of DNA sequences into an fvecs file, CPU only.

Model: zhihan1996/DNABERT-2-117M (Apache-2.0), fixed --revision. Vector = mean of the last
hidden layer over the sequence tokens ([CLS]/[SEP]/padding excluded), L2-normalized, 768-d;
use --metric cosine. NOTE: the vector is computed from the filter string itself
("correlated vectors"; reported as such, like ProteinGym).

CPU path: the model's remote code imports a Triton flash-attention kernel. A local copy of the
model snapshot is made in which flash_attn_triton.py is replaced by a stub that raises
ImportError, so bert_layers.py falls back to its plain PyTorch attention (the code path the
authors provide for this case; numerically the same attention). The remote code needs
transformers 4.x (it fails under transformers 5: missing pad_token_id, meta-device init);
run it in a separate environment with transformers 4.46.3 and a CPU build of torch:
    <env>/bin/python scripts/data/embed_dnabert2.py --in strings.txt --out vectors.fvecs
Batches are formed from length-sorted sequences with a token budget; work is split over
--procs processes with --threads torch threads each. Output keeps the input order.
Writes OUT and OUT.json.
"""
import argparse
import json
import multiprocessing as mp
import os
import shutil
import struct
import sys
import time

MODEL = "zhihan1996/DNABERT-2-117M"
REVISION = "7bce263b15377fc15361f52cfab88f8b586abda0"


def local_copy(revision):
    from huggingface_hub import snapshot_download
    src = snapshot_download(MODEL, revision=revision)
    dst = os.path.expanduser(f"~/.cache/editann_dnabert2_cpu/{revision[:8]}")
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(src):
        s, d = os.path.realpath(os.path.join(src, f)), os.path.join(dst, f)
        if os.path.exists(d):
            continue
        if f == "flash_attn_triton.py":
            with open(d, "w") as g:
                g.write('raise ImportError("triton attention disabled (CPU run; plain PyTorch attention path)")\n')
        elif f == "pytorch_model.bin":
            os.symlink(s, d)
        else:
            shutil.copyfile(s, d)
    return dst


def load_model(path):
    from transformers import AutoConfig, AutoTokenizer
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
    cls = get_class_from_dynamic_module("bert_layers.BertModel", path)
    m = cls.from_pretrained(path, config=cfg).eval()
    return tok, m


def worker(args):
    wid, seqs, path, threads, tokens = args
    import numpy as np
    import torch
    torch.set_num_threads(threads)
    tok, m = load_model(path)
    out = np.empty((len(seqs), m.config.hidden_size), dtype=np.float32)
    i, t0, last = 0, time.time(), 0
    with torch.inference_mode():
        while i < len(seqs):
            est = len(seqs[i]) // 4 + 3  # ~4-5 bp per BPE token
            j = i + max(1, tokens // est)
            batch = seqs[i:j]
            enc = tok(batch, return_tensors="pt", padding=True)
            h = m(enc["input_ids"], attention_mask=enc["attention_mask"])[0]
            mask = enc["attention_mask"].clone()
            mask[:, 0] = 0  # [CLS]
            lens = enc["attention_mask"].sum(1)
            mask[torch.arange(len(batch)), lens - 1] = 0  # [SEP]
            mask = mask.unsqueeze(-1).to(h.dtype)
            v = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
            v = torch.nn.functional.normalize(v, dim=1)
            out[i:i + len(batch)] = v.float().numpy()
            i = j
            if i - last >= 20000 or i == len(seqs):
                last = i
                print(f"[worker {wid}] {i}/{len(seqs)} {i / (time.time() - t0):.1f} seq/s", file=sys.stderr, flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--revision", default=REVISION)
    p.add_argument("--tokens", type=int, default=4096, help="token budget per batch")
    p.add_argument("--procs", type=int, default=4)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="embed only the first N sequences (throughput test)")
    a = p.parse_args()
    import numpy as np
    import torch
    import transformers
    t0 = time.time()
    path = local_copy(a.revision)
    with open(a.inp, encoding="ascii", newline="") as f:
        seqs = [l.rstrip("\n") for l in f]
    if a.limit:
        seqs = seqs[: a.limit]
    order = sorted(range(len(seqs)), key=lambda i: (len(seqs[i]), i))
    sorted_seqs = [seqs[i] for i in order]
    nchunks = a.procs * 16
    bounds = [len(order) * c // nchunks for c in range(nchunks + 1)]
    jobs = [[] for _ in range(a.procs)]
    for c in range(nchunks):
        jobs[c % a.procs].extend(range(bounds[c], bounds[c + 1]))
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.procs) as pool:
        res = pool.map(worker, [(w, [sorted_seqs[k] for k in job], path, a.threads, a.tokens)
                                for w, job in enumerate(jobs)])
    dim = res[0].shape[1]
    emb = np.empty((len(seqs), dim), dtype=np.float32)
    for job, r in zip(jobs, res):
        for k, row in zip(job, r):
            emb[order[k]] = row
    if not np.isfinite(emb).all():
        raise SystemExit("non-finite embedding values")
    with open(a.out, "wb") as f:
        hdr = struct.pack("<i", dim)
        for row in emb:
            f.write(hdr)
            f.write(row.tobytes())
    meta = {"input": a.inp, "output": a.out, "model": MODEL, "revision": a.revision,
            "attention": "plain PyTorch path (Triton kernel stubbed out, CPU)",
            "pooling": "mean of last hidden layer over sequence tokens ([CLS]/[SEP]/padding excluded)",
            "normalize": True, "tokens_per_batch": a.tokens, "procs": a.procs, "threads": a.threads,
            "texts": len(seqs), "dim": dim, "seconds": round(time.time() - t0, 1),
            "seq_per_s": round(len(seqs) / (time.time() - t0), 2), "torch": torch.__version__,
            "transformers": transformers.__version__}
    json.dump(meta, open(a.out + ".json", "w"), indent=1)
    print(json.dumps(meta), file=sys.stderr)


if __name__ == "__main__":
    main()
