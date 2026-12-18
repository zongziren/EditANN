# SSH (`loghub_ssh_dn600k`)

600,000 log lines of the OpenSSH log in Loghub. Object = one log line; string = its message (header
fields such as time, host and process removed, whitespace collapsed); vector = MiniLM embedding of the
context: the two preceding and two following messages of the same log file, joined with " | " (the
line itself is not included). Exact duplicate records (same message and same context) are removed;
distinct records may share a message. 2000 further records form the held-out pool.

Source: Loghub (Zhu et al., ISSRE 2023; https://github.com/logpai/loghub), Zenodo record 8196385,
file `SSH.tar.gz` (4,596,666 bytes, sha256 296610a35773f58b7c295e5407fc5ccdf48beb3c544fc14a6309addf904a2712).
Loghub is freely available for research or academic work; cite the Loghub paper.

```bash
mkdir -p dataset/loghub_ssh/raw
curl -L -A research-data-client/1.0 -o dataset/loghub_ssh/raw/SSH.tar.gz \
  "https://zenodo.org/records/8196385/files/SSH.tar.gz?download=1"     # zenodo.org rejects curl's default user agent
python3 scripts/data/logdata.py messages --kind ssh --raw dataset/loghub_ssh/raw/SSH.tar.gz --out dataset/loghub_ssh
python3 scripts/data/logdata.py sample --work dataset/loghub_ssh/_work --out dataset/loghub_ssh_dn600k \
  --n 600000 --n-heldout 2000 --seed 1 --window 2 --dedupe
for p in "" heldout_; do
  python3 scripts/data/embed_texts.py --in dataset/loghub_ssh_dn600k/${p}context.txt \
    --out dataset/loghub_ssh_dn600k/${p}vectors.fvecs --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 --procs 4 --threads 8
done
scripts/data/prepare_queries.sh ssh
```

Embedding: `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0), revision above, mean pooling,
max_seq_length 128, L2-normalized, 384 dimensions; settings of the paper's run in `vectors.fvecs.json`.
