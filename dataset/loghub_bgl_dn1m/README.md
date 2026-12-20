# BGL (`loghub_bgl_dn1m`)

1,000,000 log lines of the BlueGene/L log in Loghub, built exactly like SSH (see
`../loghub_ssh_dn600k/README.md`): string = log message, vector = MiniLM embedding of the two
preceding and two following messages, exact duplicate records removed, 2000 held-out records.
`loghub_bgl_dn1m` is the prefix of the first 1,000,000 records of the deduplicated full log
(`loghub_bgl_dfull`, 1,530,586 records); the vectors are the prefix of the same embedding run.

Source: Loghub, Zenodo record 8196385, file `BGL.zip` (57,489,019 bytes,
sha256 d67fd82a711aea0157a9b83175892c6ee60e384a2ddf5bc51f39118453816da8).

```bash
mkdir -p dataset/loghub_bgl/raw
curl -L -A research-data-client/1.0 -o dataset/loghub_bgl/raw/BGL.zip \
  "https://zenodo.org/records/8196385/files/BGL.zip?download=1"
python3 scripts/data/logdata.py messages --kind bgl --raw dataset/loghub_bgl/raw/BGL.zip --out dataset/loghub_bgl
python3 scripts/data/logdata.py sample --work dataset/loghub_bgl/_work --out dataset/loghub_bgl_dfull \
  --n 0 --n-heldout 2000 --seed 1 --window 2 --dedupe                  # --n 0: all records
for p in "" heldout_; do
  python3 scripts/data/embed_texts.py --in dataset/loghub_bgl_dfull/${p}context.txt \
    --out dataset/loghub_bgl_dfull/${p}vectors.fvecs --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 --procs 4 --threads 8
done
python3 scripts/data/prefix_dataset.py --src dataset/loghub_bgl_dfull --out dataset/loghub_bgl_dn1m --n 1000000
scripts/data/prepare_queries.sh bgl
```

`dataset/loghub_bgl/_work/messages.txt` (all BGL messages) is also the string pool of the SIFT and
GIST datasets.
