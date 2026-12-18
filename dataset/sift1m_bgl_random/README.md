# SIFT (`sift1m_bgl_random`)

Control dataset: the 1,000,000 SIFT1M base vectors (128 dimensions, Euclidean distance) paired at
random with 1,000,000 BGL log messages, so the string carries no information about the vector.
2000 further messages form the held-out pool.

Sources: SIFT1M from the INRIA TEXMEX corpus (Jégou et al., TPAMI 2011; http://corpus-texmex.irisa.fr/),
file `sift.tar.gz`, of which `sift_base.fvecs` is used as `dataset/sift/vectors.fvecs`; BGL messages as
in `../loghub_bgl_dn1m/README.md` (`dataset/loghub_bgl/_work/messages.txt`, all 4,713,493 messages).

```bash
mkdir -p dataset/sift && curl -sSL ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz | tar -xz -C dataset/sift
mv dataset/sift/sift/sift_base.fvecs dataset/sift/vectors.fvecs
python3 scripts/data/repair_strings.py --vectors dataset/sift/vectors.fvecs --pool dataset/loghub_bgl/_work/messages.txt \
  --out dataset/sift1m_bgl_random --mode random --seed 1 --n-heldout 2000
scripts/data/prepare_queries.sh sift
```

`vectors.fvecs` in the dataset directory is a symbolic link to the SIFT1M file. Query classes:
`noise` (a database string with e ~ U{0..3} random edits and the vector of that record, which is
excluded) and `heldout_string` (a held-out message with the vector of a database object whose message
has the same digit-masked template; that object is excluded).
