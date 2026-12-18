# UniParc (`uniparc_ecoli_1m`)

999,016 distinct protein sequences of E. coli gene families from UniParc, plus a held-out pool of
4000. String = amino-acid sequence; vector = MiniLM embedding (384 dimensions, cosine) of the record's
annotation text ("<first 3 protein names>. Organisms: <first 5 organisms>. Genes: <first 12 gene names>"),
so vector and string are only weakly related.

Source: UniProt REST API (https://rest.uniprot.org), CC BY 4.0; cite UniProt. The API serves the
current state of UniParc, so a new download can differ slightly from the paper's snapshot
(downloaded in December 2026); `prepare.json` lists the paper's counts.

```bash
D=dataset/uniparc_ecoli_1m; W=dataset/uniprot_survey
python3 -I $D/download.py $W/uniparc_ecoli                  # gene list (reviewed K-12 proteome, shuffled, seed 1) + first downloads
for r in 0 1 2 3; do python3 -I $D/download_par.py $W/uniparc_ecoli $r 4 & done; wait   # the same gene order in 4 workers
python3 -I $D/extract.py $W/uniparc_ecoli $W/uniparc_full --text v2 --dedup-text --min-len 100 --max-genes 2600
python3 $D/prepare.py --pool $W/uniparc_full --out $D --n 999016 --n-heldout 4000
#   the paper used n = min(1,000,000, available - 4000) = 999,016
python3 scripts/data/embed_texts.py --in $D/context.txt --out $D/vectors.fvecs --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 --procs 4 --threads 8
python3 scripts/data/embed_texts.py --in $D/heldout_context.txt --out $D/heldout_vectors.fvecs --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 --procs 2 --threads 8
scripts/data/prepare_queries.sh uniprot
```

Details: for each gene of the shuffled list, all UniParc entries matching
`(taxonomy_id:562) AND (gene:<name>)` are downloaded (fields upi, gene, protein, organism, length,
sequence). `extract.py` keeps distinct sequences with at least 100 residues and only the first record
of every distinct annotation text, so that no two objects share a vector, and shuffles them with seed 1.
`prepare.py` takes the first 4000 records as the held-out pool and the next n as the database. Noise
queries keep the source record's vector, because the annotation text does not change when the sequence
is edited.
