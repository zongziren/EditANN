# Parallel continuation of download.py: worker r of P downloads the genes with
# index i % P == r among the first --max-genes of genes.txt (same order, same query, same files;
# existing files are skipped). Stops early if <outdir>/STOP exists.
# Usage: python3 -I uniparc_download_par.py <outdir> <r> <P> [--max-genes 2600]
import os, sys, time, urllib.parse, urllib.request
out, r, P = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
max_genes = int(sys.argv[sys.argv.index("--max-genes") + 1]) if "--max-genes" in sys.argv else 2600
API = "https://rest.uniprot.org"
def get(url, tries=6):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-download"}), timeout=900) as resp:
                return resp.read()
        except Exception as e:
            print("retry", i, url[:120], e, flush=True)
            time.sleep(30 * (i + 1))
    raise RuntimeError("failed: " + url)
genes = open(os.path.join(out, "genes.txt")).read().split()[:max_genes]
for i, g in enumerate(genes):
    if i % P != r:
        continue
    if os.path.exists(os.path.join(out, "STOP")):
        break
    f = os.path.join(out, f"uniparc_{g}.tsv.gz")
    if os.path.exists(f):
        continue
    q = urllib.parse.quote(f"(taxonomy_id:562) AND (gene:{g})")
    data = get(f"{API}/uniparc/stream?compressed=true&format=tsv&fields=upi,gene,protein,organism,length,sequence&query={q}")
    open(f + f".part{r}", "wb").write(data)
    os.rename(f + f".part{r}", f)
    print(f"{time.strftime('%F %T')} worker {r}: gene {i+1} {g} {len(data)} bytes", flush=True)
print(f"worker {r} done", flush=True)
