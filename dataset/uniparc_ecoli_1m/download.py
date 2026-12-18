# Download UniParc entries (all strain variants) of E. coli genes from rest.uniprot.org.
# Gene list: primary gene names of the reviewed E. coli K-12 proteome (organism_id 83333),
# shuffled with seed 1; genes are downloaded in that order until --target distinct sequences.
# Output: <out>/genes.txt (order used), <out>/uniparc_<gene>.tsv.gz per gene, progress on stdout.
# Usage: python3 -I uniparc_download.py <outdir> [--target 1300000]
import gzip, os, random, sys, time, urllib.parse, urllib.request
out = sys.argv[1]
target = int(sys.argv[sys.argv.index("--target") + 1]) if "--target" in sys.argv else 1300000
os.makedirs(out, exist_ok=True)
API = "https://rest.uniprot.org"
def get(url, tries=6):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-download"}), timeout=600) as r:
                return r.read()
        except Exception as e:
            print("retry", i, url[:120], e, flush=True)
            time.sleep(30 * (i + 1))
    raise RuntimeError("failed: " + url)
gfile = os.path.join(out, "genes.txt")
if not os.path.exists(gfile):
    q = urllib.parse.quote("(organism_id:83333) AND (reviewed:true)")
    txt = gzip.decompress(get(f"{API}/uniprotkb/stream?compressed=true&format=tsv&fields=gene_primary&query={q}")).decode()
    genes = sorted({l.strip() for l in txt.split("\n")[1:] if l.strip() and " " not in l.strip()})
    random.Random(1).shuffle(genes)
    open(gfile, "w").write("\n".join(genes) + "\n")
genes = open(gfile).read().split()
seen = set()
for i, g in enumerate(genes):
    f = os.path.join(out, f"uniparc_{g}.tsv.gz")
    if not os.path.exists(f):
        q = urllib.parse.quote(f"(taxonomy_id:562) AND (gene:{g})")
        data = get(f"{API}/uniparc/stream?compressed=true&format=tsv&fields=upi,gene,protein,organism,length,sequence&query={q}")
        open(f + ".part", "wb").write(data)
        os.rename(f + ".part", f)
    for l in gzip.open(f, "rt").read().split("\n")[1:]:
        if l:
            seen.add(l.split("\t", 1)[0])
    print(f"{time.strftime('%F %T')} gene {i+1}/{len(genes)} {g}: total distinct {len(seen)}", flush=True)
    if len(seen) >= target:
        break
print("done", len(seen), flush=True)
