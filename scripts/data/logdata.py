#!/usr/bin/env python3
"""Build a log-message dataset from a Loghub raw archive.

Object = one log line. Filter string = the message text of the line (header fields such as
timestamp, host, level and component removed; whitespace runs collapsed to one space).
Vector source = the CONTEXT WINDOW of the line: the messages of the W previous and W next
lines of the same log file, joined with " | " (the line itself is not included, so the
string and the vector come from different attributes). IP addresses, host names and URLs
inside messages are plain text: never accessed or resolved.

Subcommands
  messages  --kind bgl|android|ssh|spark|hadoop|hpc|openstack|healthapp|windows --raw RAW --out DIR
      [--max-lines N] (windows: only the first N raw lines of the log, a contiguous segment)
      writes DIR/_work/messages.txt (one message per line, original order; lines whose
      message is empty are dropped) and DIR/_work/file_ids.txt (source file index per
      message; contexts never cross a file boundary).
  sample    --work DIR/_work --out DIR --n N --n-heldout H --seed S --window W [--dedupe]
      seeded permutation of all message indices: the first H are the held-out pool
      (never in the database), the next N the database (so databases built with the same
      seed are nested prefixes). --dedupe (paper Section 5.1: "exact duplicate records are
      removed, while distinct records sharing a string are retained"): before the
      permutation, every line whose (message, context text) pair already occurred earlier
      in the log is dropped -- such records have the same string and, since the vector is
      a deterministic function of the context text, the same vector. --n 0 takes every
      remaining record. Writes in DIR:
        strings.txt, record_ids.txt (message index of each object), context.txt
        heldout_strings.txt, heldout_record_ids.txt, heldout_context.txt
  screen    --work DIR/_work --window W [--json OUT]
      screening statistics of the deduplicated records (same --dedupe rule as sample):
      number of records, and the context same-template ratio: for each record, the fraction of
      its context lines (up to 2W, same file) whose message equals the record's own message after
      every digit run is replaced by "#" (mean, median, and the fraction of records with ratio 1).
Standard library only.
"""
import argparse
import io
import os
import random
import re
import sys
import tarfile
import zipfile

WS = re.compile(r"\s+")


def clean(s):
    return WS.sub(" ", s).strip()


def zip_lines(path):
    z = zipfile.ZipFile(path)
    name = [i.filename for i in z.infolist() if i.filename.endswith(".log")][0]
    with z.open(name) as f:
        for line in io.TextIOWrapper(f, encoding="utf-8", errors="replace"):
            yield 0, line.rstrip("\n")


def zip_lines_all(path):
    # every .log member (sorted by name) is its own file id
    z = zipfile.ZipFile(path)
    names = sorted(i.filename for i in z.infolist() if i.filename.endswith(".log"))
    for fid, name in enumerate(names):
        with z.open(name) as f:
            for line in io.TextIOWrapper(f, encoding="utf-8", errors="replace"):
                yield fid, line.rstrip("\n")


def openstack_lines(path):
    # members *.log; inside a member, lines of different source logs (first field) are separate files
    fids = {}
    with tarfile.open(path, "r:gz") as t:
        for m in sorted((m for m in t if m.isfile() and m.name.endswith(".log")), key=lambda m: m.name):
            f = t.extractfile(m)
            for line in io.TextIOWrapper(f, encoding="utf-8", errors="replace"):
                line = line.rstrip("\n")
                key = (m.name, line.split(" ", 1)[0])
                yield fids.setdefault(key, len(fids)), line


def tar_lines(path, single=False):
    with tarfile.open(path, "r:gz") as t:
        fid = -1
        for m in t:
            if not m.isfile() or not m.name.endswith(".log"):
                continue
            fid += 1
            f = t.extractfile(m)
            for line in io.TextIOWrapper(f, encoding="utf-8", errors="replace"):
                yield (0 if single else fid), line.rstrip("\n")


def msg_bgl(line):
    # "- 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.363779 R02-M1-N0-C:J12-U11 RAS KERNEL INFO msg"
    p = line.split(" ", 9)
    return clean(p[9]) if len(p) == 10 else ""


def msg_android(line):
    # "03-17 16:13:38.811  1702  2395 D WindowManager: message"
    i = line.find(": ", 30)
    return clean(line[i + 2:]) if i >= 0 else ""


def msg_ssh(line):
    # "Dec 10 06:55:46 LabSZ sshd[24200]: message"
    i = line.find("]: ")
    return clean(line[i + 3:]) if i >= 0 else ""


def msg_spark(line):
    # "17/06/09 20:10:40 INFO executor.CoarseGrainedExecutorBackend: message"
    p = line.split(" ", 4)
    if len(p) < 5:
        return ""
    m = p[4]
    i = m.find(": ")
    return clean(m[i + 2:] if i >= 0 else m)


HADOOP_HDR = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+ [A-Z]+ \[[^\]]*\] [^ ]+: ")


def msg_hadoop(line):
    # "2015-10-17 15:37:56,547 INFO [main] org.apache...MRAppMaster: message"; continuation lines
    # (stack traces) have no header and are dropped
    m = HADOOP_HDR.match(line)
    return clean(line[m.end():]) if m else ""


HPC_HDR = re.compile(r"^\d+ .*? \d+(?:\.\d+)? -?\d+ ")


def msg_hpc(line):
    # "LogId Node Component State Time Flag Content", e.g.
    # "460903 resourcemgmtdaeomon node-25 server subsys 1145552216 1 message" (State may contain a
    # space, so the header ends at the first "<unix time> <flag> ")
    m = HPC_HDR.match(line)
    return clean(line[m.end():]) if m else ""


def msg_openstack(line):
    # "nova-compute.log.1... 2017-05-16 15:15:54.960 2931 INFO nova.compute.manager [req-... - - -] message"
    p = line.split(" ", 6)
    if len(p) < 7:
        return ""
    m = p[6]
    if m.startswith("["):  # request context bracket
        i = m.find("] ")
        m = m[i + 2:] if i >= 0 else ""
    return clean(m)


def msg_healthapp(line):
    # "20171223-22:15:29:606|Step_LSC|30002312|message"
    p = line.split("|", 3)
    return clean(p[3]) if len(p) == 4 else ""


WIN_HDR = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d, *[A-Za-z]+ +[A-Za-z]+ +")


def msg_windows(line):
    # "2016-09-28 04:30:30, Info                  CBS    message" (the first line starts with a BOM)
    line = line.lstrip("\ufeff")
    m = WIN_HDR.match(line)
    return clean(line[m.end():]) if m else ""


KINDS = {
    "bgl": (lambda raw: zip_lines(raw), msg_bgl),
    "android": (lambda raw: zip_lines(raw), msg_android),
    "ssh": (lambda raw: tar_lines(raw, single=True), msg_ssh),
    "spark": (lambda raw: tar_lines(raw), msg_spark),
    "hadoop": (lambda raw: zip_lines_all(raw), msg_hadoop),
    "hpc": (lambda raw: zip_lines(raw), msg_hpc),
    "openstack": (lambda raw: openstack_lines(raw), msg_openstack),
    "healthapp": (lambda raw: tar_lines(raw, single=True), msg_healthapp),
    "windows": (lambda raw: tar_lines(raw), msg_windows),
}


def cmd_messages(a):
    lines, parse = KINDS[a.kind]
    work = os.path.join(a.out, "_work")
    os.makedirs(work, exist_ok=True)
    n = dropped = 0
    with open(os.path.join(work, "messages.txt"), "w", encoding="utf-8") as fm, \
            open(os.path.join(work, "file_ids.txt"), "w") as ff:
        for r, (fid, line) in enumerate(lines(a.raw)):
            if a.max_lines and r >= a.max_lines:
                break
            s = parse(line)
            if not s:
                dropped += 1
                continue
            fm.write(s + "\n")
            ff.write(f"{fid}\n")
            n += 1
    print(f"{a.kind}: {n} messages, {dropped} raw lines without a message", file=sys.stderr)


def read_lines(path):
    with open(path, encoding="utf-8", newline="") as f:
        return [l.rstrip("\n") for l in f]


def contexts(msgs, fids, ids, w):
    out = []
    n = len(msgs)
    for i in ids:
        f = fids[i]
        prev = [msgs[j] for j in range(max(0, i - w), i) if fids[j] == f]
        nxt = [msgs[j] for j in range(i + 1, min(n, i + 1 + w)) if fids[j] == f]
        out.append(" | ".join(prev + nxt))
    return out


def cmd_sample(a):
    msgs = read_lines(os.path.join(a.work, "messages.txt"))
    fids = [int(x) for x in read_lines(os.path.join(a.work, "file_ids.txt"))]
    assert len(msgs) == len(fids)
    if a.dedupe:
        seen, keep = set(), []
        ctx = contexts(msgs, fids, range(len(msgs)), a.window)
        for i in range(len(msgs)):
            k = (msgs[i], ctx[i])
            if k not in seen:
                seen.add(k)
                keep.append(i)
        del ctx, seen
        print(f"dedupe: {len(keep)} distinct (message, context) records of {len(msgs)}", file=sys.stderr)
    else:
        keep = list(range(len(msgs)))
    perm = keep
    random.Random(a.seed).shuffle(perm)
    if a.n == 0:
        a.n = len(perm) - a.n_heldout
    if a.n_heldout + a.n > len(perm):
        sys.exit(f"only {len(perm)} messages for {a.n_heldout} held-out + {a.n} database records")
    held, db = perm[:a.n_heldout], perm[a.n_heldout:a.n_heldout + a.n]
    os.makedirs(a.out, exist_ok=True)
    for prefix, ids in (("", db), ("heldout_", held)):
        with open(os.path.join(a.out, f"{prefix}strings.txt"), "w", encoding="utf-8") as f:
            f.writelines(msgs[i] + "\n" for i in ids)
        with open(os.path.join(a.out, f"{prefix}record_ids.txt"), "w") as f:
            f.writelines(f"{i}\n" for i in ids)
        with open(os.path.join(a.out, f"{prefix}context.txt"), "w", encoding="utf-8") as f:
            f.writelines(c + "\n" for c in contexts(msgs, fids, ids, a.window))
    print(f"sample: {len(msgs)} messages -> database {len(db)}, held-out {len(held)} (seed {a.seed}, "
          f"window {a.window}) in {a.out}", file=sys.stderr)


def dedupe_keep(msgs, fids, w):
    seen, keep = set(), []
    ctx = contexts(msgs, fids, range(len(msgs)), w)
    for i in range(len(msgs)):
        k = (msgs[i], ctx[i])
        if k not in seen:
            seen.add(k)
            keep.append(i)
    return keep


DIGITS = re.compile(r"[0-9]+")


def cmd_screen(a):
    import json
    import statistics
    msgs = read_lines(os.path.join(a.work, "messages.txt"))
    fids = [int(x) for x in read_lines(os.path.join(a.work, "file_ids.txt"))]
    keep = dedupe_keep(msgs, fids, a.window)
    tpl = [DIGITS.sub("#", m) for m in msgs]
    n, w = len(msgs), a.window
    ratios = []
    for i in keep:
        f = fids[i]
        js = [j for j in range(max(0, i - w), min(n, i + 1 + w)) if j != i and fids[j] == f]
        ratios.append(sum(tpl[j] == tpl[i] for j in js) / len(js) if js else 0.0)
    out = {"messages": n, "dedup_records": len(keep),
           "distinct_strings": len(set(msgs[i] for i in keep)),
           "distinct_templates": len(set(tpl[i] for i in keep)),
           "ctx_same_template_mean": statistics.fmean(ratios) if ratios else 0.0,
           "ctx_same_template_median": statistics.median(ratios) if ratios else 0.0,
           "ctx_same_template_all": sum(r == 1.0 for r in ratios) / max(1, len(ratios))}
    print(json.dumps(out))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("messages")
    m.add_argument("--kind", required=True, choices=sorted(KINDS))
    m.add_argument("--raw", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--max-lines", type=int, default=0)
    s = sp.add_parser("sample")
    s.add_argument("--work", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--n", type=int, required=True)
    s.add_argument("--n-heldout", type=int, default=2000)
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--window", type=int, default=2)
    s.add_argument("--dedupe", action="store_true")
    c = sp.add_parser("screen")
    c.add_argument("--work", required=True)
    c.add_argument("--window", type=int, default=2)
    c.add_argument("--json", default="")
    a = p.parse_args()
    {"messages": cmd_messages, "sample": cmd_sample, "screen": cmd_screen}[a.cmd](a)


if __name__ == "__main__":
    main()
