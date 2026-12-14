"""Write a FASTA with the real (non-ENTRAP_) proteins of a FASTA plus
proteins of a foreign species (accessions prefixed ENTRAP_), sampled at
random until their total length matches the real proteins' total length.
usage: make_foreign_entrapment.py <real.fasta> <foreign.fasta[.gz]> <seed> <out.fasta>"""
import sys, gzip, random
def read(path):
    op = gzip.open if path.endswith(".gz") else open
    prots, head, seq = [], None, []
    for line in op(path, "rt"):
        line = line.rstrip()
        if line.startswith(">"):
            if head: prots.append((head, "".join(seq)))
            head, seq = line[1:], []
        else:
            seq.append(line)
    if head: prots.append((head, "".join(seq)))
    return prots
real = [p for p in read(sys.argv[1]) if not p[0].startswith("ENTRAP_")]
foreign = read(sys.argv[2])
random.Random(int(sys.argv[3])).shuffle(foreign)
target = sum(len(s) for _, s in real)
out, total = [], 0
for h, s in foreign:
    if total >= target: break
    out.append((h, s)); total += len(s)
with open(sys.argv[4], "w") as f:
    for h, s in real: f.write(f">{h}\n{s}\n")
    for h, s in out: f.write(f">ENTRAP_{h.split()[0]} foreign entrapment\n{s}\n")
print(f"{len(real)} real proteins ({target} residues), {len(out)} foreign ({total} residues)")
