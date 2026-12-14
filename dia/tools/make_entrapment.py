"""Write a FASTA with a random fraction of the proteins of a FASTA plus,
for each, an entrapment protein (accession prefixed ENTRAP_): its residues
shuffled within each tryptic segment, cleavage residues K/R kept in place,
so that the entrapment peptides match the targets in length and mass
distribution but are not in the sample.
usage: make_entrapment.py <in.fasta> <fraction> <seed> <out.fasta>"""
import sys, random, re
fin, frac, seed, fout = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
rng = random.Random(seed)
prots, head, seq = [], None, []
for line in open(fin):
    line = line.rstrip()
    if line.startswith(">"):
        if head: prots.append((head, "".join(seq)))
        head, seq = line[1:], []
    else:
        seq.append(line)
if head: prots.append((head, "".join(seq)))
keep = [p for p in prots if rng.random() < frac]
def shuffle(s):
    out = []
    for seg in re.findall(r"[^KR]*[KR]?", s):
        if not seg: continue
        body, end = (seg[:-1], seg[-1]) if seg[-1] in "KR" else (seg, "")
        b = list(body); rng.shuffle(b); out.append("".join(b) + end)
    return "".join(out)
with open(fout, "w") as f:
    for h, s in keep:
        f.write(f">{h}\n{s}\n")
    for h, s in keep:
        acc = h.split()[0]
        f.write(f">ENTRAP_{acc} entrapment\n{s[0] + shuffle(s[1:])}\n")
print(len(keep), "proteins kept of", len(prots))
