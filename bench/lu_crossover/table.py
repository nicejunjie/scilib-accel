import re,glob,sys,collections
prec=sys.argv[1]
for P in (1,4,28):
    d=collections.defaultdict(list)
    for f in glob.glob(f'cross.{prec}.P{P}/*.*'):
        for l in open(f):
            m=re.match(r'\w\s+(\w+)\s+n=\s*(\d+)\s+([\d.]+) ms',l)
            if m: d[(m[1],int(m[2]))].append(float(m[3]))
    ns=sorted({k[1] for k in d})
    print(f"\n{prec}getrf, {P} process(es) x {72//P} threads (mean ms per call over processes)")
    print(f"{'n':>6}{'CPU':>10}{'hybrid':>10}{'cuSolver':>10}  fastest")
    for n in ns:
        r={p:sum(d[(p,n)])/len(d[(p,n)]) for p in ('cpu','hybrid','cusolver') if d[(p,n)]}
        b=min(r,key=r.get)
        print(f"{n:>6}"+"".join(f"{r.get(p,float('nan')):10.3f}" for p in ('cpu','hybrid','cusolver'))+f"  {b}")
