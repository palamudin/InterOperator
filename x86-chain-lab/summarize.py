"""Compare the timings of the x86 chain lab. Python 3.8+, standard library."""
from collections import defaultdict
from statistics import median
import csv
import sys

def read(paths):
    by_key = defaultdict(dict)
    for n,path in enumerate(paths):
        with open(path, newline="") as stream:
            for row in csv.DictReader(stream):
                key = (row['workset'],row['variant'])
                trial = (n,int(row['round']))
                if trial in by_key[key]:
                    raise ValueError("duplicate trial in " + path)
                ns = int(row['elapsed_ns'])/(int(row['rows'])*int(row['repeats']))
                if abs(ns-float(row['ns_per_row']))>1e-5 or ns<=0:
                    raise ValueError("timing mismatch in " + path)
                by_key[key][trial] = ns
    if any(len(v)!=21*len(paths) for v in by_key.values()):
        raise ValueError("incomplete runs")
    return by_key

def name(key):
    size,v=key
    return size+" "+v

def report(paths):
    data=read(paths)
    tune=('stream','q4s1') in data
    sizes=['stream'] if tune else ['small','stream']
    variants=(['q4','q4d256','q4d512','q4p','q4d1088','q4d2048','q4d4096','q4d8192',
               'q4s1','q4s2','q4s4','q4s8'] if tune else ['fp1','fp4','q1','q4','q1p','q4p'])
    if set(data)!={(s,v) for s in sizes for v in variants}:
        raise ValueError("unexpected combination of files. Run each experiment separately.")
    print("Median ns per 1,024-weight row. Lower is faster.")
    print("Runs in order:", ", ".join(paths))
    print(f"{'variant':18s}",*(f"{'run '+str(i+1):>9s}" for i in range(len(paths))),"   pooled")
    for size in sizes:
        for v in variants:
            key=(size,v)
            per=[median(t for (j,r),t in data[key].items() if j==i) for i in range(len(paths))]
            print(f"{name(key):18s}",*(f"{t:9.2f}" for t in per),f"{median(data[key].values()):9.2f}")
    print()
    print("Ratio of pooled median times (baseline / candidate), then paired wins.")
    pairs=([('q4',v) for v in variants[1:]] if tune else
           [('fp1','fp4'),('q1','q4'),('q1p','q4p'),('q4','q4p'),('q1','q1p')])
    for size in sizes:
        for src,dst in pairs:
            a,b=data[(size,src)],data[(size,dst)]
            ratio=median(a.values())/median(b.values())
            wins=sum(a[k]>b[k] for k in a)
            print(f"{size:7s} {src:4s} -> {dst:9s} {ratio:6.3f}x  {wins:2d}/{len(a)}")
if __name__=="__main__":
    if len(sys.argv)<2:
        sys.exit("Provide CSV paths for either the primary test or the prefetch sweep.")
    report(sys.argv[1:])
