"""Per-run and mean ± sd summary of RTAB-Map logs: python3 summarize_runs.py <run folder> <setup> [<setup> ...]
Reads <setup>-runN.log and the matching .cpu (/usr/bin/time "%U %S %e")."""
import re, sys, glob, numpy as np
for v in sys.argv[2:]:
    rows = []
    for f in sorted(glob.glob(f"{sys.argv[1]}/{v}-run*.log"), key=lambda f: int(re.search(r"run(\d+)", f).group(1))):
        t = open(f).read()
        it = np.array([[int(a), int(b), int(c)] for a, b, c in re.findall(r"camera=(\d+)ms, odom\(.*?\)=(\d+)ms, slam=(\d+)ms", t)])
        od, frame = it[:, 1], it.sum(1)  # whole pipeline per frame: camera (load) + odometry + SLAM
        q = np.array([int(x) for x in re.findall(r"quality=(\d+)/", t)])
        u, s, e = map(float, open(f[:-4] + ".cpu").read().split())
        r = dict(ate=100 * float(re.search(r"translational_rmse=\s*([\d.]+)", t).group(1)), rot=float(re.search(r"rotational_rmse=\s*([\d.]+)", t).group(1)),
                 odom=np.median(od), slow=int((od > 100).sum()), lost=int((q[1:] == 0).sum()), loops=len(re.findall(r"rmse=[\d.]+m \*", t)), cores=(u + s) / e,
                 frame=np.median(frame), frame99=np.percentile(frame, 99), over33=int((frame > 33).sum()), total=float(re.search(r"Total time=([\d.]+)s", t).group(1)))
        rows.append(r)
        print("  %-14s %-6s ATE %5.1f cm rot %5.2f  odom med %3d ms  >100ms %4d  lost %4d  loops %2d  cores %.2f  frame med %3d p99 %3d >33ms %4d  total %4.0f s" % (v, re.search(r"run\d+", f).group(), *r.values()))
    m = lambda k: np.array([r[k] for r in rows])
    print("%s n=%d  ATE %.1f ± %.1f cm  rot %.2f ± %.2f  odom %d ms  runs losing tracking %d  cores %.2f  frame med %d p99 %d ms  frames >33ms %.0f  total %.0f s\n" % (v, len(rows), m("ate").mean(), m("ate").std(ddof=1), m("rot").mean(), m("rot").std(ddof=1), np.median(m("odom")), (m("lost") > 0).sum(), m("cores").mean(), np.median(m("frame")), np.median(m("frame99")), np.median(m("over33")), np.median(m("total"))))
