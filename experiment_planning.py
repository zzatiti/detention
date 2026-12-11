import multiprocessing as mp, statistics as st, math, sys, csv
import experiment_ai as E, gamegl
def job(a): return E.run_episode(*a)
if __name__=="__main__":
    gamegl.warmup()
    N=int(sys.argv[1]); brains=sys.argv[2].split(",")
    jobs=[(b,s,None,1,"walk",0.85) for b in brains for s in range(1,N+1)]
    with mp.Pool(2) as p: rows=p.map(job,jobs,chunksize=1)
    base={r["seed"]:r["time"] for r in rows if r["brain"]==brains[0]}
    for b in brains:
        rs=[r for r in rows if r["brain"]==b]
        t=[r["time"] for r in rs]; d=[r["time"]-base[r["seed"]] for r in rs]
        print("%-10s caught %2d esc %2d  time %.1f±%.1f  paired-vs-%s %+.1f±%.1f  seen %.2f belief@player %.3f"%(b,sum(r["status"]=="caught" for r in rs),sum(r["status"]=="escaped" for r in rs),
          st.mean(t),1.96*st.stdev(t)/math.sqrt(len(t)),brains[0],st.mean(d),(1.96*st.stdev(d)/math.sqrt(len(d)) if b!=brains[0] else 0),st.mean(r["seen_frac"] for r in rs),st.mean(r["belief_at_player"] for r in rs)),flush=True)
    w=csv.DictWriter(open("results_ai/planning_comparison.csv","w",newline=""),fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
