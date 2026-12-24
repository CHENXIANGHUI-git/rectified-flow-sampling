"""Check archived metrics with the Python standard library."""
from pathlib import Path
import csv, statistics, sys, math
root = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'results'
def read(name):
    with (root/name).open(encoding='utf8') as f:
        return list(csv.DictReader(f))
raw, summary, times = map(read,['paired.csv','summary.csv','timing.csv'])
def key(x):
    return x['method'], int(x['nfe'])
main = {(m,b) for m in ['Euler','Midpoint','Heun','Middle'] for b in [4,8,12,16,24,32]}
assert len(raw)==2430 and len(times)==120 and len(summary)==27
assert set(map(key,summary)) == main | {('Early',16),('Late',16),('Euler',64)}
for row in summary:
    samples=[x for x in raw if key(x)==key(row)]
    assert {(int(x['prompt_id']),int(x['seed'])) for x in samples}=={(i,s) for i in range(30) for s in [42,123,2026]}
    for k in ['text','ref']:
        vals=[float(x[k]) for x in samples]
        assert abs(statistics.mean(vals)-float(row[k+'_mean']))<1e-7
        assert abs(statistics.stdev(vals)-float(row[k+'_sd']))<1e-7
    if key(row) in main:
        t=[x for x in times if key(x)==key(row)]
        assert {int(x['repeat']) for x in t}==set(range(5))
        ms=[1000*float(x['seconds']) for x in t]
        assert all(math.isfinite(x) and x>0 for x in ms)
        print(*key(row),row['text_mean'],row['ref_mean'],round(statistics.median(ms)),'ms')
print('OK: 27 configurations, 2430 images, 120 timings')
