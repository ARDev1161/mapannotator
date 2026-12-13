from run import run,outputs
import json
for c in [('ipa','lab_d_scan_furnitures'),('ipa','office_g_furnitures')]+[(str(outputs/'large'),f'apartment-{k}x') for k in (1,10,20)]:
    results=[]
    for order in [('stock','frontier'),('frontier','stock'),('stock','frontier')]:
        pairs={b:run(c,b) for b in order}
        assert pairs['stock']['hashes']==pairs['frontier']['hashes'],c
        results.append(pairs)
    print(json.dumps(dict(case=c,results=results)),flush=True)
