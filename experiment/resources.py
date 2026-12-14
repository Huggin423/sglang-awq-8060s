"""One-second DRM busy and Linux task-group counters during the diagnostic replay."""
from pathlib import Path
import csv
import sys
import time

cpu=Path('raw/cpu')
pids=[int(r.split()[0]) for r in (cpu/'host-processes.txt').read_text().splitlines()[1:]]
gpu=next(Path('/sys/class/drm').glob('card[0-9]*/device/gpu_busy_percent'))
with (cpu/'samples.csv').open('x',buffering=1) as f:
    w=csv.writer(f)
    w.writerow(['time','pid','comm','utime_ticks','stime_ticks','threads','voluntary_ctx','involuntary_ctx','gpu_busy_percent'])
    while not Path('raw/diag.summary.json').exists():
        now=time.time()
        busy=int(gpu.read_text())
        for pid in pids:
            try:
                d=Path('/proc')/str(pid)
                fields=(d/'stat').read_text().rsplit(')',1)[1].split()
                switches=[0,0]
                for t in (d/'task').glob('*/status'):
                    try:
                        for line in t.read_text().splitlines():
                            if line.startswith('voluntary_ctxt_switches:'):switches[0]+=int(line.split()[1])
                            if line.startswith('nonvoluntary_ctxt_switches:'):switches[1]+=int(line.split()[1])
                    except FileNotFoundError:
                        continue
                w.writerow([now,pid,(d/'comm').read_text().strip(),fields[11],fields[12],fields[17],*switches,busy])
            except FileNotFoundError:
                continue
        time.sleep(max(0,1-(time.time()-now)))
