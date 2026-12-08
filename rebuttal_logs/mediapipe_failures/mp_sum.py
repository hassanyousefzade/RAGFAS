"""Summarise mp_miss.py output: frames and videos lost to MediaPipe, per dataset and label."""
import csv, sys
from collections import defaultdict

rows = list(csv.DictReader(open(sys.argv[1])))
agg = defaultdict(lambda: [0, 0, 0, 0, 0, 0])   # videos, sampled, fail_align, fail_crop, videos_with_miss, videos_all_missed
for r in rows:
    n, f1, f2 = int(r['sampled']), int(r['fail_align']), int(r['fail_crop'])
    for key in ((r['dataset'], r['label']), (r['dataset'], 'all'), ('ALL', r['label']), ('ALL', 'all')):
        a = agg[key]
        a[0] += 1; a[1] += n; a[2] += f1; a[3] += f2
        a[4] += (f1 + f2) > 0; a[5] += n > 0 and (f1 + f2) == n
print(f'{"set":<6}{"label":<7}{"videos":>7}{"frames":>9}{"missed":>8}{"miss%":>8}'
      f'{"(align":>8}{"crop)":>7}{"vid w/ miss":>12}{"vid all missed":>15}')
order = {'O': 0, 'C': 1, 'M': 2, 'I': 3, 'ALL': 4}
for (d, l), a in sorted(agg.items(), key=lambda kv: (order[kv[0][0]], kv[0][1])):
    m = a[2] + a[3]
    print(f'{d:<6}{l:<7}{a[0]:>7}{a[1]:>9}{m:>8}{100 * m / max(a[1], 1):>7.2f}%'
          f'{a[2]:>8}{a[3]:>7}{a[4]:>12}{a[5]:>15}')
