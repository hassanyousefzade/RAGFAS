import glob,csv
for d in sorted(glob.glob("*/")):
    fs=sorted(glob.glob(d+"logs/metrics_custom_*.csv"))
    if not fs: print(d,"no csv"); continue
    rows=list(csv.DictReader(open(fs[-1])))
    if not rows: print(d,"empty"); continue
    g=lambda r,k: float(r[k])*100
    last=rows[-1]; best=max(rows,key=lambda r: float(r['test_person_auc']))
    bh=min(rows,key=lambda r: float(r['test_person_hter']))
    t=rows[-10:]
    print("%-18s ep=%3d | LAST vid %5.2f/%5.2f frm %5.2f/%5.2f | BEST-AUC ep%s vid %5.2f/%5.2f frm %5.2f/%5.2f | minHTER ep%s %5.2f | last10 vid %5.2f/%5.2f" % (
      d[:-1], len(rows), g(last,'test_person_hter'), g(last,'test_person_auc'), g(last,'test_frame_hter'), g(last,'test_frame_auc'),
      best['epoch'], g(best,'test_person_hter'), g(best,'test_person_auc'), g(best,'test_frame_hter'), g(best,'test_frame_auc'),
      bh['epoch'], g(bh,'test_person_hter'),
      sum(g(r,'test_person_hter') for r in t)/len(t), sum(g(r,'test_person_auc') for r in t)/len(t)))
    print("   vid HTER every 10 ep:", " ".join("%.1f"%g(r,'test_person_hter') for r in rows[9::10]))
