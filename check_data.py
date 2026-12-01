"""Quick health check: how much data has the logger saved? Run: python check_data.py"""
import gzip, json
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
for day in sorted(p for p in DATA.iterdir() if p.is_dir() and p.name[:2] == "20"):
    stats = {}
    for f in sorted(day.glob("*.jsonl.gz")):
        kind = f.name.split(".")[0].split("_")[0]
        n, last = stats.get(kind, (0, ""))
        try:
            with gzip.open(f, "rt", encoding="utf-8") as fh:
                for line in fh:
                    n += 1
                    t = json.loads(line)["logged_at"][11:19]
                    last = max(last, t)
        except (EOFError, OSError, ValueError):
            pass
        stats[kind] = (n, last)
    parts = [f"{k}: {n} (last {t or '-'})" for k, (n, t) in sorted(stats.items())]
    print(day.name, " | ".join(parts))
