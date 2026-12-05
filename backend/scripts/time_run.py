"""Bir kişinin klasörüyle pipeline'ı çalıştırıp adım sürelerini yazdırır.

Kullanım (backend/ içinden):
    python -m scripts.time_run ../data/kisi1                    # tam akış
    python -m scripts.time_run ../data/kisi1 --job kisi1        # outputs/kisi1/ altına
    python -m scripts.time_run ../data/kisi1 --job kisi1 --from texture   # önceki adımlar önbellekten
"""
import argparse
import json
import time
from pathlib import Path

from app import config, pipeline

NAMES = config.REQUIRED_PHOTOS + config.OPTIONAL_INPUTS


def collect_inputs(folder: Path) -> dict[str, Path]:
    found = {}
    for f in sorted(folder.iterdir()):
        if f.stem in NAMES:
            found[f.stem] = f
    missing = [n for n in config.REQUIRED_PHOTOS if n not in found]
    if missing:
        raise SystemExit(f"Eksik fotoğraf: {missing} (beklenen adlar: CONTRACT §4)")
    return found


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--job", default=None)
    ap.add_argument("--from", dest="start_from", choices=pipeline.STEPS, default=None)
    args = ap.parse_args()

    inputs = collect_inputs(args.folder)
    t = time.perf_counter()
    pipeline.warmup()
    print(f"warmup: {time.perf_counter() - t:.2f} sn (sayaca dahil değil)")
    job_dir = config.OUTPUTS / (args.job or args.folder.name)
    res = pipeline.run(job_dir, inputs, start_from=args.start_from)
    print(json.dumps(res.to_json(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
