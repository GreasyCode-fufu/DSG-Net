"""Archive one complete DSG recipe with paired split checks and file hashes."""
import argparse
import csv
import json
from pathlib import Path
import shutil
from statistics import mean

from audit_dsg_round3 import load_prediction, verify
from consensus_manifest import sha256_file
from dsg_round2_fusion import METRICS
from dsg_round2_views import SEEDS

SPLITS = ("val","test")
INCUMBENT = Path("audit/round3/selected/live")
FILES = ("predictions.csv","provenance.json","results.json")


def read_csv(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def compare(cached, checked):
    left, right = read_csv(cached/"predictions.csv"), read_csv(checked/"predictions.csv")
    if len(left) != len(right):
        raise ValueError("The cached and live outputs have different row counts")
    maximum = 0.
    for a,b in zip(left,right,strict=True):
        if any(a[k]!=b[k] for k in ("image_path","true_label","pred_label")):
            raise ValueError("Cached and live outputs disagree on the deterministic class decision")
        maximum = max(maximum, *(abs(float(a[k])-float(b[k])) for k in a if k.startswith("prob_")))
    return maximum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--live", type=Path)
    args = parser.parse_args()
    truth = {s:load_prediction(INCUMBENT / "seed42" / s / "predictions.csv",s) for s in SPLITS}
    stored = []
    for seed in SEEDS:
        for split in SPLITS:
            piece = Path(f"seed{seed}") / split
            cached = args.case / piece
            current = (args.live or args.case) / piece
            reference = verify(cached,seed,split,truth[split])
            actual = verify(current,seed,split,truth[split])
            if reference["checkpoint_sha256"] != actual["checkpoint_sha256"]:
                raise ValueError("Verification used different weights")
            relative = "live" if args.live else "evaluated"
            data = dict(metrics=actual, cached_metrics=reference,
                        agreement_probability_error=compare(cached,current) if args.live else None,
                        destination=str(Path(relative) / piece))
            stored.append((data,current,cached))
    args.output.mkdir(parents=True,exist_ok=False)
    for data,source,cached in stored:
        out = args.output / data["destination"]
        out.mkdir(parents=True,exist_ok=False)
        for name in FILES:
            shutil.copy2(source / name,out / name)
        data["archived_sha256"] = {name:sha256_file(out / name) for name in FILES}
        if data["metrics"]["split"] == "val":
            p = args.output / "fit" / f"seed{data['metrics']['seed']}" / "val"
            p.mkdir(parents=True)
            shutil.copy2(cached / "provenance.json",p / "provenance.json")
    rows = [data for data,_,_ in stored]
    tests = [r["metrics"] for r in rows if r["metrics"]["split"] == "test"]
    summary = dict(cached=str(args.case), live_from_images=str(args.live) if args.live else None,
                   mean_test={m:mean(r[m] for r in tests) for m in (*METRICS,"views")},
                   sheets=rows)
    (args.output / "result_manifest.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary["mean_test"])


if __name__ == "__main__":
    main()
