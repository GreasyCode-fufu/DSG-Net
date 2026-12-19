#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
quota="$1"
shift
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
py=/home/login/miniconda3/envs/sunfuxiang/bin/python
folder=audit/round4/final
mkdir -p "$folder"
"$py" dsg_round3_jobs.py --registry runs/round4/jobs.json stop "$quota" "$folder/stop.json" "$@"
"$py" - "$folder/stop.json" <<'PYWAIT'
import json
from pathlib import Path
import sys
import time
from dsg_round3_jobs import own
record = json.loads(Path(sys.argv[1]).read_text())
leave = set(record["retained_for_verification"])
jobs = [job for job in record["registered"] if job["pid"] in leave]
for _ in range(45):
    if not any(own(job) for job in jobs):
        break
    time.sleep(1)
PYWAIT
"$py" dsg_round3_jobs.py --registry runs/round4/jobs.json status > "$folder/remaining_jobs.json"
"$py" audit_dsg_round4.py "$folder"
"$py" summarize_dsg_round4_training.py "$folder/training"
"$py" dsg_round4_orient_audit.py "$folder/orientation_diagnostics.json"
"$py" - <<'PY'
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

folder = Path("audit/round4/final")
stop = json.loads((folder/"stop.json").read_text())
left = json.loads((folder/"remaining_jobs.json").read_text())
assert not left and not stop["still_alive"]
score = json.loads((folder/"selection.json").read_text())
p = Path("docs/DSG_TUNING_ROUND4_SELECTION.md")
current = p.read_text()
sentinel = "\n## 本轮收尾\n"
if sentinel in current:
    current = current.split(sentinel,1)[0]
when = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M")
used = stop["five_hour_window"]["usedPercent"]
trigger = "按用户通知收尾" if stop["reason"] == "user_requested" else "按额度收尾"
best = score["top"]
details = f"""
## 本轮收尾

{when}，{trigger}。5 小时窗口显示已用 **{used}%**。停止本轮实验进程并核对完成记录。除第三轮参照外，本轮共有 **{score['complete_new']}** 个完整三种子配置，另有 **{score['partial']}** 个配置只留下部分种子、部分划分或排队记录。结果排名按 Macro-F1、Macro-AUROC 与平均前向次数依次比较。

完整比较排名首位为 **{best['family']}/{best['recipe']}**。原图结构对照、部分结果和停止记录可在对应文件核对。[配置排名](../audit/round4/final/ranking.csv) · [纯训练对照](../audit/round4/final/training/models.csv) · [部分结果](../audit/round4/final/partial.json) · [额度与进程记录](../audit/round4/final/stop.json)
"""
p.write_text(current.rstrip()+"\n"+details)
PY
git add audit/round4/final docs/DSG_TUNING_ROUND4_SELECTION.md
git -c core.whitespace=cr-at-eol diff --cached --check
git commit -qm 'Finalize the DSG optimization round at the recorded account limit'
git status --short --branch
git log -1 --oneline
