"""두 번 측정한 결과의 평균으로 최종 표를 만든다.

- 파일 크기, 최대 메모리, 정확도: results/run1, results/run2 의 summary.json (measure.py 결과)
- 속도: results/speed/run1.json, run2.json 이 있으면 그것을 쓴다 (speed.py 결과).
  없으면 summary.json 안의 속도를 쓴다.

사용법: python scripts/average_runs.py
결과: results/final_table.md, results/final_summary.json
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
PRECISIONS = ["f32", "f16", "q8_0", "q4_k_m"]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


runs = [load(RES / d / "summary.json") for d in ["run1", "run2"]]
speed_files = [RES / "speed" / f"{d}.json" for d in ["run1", "run2"]]
speeds = [load(f) for f in speed_files] if all(f.exists() for f in speed_files) else runs

final = {}
for p in PRECISIONS:
    a, b = runs[0][p], runs[1][p]
    sa, sb = speeds[0][p], speeds[1][p]
    final[p] = {
        "precision": a["precision"],
        "file_mib": a["file_mib"],
        "peak_mem_mib": (a["peak_mem_mib"] + b["peak_mem_mib"]) / 2,
        "pp_tps": (sa["pp_tps"] + sb["pp_tps"]) / 2,
        "tg_tps": (sa["tg_tps"] + sb["tg_tps"]) / 2,
        "pp_runs": [sa["pp_tps"], sb["pp_tps"]],
        "tg_runs": [sa["tg_tps"], sb["tg_tps"]],
        "correct": [a["correct"], b["correct"]],
    }

base = final["f32"]
lines = ["| 정밀도 | 파일 크기 (MiB) | 최대 메모리 (MiB) | prompt 처리 (token/s) | 생성 (token/s) | 생성 속도 (FP32 대비) | 정확도 |",
         "|---|---|---|---|---|---|---|"]
for p in PRECISIONS:
    r = final[p]
    acc = f"{r['correct'][0]}/20" if r["correct"][0] == r["correct"][1] else f"{r['correct'][0]}/20, {r['correct'][1]}/20"
    lines.append(
        f"| {r['precision']} | {r['file_mib']:.1f} | {r['peak_mem_mib']:.1f} | "
        f"{r['pp_tps']:.1f} ({r['pp_runs'][0]:.1f} / {r['pp_runs'][1]:.1f}) | "
        f"{r['tg_tps']:.1f} ({r['tg_runs'][0]:.1f} / {r['tg_runs'][1]:.1f}) | "
        f"{r['tg_tps'] / base['tg_tps']:.2f}배 | {acc} |")
table = "\n".join(lines)
note = "\n\n괄호 안은 1차 / 2차 측정값. 1차는 FP32 → INT4, 2차는 INT4 → FP32 순서로 측정.\n"
(RES / "final_table.md").write_text(table + note, encoding="utf-8")
(RES / "final_summary.json").write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")
print(table + note)
