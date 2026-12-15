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

# 정밀도별 가중치 1개당 평균 비트 수 (llama-quantize 로그의 BPW)
BPW = {"f32": 32.0, "f16": 16.0, "q8_0": 8.5, "q4_k_m": 6.35}


def same_as_fp32(p):
    """FP32와 글자까지 같은 답을 낸 문항 수 (1차 측정의 답 기준)"""
    ref = load(RES / "run1" / "answers_f32.json")
    ans = load(RES / "run1" / f"answers_{p}.json")
    return sum(a["model_answer"] == r["model_answer"] for a, r in zip(ans, ref)), len(ref)


def machine():
    """측정한 컴퓨터의 CPU 이름과 RAM 용량 (Windows)"""
    import subprocess
    ps = ("(Get-CimInstance Win32_Processor | Select-Object -First 1).Name;"
          "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB)")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                             capture_output=True, text=True, timeout=30).stdout.split("\n")
        return out[0].strip(), out[1].strip()
    except Exception:
        return "(확인 실패)", "?"


cpu, ram = machine()
# 과제 안내문의 측정 표 템플릿과 같은 열
lines = [f"CPU : {cpu}　　RAM : {ram} GB", "",
         "| 모델 | 정밀도 | 파일 크기 (MB) | 최대 메모리 (MB) | 속도 (token/s) | 정확도 또는 품질 | 비고 |",
         "|---|---|---|---|---|---|---|"]
for p in PRECISIONS:
    r = final[p]
    acc = f"{r['correct'][0]}/20" if r["correct"][0] == r["correct"][1] else f"{r['correct'][0]}/20, {r['correct'][1]}/20"
    same, n = same_as_fp32(p)
    lines.append(
        f"| Qwen2.5-0.5B-Instruct | {r['precision']} | {r['file_mib']:.1f} | {r['peak_mem_mib']:.1f} | "
        f"생성 {r['tg_tps']:.1f} / prompt {r['pp_tps']:.1f} | "
        f"정답 {acc}, FP32와 같은 답 {same}/{n} | "
        f"{BPW[p]} BPW, 생성 속도 FP32의 {r['tg_tps'] / base['tg_tps']:.2f}배 |")
lines += ["", "### 속도 자세히 (괄호 안은 1차 / 2차 측정값)", "",
          "| 정밀도 | prompt 처리 (token/s) | 생성 (token/s) |", "|---|---|---|"]
for p in PRECISIONS:
    r = final[p]
    lines.append(f"| {r['precision']} | {r['pp_tps']:.1f} ({r['pp_runs'][0]:.1f} / {r['pp_runs'][1]:.1f}) | "
                 f"{r['tg_tps']:.1f} ({r['tg_runs'][0]:.1f} / {r['tg_runs'][1]:.1f}) |")
table = "\n".join(lines)
note = ("\n\nMB는 MiB(2^20 바이트) 기준. 속도는 2번 측정한 평균 "
        "(1차는 FP32 → INT4, 2차는 INT4 → FP32 순서). 스레드 4, 컨텍스트 2048.\n"
        "정확도: 직접 만든 20문항(eval/questions.json)의 정답 수. "
        "\"FP32와 같은 답\"은 FP32와 글자까지 똑같은 답을 낸 문항 수.\n")
(RES / "final_table.md").write_text(table + note, encoding="utf-8")
(RES / "final_summary.json").write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")
print(table + note)
