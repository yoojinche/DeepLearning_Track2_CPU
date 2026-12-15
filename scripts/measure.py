"""정밀도별 모델 측정 스크립트 (딥러닝개론 과제 트랙 2, 2-2)

정밀도마다 같은 조건으로 다음을 측정한다.
  1) 모델 파일 크기 (MiB)
  2) 속도: llama-bench로 prompt 처리(pp)와 생성(tg) token/s, 3회 평균
  3) 최대 메모리: llama-completion 실행 중 프로세스의 최대 메모리(peak working set, MiB)
  4) 정확도: eval/questions.json의 20문항을 llama-server로 묻고 정답 키워드가 들어 있는지 채점

사용법 (프로젝트 폴더에서):
  python scripts/measure.py                 # 4개 정밀도 전부
  python scripts/measure.py f32 q8_0        # 일부만
"""
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "tools" / "llama-bin"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

# ---- 모든 정밀도에 똑같이 쓰는 측정 조건 ----
THREADS = int(os.environ.get("THREADS", "4"))  # CPU 물리 코어 수. 다른 컴퓨터에서는 $env:THREADS로 바꾼다
CTX = 2048             # 컨텍스트 길이 (KV cache 크기를 정함)
BENCH_PROMPT = 128     # llama-bench prompt 길이
BENCH_GEN = 64         # llama-bench 생성 길이
BENCH_REPS = 3         # 반복 횟수
MEM_GEN = 128          # 메모리 측정 때 생성할 토큰 수
ANSWER_MAX_TOKENS = 64 # 20문항 답변 최대 길이
PORT = 8089
SYSTEM_PROMPT = "You are a helpful assistant. Answer briefly with just the answer."

PRECISIONS = ["f32", "f16", "q8_0", "q4_k_m"]
LABEL = {"f32": "FP32", "f16": "FP16", "q8_0": "INT8 (Q8_0)", "q4_k_m": "INT4 (Q4_K_M)"}


def model_path(p):
    return MODELS / f"qwen0.5b-{p}.gguf"


def measure_speed(p):
    cmd = [str(BIN / "llama-bench.exe"), "-m", str(model_path(p)), "-t", str(THREADS),
           "-p", str(BENCH_PROMPT), "-n", str(BENCH_GEN), "-r", str(BENCH_REPS), "-o", "json"]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    data = json.loads(out[out.index("["):])
    pp = next(d for d in data if d["n_prompt"] > 0 and d["n_gen"] == 0)
    tg = next(d for d in data if d["n_gen"] > 0 and d["n_prompt"] == 0)
    return {"pp_tps": pp["avg_ts"], "pp_std": pp["stddev_ts"],
            "tg_tps": tg["avg_ts"], "tg_std": tg["stddev_ts"]}


def run_and_track_peak(cmd):
    """명령을 실행하면서 그 프로세스의 최대 메모리(MiB)를 기록한다."""
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ps = psutil.Process(proc.pid)
    peak = 0
    while proc.poll() is None:
        try:
            mi = ps.memory_info()
            peak = max(peak, getattr(mi, "peak_wset", mi.rss))
        except psutil.Error:
            break
        time.sleep(0.05)
    return peak / 2**20


def measure_memory(p, ctx=CTX):
    cmd = [str(BIN / "llama-completion.exe"), "-m", str(model_path(p)), "-t", str(THREADS),
           "-c", str(ctx), "-n", str(MEM_GEN), "--temp", "0", "-no-cnv", "--ignore-eos",
           "-p", "Write a short story about a robot learning to paint."]
    return run_and_track_peak(cmd)


def chat(question):
    body = json.dumps({
        "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": question}],
        "temperature": 0, "max_tokens": ANSWER_MAX_TOKENS, "seed": 0,
    }).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", body,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)["choices"][0]["message"]["content"].strip()


def is_correct(answer, keys):
    a = answer.lower()
    for k in keys:
        k = k.lower()
        if k.isdigit():  # 숫자는 앞뒤가 다른 숫자가 아닐 때만 정답 (예: '12'가 '120'에 걸리지 않게)
            if re.search(rf"(?<!\d){k}(?!\d)", a):
                return True
        elif k in a:
            return True
    return False


def measure_accuracy(p):
    questions = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
    server = subprocess.Popen(
        [str(BIN / "llama-server.exe"), "-m", str(model_path(p)), "-t", str(THREADS),
         "-c", str(CTX), "--port", str(PORT), "--host", "127.0.0.1"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(240):  # 모델 로딩 대기 (최대 2분)
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            time.sleep(0.5)
        rows = []
        for q in questions:
            ans = chat(q["q"])
            rows.append({**q, "model_answer": ans, "correct": is_correct(ans, q["answers"])})
        return rows
    finally:
        server.terminate()
        server.wait()


def main():
    targets = sys.argv[1:] or PRECISIONS
    RESULTS.mkdir(exist_ok=True)
    summary_path = RESULTS / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    for p in targets:
        print(f"\n===== {LABEL[p]} =====", flush=True)
        r = {"precision": LABEL[p], "file_mib": model_path(p).stat().st_size / 2**20}
        print(f"파일 크기: {r['file_mib']:.1f} MiB", flush=True)

        r.update(measure_speed(p))
        print(f"속도: prompt {r['pp_tps']:.1f} t/s, 생성 {r['tg_tps']:.1f} t/s", flush=True)

        r["peak_mem_mib"] = measure_memory(p)
        print(f"최대 메모리: {r['peak_mem_mib']:.1f} MiB", flush=True)

        rows = measure_accuracy(p)
        r["correct"] = sum(x["correct"] for x in rows)
        (RESULTS / f"answers_{p}.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"정확도: {r['correct']}/20", flush=True)

        summary[p] = r
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # 보고서에 붙일 표
    lines = ["| 정밀도 | 파일 크기 (MiB) | 최대 메모리 (MiB) | prompt 처리 (token/s) | 생성 (token/s) | 정확도 (20문항) |",
             "|---|---|---|---|---|---|"]
    for p in PRECISIONS:
        if p in summary:
            r = summary[p]
            lines.append(f"| {r['precision']} | {r['file_mib']:.1f} | {r['peak_mem_mib']:.1f} | "
                         f"{r['pp_tps']:.1f} ± {r['pp_std']:.1f} | {r['tg_tps']:.1f} ± {r['tg_std']:.1f} | "
                         f"{r['correct']}/20 |")
    table = "\n".join(lines)
    (RESULTS / "table.md").write_text(table + "\n", encoding="utf-8")
    print("\n" + table)


if __name__ == "__main__":
    main()
