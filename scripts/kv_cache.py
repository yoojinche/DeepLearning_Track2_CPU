"""KV cache 실험 (딥러닝개론 과제 트랙 2, 2-3)

실험 A: 컨텍스트 길이(-c)를 바꿔 가며
        (1) 공식으로 계산한 KV cache 크기
        (2) llama.cpp가 로그로 알려 주는 KV cache 크기
        (3) 실제 프로세스 최대 메모리
        를 비교한다. KV cache 자료형을 f16 / q8_0 로 바꾼 경우도 잰다.
실험 B: 앞에 쌓인 토큰 수(depth)를 바꿔 가며 생성 속도를 잰다.
        토큰이 쌓일수록 attention이 읽어야 할 KV가 늘어 생성이 느려지는지 확인.

공식 (config.json 값):
  KV bytes = 2(K,V) x n_layers x n_kv_heads x head_dim x n_tokens x bytes_per_elem
           = 2 x 24 x 2 x 64 x n_tokens x 2(f16)  = 12,288 bytes/token = 12 KiB/token

사용법: python scripts/kv_cache.py
"""
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "tools" / "llama-bin"
RESULTS = ROOT / "results"
MODEL = ROOT / "models" / "qwen0.5b-q4_k_m.gguf"  # 가중치가 작은 INT4로 KV 비중을 잘 보이게
THREADS = int(os.environ.get("THREADS", "4"))  # CPU 물리 코어 수. 다른 컴퓨터에서는 $env:THREADS로 바꾼다

cfg = json.loads((ROOT / "models" / "qwen2.5-0.5b-hf" / "config.json").read_text())
N_LAYERS = cfg["num_hidden_layers"]
N_KV_HEADS = cfg["num_key_value_heads"]
HEAD_DIM = cfg["hidden_size"] // cfg["num_attention_heads"]
N_HEADS = cfg["num_attention_heads"]
BYTES = {"f16": 2.0, "q8_0": 34 / 32}  # q8_0: 32개마다 1바이트x32 + f16 scale 2바이트

CTX_LIST = [512, 2048, 8192, 32768]
DEPTHS = [0, 512, 2048, 8192]
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def formula_mib(n_tokens, kv_type="f16", n_kv_heads=N_KV_HEADS):
    return 2 * N_LAYERS * n_kv_heads * HEAD_DIM * n_tokens * BYTES[kv_type] / 2**20


def run_ctx(ctx, kv_type):
    log = Path(tempfile.mktemp(suffix=".log"))
    cmd = [str(BIN / "llama-completion.exe"), "-m", str(MODEL), "-t", str(THREADS),
           "-c", str(ctx), "-n", "16", "--temp", "0", "-no-cnv", "-v",
           "-ctk", kv_type, "-ctv", kv_type, "-p", "Hello"]
    with open(log, "w", encoding="utf-8", errors="ignore") as f:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=f)
        ps = psutil.Process(proc.pid)
        peak = 0
        while proc.poll() is None:
            try:
                mi = ps.memory_info()
                peak = max(peak, getattr(mi, "peak_wset", mi.rss))
            except psutil.Error:
                break
            time.sleep(0.02)
    text = ANSI.sub("", log.read_text(encoding="utf-8", errors="ignore"))
    log.unlink(missing_ok=True)
    kv = re.findall(r"llama_kv_cache: size =\s*([\d.]+) MiB", text)
    comp = re.findall(r"CPU compute buffer size =\s*([\d.]+) MiB", text)
    return {"ctx": ctx, "kv_type": kv_type,
            "kv_formula_mib": formula_mib(ctx, kv_type),
            "kv_log_mib": float(kv[-1]) if kv else None,
            "compute_buf_mib": float(comp[-1]) if comp else None,
            "peak_mem_mib": peak / 2**20}


def run_depth():
    cmd = [str(BIN / "llama-bench.exe"), "-m", str(MODEL), "-t", str(THREADS),
           "-p", "0", "-n", "32", "-r", "3", "-d", ",".join(map(str, DEPTHS)), "-o", "json"]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    data = json.loads(out[out.index("["):])
    return [{"depth": d["n_depth"], "tg_tps": d["avg_ts"], "tg_std": d["stddev_ts"]} for d in data]


def main():
    RESULTS.mkdir(exist_ok=True)
    print(f"모델: {MODEL.name} | 층 {N_LAYERS}, KV head {N_KV_HEADS}, head 차원 {HEAD_DIM}")
    print(f"공식: 토큰당 KV = {formula_mib(1) * 2**20:.0f} bytes (f16)\n")

    rows = []
    for kv_type in ["f16", "q8_0"]:
        for ctx in CTX_LIST:
            r = run_ctx(ctx, kv_type)
            rows.append(r)
            print(f"[{kv_type}] ctx {ctx:>6}: 공식 {r['kv_formula_mib']:7.2f} MiB | 로그 {r['kv_log_mib']} MiB"
                  f" | compute {r['compute_buf_mib']} MiB | 최대 메모리 {r['peak_mem_mib']:.1f} MiB", flush=True)

    depth = run_depth()
    for d in depth:
        print(f"depth {d['depth']:>5}: 생성 {d['tg_tps']:.1f} ± {d['tg_std']:.1f} token/s", flush=True)

    (RESULTS / "kv_cache.json").write_text(json.dumps({"ctx": rows, "depth": depth}, indent=2), encoding="utf-8")

    # 만약 GQA가 없었다면 (KV head = attention head 14개) KV가 얼마였을지
    lines = ["## 실험 A: 컨텍스트 길이별 KV cache와 메모리 (INT4 가중치)", "",
             "| KV 자료형 | 컨텍스트 | 공식 계산 (MiB) | llama.cpp 로그 (MiB) | GQA 없었다면 (MiB) | 최대 메모리 (MiB) |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['kv_type']} | {r['ctx']} | {r['kv_formula_mib']:.2f} | {r['kv_log_mib']} | "
                     f"{formula_mib(r['ctx'], r['kv_type'], N_HEADS):.1f} | {r['peak_mem_mib']:.1f} |")
    lines += ["", "## 실험 B: 앞에 쌓인 토큰 수별 생성 속도 (INT4)", "",
              "| 앞에 쌓인 토큰 수 | 생성 속도 (token/s) |", "|---|---|"]
    for d in depth:
        lines.append(f"| {d['depth']} | {d['tg_tps']:.1f} ± {d['tg_std']:.1f} |")
    (RESULTS / "kv_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
