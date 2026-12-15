"""Stable Diffusion 1.5 해상도별 생성 시간 측정 (딥러닝개론 과제 트랙 2, 2-5 가산)

해상도마다 같은 프롬프트, 같은 seed, 같은 step 수로 이미지 1장을 만들고 시간을 잰다.
UNet 안의 self-attention(attn1)과 cross-attention(attn2)에 걸린 시간도 hook으로 따로 잰다.

사용법: python scripts/sd_bench.py               # 256, 384, 512, 768 각 2회
        python scripts/sd_bench.py 256 512      # 일부 해상도만
        python scripts/sd_bench.py 768 -r 1     # 반복 횟수 지정
결과: results/sd/sd_bench.json, results/sd/sd_table.md, results/sd/img_<해상도>.png
"""
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import psutil
import torch
from diffusers import StableDiffusionPipeline
from diffusers.models.attention import BasicTransformerBlock

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "sd15"
OUT = ROOT / "results" / "sd"

THREADS = int(os.environ.get("THREADS", "4"))  # CPU 물리 코어 수. 다른 컴퓨터에서는 $env:THREADS로 바꾼다
STEPS = 10      # 시간은 step 수에 비례하므로 해상도 사이의 배수에는 영향이 없다
REPEATS = 2
SEED = 0
GUIDANCE = 7.5   # classifier-free guidance: UNet이 step마다 배치 2개(조건/무조건)를 계산
PROMPT = "a photo of a cat sitting on a wooden table, high quality"
_args = sys.argv[1:]
if "-r" in _args:  # 반복 횟수 지정: -r 1
    i = _args.index("-r"); REPEATS = int(_args[i + 1]); _args = _args[:i] + _args[i + 2:]
RESOLUTIONS = [int(x) for x in _args] or [256, 384, 512, 768]


class Timer:
    """모듈 실행 시간을 종류별로 누적한다. CPU는 동기 실행이라 perf_counter로 충분하다."""

    def __init__(self):
        self.total = defaultdict(float)
        self.calls = defaultdict(int)
        self.seq_lens = defaultdict(set)
        self._start = {}

    def attach(self, module, name, record_len=False):
        def pre(mod, args, kwargs):
            self._start[id(mod)] = time.perf_counter()
            if record_len:
                hs = args[0] if args else kwargs["hidden_states"]
                self.seq_lens[name].add(int(hs.shape[1]))

        def post(mod, args, kwargs, output):
            self.total[name] += time.perf_counter() - self._start.pop(id(mod))
            self.calls[name] += 1

        module.register_forward_pre_hook(pre, with_kwargs=True)
        module.register_forward_hook(post, with_kwargs=True)

    def reset(self):
        self.total.clear(); self.calls.clear(); self.seq_lens.clear()


def main():
    torch.set_num_threads(THREADS)
    OUT.mkdir(parents=True, exist_ok=True)
    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL, variant="fp16", torch_dtype=torch.float32,  # fp16 파일을 받아 CPU에서는 FP32로 계산
        safety_checker=None, requires_safety_checker=False)
    pipe.set_progress_bar_config(disable=True)

    timer = Timer()
    for blk in pipe.unet.modules():
        if isinstance(blk, BasicTransformerBlock):
            timer.attach(blk.attn1, "self_attn", record_len=True)
            timer.attach(blk.attn2, "cross_attn")
    timer.attach(pipe.unet, "unet")
    timer.attach(pipe.vae.decoder, "vae_decode")
    timer.attach(pipe.text_encoder, "text_encoder")

    # 워밍업 (첫 실행의 메모리 할당, 커널 준비 시간을 측정에서 빼기 위해)
    pipe(PROMPT, height=256, width=256, num_inference_steps=2, guidance_scale=GUIDANCE)

    proc = psutil.Process()
    results = []
    for res in RESOLUTIONS:
        for rep in range(REPEATS):
            timer.reset()
            gen = torch.Generator("cpu").manual_seed(SEED)
            t0 = time.perf_counter()
            img = pipe(PROMPT, height=res, width=res, num_inference_steps=STEPS,
                       guidance_scale=GUIDANCE, generator=gen).images[0]
            total = time.perf_counter() - t0
            if rep == 0:
                img.save(OUT / f"img_{res}.png")
            r = {"res": res, "rep": rep + 1, "total_s": total,
                 "unet_s": timer.total["unet"], "self_attn_s": timer.total["self_attn"],
                 "cross_attn_s": timer.total["cross_attn"], "vae_s": timer.total["vae_decode"],
                 "latent": res // 8, "tokens_top": (res // 8) ** 2,
                 "self_attn_seq_lens": sorted(timer.seq_lens["self_attn"], reverse=True),
                 "rss_mib": proc.memory_info().rss / 2**20}
            results.append(r)
            print(f"{res}x{res} #{rep + 1}: 전체 {total:6.1f}s | UNet {r['unet_s']:6.1f}s | "
                  f"self-attn {r['self_attn_s']:6.1f}s | cross-attn {r['cross_attn_s']:5.1f}s | "
                  f"VAE {r['vae_s']:5.1f}s | 토큰 {r['self_attn_seq_lens']}", flush=True)
            (OUT / "sd_bench.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # 해상도별 평균과 표
    avg = {}
    for res in RESOLUTIONS:
        rs = [r for r in results if r["res"] == res]
        avg[res] = {k: sum(r[k] for r in rs) / len(rs) for k in ["total_s", "unet_s", "self_attn_s", "cross_attn_s", "vae_s"]}
        avg[res]["tokens_top"] = rs[0]["tokens_top"]
        avg[res]["runs"] = [r["total_s"] for r in rs]
    base = RESOLUTIONS[0]
    lines = [f"조건: SD 1.5, FP32, CPU 스레드 {THREADS}, {STEPS} step, guidance {GUIDANCE}, seed {SEED}, {REPEATS}회 평균", "",
             "| 해상도 | latent | 가장 큰 층 토큰 수 N | 이미지 1장 (s) | UNet (s) | self-attn (s) | cross-attn (s) | VAE decode (s) |",
             "|---|---|---|---|---|---|---|---|"]
    for res in RESOLUTIONS:
        a = avg[res]
        lines.append(f"| {res}×{res} | {res//8}×{res//8} | {a['tokens_top']:,} | {a['total_s']:.1f} "
                     f"({' / '.join(f'{x:.1f}' for x in a['runs'])}) | {a['unet_s']:.1f} | {a['self_attn_s']:.1f} | "
                     f"{a['cross_attn_s']:.1f} | {a['vae_s']:.1f} |")
    lines += ["", f"### {base}×{base} 대비 배수 (측정 / 이론)", "",
              "| 해상도 | 토큰 수 N | 이미지 1장 | self-attn (측정 / 이론 N²) | cross-attn (측정 / 이론 N) |",
              "|---|---|---|---|---|"]
    for res in RESOLUTIONS:
        a, b = avg[res], avg[base]
        n = a["tokens_top"] / b["tokens_top"]
        lines.append(f"| {res}×{res} | {n:.2f}배 | {a['total_s'] / b['total_s']:.2f}배 | "
                     f"{a['self_attn_s'] / b['self_attn_s']:.2f}배 / {n*n:.2f}배 | "
                     f"{a['cross_attn_s'] / b['cross_attn_s']:.2f}배 / {n:.2f}배 |")
    table = "\n".join(lines)
    (OUT / "sd_table.md").write_text(table + "\n", encoding="utf-8")
    print("\n" + table)


if __name__ == "__main__":
    main()
