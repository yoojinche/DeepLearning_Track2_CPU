"""보고서용 그림 만들기 (측정 결과 json에서 바로 그린다)

그림 1: KV cache 크기 vs 컨텍스트 길이 (results/kv_cache.json)
그림 2: 정밀도별 생성 속도 (FP32 대비) vs 가중치 크기만으로 예상한 속도 (results/final_summary.json)

사용법: python scripts/make_figures.py
결과: results/figures/fig1_kv_cache.png, results/figures/fig2_precision.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = RES / "figures"

# 색: 범주 1번 파랑, 2번 주황 (색각 이상 검사 통과). 글자는 항상 회색 계열 글자색.
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
INT4_WEIGHTS_MIB = 373.71  # llama-quantize 로그의 INT4 가중치 크기 (Q4_K_M quant size)

plt.rcParams.update({
    "font.family": "Malgun Gothic", "axes.unicode_minus": False,
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": AXIS,
    "axes.spines.top": False, "axes.spines.right": False,
})


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def fig_kv():
    rows = json.loads((RES / "kv_cache.json").read_text(encoding="utf-8"))["ctx"]
    f16 = sorted((r for r in rows if r["kv_type"] == "f16"), key=lambda r: r["ctx"])
    q8 = sorted((r for r in rows if r["kv_type"] == "q8_0"), key=lambda r: r["ctx"])

    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=200)
    style(ax)
    xmax = 32768
    # 공식 계산 = 원점을 지나는 직선, 점 = llama.cpp가 실제로 확보한 크기
    for data, color, name in [(f16, BLUE, "KV cache (f16)"), (q8, ORANGE, "KV cache (q8_0)")]:
        slope = data[-1]["kv_formula_mib"] / data[-1]["ctx"]
        ax.plot([0, xmax], [0, slope * xmax], color=color, linewidth=2, zorder=2)
        ax.scatter([r["ctx"] for r in data], [r["kv_log_mib"] for r in data], s=42, color=color,
                   edgecolors="white", linewidths=2, zorder=3)
        end = data[-1]
        ax.annotate(f"{name}  {end['kv_log_mib']:.0f} MiB", (end["ctx"], end["kv_log_mib"]),
                    xytext=(8, 0), textcoords="offset points", va="center", fontsize=9.5, color=TEXT)

    ax.axhline(INT4_WEIGHTS_MIB, color=TEXT2, linewidth=1.2, linestyle=(0, (4, 3)), zorder=1)
    ax.text(600, INT4_WEIGHTS_MIB + 8, f"INT4 가중치 전체  {INT4_WEIGHTS_MIB:.0f} MiB", fontsize=9.5, color=TEXT2)

    # 교차점: f16 KV가 가중치를 넘는 토큰 수
    cross = INT4_WEIGHTS_MIB / (f16[-1]["kv_formula_mib"] / f16[-1]["ctx"])
    ax.annotate(f"약 {round(cross, -2):,.0f} 토큰부터\nKV cache가 가중치보다 커진다", (cross, INT4_WEIGHTS_MIB),
                xytext=(9000, 320), textcoords="data", fontsize=9, color=TEXT, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=TEXT2, linewidth=0.8, shrinkA=2, shrinkB=4))

    ax.set_xlim(0, xmax * 1.36)
    ax.set_ylim(0, 430)
    ax.set_xticks([0, 8192, 16384, 24576, 32768])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax.tick_params(axis="x", labelsize=8.5)
    ax.set_xlabel("컨텍스트 길이 N (토큰)")
    ax.set_ylabel("메모리 (MiB)")
    ax.set_title("KV cache는 컨텍스트 길이에 비례해 커진다", loc="left", fontsize=12, fontweight="bold", pad=22)
    ax.text(0, 1.03, "선: 공식 계산 (토큰당 12 KiB) · 점: llama.cpp가 실제로 확보한 크기 · Qwen2.5-0.5B INT4",
            transform=ax.transAxes, fontsize=8.5, color=TEXT2)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_kv_cache.png", facecolor="white")
    plt.close(fig)


def fig_precision():
    s = json.loads((RES / "final_summary.json").read_text(encoding="utf-8"))
    order = ["f32", "f16", "q8_0", "q4_k_m"]
    names = ["FP32", "FP16", "INT8\n(Q8_0)", "INT4\n(Q4_K_M)"]
    ideal = [s["f32"]["file_mib"] / s[p]["file_mib"] for p in order]   # 가중치 읽는 양에 반비례할 때
    meas = [s[p]["tg_tps"] / s["f32"]["tg_tps"] for p in order]
    lo = [min(s[p]["tg_ratio_runs"]) for p in order]
    hi = [max(s[p]["tg_ratio_runs"]) for p in order]
    n = len(s["f32"]["tg_runs"])

    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=200)
    style(ax)
    x = list(range(len(order)))
    w = 0.36
    b1 = ax.bar([i - w / 2 for i in x], ideal, width=w, color=BLUE, edgecolor="white", linewidth=2,
                label="예상: 가중치 크기에 반비례 (메모리가 병목일 때)", zorder=2)
    b2 = ax.bar([i + w / 2 for i in x], meas, width=w, color=ORANGE, edgecolor="white", linewidth=2,
                label=f"측정: 생성 속도 ({n}번 평균, 선은 최소 ~ 최대)", zorder=2)
    ax.vlines([i + w / 2 for i in x], lo, hi, color=TEXT, linewidth=1.2, zorder=3)
    for b, v in zip(b1, ideal):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=9, color=TEXT)
    for b, v, top in zip(b2, meas, hi):   # 측정값은 범위 선 위에 적는다
        ax.text(b.get_x() + b.get_width() / 2, top + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.axhline(1, color=AXIS, linewidth=1, zorder=1)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 5.9)
    ax.set_ylabel("FP32 대비 속도 (배)")
    ax.legend(loc="upper left", frameon=False, ncol=1, fontsize=9)
    ax.set_title("FP16까지는 예상대로 2배, 그보다 작게 줄이면 예상만큼 빨라지지 않는다", loc="left",
                 fontsize=11.5, fontweight="bold", pad=22)
    ax.text(0, 1.03, f"FP32 기준: 파일 {s['f32']['file_mib']:.0f} MiB, 생성 {s['f32']['tg_tps']:.1f} token/s · 스레드 4",
            transform=ax.transAxes, fontsize=8.5, color=TEXT2)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_precision.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_kv()
    fig_precision()
    print("저장:", *(p.name for p in sorted(OUT.glob("*.png"))))
