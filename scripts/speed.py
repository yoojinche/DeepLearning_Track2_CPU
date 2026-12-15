"""속도만 다시 측정한다 (measure.py와 같은 llama-bench 조건).

사용법: python scripts/speed.py <이름> <정밀도 순서...>
  예) python scripts/speed.py run1 f32 f16 q8_0 q4_k_m
      python scripts/speed.py run2 q4_k_m q8_0 f16 f32
결과: results/speed/<이름>.json
"""
import json
import sys
from pathlib import Path

from measure import LABEL, measure_speed

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "speed"


def main():
    name, order = sys.argv[1], sys.argv[2:]
    OUT.mkdir(parents=True, exist_ok=True)
    result = {}
    for p in order:
        r = measure_speed(p)
        result[p] = r
        print(f"{LABEL[p]:<14} prompt {r['pp_tps']:6.1f} ± {r['pp_std']:4.1f} | 생성 {r['tg_tps']:5.1f} ± {r['tg_std']:4.1f} token/s",
              flush=True)
    (OUT / f"{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
