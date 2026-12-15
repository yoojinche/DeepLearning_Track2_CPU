# 딥러닝 개론 과제 트랙 2: Pre-trained 모델을 CPU에서 돌리기

작은 LLM인 **Qwen2.5-0.5B-Instruct**를 **llama.cpp**로 노트북 CPU에서 실행하고,
정밀도 4가지(FP32, FP16, INT8, INT4)에서 파일 크기, 최대 메모리, 속도, 정확도를 측정합니다.
컨텍스트 길이를 바꿔 가며 KV cache 메모리와 생성 속도도 측정합니다.
가산 문항으로 **Stable Diffusion 1.5**를 CPU에서 해상도별로 돌려 생성 시간을 측정합니다.

다른 컴퓨터에서도 이 README의 명령을 **위에서부터 순서대로** 실행하면 같은 측정을 다시 할 수 있습니다.

---

## 0. 한눈에 보기

| 단계 | 하는 일 | 걸리는 시간 (4코어 노트북 기준) |
|---|---|---|
| 1 | 준비물 확인 | 1분 |
| 2 | 저장소 받기 | 1분 |
| 3 | llama.cpp, Python 패키지, 모델 받기 | 10~20분 (인터넷 속도에 따라) |
| 4 | 정밀도별 모델 만들기 | 3분 |
| 5 | 측정 전 준비 | 2분 |
| 6-1 | 정밀도별 측정 (2-2) | 약 20분 |
| 6-2 | KV cache 실험 (2-3) | 약 5분 |
| 6-3 | Stable Diffusion (2-5 가산) | 약 30분 (2회 반복 시) |
| 6-4 | 그림 만들기 | 10초 |

## 1. 준비물

| 항목 | 필요한 것 | 확인 방법 |
|---|---|---|
| OS | **Windows 10 / 11 64비트** (스크립트가 llama.cpp의 Windows용 `.exe`를 실행합니다) | |
| Python | **3.11** (3.11.9에서 측정) | `python --version` |
| Git | 아무 버전 | `git --version` |
| RAM | 8 GB 이상 (FP32 모델 약 2 GB, Stable Diffusion 768×768에서 수 GB) | |
| 디스크 | 여유 공간 **10 GB 이상** (LLM 약 6 GB + Stable Diffusion 약 2 GB + 패키지) | |
| 인터넷 | GitHub, Hugging Face, PyPI 접속 (로그인이나 토큰은 필요 없음) | |

> `python`이 없다고 나오면 [python.org](https://www.python.org/downloads/)에서 3.11을 설치하고,
> 설치 첫 화면에서 **"Add python.exe to PATH"**를 체크합니다.

모든 명령은 **PowerShell**에서 실행합니다. (시작 메뉴 → "PowerShell" 검색)

## 2. 저장소 받기

**짧은 경로**에 받는 것을 권장합니다. 경로가 길면 Windows의 경로 길이 제한(260자) 때문에 설치가 실패할 수 있습니다.

```powershell
cd C:\
```
```powershell
git clone https://github.com/yoojinche/DeepLearning_Track2_CPU.git dl-track2
```
```powershell
cd C:\dl-track2
```

이후 모든 명령은 **이 폴더(`C:\dl-track2`, README가 있는 폴더)에서** 실행합니다.

## 3. 설치

### 3-1. llama.cpp 실행 파일 받기 (약 26 MB)
```powershell
New-Item -ItemType Directory -Force tools, models
Invoke-WebRequest https://github.com/ggml-org/llama.cpp/releases/download/b13304/llama-b13304-bin-win-cpu-x64.zip -OutFile tools\llama-bin.zip
Expand-Archive tools\llama-bin.zip -DestinationPath tools\llama-bin -Force
.\tools\llama-bin\llama-cli.exe --version
```
`version: ... (build 13304, commit 2dbf557c4)`가 나오면 성공입니다.

> GitHub의 "Latest release"는 실행 파일이 없는 다른 릴리스일 수 있으므로, 위처럼 **b13304를 직접 지정**합니다.

### 3-2. llama.cpp 소스 받기 (모델 변환 스크립트용)
```powershell
git -c core.longpaths=true clone --depth 1 --branch b13304 https://github.com/ggml-org/llama.cpp.git tools\llama-src
```

### 3-3. Python 패키지 설치
```powershell
python -m pip install -r requirements.txt
```
```powershell
python -m pip install .\tools\llama-src\gguf-py
```
설치 확인:
```powershell
python -c "import torch, transformers, gguf, psutil, diffusers, matplotlib; print('OK', torch.__version__)"
```
`OK 2.15.0+cpu`가 나오면 성공입니다.

> 이미 다른 버전의 torch가 깔려 있다면, 다른 과제와 섞이지 않게 가상환경을 쓰는 것을 권장합니다:
> `python -m venv .venv` → `.\.venv\Scripts\Activate.ps1` → 위 설치 명령 실행.
> (`Activate.ps1`이 막히면 `Set-ExecutionPolicy -Scope Process Bypass`를 먼저 실행합니다. 이 창에서만 적용됩니다.)

### 3-4. LLM 원본 모델 받기 (약 1 GB)
```powershell
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B-Instruct', revision='7ae557604adf67be50417f59c2c2f167def9a775', local_dir='models/qwen2.5-0.5b-hf')"
```

### 3-5. Stable Diffusion 1.5 받기 (약 2 GB, 2-5 가산 문항용)
```powershell
python -c "from huggingface_hub import snapshot_download; snapshot_download('stable-diffusion-v1-5/stable-diffusion-v1-5', revision='451f4fe16113bff5a5d2269ed5ad43b0592e9a14', local_dir='models/sd15', allow_patterns=['model_index.json','scheduler/*','tokenizer/*','feature_extractor/*','text_encoder/config.json','text_encoder/model.fp16.safetensors','unet/config.json','unet/diffusion_pytorch_model.fp16.safetensors','vae/config.json','vae/diffusion_pytorch_model.fp16.safetensors'])"
```
> 용량을 줄이려고 fp16 가중치만 받습니다. 스크립트가 CPU에서 FP32로 바꿔 계산합니다.

## 4. 정밀도별 모델 만들기

모든 정밀도를 **같은 원본에서** 만듭니다. 먼저 FP32 GGUF로 변환한 뒤, 그 파일을 양자화합니다.

```powershell
python tools\llama-src\convert_hf_to_gguf.py models\qwen2.5-0.5b-hf --outtype f32 --outfile models\qwen0.5b-f32.gguf
```
```powershell
.\tools\llama-bin\llama-quantize.exe models\qwen0.5b-f32.gguf models\qwen0.5b-f16.gguf F16
```
```powershell
.\tools\llama-bin\llama-quantize.exe models\qwen0.5b-f32.gguf models\qwen0.5b-q8_0.gguf Q8_0
```
```powershell
.\tools\llama-bin\llama-quantize.exe models\qwen0.5b-f32.gguf models\qwen0.5b-q4_k_m.gguf Q4_K_M
```

**같은 파일이 만들어졌는지 확인** (아래 표의 해시 앞 16자리와 같아야 합니다):
```powershell
Get-ChildItem models\*.gguf | ForEach-Object { "{0,-24} {1,8:N1} MiB  {2}" -f $_.Name, ($_.Length/1MB), (Get-FileHash $_ -Algorithm SHA256).Hash.Substring(0,16).ToLower() }
```

| 파일 | 정밀도 | 크기 | SHA-256 (앞 16자리) |
|---|---|---|---|
| `qwen0.5b-f32.gguf` | FP32 | 1890.3 MiB | `bab8d7fb30ee8695` |
| `qwen0.5b-f16.gguf` | FP16 | 948.1 MiB | `9ab13968fd6e4d72` |
| `qwen0.5b-q8_0.gguf` | INT8 (Q8_0) | 506.5 MiB | `ba85dd568a6c9f69` |
| `qwen0.5b-q4_k_m.gguf` | INT4 (Q4_K_M) | 379.4 MiB | `08a861352c761ca0` |

> 해시가 다르면 3-1, 3-2, 3-4의 버전(b13304, revision)이 맞는지 확인합니다.
> 원본 모델은 BF16(16비트)으로 저장되어 있어서, FP32로 변환하면 파일은 커지지만 정보가 늘지는 않습니다.

실행 확인:
```powershell
.\tools\llama-bin\llama-completion.exe -m models\qwen0.5b-q4_k_m.gguf -p "The capital of South Korea is" -n 16 --temp 0 -no-cnv
```

## 5. 측정 전 준비

### 5-1. 스레드 수를 내 CPU에 맞추기
스크립트는 기본으로 **스레드 4개**를 씁니다 (측정한 CPU의 물리 코어 수). 다른 컴퓨터에서는 **물리 코어 수**로 맞춥니다.
```powershell
(Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum
```
나온 숫자가 4가 아니면, 측정하는 PowerShell 창에서 먼저 실행합니다 (예: 6코어):
```powershell
$env:THREADS = '6'
```

### 5-2. 한글 출력 설정
측정하는 PowerShell 창에서 한 번 실행합니다.
```powershell
$env:PYTHONIOENCODING = 'utf-8'
```

### 5-3. 측정 환경 정리
- **충전기를 연결**하고, Windows 전원 모드를 **"최고 성능"**으로 둡니다. (설정 → 시스템 → 전원 및 배터리 → 전원 모드)
- 클라우드 동기화, 브라우저 등 **CPU를 쓰는 프로그램을 모두 종료**합니다. 작업 관리자에서 CPU 사용률이 10% 이하인지 확인합니다.
  스레드들이 서로 기다리며 일하기 때문에, 다른 프로그램이 코어 하나만 써도 전체가 느려지고 속도가 들쭉날쭉해집니다.
- 측정 중에는 노트북을 쓰지 않습니다.

## 6. 측정 실행

### 6-1. 정밀도별 측정 (2-2)

**(1) 파일 크기, 최대 메모리, 정확도.** 정밀도 순서를 바꿔 2번 측정합니다.
```powershell
python scripts\measure.py f32 f16 q8_0 q4_k_m; New-Item -ItemType Directory -Force results\run1 | Out-Null; Move-Item -Force results\summary.json, results\table.md, results\answers_*.json results\run1\
```
```powershell
python scripts\measure.py q4_k_m q8_0 f16 f32; New-Item -ItemType Directory -Force results\run2 | Out-Null; Move-Item -Force results\summary.json, results\table.md, results\answers_*.json results\run2\
```

**(2) 속도.** 다른 프로그램이 모두 꺼진 상태에서, 순서를 바꿔 2번 측정합니다.
같은 정밀도도 측정마다 속도가 ±30% 정도 흔들려서, 원래 측정에서는 같은 명령을 `run3` ~ `run6`으로 더 돌려 **모두 6번** 측정했습니다. `average_runs.py`는 `results/speed/` 안의 `run*.json`을 모두 평균합니다.
```powershell
python scripts\speed.py run1 f32 f16 q8_0 q4_k_m; python scripts\speed.py run2 q4_k_m q8_0 f16 f32
```

**(3) 평균으로 최종 표 만들기.** 과제 측정표 양식(CPU, RAM, 모델, 정밀도, 파일 크기, 최대 메모리, 속도, 정확도, 비고)으로 만들어집니다.
```powershell
python scripts\average_runs.py
```
최종 표는 `results/final_table.md`, 문항별 답과 채점은 `results/run1/answers_<정밀도>.json`에 저장됩니다.

**모든 정밀도에 똑같이 적용한 조건**

| 조건 | 값 |
|---|---|
| 스레드 수 | 4 (물리 코어 수, `$env:THREADS`로 변경) |
| 컨텍스트 길이 | 2048 |
| 속도 | `llama-bench`, prompt 128 토큰 처리(pp) / 64 토큰 생성(tg), 한 번에 3회 반복. 정밀도 순서를 바꿔 2번 측정한 평균 |
| 최대 메모리 | `llama-completion`으로 128 토큰 생성하는 동안 프로세스의 peak working set (psutil) |
| 정확도 | `llama-server`의 채팅 API, temperature 0, seed 0, 최대 64 토큰 |
| 전원 | 충전기 연결, Windows 전원 모드 "최고 성능" |

**정확도 평가 방법**
- `eval/questions.json`의 20문항을 사용합니다 (계산 5, 상식 13, 번역 2 / 한국어 10, 영어 10).
- 시스템 프롬프트: `You are a helpful assistant. Answer briefly with just the answer.`
- 모델의 답에 정답 키워드(예: "서울" 또는 "Seoul")가 들어 있으면 정답으로 셉니다.
  숫자 정답은 앞뒤에 다른 숫자가 붙지 않을 때만 인정합니다 (예: 정답 12가 120에 걸리지 않게).

### 6-2. KV cache 실험 (2-3)
```powershell
python scripts\kv_cache.py
```
- INT4 모델로 컨텍스트 길이를 512, 2048, 8192, 32768로 바꾸고, KV cache 자료형을 f16 / q8_0으로 바꿔 측정합니다.
- 공식 계산값, llama.cpp 로그 값, 실제 최대 메모리를 비교합니다.
- 앞에 쌓인 토큰 수(0, 512, 2048, 8192)별 생성 속도도 측정합니다 (`llama-bench -d`).
- 결과는 `results/kv_table.md`, `results/kv_cache.json`에 저장됩니다.

KV cache 공식 (값은 `models/qwen2.5-0.5b-hf/config.json`에서 가져옴):
```
KV 크기 = 2 (K와 V) × 층 수 24 × KV head 2 × head 차원 64 × 토큰 수 × 2 바이트 (f16)
        = 토큰당 12,288 바이트 (12 KiB)
```

### 6-3. Stable Diffusion 해상도별 측정 (2-5 가산)
```powershell
python scripts\sd_bench.py
```
- 해상도 256, 384, 512, 768로 이미지 1장씩, 각 2회 생성합니다. 같은 프롬프트, seed 0, 10 step, FP32입니다.
- 이미지 1장 전체 시간과 함께, UNet 안의 self-attention과 cross-attention에 걸린 시간을 따로 잽니다.
- 시간이 오래 걸리면 해상도나 반복 횟수를 줄일 수 있습니다: `python scripts\sd_bench.py 256 512 -r 1`
- 결과는 `results/sd/sd_table.md`, `results/sd/sd_bench.json`, 생성 이미지 `results/sd/img_<해상도>.png`에 저장됩니다.

### 6-4. 보고서용 그림 만들기
```powershell
python scripts\make_figures.py
```
`results/figures/`에 그림 1, 2가 저장됩니다. (6-1, 6-2를 먼저 실행해야 합니다.) 그림 3(`fig3_sd_images.png`)은 6-3에서 만든 `results/sd/img_*.png` 4장을 이어 붙인 것입니다.

## 7. 내 결과가 맞는지 비교하는 방법

컴퓨터마다 CPU가 달라서 **모든 숫자가 똑같이 나오지는 않습니다.** 아래 기준으로 비교합니다.

| 항목 | 다른 컴퓨터에서 기대할 결과 |
|---|---|
| 파일 크기, 해시 | **똑같아야 합니다.** 다르면 버전이 다른 것입니다. |
| KV cache 크기 (공식, llama.cpp 로그) | **똑같아야 합니다.** 모델 구조로만 정해지는 값입니다. |
| 최대 메모리 | 거의 같아야 합니다 (수 MiB 차이). |
| 정확도 (20문항) | 대부분 같습니다. CPU 명령어(AVX2, AVX-512 등)에 따라 계산 순서가 달라 한두 문항 답이 바뀔 수 있습니다. |
| 속도 (token/s, 초) | **절댓값은 다릅니다.** FP32 대비 비율, 해상도 사이의 배수처럼 **상대 비교**를 봅니다. |

**실제로 다시 해 본 결과:** 새 폴더(`C:\dl-track2`)의 빈 가상환경에서 이 README의 명령을 처음부터 끝까지 그대로 실행했습니다 (총 약 46분).

| 항목 | 원래 측정 | README대로 다시 실행 |
|---|---|---|
| 모든 단계 | | 오류 없이 끝남 (pip가 이 저장소와 관계없는 다른 패키지에 대해 경고를 낼 수 있으나 무시해도 됨) |
| GGUF 파일 4개의 해시 | `bab8…`, `9ab1…`, `ba85…`, `08a8…` | **같음** |
| KV cache 크기 (8가지 조건) | 6 ~ 384 MiB | **같음** |
| 최대 메모리 | 508.1 ~ 1989.3 MiB | 차이 0.3 MiB 이내 |
| 20문항 답 (4개 정밀도 × 2번 = 160개) | | **글자까지 모두 같음** |
| 생성 속도 (FP32 대비) | FP16 2.03배, INT8 1.95배, INT4 1.94배 (2번 평균) | FP16 1.99배, INT8 2.65배, INT4 2.72배 (2번 평균) |
| SD 이미지 1장 (512 / 256) | 3.7배 | 5.0배 |

속도는 같은 컴퓨터에서도 측정마다 크게 흔들렸습니다. 그래서 최종 표의 속도는 원래 2번, 다시 실행한 2번, 그 뒤 2번을 더한 **6번의 평균**입니다.

## 8. 원래 측정 환경과 결과

### 측정 환경
| 항목 | 값 |
|---|---|
| CPU | Intel Core i5-1135G7 @ 2.40GHz (4코어 8스레드) |
| RAM | 16 GB (15.7 GB 인식) |
| OS | Windows 11 Pro |
| Python | 3.11.9 |
| llama.cpp | 릴리스 `b13304` (commit `2dbf557`), Windows CPU x64 빌드 |
| LLM | `Qwen/Qwen2.5-0.5B-Instruct` (revision `7ae557604adf67be50417f59c2c2f167def9a775`) |
| Stable Diffusion | `stable-diffusion-v1-5/stable-diffusion-v1-5` (revision `451f4fe16113bff5a5d2269ed5ad43b0592e9a14`) |

### 정밀도별 측정 (`results/final_table.md`, 과제 측정표 양식)
CPU : 11th Gen Intel(R) Core(TM) i5-1135G7 @ 2.40GHz　　RAM : 16 GB

| 모델 | 정밀도 | 파일 크기 (MB) | 최대 메모리 (MB) | 속도 (token/s) | 정확도 또는 품질 | 비고 |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | FP32 | 1890.3 | 1989.3 | 생성 14.1 / prompt 170.1 | 정답 15/20, FP32와 같은 답 20/20 | 32.0 BPW, 생성 속도 FP32의 1.00배 |
| Qwen2.5-0.5B-Instruct | FP16 | 948.1 | 1047.2 | 생성 28.7 / prompt 141.1 | 정답 15/20, FP32와 같은 답 20/20 | 16.0 BPW, 생성 속도 FP32의 2.03배 |
| Qwen2.5-0.5B-Instruct | INT8 (Q8_0) | 506.5 | 605.6 | 생성 31.6 / prompt 129.7 | 정답 15/20, FP32와 같은 답 18/20 | 8.5 BPW, 생성 속도 FP32의 2.23배 |
| Qwen2.5-0.5B-Instruct | INT4 (Q4_K_M) | 379.4 | 508.1 | 생성 33.4 / prompt 148.9 | 정답 14/20, FP32와 같은 답 10/20 | 6.35 BPW, 생성 속도 FP32의 2.36배 |

#### 속도 자세히 (6번 측정의 평균, 괄호 안은 최소 ~ 최대)

| 정밀도 | prompt 처리 (token/s) | 생성 (token/s) | 생성 속도 FP32 대비 (배) |
|---|---|---|---|
| FP32 | 170.1 (109.5 ~ 256.7) | 14.1 (13.1 ~ 16.2) | 1.00 (1.00 ~ 1.00) |
| FP16 | 141.1 (117.3 ~ 156.5) | 28.7 (23.1 ~ 34.2) | 2.03 (1.58 ~ 2.54) |
| INT8 (Q8_0) | 129.7 (68.0 ~ 164.9) | 31.6 (23.3 ~ 40.2) | 2.23 (1.77 ~ 3.07) |
| INT4 (Q4_K_M) | 148.9 (118.5 ~ 173.8) | 33.4 (21.3 ~ 41.8) | 2.36 (1.62 ~ 3.20) |

MB는 MiB(2^20 바이트) 기준. 속도는 6번 측정한 평균 (홀수 회차는 FP32 → INT4, 짝수 회차는 INT4 → FP32 순서). 스레드 4, 컨텍스트 2048.
정확도: 직접 만든 20문항(eval/questions.json)의 정답 수. "FP32와 같은 답"은 FP32와 글자까지 똑같은 답을 낸 문항 수.

### KV cache (INT4 가중치, f16 KV)
| 컨텍스트 | 공식 계산 (MiB) | llama.cpp 로그 (MiB) | 최대 메모리 (MiB) |
|---|---|---|---|
| 512 | 6.00 | 6.0 | 488.2 |
| 2048 | 24.00 | 24.0 | 506.0 |
| 8192 | 96.00 | 96.0 | 578.2 |
| 32768 | 384.00 | 384.0 | 867.6 |

| 앞에 쌓인 토큰 수 | 생성 속도 (token/s) |
|---|---|
| 0 | 31.4 ± 3.4 |
| 512 | 28.6 ± 4.3 |
| 2048 | 24.2 ± 1.5 |
| 8192 | 13.1 ± 0.5 |

### Stable Diffusion (`results/sd/sd_table.md`)
조건: SD 1.5, FP32, CPU 스레드 4, 10 step, guidance 7.5, seed 0, 2회 평균

| 해상도 | latent | 가장 큰 층 토큰 수 N | 이미지 1장 (s) | UNet (s) | self-attn (s) | cross-attn (s) | VAE decode (s) |
|---|---|---|---|---|---|---|---|
| 256×256 | 32×32 | 1,024 | 53.3 (50.1 / 56.6) | 46.6 | 5.8 | 3.1 | 6.2 |
| 384×384 | 48×48 | 2,304 | 117.0 (139.4 / 94.5) | 105.4 | 19.9 | 5.9 | 11.1 |
| 512×512 | 64×64 | 4,096 | 198.7 (209.0 / 188.3) | 176.5 | 45.9 | 8.1 | 21.6 |
| 768×768 | 96×96 | 9,216 | 505.1 (530.0 / 480.3) | 454.6 | 192.8 | 15.6 | 49.8 |

### 256×256 대비 배수 (측정 / 이론)

| 해상도 | 토큰 수 N | 이미지 1장 | self-attn (측정 / 이론 N²) | cross-attn (측정 / 이론 N) |
|---|---|---|---|---|
| 256×256 | 1.00배 | 1.00배 | 1.00배 / 1.00배 | 1.00배 / 1.00배 |
| 384×384 | 2.25배 | 2.19배 | 3.42배 / 5.06배 | 1.90배 / 2.25배 |
| 512×512 | 4.00배 | 3.72배 | 7.91배 / 16.00배 | 2.62배 / 4.00배 |
| 768×768 | 9.00배 | 9.47배 | 33.24배 / 81.00배 | 5.03배 / 9.00배 |

## 9. 문제 해결

| 증상 | 해결 |
|---|---|
| `git clone`에서 `Filename too long` | 짧은 경로(예: `C:\dl-track2`)에 받거나, `git -c core.longpaths=true clone ...`으로 실행 |
| `python -m venv` 실패 (`ensurepip` 오류) | 폴더 경로가 너무 길어서 생김. 짧은 경로로 폴더를 옮기거나 가상환경 없이 설치 |
| `pip install -r requirements.txt`에서 `UnicodeDecodeError` | requirements.txt에 한글이 들어가면 생김 (한국어 Windows는 cp949로 읽음). 이 파일은 영어로만 작성 |
| 한글 출력이 깨지거나 `UnicodeEncodeError` | 실행 전에 `$env:PYTHONIOENCODING='utf-8'` 설정 |
| `llama-cli`에서 `-no-cnv`가 안 됨 | 이 버전에서는 `llama-completion.exe`를 사용 |
| 같은 모델인데 속도가 실행마다 크게 다름 | 작업 관리자에서 CPU를 쓰는 프로그램(클라우드 동기화 등)을 종료하고 다시 측정 |
| 정확도 측정에서 포트 오류 | 8089 포트를 다른 프로그램이 쓰는 경우. `scripts/measure.py`의 `PORT` 값을 바꿈 |
| `Activate.ps1`을 실행할 수 없음 | `Set-ExecutionPolicy -Scope Process Bypass` 실행 후 다시 시도 (이 창에서만 적용) |
| Stable Diffusion이 너무 오래 걸림 | `python scripts\sd_bench.py 256 512 -r 1`처럼 해상도와 반복 횟수를 줄임 |

## 10. 폴더 구조

```
.
├── README.md
├── requirements.txt
├── .gitignore                # tools/, models/는 GitHub에 올리지 않음 (3~4단계에서 다시 만듦)
├── AI_사용기록.md            # 2-4: AI 사용 기록
├── eval/questions.json       # 정확도 평가용 20문항과 정답 키워드
├── scripts/
│   ├── measure.py            # 2-2: 정밀도별 크기, 메모리, 속도, 정확도 측정
│   ├── speed.py              # 2-2: 속도만 다시 측정
│   ├── average_runs.py       # 2-2: 두 번 측정한 결과의 평균으로 최종 표 만들기
│   ├── kv_cache.py           # 2-3: 컨텍스트 길이별 KV cache 메모리, 생성 속도 측정
│   ├── sd_bench.py           # 2-5: Stable Diffusion 해상도별 생성 시간, attention 시간 측정
│   └── make_figures.py       # 보고서용 그림
├── results/                  # 측정 결과 (스크립트가 만듦)
│   ├── final_table.md, final_summary.json   # 최종 표
│   ├── run1/, run2/          # 메모리, 정확도, 문항별 답변 (2번 측정)
│   ├── speed/                # 속도 (6번 측정)
│   ├── kv_table.md, kv_cache.json
│   ├── sd/                   # Stable Diffusion 결과와 생성 이미지
│   └── figures/              # 보고서용 그림
├── tools/                    # llama.cpp (3단계에서 받음, GitHub에 올리지 않음)
└── models/                   # 모델 파일 (3~4단계에서 만듦, GitHub에 올리지 않음)
```
