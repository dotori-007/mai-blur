# mai-blur (maimai 플레이 영상 자동 정리)

[![GitHub license](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10+-brightgreen.svg)](https://www.python.org/)
[![OS Support](https://img.shields.io/badge/OS-Windows%2010%20%7C%2011-0078D6.svg)](#빠른-시작-quick-start)
[![FFmpeg](https://img.shields.io/badge/FFmpeg-required-007808.svg)](https://ffmpeg.org/)

오락실에서 녹화한 maimai DX 플레이 영상을 넣으면 곡마다 기록(곡명, 보면, 달성률, 랭크, 판정, 이전 최고 기록)을
자동으로 읽고, 카메라에 나온 얼굴을 블러 처리한 곡별·게임별 영상과 결과 카드를 만들어 주는 Windows 프로그램입니다.

---

## 주요 특징 (Key Features)

1. **기록 자동 인식 (Auto Analysis)**:
   - 녹화에서 곡 소개 화면과 결과 화면을 찾아 곡명, 보면 난이도, 달성률, 랭크, DX 스코어, 판정표, FAST/LATE, 이전 최고 기록을 읽습니다.
   - 확실하지 않은 값만 골라 표시해 주므로 그 부분만 확인하면 됩니다.
2. **얼굴 블러 (Face Blur)**:
   - 카메라 화면 위에 사각형, 원형, 직접 그리기로 블러 영역을 정합니다.
   - 한 번 저장한 영역은 다음 녹화에서도 그대로 쓰입니다.
3. **움직이는 결과 카드 (Animated Result Card)**:
   - 곡이 끝나면 배경이 블러되면서 결과 카드가 올라오고, 잠시 머문 뒤 내려가며 다음 곡으로 자연스럽게 이어집니다.
   - 소리도 페이드되고, 게임 단위 영상 마지막에는 "오늘의 기록" 요약이 오른쪽에서 밀려 나옵니다.
4. **곡별 / 게임 단위 영상 (Per-Song / Per-Game Export)**:
   - 곡마다 한 파일, 또는 게임(크레딧)마다 한 파일을 만들고, 게임 단위 영상에는 챕터 파일도 함께 만듭니다.
   - 그래픽카드 인코더(NVENC / QSV / AMF)를 자동으로 찾아 쓰고, 없으면 libx264를 씁니다.
5. **화면 배치 프리셋 (Layout Presets)**:
   - 녹화 화면 속 메인 게임 화면, 서브 화면, 카메라 위치를 프리셋으로 저장합니다.
   - 다른 오락실에서 녹화한 영상도 새 배치를 그려 바로 쓸 수 있습니다.
6. **더블클릭 설치 (One-Click Setup)**:
   - `start.bat` 하나로 설치부터 실행까지 끝납니다. Python과 FFmpeg가 없으면 설치할지 물어봅니다.

---

## 빠른 시작 (Quick Start)

### 1. 내려받기

```bash
git clone https://github.com/dotori-007/mai-blur.git
```

또는 GitHub의 **Code → Download ZIP**으로 받아 압축을 풉니다.

### 2. 실행

폴더 안의 **`start.bat`**을 더블클릭합니다.

> `start.bat`은 처음 실행할 때 다음을 자동으로 합니다.
> 1. Python 3.10 이상이 있는지 확인하고, 없으면 설치할지 묻습니다.
> 2. `.venv` 가상 환경을 만들고 필요한 패키지를 설치합니다.
> 3. FFmpeg가 있는지 확인하고, 없으면 설치할지 묻습니다.
> 4. 프로그램 창을 엽니다.
>
> 다음부터는 바로 창이 열립니다. 업데이트 후 문제가 생기면 `setup.bat`을 한 번 실행해 다시 설치하세요.

---

## 사용 방법

```mermaid
flowchart LR
    A["1. 녹화<br/>파일 넣기 · 화면 배치 고르기"] --> B["2. 확인<br/>읽은 값 확인 · 수정"]
    B --> C["3. 블러<br/>얼굴 영역 그리기"]
    C --> D["4. 내보내기<br/>곡별 · 게임 단위 영상"]
```

### 1단계: 녹화

- 녹화 파일(.mp4 .mkv .mov)을 창에 끌어다 놓거나 **파일 선택** / **폴더 선택**으로 넣습니다.
- 여러 파일은 파일 이름의 시각 순서대로 이어서 분석합니다 (예: `2026 11 16 04 40 49.mp4`). 이름에 시각이 없으면 파일 수정 시각을 씁니다.
- **화면 배치**를 고릅니다. 기본은 `woorigame2`이고, 다른 오락실이라면 **새 배치 만들기**로 각 화면에 상자를 맞춰 저장합니다.
- **분석 시작**을 누릅니다. 전에 분석한 녹화라면 **분석 결과 열기**로 바로 불러옵니다.

### 2단계: 확인

- 읽은 곡 목록이 나오고, 확실하지 않은 값이 표시됩니다.
- 곡명은 물론 판정표 전체도 **판정표 (전체)**에서 직접 고칠 수 있습니다.
- 확인할 값이 없으면 이 단계는 자동으로 건너뜁니다.

### 3단계: 블러

- 카메라 화면 위에 얼굴이 지나가는 곳을 모두 덮도록 그립니다.
- 아래 썸네일로 다른 장면을 넘겨 보며 빠진 곳이 없는지 확인한 뒤 **저장하고 다음**을 누릅니다.

### 4단계: 내보내기

| 선택 | 결과 |
| :--- | :--- |
| 곡별 | 곡마다 한 파일 (곡 소개 ~ 결과 화면 + 결과 카드) |
| 게임 단위 | 게임마다 한 파일 + "오늘의 기록" 요약 + 챕터 파일 `..._chapters.txt` |
| 둘 다 | 곡별과 게임 단위를 모두 만듭니다 (기본) |

- 저장 폴더는 기본으로 녹화 폴더의 `output`이며 **변경**으로 바꿀 수 있습니다.
- 만드는 중에는 진행 막대 옆 **X**로 멈출 수 있고, 다 만들면 **폴더 열기**로 결과를 봅니다.

---

## 데이터 저장 위치

| 내용 | 위치 |
| :--- | :--- |
| 분석 결과 | 녹화 폴더의 `analysis.json`, `analysis_assets/` |
| 만든 영상 | 녹화 폴더의 `output/` (변경 가능) |
| 블러 영역 | `%LOCALAPPDATA%\maiblur\presets\` |
| 화면 배치 | `%LOCALAPPDATA%\maiblur\layouts\` |
| 곡 목록, 앨범 아트 | `%LOCALAPPDATA%\maiblur\cache\` |

- 처음 분석할 때 곡 목록과 앨범 아트를 받습니다 (약 116 MB). 이후에는 캐시를 쓰고 곡 목록이 오래되면 새로 받습니다.
- 인터넷이 안 되면 캐시로 분석하고, 캐시도 없으면 곡명 없이 분석합니다.
- 결과 카드는 Windows에 들어 있는 Edge(WebView2)로 그립니다.

---

## 명령어로 쓰기 (CLI)

GUI와 같은 일을 명령어로도 할 수 있습니다. `.venv\Scripts\activate`로 가상 환경을 켠 뒤 실행합니다.

```bash
mai-blur analyze <녹화 파일 또는 폴더>... [--layout 이름] [--out 경로] [--no-prompt]
mai-blur render analysis.json [--mode song|game|both] [--preset 이름] [--out 폴더] [--force]
```

- `render`는 GUI 3단계에서 저장한 블러 영역을 씁니다.
- 확실하지 않은 값이 남아 있으면 `render`는 영상을 만들지 않습니다. 확인 후 다시 실행하거나 `--force`를 붙입니다.

---

## 프로젝트 구조

```
mai-blur/
├── start.bat / setup.bat     더블클릭 실행 / 설치
├── src/maiblur/
│   ├── analyze.py            녹화 분석 (화면 판별 → 기록 읽기)
│   ├── readers.py            결과·곡 소개 화면에서 값 읽기
│   ├── render.py, export.py  FFmpeg로 블러 영상과 결과 카드 만들기
│   ├── cards.py              결과 카드 / 오늘의 기록 HTML
│   ├── layouts/              기본 화면 배치 (woorigame2)
│   └── gui/                  pywebview 창 프로그램 (web/ 화면)
├── tests/                    pytest (테스트 화면은 카메라를 가린 이미지)
└── tools/                    개발용 도구
```

---

## 개발 및 테스트

```bash
.venv\Scripts\python -m pip install -e .[gui,dev]
.venv\Scripts\python -m pytest -m "not network"
```

- 실제 녹화로 하는 느린 테스트(`-m slow`)는 원본이 있는 폴더를 `MAIBLUR_SAMPLES` 환경 변수로 지정해서 실행합니다.
- 원본 녹화, 분석 결과, 만든 영상은 커밋하지 않습니다 (`.gitignore`).

---

## 라이선스

MIT License (c) 2026 dotori-007. 자세한 내용은 [LICENSE](LICENSE)를 보세요.

- maimai는 SEGA의 상표이며, 이 프로젝트는 SEGA와 관련 없는 개인 팬 프로젝트입니다.
- 곡 목록과 앨범 아트는 공개 곡 데이터에서 받아 개인 PC에만 저장하며, 저장소에는 포함하지 않습니다.
- 포함된 글꼴(Inter, Outfit, JetBrains Mono)은 SIL Open Font License를 따릅니다 (`src/maiblur/gui/web/fonts/`).
