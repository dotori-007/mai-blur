# mai-blur

maimai DX 플레이 녹화를 분석해 곡별 기록(곡명, 보면, 달성률, 랭크, 판정, 이전 최고 등)을
JSON으로 저장하고(`analyze`), 그 결과로 카메라의 얼굴을 블러 처리한 곡별·게임별 영상과
결과 카드를 만듭니다(`render`).

## 설치

Python 3.10 이상.

```
pip install -e .
```

## 사용법

```
python -m maiblur analyze <녹화 파일 또는 폴더>...
mai-blur analyze <녹화 파일 또는 폴더>...        (설치 후 같은 명령)
```

녹화 시작 시각은 `2026 11 16 04 40 49.mp4` 같은 파일 이름에서 읽고, 이름에 시각이 없으면
파일 수정 시각으로 짐작합니다. 폴더를 주면 그 안의 녹화(.mp4 .mkv .mov)를 모두 시간순으로
분석합니다.

| 옵션 | 설명 |
| --- | --- |
| `--layout 이름` | 화면 구성 (기본 `woorigame2`, 또는 레이아웃 .json 경로) |
| `--out 경로` | 결과 JSON 경로 (기본 `analysis.json`; 그림은 옆의 `analysis_assets/`) |
| `--no-prompt` | 확실하지 않은 값을 묻지 않고 표에 `?`로 표시만 함 |
| `--refresh-songs` | 곡 목록을 새로 받기 |

## 곡 목록과 캐시

곡 목록과 앨범 아트는 `%LOCALAPPDATA%\maiblur\cache`에 저장됩니다. 처음 실행할 때 앨범 아트를
한 번에 받아 둡니다(약 116 MB). 그 뒤로는 캐시를 쓰고, 곡 목록은 오래되면 새로 받습니다.
인터넷이 안 되면 캐시로, 캐시도 없으면 곡명 없이 분석합니다.

## 확인 질문

분석이 끝나면 결과 표를 보여 주고, 읽은 값이 확실하지 않은 항목만 하나씩 묻습니다
(Enter = 읽은 값 그대로). 그다음 "틀린 값이 있으면 수정하시겠어요? [y/N]"에서 y를 누르면
곡 번호와 항목을 골라 어떤 값이든 고칠 수 있습니다. 질문 중 Ctrl-C를 눌러도 그때까지 입력한
값은 저장됩니다.

`--no-prompt`를 주거나 터미널이 아닌 곳에서 실행하면 묻지 않고, 확실하지 않은 값은 표에 `?`로,
JSON의 `"doubtful"`에 남깁니다.

## 결과 JSON 직접 고치기

`analysis.json`은 텍스트 편집기로 직접 고쳐도 됩니다(UTF-8). 랭크를 `null`로 두면 달성률로
다시 계산합니다. 고친 파일은 다음 분석이 덮어쓰지 않고 `analysis-1.json`처럼 새 이름으로
저장합니다.

## 영상 만들기 (render)

```
mai-blur render analysis.json [--mode song|game|both] [--preset 이름] [--edit-blur] [--out 폴더] [--force]
```

FFmpeg가 필요합니다(`winget install Gyan.FFmpeg`). 결과 카드는 Windows에 들어 있는 Edge로
그립니다.

- 처음 실행하면 카메라 화면에서 얼굴이 자주 나오는 곳을 찾아 블러 영역을 제안하고, 영역 창을
  엽니다. 드래그로 추가·이동·크기 조절, Delete 삭제, ←/→ 다른 장면, `f` 얼굴 자동 블러 켜기/끄기,
  Enter 저장, Esc 취소. 저장한 영역은 `%LOCALAPPDATA%\maiblur\presets\기본.json`에 남아 다음부터
  그대로 쓰입니다. 다시 고치려면 `--edit-blur`.
- 고정 영역이 주된 보호입니다. 얼굴 자동 인식(YuNet)은 옆얼굴·안경을 잘 놓쳐 보조로만 씁니다.
  영역 밖에서 얼굴이 잡힌 구간만 추가로 블러합니다.
- `--mode song`: 곡마다 한 파일(인트로~결과 화면 + 결과 카드 4초).
  `--mode game`: 게임(크레딧)마다 한 파일 + 마지막에 오늘의 기록 5초 + YouTube 챕터
  `..._chapters.txt`. 기본은 둘 다.
- 확실하지 않은 값이 남아 있으면 내보내지 않습니다. `analyze`로 확인하거나 `--force`.
- 인코더는 NVENC/QSV/AMF 중 되는 것을, 없으면 libx264를 씁니다.

## 저장소에 올리지 않는 것

원본 녹화 파일과 분석 결과(`analysis*.json`, `analysis_assets/`, 앨범 아트)는 커밋하지
않습니다(`.gitignore`). 실제 녹화로 하는 느린 테스트(`-m slow`)는 원본이 있는 폴더를
`MAIBLUR_SAMPLES` 환경 변수로 지정해 실행합니다.
