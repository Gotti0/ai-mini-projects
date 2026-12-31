# uv 가상환경 설정

모든 명령어는 기존 `ai-mini-projects` 프로젝트의 최상위 폴더에서 실행합니다.

## 1. pyproject.toml 정리

기존 `uv init --package`로 생성된 `src/` 폴더를 삭제합니다. 단, 직접 작성한 코드가 없는 경우에만 삭제합니다.

`pyproject.toml`을 다음 내용으로 변경합니다.

```toml
[project]
name = "ai-mini-projects"
version = "0.1.0"
description = "멀티캠퍼스 AI 엔지니어 트랙 미니 프로젝트 모음"
readme = "README.md"
requires-python = ">=3.11"
dependencies = []
```

기존 `[build-system]` 등 패키지 배포용 설정은 제거합니다. `README.md` 파일이 존재하는지도 확인합니다.

## 2. Python 버전 확인

기존에 생성된 `.python-version` 파일을 열어 다음과 같이 설정되어 있는지 확인합니다.

```text
3.11
```

이미 `3.11`이라면 별도의 설정 명령어는 필요하지 않습니다. 다른 버전이라면 `3.11`로 수정합니다.

## 3. 가상환경 생성 및 패키지 설치

```bash
uv add pandas numpy matplotlib scikit-learn ipykernel joblib
```

명령어를 실행하면 다음 작업이 자동으로 진행됩니다.

- `.venv/` — 가상환경 생성 및 패키지 설치
- `pyproject.toml` — 패키지 의존성 기록
- `uv.lock` — 패키지 버전 잠금

## 4. VS Code Jupyter 커널 설정

Jupyter Notebook을 열고 오른쪽 위 **Select Kernel → Python Environments**에서 `ai-mini-projects/.venv`에 해당하는 Python 3.11 환경을 선택합니다.

커널 이름은 환경에 따라 `ai-mini-projects`, `.venv` 등으로 표시될 수 있습니다.

## 5. Git 관리

`.gitignore`에 다음 항목이 포함되어 있는지 확인합니다.

```gitignore
.venv/
.ipynb_checkpoints/
```

**GitHub에 업로드할 파일**

- `pyproject.toml`
- `uv.lock`
- `.python-version`
- `.gitignore`
- `README.md`

`.venv/` 폴더는 GitHub에 업로드하지 않습니다.

환경 설정을 마쳤다면 해당 파일들을 Commit하고 Push합니다.

---

# AI Mini Projects

AI 엔지니어 과정에서 진행하는 미니프로젝트의
구현 과정과 실험 결과, 의사결정을 기록하는 저장소입니다.

## Mini Project 01

- 목표: AI 모델을 실험하고 결과를 분석하여
  적절한 방법을 선택하는 능력 기르기

  ### 프로젝트 자료

- [실험 코드](mini-project-01/code/)
- [실험 결과](mini-project-01/results/)
- [회귀 데이터 분석](mini-project-01/docs/01_regression_data_analysis.md)
- [회귀 모델 실험 및 오류 분석](mini-project-01/docs/01_regression_model_analysis.md)
- [분류 데이터 분석](mini-project-01/docs/02_classification_data_analysis.md)
- [분류 모델 실험 및 오류 분석](mini-project-01/docs/02_classification_model_analysis.md)
- [핵심 의사결정(ADR)](mini-project-01/docs/adr.md)

## Mini Project 02

- 목표: 사전학습된 모델의 성능을 직접 평가하고 실험 결과를 바탕으로 적절한 설정 또는 검색 방식을 선택하는 능력 기르기
- 진행 방식: CV와 NLP 중 하나를 선택하여 진행

### CV — YOLO 객체 탐지 모델의 성능 평가 및 최적 설정 선택

- [실험 코드](mini-project-02/code/CV_YOLO26_MiniProject.ipynb)
- [데이터 분석](mini-project-02/docs/01_cv_data_analysis.md)
- [모델 실험 및 오류 분석](mini-project-02/docs/01_cv_model_analysis.md)

### NLP — BERT 기반 한국어 의미 검색 시스템 개발 및 성능 비교

- [실험 코드](mini-project-02/code/NLP_BERT_MiniProject_Student.ipynb)
- [데이터 분석](mini-project-02/docs/02_nlp_data_analysis.md)
- [모델 실험 및 오류 분석](mini-project-02/docs/02_nlp_model_analysis.md)

### 공통 의사결정 기록

- [핵심 의사결정(ADR)](mini-project-02/docs/ADR.md)

## Mini Project 03

- 목표: 이전 파인튜닝 실험 결과를 근거로 학습 데이터와 학습 방식을 정하고, 개선 가설 검증과 독립 테스트를 거쳐 업무 도입 여부를 판단하는 능력 기르기

### SLM — 은행 고객 문의 자동 분류 모델 개발

- [진행 안내](mini-project-03/README.md)
- [실험 코드](mini-project-03/code/SLM_Qwen_MiniProject.ipynb)
- [실험 결과](mini-project-03/results/practice/)
- [데이터 분석](mini-project-03/docs/01_slm_data_analysis.md)
- [모델 실험 및 오류 분석](mini-project-03/docs/01_slm_model_analysis.md)
- [핵심 의사결정(ADR)](mini-project-03/docs/ADR.md)

### 핵심 성과

Qwen2.5-0.5B-Instruct를 학습 데이터 3,000건으로 LoRA 파인튜닝한 `R1_e3`이 독립 테스트에서 세 업무 기준을 모두 충족해 도입하기로 결정했습니다.

| 지표 | 업무 기준 | 원본 모델 (검증) | `R1_e3` (검증) | `R1_e3` (독립 테스트) |
|---|---:|---:|---:|---:|
| 보안 사고 누락률 | 6% 이하 | 45.14% | 3.47% | 3.24% |
| 일반 문의의 보안 오분류율 | 1.2% 이하 | 6.95% | 0.27% | 0.60% |
| 일반 문의 정확도 | 97% 이상 | 72.92% | 98.43% | 97.78% |

- 학습 중 최대 GPU 할당 메모리는 8.317GiB로 제한(13GiB)을 지켰습니다.
- 보안 학습 문항을 450건에서 592건으로 늘린 2차 실험은 보안 누락이 5건에서 4건으로 줄었지만, 미리 정한 기준(2건 이하)에 못 미쳐 판단을 보류했습니다.
- 독립 테스트의 보안 문의가 216건뿐이어서 누락률의 95% 신뢰구간은 약 1.6~6.5%입니다. 그래서 보안이 아닌 부서로 분류된 문의를 다시 확인하는 절차를 도입 조건으로 두었습니다.

### 문서 관리 원칙

- 실험별 상세 분석은 번호가 붙은 analysis 문서에 기록합니다.
- 주요 기술적 선택과 근거는 프로젝트별 ADR 문서에 요약합니다.
- 프로젝트 결과가 완성되면 이 README에 핵심 성과를 정리합니다.