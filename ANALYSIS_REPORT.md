# TaskNeuralGraph Colab 노트북 상세 분석 보고서

## 1. 원본 노트북 구조

첨부 노트북 `TaskNeuralGraph_Colab (1).ipynb`는 총 30개 셀로 구성되어 있으며, 기능상 다음 12개 블록으로 나뉩니다.

| 구분 | 원본 셀 | 핵심 내용 | 전환 처리 |
|---|---:|---|---|
| 환경 설치/경로 | 1 | Colab/Google Drive 경로, Plotly 설치 | `.env`, `data/` 경로, `requirements.txt`로 대체 |
| 핵심 그래프 엔진 | 2 | `TaskNode`, `TaskLink`, `ExecutionTrace`, `TaskNeuralGraph` | `src/task_graph.py`로 모듈화 |
| 로그 분해기 | 3 | OpenClaw/Hermes/generic 로그를 원자 Task로 분해 | `src/decomposer.py`로 모듈화 |
| 에이전트 어댑터 | 4 | OpenClaw/Hermes 어댑터, 공통 Coordinator | `src/adapters.py`로 모듈화 |
| 데모 데이터 | 5 | KOSPI/시장/이메일 샘플 로그 | `src/sample_logs.py`로 분리 |
| 학습 실행 | 6 | 성공/실패 trace 학습, Fast Path 등록 | Streamlit “데모 학습” 탭으로 전환 |
| Plotly 시각화 | 7 | 그래프/가중치 분포 | `src/visualization.py`, Streamlit chart로 전환 |
| 플랜 조회 | 8 | Fast Path/유사 경험/무경험 플랜 출력 | Streamlit “Fast Path 조회” 탭으로 전환 |
| Continual Learning | 9 | trace 임계치/야간 재학습 스케줄러 | `src/scheduler.py`로 분리 |
| LLM 학습 데이터 | 10 | SFT/DPO/RAG export | `src/training_pipeline.py`, 다운로드 버튼으로 전환 |
| 커스텀 로그 학습 | 11 | JSON 직접 입력/업로드 | Streamlit “커스텀 로그 학습” 탭으로 전환 |
| 자체 테스트 | 12 | 7개 단위 테스트 | `tests/test_core.py`로 전환 |

## 2. 원본 핵심 알고리즘

### 2.1 TaskNode

`TaskNode`는 최소 업무 단위입니다. 주요 필드는 다음과 같습니다.

- `task_type`: search, analyze, write, execute, plan, classify, summarize, validate, transform, decide 등
- `description`: 업무 설명
- `keywords`: 검색/유사도용 키워드
- `success_count`, `fail_count`: 성공/실패 활성화 횟수
- `avg_duration_ms`: 이동평균 수행시간
- `activation_count`: 노드 활성화 횟수

신뢰도는 성공률에 활성화 빈도 보너스를 더해 산정합니다.

### 2.2 TaskLink

`TaskLink`는 업무 흐름에서 노드 간 방향성 연결입니다. 원본은 이를 신경망의 시냅스처럼 처리합니다.

- 성공 시: `weight += lr × (1 - weight)`
- 실패 시: `weight -= lr × weight × 0.5`
- 기본 학습률: `0.15`
- 가중치 범위: `0.01 ~ 1.0`

### 2.3 ExecutionTrace

에이전트의 실제 수행 결과입니다. `task_sequence`, `link_sequence`, `success`, `total_duration_ms`, `agent_name`, `goal` 등을 저장합니다.

### 2.4 Fast Path

동일 목표가 성공 trace로 3회 이상 반복되면 가장 빠른 성공 경로를 Fast Path로 캐싱합니다. 이후 같은 목표가 들어오면 계획 단계를 다시 하지 않고 검증된 실행 경로를 즉시 반환합니다.

## 3. VS Code/Streamlit 전환 설계

원본 Colab은 셀 실행 순서에 의존하고, `/content` 및 `google.colab.files.download()` 등 Colab 전용 코드가 포함되어 있었습니다. 전환본은 다음 기준으로 재설계했습니다.

1. **셀 의존 제거**: 모든 핵심 클래스를 독립 모듈로 분리했습니다.
2. **로컬/배포 공통 경로**: `data/task_graph.json`, `data/llm_training/`로 통일했습니다.
3. **토큰 보안**: `HF_TOKEN`은 `.env` 또는 Streamlit Secrets에서만 읽습니다.
4. **HF Router fallback**: 사용자가 지정한 `HF_ROUTER_MODEL`과 `HF_MODEL_CANDIDATES`를 순서대로 호출합니다.
5. **UI 중심 워크플로우**: 데모 학습, JSON 학습, Fast Path 조회, 시각화, LLM 분석, 학습 데이터 내보내기를 탭으로 구성했습니다.

## 4. 생성된 프로젝트 구조

```text
task_neural_graph_streamlit/
├─ app.py
├─ requirements.txt
├─ .env.example
├─ .streamlit/
│  └─ secrets.toml.example
├─ data/
│  └─ .gitkeep
├─ src/
│  ├─ __init__.py
│  ├─ adapters.py
│  ├─ decomposer.py
│  ├─ llm.py
│  ├─ sample_logs.py
│  ├─ scheduler.py
│  ├─ task_graph.py
│  ├─ training_pipeline.py
│  └─ visualization.py
└─ tests/
   └─ test_core.py
```

## 5. HF_TOKEN / Hugging Face Router 구현

`src/llm.py`는 Hugging Face Router의 OpenAI 호환 Chat Completions 엔드포인트를 사용합니다.

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=HF_TOKEN,
)
completion = client.chat.completions.create(
    model="google/gemma-4-26B-A4B-it:deepinfra",
    messages=[...],
)
```

구현상 모델 후보는 다음 순서로 fallback 됩니다.

1. `HF_ROUTER_MODEL`
2. `HF_MODEL_CANDIDATES`의 쉼표 구분 후보

각 후보가 실패하면 다음 후보로 넘어가고, 모든 후보가 실패하면 오류 목록을 UI에 표시합니다.

## 6. 기존 Colab 대비 개선점

| 항목 | 기존 Colab | 전환본 |
|---|---|---|
| 실행 방식 | 셀 순차 실행 | `streamlit run app.py` |
| 저장 경로 | `/content`, Google Drive 선택 | `data/task_graph.json` |
| 다운로드 | Colab `files.download()` | Streamlit 다운로드 버튼 |
| 코드 구조 | 단일 노트북 | 모듈형 Python 패키지 |
| LLM 호출 | 학습 데이터 export 중심 | HF Router 실시간 플랜 감사/요약 추가 |
| 배포 | Colab 전용 | VS Code 로컬 + Streamlit Cloud 가능 |
| 테스트 | 노트북 unittest | `pytest` 기반 테스트 |
| 보안 | 토큰 설정 없음 | `.env`/Secrets 방식 |

## 7. 운영상 주의점

- `HF_TOKEN`은 GitHub에 올리지 마세요.
- Streamlit Cloud에서는 `.streamlit/secrets.toml` 파일을 업로드하지 말고, 앱 Settings → Secrets에 내용을 붙여넣으세요.
- Hugging Face 모델 후보 문자열은 실제 Router에서 사용 가능한 모델/프로바이더 조합이어야 합니다. 실패하면 후보 fallback이 작동합니다.
- 이 앱은 에이전트 실행 결과를 학습하는 메모리/플래닝 계층입니다. 실제 OpenClaw/Hermes API 호출은 각 플랫폼의 SDK/API에 맞춰 hook을 연결해야 합니다.
