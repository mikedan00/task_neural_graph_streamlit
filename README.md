# TaskNeuralGraph Streamlit

첨부 Colab 노트북을 VS Code 로컬 실행 및 Streamlit 배포가 가능하도록 모듈화한 버전입니다.

- OpenClaw / Hermes 실행 로그 학습
- TaskNode / TaskLink 기반 업무 흐름 그래프 저장
- Hebbian 강화학습 방식 링크 가중치 업데이트
- 반복 성공 목표의 Fast Path 즉시 반환
- SFT / DPO / RAG 학습 데이터 내보내기
- Hugging Face `HF_TOKEN` 기반 LLM 플랜 감사/요약

## 1. 로컬 실행

```powershell
cd task_neural_graph_streamlit
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
notepad .env
streamlit run app.py
```

`.env` 파일에서 토큰을 설정합니다.

```env
LLM_ENGINE=hf_api
HF_TOKEN=hf_여기에_허깅페이스_토큰
HF_ROUTER_MODEL=google/gemma-4-26B-A4B-it:deepinfra
HF_MODEL_CANDIDATES=google/gemma-4-26B-A4B-it:deepinfra,google/gemma-4-26B-A4B-it:novita,google/gemma-4-31B-it:deepinfra,google/gemma-4-31B-it:together,Qwen/Qwen3.5-9B:together,Qwen/Qwen2.5-7B-Instruct:together
```

## 2. Streamlit Cloud 배포

1. 이 폴더를 GitHub 저장소에 업로드합니다.
2. Streamlit Cloud에서 새 앱을 만들고 `app.py`를 지정합니다.
3. App Settings → Secrets에 다음 값을 입력합니다.

```toml
LLM_ENGINE = "hf_api"
HF_TOKEN = "hf_여기에_허깅페이스_토큰"
HF_ROUTER_MODEL = "google/gemma-4-26B-A4B-it:deepinfra"
HF_MODEL_CANDIDATES = "google/gemma-4-26B-A4B-it:deepinfra,google/gemma-4-26B-A4B-it:novita,google/gemma-4-31B-it:deepinfra,google/gemma-4-31B-it:together,Qwen/Qwen3.5-9B:together,Qwen/Qwen2.5-7B-Instruct:together"
LLM_TEMPERATURE = "0.2"
LLM_MAX_TOKENS = "1200"
```

실제 `secrets.toml` 또는 `.env` 파일은 GitHub에 올리지 마세요.

## 3. 주요 사용 흐름

1. **데모 학습** 탭에서 `Fast Path 데모 세트 일괄 학습`을 클릭합니다.
2. **Fast Path 조회** 탭에서 `KOSPI 상위 20개 종목 내일 주가 방향 예측`을 조회합니다.
3. 3회 이상 성공 학습된 목표는 `fast_path`로 반환됩니다.
4. **시각화** 탭에서 노드/링크 그래프와 링크 가중치 분포를 확인합니다.
5. **LLM 분석** 탭에서 HF Router 모델로 플랜 감사/요약을 실행합니다.
6. **내보내기** 탭에서 SFT/DPO/RAG 학습 데이터를 생성하고 다운로드합니다.

## 4. 커스텀 로그 형식

### OpenClaw 형식

```json
{
  "task": "목표",
  "success": true,
  "total_duration_ms": 5000,
  "steps": [
    {"tool": "web_search", "tool_input": "검색어", "tool_output": "결과", "duration_ms": 500, "success": true},
    {"tool": "analyze", "tool_input": "분석 대상", "tool_output": "완료", "duration_ms": 1500, "success": true}
  ]
}
```

### Hermes 형식

```json
{
  "initial_query": "목표",
  "status": "completed",
  "total_duration_ms": 9000,
  "actions": [
    {"action": "collect_data", "params": "입력", "observation": "결과", "duration_ms": 1000, "status": "success"}
  ]
}
```

## 5. 테스트

```powershell
pytest -q
```

## 6. 파일 설명

| 파일 | 설명 |
|---|---|
| `app.py` | Streamlit UI |
| `src/task_graph.py` | 핵심 그래프/학습 엔진 |
| `src/decomposer.py` | 로그 → 원자 Task 분해기 |
| `src/adapters.py` | OpenClaw/Hermes/Coordinator 어댑터 |
| `src/llm.py` | HF_TOKEN 기반 Hugging Face Router 호출 |
| `src/training_pipeline.py` | SFT/DPO/RAG 데이터 export |
| `src/visualization.py` | Plotly 그래프 생성 |
| `src/sample_logs.py` | 데모 로그 |
| `tests/test_core.py` | 핵심 동작 테스트 |
| `ANALYSIS_REPORT.md` | 원본 노트북 분석 보고서 |
