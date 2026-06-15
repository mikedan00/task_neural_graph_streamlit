from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.adapters import MultiAgentCoordinator
from src.llm import DEFAULT_CANDIDATES, DEFAULT_MODEL, LLMSettings, summarize_plan_with_llm
from src.sample_logs import DEMO_LOGS
from src.training_pipeline import LLMTrainingPipeline
from src.visualization import plot_graph, plot_weight_distribution

load_dotenv()

APP_DIR = Path(__file__).parent
DATA_DIR = APP_DIR / "data"
GRAPH_PATH = DATA_DIR / "task_graph.json"
EXPORT_DIR = DATA_DIR / "llm_training"

st.set_page_config(page_title="TaskNeuralGraph", page_icon="🧠", layout="wide")


def secret_or_env(name: str, default: str = "") -> str:
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return os.getenv(name, default)


def get_llm_settings() -> LLMSettings:
    return LLMSettings(
        engine=secret_or_env("LLM_ENGINE", "hf_api"),
        hf_token=secret_or_env("HF_TOKEN", ""),
        router_model=secret_or_env("HF_ROUTER_MODEL", DEFAULT_MODEL),
        model_candidates=secret_or_env("HF_MODEL_CANDIDATES", DEFAULT_CANDIDATES),
        temperature=float(secret_or_env("LLM_TEMPERATURE", "0.2")),
        max_tokens=int(secret_or_env("LLM_MAX_TOKENS", "1200")),
    )


@st.cache_resource(show_spinner=False)
def get_coordinator(db_path: str) -> MultiAgentCoordinator:
    return MultiAgentCoordinator(db_path=db_path)


def reload_coordinator() -> MultiAgentCoordinator:
    get_coordinator.clear()
    return get_coordinator(str(GRAPH_PATH))


def plan_rows(plan: dict) -> pd.DataFrame:
    rows = plan.get("plan") or plan.get("guided_steps") or plan.get("nodes") or []
    normalized = []
    for index, row in enumerate(rows):
        normalized.append(
            {
                "step": row.get("step", row.get("index", index) + 1),
                "type/tool": row.get("tool", row.get("action_type", row.get("type", ""))),
                "description": row.get("description", row.get("desc", "")),
                "reliability": row.get("expected_reliability", row.get("confidence", row.get("reliability", ""))),
            }
        )
    return pd.DataFrame(normalized)


DATA_DIR.mkdir(exist_ok=True)
EXPORT_DIR.mkdir(parents=True, exist_ok=True)
coord = get_coordinator(str(GRAPH_PATH))
settings = get_llm_settings()

with st.sidebar:
    st.header("⚙️ 설정")
    st.write(f"DB: `{GRAPH_PATH.relative_to(APP_DIR)}`")
    st.write(f"LLM_ENGINE: `{settings.engine}`")
    st.write(f"HF_TOKEN: {'설정됨' if settings.hf_token else '미설정'}")
    st.caption("토큰은 .env 또는 Streamlit Secrets에 저장하세요. 코드에는 넣지 않습니다.")
    if st.button("🔄 그래프 다시 로드"):
        coord = reload_coordinator()
        st.rerun()
    if st.button("🧹 그래프 초기화", type="secondary"):
        coord.graph.reset()
        reload_coordinator()
        st.rerun()

st.title("🧠 TaskNeuralGraph — 에이전트 업무 학습 그래프")
st.caption("OpenClaw/Hermes 실행 로그를 원자적 Task 노드와 링크로 학습하고, 반복 성공 경로를 Fast Path로 재사용합니다.")

stats = coord.get_stats()
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Nodes", stats["total_nodes"])
col2.metric("Links", stats["total_links"])
col3.metric("Traces", stats["total_traces"])
col4.metric("Fast Paths", stats["fast_paths"])
col5.metric("Avg Weight", stats["avg_link_weight"])

tabs = st.tabs(["분석 요약", "데모 학습", "커스텀 로그 학습", "Fast Path 조회", "시각화", "LLM 분석", "내보내기"])

with tabs[0]:
    st.subheader("노트북 → VS Code/Streamlit 전환 분석")
    st.markdown(
        """
        - 원본 Colab 노트북은 12개 기능 블록으로 구성되어 있습니다: 환경 설정, 핵심 그래프 엔진, 로그 분해기, OpenClaw/Hermes 어댑터, 데모 학습, Plotly 시각화, Fast Path 조회, 스케줄러, SFT/DPO/RAG 내보내기, 커스텀 로그 학습, 자체 테스트.
        - Colab 전용 요소(`/content`, Google Drive mount, `files.download`)는 제거하고 `data/task_graph.json`, `data/llm_training/` 경로로 로컬/배포 공통화했습니다.
        - 핵심 코드는 `src/` 하위 모듈로 분리했습니다. Streamlit 앱은 UI와 상태 관리만 담당합니다.
        - HF Router 호출은 `src/llm.py`에서 OpenAI 호환 엔드포인트 방식으로 구현했습니다.
        """
    )
    if stats["top_nodes"]:
        st.dataframe(pd.DataFrame(stats["top_nodes"]), use_container_width=True)

with tabs[1]:
    st.subheader("샘플 로그 학습")
    demo_name = st.selectbox("데모 로그 선택", list(DEMO_LOGS.keys()))
    repeat = st.number_input("반복 학습 횟수", min_value=1, max_value=10, value=1)
    agent_name, log, goal = DEMO_LOGS[demo_name]
    st.code(json.dumps(log, ensure_ascii=False, indent=2), language="json")
    if st.button("선택 데모 학습"):
        trace_ids = [coord.register_completion(agent_name, log, goal) for _ in range(int(repeat))]
        st.success(f"학습 완료: {', '.join(trace_ids)}")
        st.rerun()
    if st.button("Fast Path 데모 세트 일괄 학습"):
        for _ in range(3):
            coord.register_completion("openclaw", DEMO_LOGS["OpenClaw KOSPI 성공"][1], DEMO_LOGS["OpenClaw KOSPI 성공"][2])
        coord.register_completion("openclaw", DEMO_LOGS["OpenClaw KOSPI 실패"][1], DEMO_LOGS["OpenClaw KOSPI 실패"][2])
        for _ in range(2):
            coord.register_completion("hermes", DEMO_LOGS["Hermes 시장 분석"][1], DEMO_LOGS["Hermes 시장 분석"][2])
        for _ in range(2):
            coord.register_completion("openclaw", DEMO_LOGS["OpenClaw 이메일 분류"][1], DEMO_LOGS["OpenClaw 이메일 분류"][2])
        st.success("데모 세트 학습 완료")
        st.rerun()

with tabs[2]:
    st.subheader("커스텀 에이전트 로그 직접 학습")
    agent_name = st.selectbox("에이전트 형식", ["openclaw", "hermes", "generic"])
    uploaded = st.file_uploader("JSON 로그 파일 업로드", type=["json"])
    default_json = json.dumps(DEMO_LOGS["OpenClaw KOSPI 성공"][1], ensure_ascii=False, indent=2)
    text = st.text_area("또는 JSON 직접 입력", value=default_json, height=360)
    goal_override = st.text_input("목표명 수동 지정(비워두면 JSON에서 추론)")
    if st.button("커스텀 로그 학습"):
        try:
            payload = json.loads(uploaded.read().decode("utf-8") if uploaded else text)
            goal = goal_override or payload.get("task") or payload.get("initial_query") or payload.get("goal") or "custom goal"
            trace_id = coord.register_completion(agent_name, payload, goal)
            st.success(f"학습 완료: trace={trace_id}")
            st.rerun()
        except Exception as exc:
            st.error(f"JSON 처리 실패: {exc}")

with tabs[3]:
    st.subheader("경험 기반 플랜 조회")
    goal = st.text_input("목표", value="KOSPI 상위 20개 종목 내일 주가 방향 예측")
    target_agent = st.selectbox("출력 포맷", ["openclaw", "hermes", "raw"])
    if st.button("플랜 조회"):
        if target_agent == "raw":
            plan = coord.graph.plan_from_experience(goal)
        else:
            plan = coord.get_plan(goal, target_agent)
        st.session_state["last_goal"] = goal
        st.session_state["last_plan"] = plan
    if "last_plan" in st.session_state:
        plan = st.session_state["last_plan"]
        st.json(plan)
        rows = plan_rows(plan)
        if not rows.empty:
            st.dataframe(rows, use_container_width=True)

with tabs[4]:
    st.subheader("그래프 시각화")
    st.plotly_chart(plot_graph(coord.graph), use_container_width=True)
    st.plotly_chart(plot_weight_distribution(coord.graph), use_container_width=True)

with tabs[5]:
    st.subheader("HF_TOKEN 기반 LLM 플랜 분석")
    st.write(f"현재 모델: `{settings.router_model}`")
    st.caption("후보 모델은 실패 시 순차 fallback 됩니다.")
    if "last_plan" not in st.session_state:
        st.info("먼저 Fast Path 조회 탭에서 플랜을 조회하세요.")
    elif st.button("LLM으로 플랜 감사/요약"):
        with st.spinner("HF Router 호출 중..."):
            result = summarize_plan_with_llm(st.session_state.get("last_goal", ""), st.session_state["last_plan"], settings)
        if result.get("ok"):
            st.success(f"사용 모델: {result['model']}")
            st.markdown(result["content"])
        else:
            st.error("모든 후보 모델 호출 실패")
            st.code("\n".join(result.get("errors", [])))

with tabs[6]:
    st.subheader("SFT / DPO / RAG 데이터 내보내기")
    if st.button("학습 데이터 생성"):
        counts = LLMTrainingPipeline(coord.graph).export_all(str(EXPORT_DIR))
        st.success(f"생성 완료: {counts}")
    for file_name in ["sft_dataset.jsonl", "dpo_dataset.jsonl", "rag_knowledge_base.jsonl", "TRAINING_GUIDE.md"]:
        path = EXPORT_DIR / file_name
        if path.exists():
            st.download_button(
                label=f"다운로드: {file_name}",
                data=path.read_bytes(),
                file_name=file_name,
                mime="text/plain",
            )
