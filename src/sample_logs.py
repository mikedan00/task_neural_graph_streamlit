OPENCLAW_KOSPI_OK = {
    "task": "KOSPI 상위 20개 종목 내일 주가 방향 예측",
    "agent_version": "openclaw-2.1",
    "success": True,
    "total_duration_ms": 12400,
    "steps": [
        {"tool": "web_search", "tool_input": "KOSPI 상위 20 시가총액", "tool_output": "종목 목록 반환", "duration_ms": 800, "success": True},
        {"tool": "fetch_financial_data", "tool_input": "OHLCV 데이터", "tool_output": "20종목 OHLCV", "duration_ms": 1200, "success": True},
        {"tool": "analyze_technical", "tool_input": "RSI/MACD/볼린저", "tool_output": "기술지표 완료", "duration_ms": 2100, "success": True},
        {"tool": "search_news", "tool_input": "금일 뉴스/공시", "tool_output": "뉴스 15건", "duration_ms": 900, "success": True},
        {"tool": "llm_analyze", "tool_input": "감성 분석", "tool_output": "긍정7/부정5", "duration_ms": 1800, "success": True},
        {"tool": "generate_prediction", "tool_input": "종합 예측", "tool_output": "UP12/DOWN5", "duration_ms": 3200, "success": True},
        {"tool": "create_report", "tool_input": "HTML 리포트", "tool_output": "report.html", "duration_ms": 2400, "success": True},
    ],
}

OPENCLAW_KOSPI_FAIL = {
    "task": "KOSPI 상위 20개 종목 내일 주가 방향 예측",
    "agent_version": "openclaw-2.0",
    "success": False,
    "total_duration_ms": 3200,
    "steps": [
        {"tool": "web_search", "tool_input": "KOSPI 시총 상위", "tool_output": "timeout", "duration_ms": 1700, "success": False},
        {"tool": "generate_prediction", "tool_input": "불완전 데이터", "tool_output": "low confidence", "duration_ms": 1500, "success": False},
    ],
}

HERMES_MARKET = {
    "initial_query": "KOSPI 시장 전체 분석 및 섹터별 흐름 파악",
    "model_version": "hermes-1.4",
    "status": "completed",
    "total_duration_ms": 9000,
    "actions": [
        {"action": "collect_index_data", "params": "KOSPI/KOSDAQ", "observation": "지수 데이터 수집", "duration_ms": 1000, "status": "success"},
        {"action": "classify_sector", "params": "업종별 등락률", "observation": "섹터 분류", "duration_ms": 1500, "status": "success"},
        {"action": "analyze_flow", "params": "기관/외인 수급", "observation": "수급 분석", "duration_ms": 2200, "status": "success"},
        {"action": "summarize_market", "params": "시장 요약", "observation": "핵심 요약", "duration_ms": 1800, "status": "success"},
        {"action": "write_report", "params": "마켓 리포트", "observation": "보고서 생성", "duration_ms": 2500, "status": "success"},
    ],
}

OPENCLAW_EMAIL = {
    "task": "중요 이메일 분류 및 긴급 처리 목록 추출",
    "agent_version": "openclaw-2.1",
    "success": True,
    "total_duration_ms": 4300,
    "steps": [
        {"tool": "fetch_email", "tool_input": "inbox unread", "tool_output": "42 emails", "duration_ms": 600, "success": True},
        {"tool": "classify_priority", "tool_input": "urgent/business/personal", "tool_output": "urgent 5", "duration_ms": 1200, "success": True},
        {"tool": "summarize", "tool_input": "urgent mails", "tool_output": "summary", "duration_ms": 1000, "success": True},
        {"tool": "create_todo", "tool_input": "처리 목록", "tool_output": "todo.md", "duration_ms": 1500, "success": True},
    ],
}

DEMO_LOGS = {
    "OpenClaw KOSPI 성공": ("openclaw", OPENCLAW_KOSPI_OK, OPENCLAW_KOSPI_OK["task"]),
    "OpenClaw KOSPI 실패": ("openclaw", OPENCLAW_KOSPI_FAIL, OPENCLAW_KOSPI_FAIL["task"]),
    "Hermes 시장 분석": ("hermes", HERMES_MARKET, HERMES_MARKET["initial_query"]),
    "OpenClaw 이메일 분류": ("openclaw", OPENCLAW_EMAIL, OPENCLAW_EMAIL["task"]),
}
