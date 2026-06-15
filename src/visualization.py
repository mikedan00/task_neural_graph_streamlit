from __future__ import annotations

import math
import random

import plotly.graph_objects as go

from .task_graph import TaskNeuralGraph

TYPE_COLOR = {
    "search": "#4d9de0",
    "analyze": "#3dba8c",
    "write": "#9b7fe8",
    "execute": "#e05c5c",
    "plan": "#e8a838",
    "classify": "#e07490",
    "summarize": "#3ab8c4",
    "validate": "#82c146",
    "transform": "#4d9de0",
    "decide": "#e8a838",
    "general": "#aaaaaa",
}


def make_layout(graph: TaskNeuralGraph) -> dict[str, tuple[float, float]]:
    groups: dict[str, list] = {}
    for node in graph.nodes.values():
        groups.setdefault(node.task_type, []).append(node)
    if not groups:
        return {}
    positions: dict[str, tuple[float, float]] = {}
    for group_index, task_type in enumerate(groups):
        base_angle = 2 * math.pi * group_index / max(len(groups), 1)
        members = groups[task_type]
        for member_index, node in enumerate(members):
            spread = 2 * math.pi * member_index / max(len(members), 1) * 0.35
            angle = base_angle + spread
            radius = 2.2 + node.activation_count * 0.08
            positions[node.node_id] = (
                radius * math.cos(angle) + random.uniform(-0.05, 0.05),
                radius * math.sin(angle) + random.uniform(-0.05, 0.05),
            )
    return positions


def plot_graph(graph: TaskNeuralGraph, title: str = "TaskNeuralGraph"):
    positions = make_layout(graph)
    fig = go.Figure()
    if not positions:
        fig.update_layout(title="학습 데이터가 없습니다.")
        return fig

    for link in graph.links.values():
        if link.source_id not in positions or link.target_id not in positions:
            continue
        x0, y0 = positions[link.source_id]
        x1, y1 = positions[link.target_id]
        fig.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line={"width": max(1, link.weight * 6), "color": "rgba(120,120,120,0.55)"},
                hoverinfo="text",
                text=f"{link.source_id} → {link.target_id}<br>weight={link.weight:.2f}<br>success={link.success_rate:.0%}",
                showlegend=False,
            )
        )

    for task_type in sorted({node.task_type for node in graph.nodes.values()}):
        nodes = [node for node in graph.nodes.values() if node.task_type == task_type]
        fig.add_trace(
            go.Scatter(
                x=[positions[node.node_id][0] for node in nodes],
                y=[positions[node.node_id][1] for node in nodes],
                mode="markers+text",
                marker={
                    "size": [18 + node.activation_count * 3 for node in nodes],
                    "color": TYPE_COLOR.get(task_type, TYPE_COLOR["general"]),
                    "line": {"width": 1, "color": "white"},
                },
                text=[node.task_type for node in nodes],
                textposition="top center",
                name=task_type,
                hovertext=[
                    f"{node.description}<br>reliability={node.reliability_score:.2f}<br>activation={node.activation_count}"
                    for node in nodes
                ],
                hoverinfo="text",
            )
        )
    fig.update_layout(title=title, height=600, margin={"l": 20, "r": 20, "t": 50, "b": 20})
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def plot_weight_distribution(graph: TaskNeuralGraph):
    weights = [link.weight for link in graph.links.values()]
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=weights, nbinsx=20, name="link weight"))
    fig.update_layout(title="링크 가중치 분포", xaxis_title="Weight", yaxis_title="Count", height=360)
    return fig
