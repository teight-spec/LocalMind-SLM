"""Strict Pydantic schema for structured reading-note knowledge cards."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field

ALLOWED_DOMAINS = (
    "AI与工程",
    "产品与商业",
    "文学与艺术",
    "心理学与认知",
    "经济与社会",
    "历史与哲学",
)

DomainType = Literal[
    "AI与工程",
    "产品与商业",
    "文学与艺术",
    "心理学与认知",
    "经济与社会",
    "历史与哲学",
]


class ReadingCard(BaseModel):
    """Structured knowledge card extracted strictly offline by LocalMind-SLM."""

    title: str = Field(..., min_length=2, max_length=40, description="精炼的卡片标题")
    domain: DomainType = Field(..., description="所属领域，必须从预设枚举中选择")
    summary: str = Field(..., min_length=15, max_length=160, description="一句话核心摘要")
    core_arguments: list[str] = Field(
        ..., min_length=2, max_length=4, description="2-4条核心论点"
    )
    key_quotes: list[str] = Field(
        ..., min_length=1, max_length=3, description="1-3句值得保留的原文金句或关键表述"
    )
    tags: list[str] = Field(
        ..., min_length=2, max_length=5, description="2-5个短标签，便于本地图谱关联"
    )
    action_items: list[str] = Field(
        ..., min_length=1, max_length=3, description="1-3条可落地的思考启发或后续行动"
    )


SYSTEM_PROMPT = (
    "你是 LocalMind-SLM，一个运行在端侧的中文私人知识与阅读整理助手。"
    "请将用户提供的阅读笔记或摘录提炼为严格合法的 JSON 对象（不要输出任何 Markdown 代码块或多余解释），"
    "必须包含且仅包含以下字段："
    "title（字符串）、"
    "domain（只能是以下之一：AI与工程、产品与商业、文学与艺术、心理学与认知、经济与社会、历史与哲学）、"
    "summary（一句话核心摘要）、"
    "core_arguments（2-4条核心论点数组）、"
    "key_quotes（1-3句原文关键句数组）、"
    "tags（2-5个短标签数组）、"
    "action_items（1-3条延伸思考或行动建议数组）。"
)
