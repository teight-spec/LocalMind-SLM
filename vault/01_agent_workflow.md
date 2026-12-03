---
title: 高效 Agent 架构：优先可组合工作流
domain: AI与工程
tags:
  - Agent架构
  - Workflow
  - 工程落地
updated_at: '2026-12-02 09:00'
---

读完 Anthropic 的《Building Effective Agents》后最大的启发是：绝大多数业务场景根本不需要复杂的多智能体自治循环。真正能在生产环境稳定运行的，往往是可组合的确定性工作流（Prompt Chaining、Routing、Orchestrator-Workers）。

只有在任务步骤无法提前穷举、且每一步都强依赖环境动态反馈时，才值得引入真正的自治 Agent Loop；而且一旦引入，必须配套严格的护栏（Guardrails）、最大步数限制和 Token 成本熔断机制。
