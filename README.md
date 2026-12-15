# LocalMind-SLM

[![License: MIT](https://img.shields.io/badge/License-MIT-2f6f4f?style=flat-square)](LICENSE)
[![CI](https://github.com/teight-spec/LocalMind-SLM/actions/workflows/ci.yml/badge.svg)](https://github.com/teight-spec/LocalMind-SLM/actions/workflows/ci.yml)

**基于 Apple Silicon MLX 的本地阅读笔记整理与检索工具**：笔记是纯 Markdown + YAML Frontmatter，可直接用 Obsidian 打开；结构化卡片抽取与知识库问答均在本机完成，无需外部 API。

![LocalMind-SLM 架构示意](docs/assets/architecture.svg)

*示意图：展示 Markdown vault、混合检索、MLX 推理、三阶段解析与评估的分工，不是界面截图。*

## 30 秒入口

- **跑起来**：按下方「本地运行」建 venv、`pip install -r requirements.txt`，再 `uvicorn backend.app:app --host 127.0.0.1 --port 8765`（需要 Apple Silicon Mac，首次会下载约 900MB 基座权重）
- **跑测试**：`python -m unittest discover -s tests -v`
- **看评测口径**：下方「数据集与评测结果」。**注意样本很小**：12 条未见测试集、单机 M4 16GB，只按 pilot 结果解读，不外推为通用能力结论
- **先读什么**：`backend/retriever.py`（混合检索）、`backend/slm_engine.py`（Base/LoRA 路由）、`backend/evaluator.py`（忠实度核验）
- **许可证**：[MIT](LICENSE)

---

## 核心设计

- **扁平 Markdown 存储**：参考 Reor 的本地优先思路，抽取出的标题、领域分类、核心论点、原文摘录与标签直接写回 `.md` 文件头部，支持拖拽导入 `.md` / `.txt`，可直接用 Obsidian 打开，不做私有数据库锁定。
- **混合检索与知识星图**：内置 BM25 + 中英文二元词（Bigram）TF-IDF 余弦加权检索（`backend/retriever.py`），自动召回相似旧笔记、生成交互式知识星图（`/api/graph`），并在问答时标注命中的本地文件名。
- **单基座双模式路由与实时流式推理**：基于 `mlx-community/Qwen2.5-1.5B-Instruct-4bit`，结构化卡片抽取挂载本地微调的 LoRA 权重，开放式 RAG 问答切回原版 Instruct 基座并通过 FastAPI SSE + `mlx_lm.stream_generate` 逐字流式输出（实时统计 TTFT 首字延迟）；界面支持 **Base vs. LoRA 同屏对决（Arena）**。
- **确定性忠实度核验与 DPO 数据飞轮**：借鉴 RAGAS / Promptfoo 的 Faithfulness 思路，在 `backend/evaluator.py` 中对每张生成卡片做原文引用命中率与摘要忠实度打分（Grade A/B/C）；配套 `training/dpo_prep.py` 自动从 Eval 错题中挖掘 `(prompt, chosen, rejected)` 偏好对（已挖掘 13 组至 `data/dpo_pairs.jsonl`）。

## 数据集与评测结果

数据构建脚本 `data_pipeline/build_dataset.py` 对 62 篇跨 6 个领域（`AI与工程`、`产品与商业`、`文学与艺术`、`心理学与认知`、`经济与社会`、`历史与哲学`）的源笔记做 SHA-256 去重与 `ReadingCard` Schema 校验，按领域分层切分为训练集 132 条（含指令句式变换）、验证集 6 条、独立测试集 12 条（详见 `data/dataset_stats.json`）。

在 Apple M4（16GB 统一内存）上对 12 条未见测试集运行零后处理严格评测（直接对原始输出执行 `json.loads()` 与 Pydantic 校验，不剥离代码块，完整记录见 `eval_results/benchmark_report.json`）：

| 指标 | 原始基座 (Untuned) | LoRA 微调后 | 变化 |
| :--- | :---: | :---: | :---: |
| Raw JSON 合法率 | 0.0% (0/12) | **100.0%** (12/12) | +100.0 pp |
| Pydantic Schema 合规率 | 0.0% (0/12) | **100.0%** (12/12) | +100.0 pp |
| 6 领域分类准确率 | 58.3% (7/12) | **91.7%** (11/12) | +33.4 pp |
| 必填字段完整率 | 98.8% | **100.0%** | +1.2 pp |
| 单篇平均耗时 / 吞吐 | 2.80s (90.3 tok/s) | **2.75s (83.8 tok/s)** | -0.05s |

误差观察：未微调的 1.5B 基座在 12 条样本中均包裹了 Markdown 代码块或输出了顶层数组 `[...]`，导致严格解析全部失败；LoRA 微调后格式问题消除，剩余 1 条分类偏差出现在跨学科样本（“叙事谬误”在 `心理学与认知` 与 `历史与哲学` 之间边界模糊）。此外 1.5B 参数量在处理具体历史人名细节时偶有泛化失真，系统已在推理层接入 `evaluator.py` 实时忠实度核验，并通过 `training/dpo_prep.py` 自动沉淀出 13 组 DPO 偏好对用于二阶段对齐。

> 口径提醒：以上是 12 条未见样本、单机单次的 pilot 结果；13 组 DPO 偏好对只够跑通流程，不足以声称已对齐。引用时请保留样本量与硬件条件。

## 目录结构

```text
├── adapters/localmind_lora/   # MLX LoRA 微调权重与训练配置记录
├── backend/
│   ├── app.py                 # FastAPI v2.0 路由（抽取/同屏对决/星图/SSE流式问答/上传）
│   ├── slm_engine.py          # MLX 推理封装、Base/LoRA 热切换与 stream_generate 流式生成
│   ├── evaluator.py           # 零外部 API 原文引用核验与忠实度评分引擎（Faithfulness）
│   ├── retriever.py           # BM25 + N-Gram TF-IDF 本地混合检索
│   └── vault.py               # Markdown + YAML Frontmatter 读写管理
├── data/                      # train / valid / test JSONL、统计摘要与挖掘的 dpo_pairs.jsonl
├── data_pipeline/             # Pydantic ReadingCard 定义、去重与分层切分管线
├── eval_results/              # 实测基准对比报告 benchmark_report.json
├── frontend/index.html        # 明暗双主题本地 Web 界面（知识库/星图/流式问答/Eval Diff）
├── tests/test_core.py         # 覆盖 Schema、忠实度核验、检索、图谱与 API 的单元测试
├── training/                  # LoRA 配置、训练、严格评测与 DPO 错题挖掘脚本
└── vault/                     # 示例 Markdown 笔记
```

## 本地运行

环境要求：Apple Silicon Mac（建议 16GB 及以上内存），Python 3.10+。首次推理或评测会自动从 Hugging Face 下载约 900MB 的 `Qwen2.5-1.5B-Instruct-4bit` 基座权重。

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 运行单元测试
python -m unittest discover -s tests -v

# 启动本地服务（仓库已内置训练好的 LoRA 权重与评测结果）
uvicorn backend.app:app --host 127.0.0.1 --port 8765
```

浏览器访问 `http://127.0.0.1:8765` 即可使用。如需从头复现数据切分、LoRA 微调、基准评测与 DPO 样本构建：

```bash
python data_pipeline/build_dataset.py
python training/train_lora.py
python training/eval_benchmark.py
python training/dpo_prep.py
```

## License

原创代码与文档：[MIT](LICENSE) © 2026 teight-spec。

- `data/` 与 `vault/` 中的数据集由本仓库作者的阅读笔记生成；LoRA 权重（`adapters/localmind_lora/`）派生自 [mlx-community/Qwen2.5-1.5B-Instruct-4bit](https://huggingface.co/mlx-community/Qwen2.5-1.5B-Instruct-4bit)（Apache-2.0）。
- 第三方依赖保留各自许可，详见 [NOTICE.md](NOTICE.md)。
