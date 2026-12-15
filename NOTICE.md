# 第三方材料与来源说明

本仓库的原创代码与文档以 [MIT](LICENSE) 发布（© 2026 teight-spec）。以下内容不适用 MIT，保留各自许可。

## 基座模型

`adapters/localmind_lora/` 中的 LoRA 权重是在 [mlx-community/Qwen2.5-1.5B-Instruct-4bit](https://huggingface.co/mlx-community/Qwen2.5-1.5B-Instruct-4bit) 之上微调得到的，该模型是 [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) 的 4-bit MLX 转换版，两者均以 Apache License 2.0 分发，许可归各自作者。基座权重不包含在本仓库中，首次运行时从 Hugging Face 下载。

## 数据集

`data/*.jsonl` 与 `vault/*.md` 由本仓库作者自己的阅读笔记生成（共 62 篇源笔记，`vault/` 保留其中 6 篇作为示例）。这些笔记是作者本人的概括与评论；其中出现的对已出版作品的简短引用，权利仍归各自权利人。

## 运行时依赖

MLX、mlx-lm、FastAPI、Pydantic 以及 `requirements.txt` 中的其他依赖保留各自许可，本仓库没有内置它们的源码。
