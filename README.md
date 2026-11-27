# 第 6 章 · 提示工程（Qwen2.5-0.5B 复刻）

**Notebook**：[第6章_提示工程_Qwen复刻.ipynb](第6章_提示工程_Qwen复刻.ipynb)  
**内核**：`study`（本机实际运行；transformers 5.24.1 / CPU）  
**模型**：`Qwen/Qwen2.5-0.5B-Instruct`；语法约束段使用同型号 FP16 GGUF

这份 Notebook 按 *Hands-On Large Language Models* 第 6 章的顺序复刻各代码实验，并把 Phi-3-mini 换成本地可运行的 **Qwen2.5-0.5B-Instruct**。Markdown、注释、提示词和摘要材料做了中文化，模型输出保留实际运行结果。

## 内容

1. 基础调用、聊天模板，以及 `temperature` / `top_p` 对输出的影响。
2. 复杂提示组件：角色、指令、背景、输出格式、受众、语气与原始材料。
3. 上下文学习：用 Gigamuru / screeg 的造句示例演示 one-shot。
4. 提示链：产品名与口号 → 推介词，观察第二步怎样消费第一步的输出。
5. 标准提示 vs 有示例 CoT vs 零样本 CoT。
6. Self-Consistency：同一道题采样 15 次，从每次回复末尾提取答案并投票。
7. 思维树：用一次提示模拟三位专家逐轮讨论。
8. 输出校验：零样本 JSON、单样本 JSON 模板，以及 JSON 对象语法约束。

## 结果速览

| 实验 | 观察 |
| --- | --- |
| Self-Consistency | 15 次采样中，11 个网球得 10 票，21 个网球得 1 票，4 次未提取；多数结果为 11（10/15）。 |
| 零样本 JSON | 输出带 Markdown 围栏和额外解释，需要先清洗才能解析。 |
| 单样本 JSON | 按 `description` / `name` / `armor` / `weapon` 四个字段返回，结构明显更稳定。 |
| 语法约束 JSON | `response_format={"type": "json_object"}` 的输出可被 `json.loads` 解析。 |
| 思维树 | 这里是“单次调用模拟专家讨论”，不是真正的多次树搜索；小模型输出质量有限，但能看出方法形状。 |

> 这些结果用于观察提示方法的行为，不是模型能力评测。换模型、量化版本或推理后端，文本和数值都可能变化。

## 运行

```bash
python -m pip install torch transformers huggingface-hub jupyterlab
jupyter lab
```

打开 Notebook 后选择 `study` 内核，从上到下运行。模型默认优先读取 ModelScope 缓存；也可以用 `QWEN_MODEL_DIR` 指向本地 Hugging Face 格式目录。

最后的 JSON 语法约束段优先调用本机 `llama-server`：

- 可用 `LLAMA_SERVER_PATH` 指定可执行文件；
- 找不到时回退到 `llama-cpp-python`；
- 可用 `QWEN_GGUF_PATH` 指定本地 GGUF 权重。

这台机器原有的 `llama-cpp-python 0.3.38` 在初始化时会触发 Windows 非法指令错误，因此实际运行改用本机已有的 `llama-server`。其他环境只要 llama.cpp 可用，不依赖这个路径。

模型权重和运行产物不提交到仓库：前者体积大，后者可由 Notebook 重新生成。

## 参考

- [Hands-On Large Language Models · 第 6 章 Notebook](https://github.com/HandsOnLLM/Hands-On-Large-Language-Models/tree/main/chapter06)
- [Qwen2.5-0.5B-Instruct 模型卡](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- [Qwen2.5-0.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF)
- [Self-Consistency Improves Chain of Thought Reasoning](https://arxiv.org/abs/2203.11171)
- [Tree of Thoughts](https://arxiv.org/abs/2305.10601)
- [llama-cpp-python 文档](https://llama-cpp-python.readthedocs.io/en/latest/)
- [llama.cpp JSON Schema 支持范围](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md)
