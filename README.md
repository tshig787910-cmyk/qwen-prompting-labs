# Qwen 小模型提示工程实验

三个可直接运行的 Jupyter Notebook，用 **Qwen2.5-0.5B-Instruct** 在 CPU 上完成三组实验：一组比较推理提示，一组比较 JSON 结构化输出，还有一份教材第 6 章的完整复刻。所有单元已在本地执行，输出随 Notebook 一起提交，GitHub 可以直接渲染。

| Notebook | 内核 | 内容 |
| --- | --- | --- |
| [01-reasoning-study.ipynb](01-reasoning-study.ipynb) | `study` | 两步提示链、三种提示同题对照、五次采样与投票 |
| [02-json-qwen-json.ipynb](02-json-qwen-json.ipynb) | `qwen-json` | 三种 JSON 生成方式、逐层校验、四个人工反例 |
| [第6章_提示工程_Qwen复刻.ipynb](第6章_提示工程_Qwen复刻.ipynb) | `study` | 教材第 6 章完整复刻：基础生成、采样参数、复杂提示、上下文学习、提示链、CoT、Self-Consistency、ToT、JSON 示例与语法约束 |

---

## 01 · 推理提示：提示链、CoT 与投票

**文件**：[01-reasoning-study.ipynb](01-reasoning-study.ipynb)  
**内核**：`study`（Python 3.12 / transformers 5.24.1 / CPU）  
**模型**：`Qwen/Qwen2.5-0.5B-Instruct`

### 实验设计

1. **两步提示链**：第一步让模型为“课堂笔记转复习卡片”的课程助手拟产品名和口号；第二步把第一步的真实输出原样拼进提示，要求沿用名称写推介词。重点是观察第二步实际收到的提示，以及名称、功能是否被忠实传递。
2. **同一道题，三种提示**：固定模型、题目和贪心解码，只改变提示——直接回答、有示例 CoT、零样本 CoT。评价时分开看两件事：最终数值是否正确，末行是否严格符合“答案：整数”。
3. **Self-Consistency**：对同一个零样本 CoT 提示做五次采样（temperature 0.8、top_p 0.95，仅改变随机种子），保留五次原文，再按末行明确写出的答案计票；并列最高票或没有有效票时弃权。

### 结果速览

| 实验 | 观察 |
| --- | --- |
| 两步提示链 | 第二步沿用了“知识笔记转化器”，但推介词增加了“一键操作”“效率倍增”等原始描述中没有的功能——名称被保留，功能边界没有被保留。 |
| 直接回答 | 输出 `答案：15`，数值错误；末行格式严格通过。 |
| 有示例 CoT | 数值正确（9），但末行是 `答案是“9”。`，严格末行格式失败。 |
| 零样本 CoT | 数值正确（9），但先输出 `答案：整数`，末行是 `所以答案是9个苹果。`，严格末行格式失败。 |
| 五次采样投票 | 五个种子分别提取到 `47 / 未解析 / 15 / 未解析 / 9`；三个数值各一票，两次未解析，最高票并列，投票弃权。 |

> 单题只演示行为，不足以比较提示方法的平均效果。投票实验同时暴露了两个问题：小模型单次采样很不稳定；末行答案的解析规则会直接影响可计票数。

### 截图：第二步实际收到的提示与三种回答

![两步提示链：第二步实际收到的提示](docs/01-prompt-chain.png)

![同一道题的三种提示与原文回答](docs/01-three-prompts.png)

<details>
<summary>展开：五次采样原文与投票结果</summary>

![五次采样与投票](docs/01-self-consistency.png)

</details>

---

## 02 · JSON 生成与逐层校验

**文件**：[02-json-qwen-json.ipynb](02-json-qwen-json.ipynb)  
**内核**：`qwen-json`（llama-cpp-python 0.3.19 CPU / GGUF Q4_K_M）  
**模型**：`Qwen2.5-0.5B-Instruct-GGUF` 的 `qwen2.5-0.5b-instruct-q4_k_m.gguf`

### 实验设计

同一道苹果题、同一份 GGUF 权重、同样的贪心设置，比较三种让模型输出 `{"remaining": <整数>}` 的方式：

1. **仅提示**：文字要求“只输出一个 JSON 对象，只含字段 remaining”。
2. **JSON 对象模式**：`response_format={"type": "json_object"}`，只约束“是 JSON 对象”。
3. **字段语法**：在 JSON 对象模式上再给 JSON Schema，由后端把键名、必填和整数类型转换成采样语法；数字本身仍由模型计算。

随后对整段回复做三层检查：

1. `json.loads` 能否解析完整回复（同时拒绝 `NaN`、`Infinity` 等非标准常量）；
2. 顶层是否为对象、键集合是否恰好为 `{"remaining"}`、值是否为 `int`；
3. 数值是否等于题目独立算出的答案（23 − 20 + 6 = 9）。

### 结果速览

| 生成方式 | 原文 | JSON 解析 | 字段/类型 | 数值 |
| --- | --- | --- | --- | --- |
| 仅提示 | Markdown 围栏包裹的 `{"remaining": 13}` | 失败 | 未检验 | 未检验 |
| JSON 对象 | `{"remaining": 13}` | 通过 | 通过 | 失败（13 ≠ 9） |
| 字段语法 | `{"remaining": 13}` | 通过 | 通过 | 失败（13 ≠ 9） |

三次生成都把答案算成了 13。Schema 能保证“长得对”，不能保证“算得对”；数值校验必须单独做。

四个人工反例刻意独立于模型输出，用来隔离每一层检查：

| 反例 | 输入 | JSON 解析 | 字段/类型 | 数值 |
| --- | --- | --- | --- | --- |
| 多余说明 | `结果是 {"remaining": 9}` | 失败 | 未检验 | 未检验 |
| 数值是字符串 | `{"remaining":"9"}` | 通过 | 失败 | 未检验 |
| 格式对但算错 | `{"remaining":8}` | 通过 | 通过 | 失败 |
| 全部正确 | `{"remaining":9}` | 通过 | 通过 | 通过 |

### 截图：三种生成方式与逐层校验

![三种 JSON 生成方式](docs/02-json-modes.png)

![逐层校验与四个人工反例](docs/02-validation.png)

---

## 03 · 第 6 章完整复刻

**文件**：[第6章_提示工程_Qwen复刻.ipynb](第6章_提示工程_Qwen复刻.ipynb)  
**内核**：`study`（本机实际运行；transformers 5.24.1 / CPU）  
**模型**：`Qwen/Qwen2.5-0.5B-Instruct`；语法约束段使用同型号 FP16 GGUF

这一份按教材第 6 章的顺序复刻全部代码实验，和 01/02 的“定点实验”互补：01 聚焦推理提示，02 聚焦 JSON 校验，03 把基础调用、采样参数、上下文学习、提示链、CoT、Self-Consistency、ToT 和输出校验串成一条完整流程。

### 内容

1. 基础调用、聊天模板、temperature/top_p 对照。
2. 复杂提示组件与上下文学习（Gigamuru / screeg）。
3. 提示链：产品名/口号 → 推介词。
4. 标准提示 vs 有示例 CoT vs 零样本 CoT。
5. Self-Consistency：15 次采样，从末行提取答案并投票。
6. 思维树：用一次提示模拟三位专家讨论。
7. 输出校验：零样本 JSON、单样本 JSON 模板、JSON 对象语法约束。

### 结果速览

- Self-Consistency：15 次采样中，11 个网球得 10 票，21 个网球得 1 票，4 次未提取；多数结果为 11（10/15）。
- 零样本 JSON：输出带 Markdown 围栏和解释，需要额外清洗。
- 单样本 JSON：按四个字段返回，结构明显更稳定。
- 语法约束：`response_format={"type": "json_object"}` 的输出可被 `json.loads` 解析。
- ToT 段是“单次调用模拟专家讨论”，不是真正的多次树搜索；小模型输出质量有限，但能看出方法形状。

### 运行提示

- 默认优先读取 ModelScope 缓存；可用 `QWEN_MODEL_DIR` 指向本地 Hugging Face 格式目录。
- 语法约束段优先使用 `LLAMA_SERVER_PATH`、`E:\Qwen\runtime\llama-server.exe` 或 PATH 中的 `llama-server`；找不到时回退到 `llama-cpp-python`。
- 03 依赖本机已有的 `llama-server` 或兼容的 `llama-cpp-python`；如果只想快速复现重点，先看 01/02。

---

## Windows 兼容性说明

这台机器原有的 **llama-cpp-python 0.3.38** 在初始化时触发 Windows 非法指令错误（`0xc000001d`，`STATUS_ILLEGAL_INSTRUCTION`）。实际跑通的是官方 **0.3.19 CPU wheel**。

`02-json-qwen-json.ipynb` 的第一个代码单元会处理这个问题：

1. 在独立子进程里执行 `import llama_cpp; llama_cpp.llama_backend_init()`，避免原生库崩溃直接带走内核；
2. 只有当返回码命中 `0xc000001d`，且平台是 Windows x64 + CPython 3.12 时，才下载官方 0.3.19 wheel；
3. 用 `pip install --target .llama-cpp-0.3.19-cp312 --no-index --no-deps` 装到当前目录，不改动原 conda 环境；
4. 通过 `sys.path` 优先加载兼容版本，并检查已加载模块的位置；如果内核里已经加载了旧版，会提示重启内核。

首次运行需要联网下载 wheel；如果本机安装本来就能初始化，则完全跳过下载。

---

## 运行方式

### 01 · study 内核

```bash
python -m pip install torch transformers jupyterlab
jupyter lab
```

打开 `01-reasoning-study.ipynb`，选择 `study` 内核，从上到下运行。模型默认从 ModelScope 缓存读取；也可以设置 `QWEN_MODEL_PATH` 指向本地 Hugging Face 格式目录。

### 02 · qwen-json 内核

```bash
python -m pip install jupyterlab huggingface_hub
jupyter lab
```

打开 `02-json-qwen-json.ipynb`，选择 `qwen-json` 内核，从上到下运行。首个单元会探测并（必要时）安装兼容版 llama-cpp-python；模型单元优先读取当前目录的 `qwen2.5-0.5b-instruct-q4_k_m.gguf`，找不到时用 `huggingface_hub` 下载，也可以用 `QWEN_GGUF_PATH` 指定本地文件。

### 03 · 第 6 章完整复刻

打开 `第6章_提示工程_Qwen复刻.ipynb`，选择 `study` 内核，从上到下运行。基础部分只需要 transformers；最后的 JSON 语法段优先调用本机 `llama-server`，没有时回退 `llama-cpp-python`，并可用 `QWEN_GGUF_PATH` 指定 GGUF。

### 本机内核位置

| 内核 | Python |
| --- | --- |
| `study` | `D:\conda-envs\study\python.exe` |
| `qwen-json` | `D:\conda-envs\qwen-json\python.exe` |

模型权重和兼容依赖目录不提交到仓库：前者体积大，后者可由首个单元自动准备。采样实验固定了种子，但不同 CPU、推理后端和库版本仍可能产生不同文本；Notebook 中保留的是本机这次运行的原文。

---

## 文件

```text
.
├── 01-reasoning-study.ipynb
├── 02-json-qwen-json.ipynb
├── 第6章_提示工程_Qwen复刻.ipynb
├── README.md
├── .gitignore
└── docs/
    ├── 01-prompt-chain.png
    ├── 01-three-prompts.png
    ├── 01-self-consistency.png
    ├── 02-json-modes.png
    └── 02-validation.png
```

## 参考

- [Hands-On Large Language Models · 第 6 章 Notebook](https://github.com/HandsOnLLM/Hands-On-Large-Language-Models/tree/main/chapter06)
- [Qwen2.5-0.5B-Instruct 模型卡](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- [Qwen2.5-0.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF)
- [Self-Consistency Improves Chain of Thought Reasoning](https://arxiv.org/abs/2203.11171)
- [Tree of Thoughts](https://arxiv.org/abs/2305.10601)
- [llama-cpp-python 文档](https://llama-cpp-python.readthedocs.io/en/latest/)
- [llama.cpp JSON Schema 支持范围](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md)
