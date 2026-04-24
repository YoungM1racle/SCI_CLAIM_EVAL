# SciClaimEval Subtask 1 复现说明

这套文件的目标是帮你用 `OpenRouter API + Qwen3-VL-30B-A3B-Thinking` 跑通 `SciClaimEval Subtask 1`。

先说最重要的一句：

官方网页公布了 `Qwen3-VL-30B-A3B` 的 baseline 分数，但截至我写这份说明时，官方仓库里没有公开这条 baseline 的完整 prompt、完整推理脚本和全部细节设置。所以你现在能做的是：

1. 先做一个“尽量贴近官方”的复现版本。
2. 在这个版本上调 prompt 和参数，去逼近官网分数。

这很正常，不是你做错了。

## 1. 你现在手里需要有什么

你已经有：

- `OpenRouter API key`

你还需要：

- `Python 3`
- `SciClaimEval` 数据集

## 2. 先准备数据

官方开发集地址：

- [https://huggingface.co/datasets/alabnii/sciclaimeval-shared-task](https://huggingface.co/datasets/alabnii/sciclaimeval-shared-task)

比赛官网：

- [https://sciclaimeval.github.io/](https://sciclaimeval.github.io/)

推荐的数据目录结构：

```text
C:\Users\young\Documents\Playground\
  sciclaimeval_task1_openrouter.py
  sciclaimeval_task1_eval.py
  README_sciclaimeval_qwen_openrouter.md
  sciclaimeval-shared-task\
    data\
      dev_task1_release.json
      figures\...
      tables_png\...
      tables\...
      papers\...
```

如果你下载后看到的开发集 JSON 文件名和这里不完全一样，也没关系。

- 只要它是 `Subtask 1` 的开发集 JSON
- 并且里面有 `claim_id / claim / caption / evi_path / label`

你把命令里的文件路径替换成你自己的实际文件名就行。

注意：

- 公开开发集页面里能确认 `evi_path` 这类字段是相对 `data` 目录的。
- 例如样例里会出现 `tables_png/dev/val_tab_0001.png` 和 `papers/dev/ml_2403.19137.json`。
- 所以脚本里的 `--data-root` 应该指向 `...\\sciclaimeval-shared-task\\data`。

如果你不知道怎么下数据，最简单是直接去 Hugging Face 页面手动下载，或者用 git / Git LFS 把数据仓库拉下来。

## 3. 设置 OpenRouter API key

PowerShell 当前窗口临时设置：

```powershell
$env:OPENROUTER_API_KEY="你的_openrouter_key"
```

如果你关掉终端就失效，这是正常的。

## 4. 先小规模试跑 3 条

先不要一口气跑完整个开发集，先试 3 条，确认路径、API、输出格式都没问题。

```powershell
python .\sciclaimeval_task1_openrouter.py `
  --input-json "C:\Users\young\Documents\Playground\sciclaimeval-shared-task\data\dev_task1_release.json" `
  --data-root "C:\Users\young\Documents\Playground\sciclaimeval-shared-task\data" `
  --output-json "C:\Users\young\Documents\Playground\pred_task1_qwen30b_trial.json" `
  --raw-jsonl "C:\Users\young\Documents\Playground\pred_task1_qwen30b_trial_raw.jsonl" `
  --model "qwen/qwen3-vl-30b-a3b-thinking" `
  --max-tokens 4000 `
  --limit 3 `
  --resume
```

跑完以后你应该会得到：

- 一个预测文件 `pred_task1_qwen30b_trial.json`
- 一个调试文件 `pred_task1_qwen30b_trial_raw.jsonl`

## 5. 跑完整开发集

如果上一步没报错，再跑完整开发集：

```powershell
python .\sciclaimeval_task1_openrouter.py `
  --input-json "C:\Users\young\Documents\Playground\sciclaimeval-shared-task\data\dev_task1_release.json" `
  --data-root "C:\Users\young\Documents\Playground\sciclaimeval-shared-task\data" `
  --output-json "C:\Users\young\Documents\Playground\pred_task1_qwen30b_dev.json" `
  --raw-jsonl "C:\Users\young\Documents\Playground\pred_task1_qwen30b_dev_raw.jsonl" `
  --model "qwen/qwen3-vl-30b-a3b-thinking" `
  --max-tokens 4000 `
  --resume
```

## 6. 本地评测

跑完以后，用本地评测脚本看分数：

```powershell
python .\sciclaimeval_task1_eval.py `
  --gold "C:\Users\young\Documents\Playground\sciclaimeval-shared-task\data\dev_task1_release.json" `
  --pred "C:\Users\young\Documents\Playground\pred_task1_qwen30b_dev.json"
```

你会看到两块结果：

- `Individual`
- `Pair`

其中最重要的是：

- `pair_accuracy`

因为官网明确写了 `Subtask 1` 的主指标是 `claim pair accuracy`。

## 7. 这份脚本现在默认用了什么参数

脚本默认模型：

- `qwen/qwen3-vl-30b-a3b-thinking`

默认采样参数：

- `temperature=0.6`
- `top_p=0.95`
- `top_k=20`
- `presence_penalty=0.0`
- `repetition_penalty=1.0`
- `seed=1234`
- `max_tokens=4000`

这些值不是我随便拍脑袋定的，它们来自 Qwen 官方仓库里 `Qwen3-VL` 的 “Evaluation Reproduction / Generation Hyperparameters / Thinking models”，其中我把官方的 `out_seq_length=40960` 改成了更适合当前任务成本与稳定性的 `max_tokens=4000`。

## 8. 如果你想更稳一点，可以改成更像分类器的设置

虽然上面的默认参数更贴近 Qwen 官方评测口径，但对二分类任务，很多时候更稳定的做法是降低随机性。

你可以试这个版本：

```powershell
python .\sciclaimeval_task1_openrouter.py `
  --input-json "C:\Users\young\Documents\Playground\sciclaimeval-shared-task\data\dev_task1_release.json" `
  --data-root "C:\Users\young\Documents\Playground\sciclaimeval-shared-task\data" `
  --output-json "C:\Users\young\Documents\Playground\pred_task1_qwen30b_dev_temp0.json" `
  --model "qwen/qwen3-vl-30b-a3b-thinking" `
  --max-tokens 4000 `
  --temperature 0 `
  --top-p 1 `
  --top-k 1 `
  --presence-penalty 0 `
  --repetition-penalty 1 `
  --seed 3407 `
  --resume
```

这版通常更适合“只要输出 Supported 或 Refuted”的任务。

## 9. 为什么你可能复现不到官网 77.1 / 54.8

主要有 6 个常见原因：

1. 官方没有公开完整 baseline prompt。
2. 官方没有公开是否额外使用了 paper text、表格源码、更多清洗规则。
3. OpenRouter 的上游 provider 路由可能和官方本地推理环境不同。
4. 多模态模型对图片缩放、provider 差异、采样参数都比较敏感。
5. `pair_accuracy` 很容易受少量样本波动影响。
6. 官网分数不一定就是你现在手头这个开发集直接跑出来的分数。

所以你的目标应该是：

- 第一阶段：先完整跑通。
- 第二阶段：先拿到一组可评测结果。
- 第三阶段：通过 prompt 和参数调优去接近官网数字。

## 10. 我建议你的调参顺序

不要同时改很多东西，按下面顺序来：

1. 先跑默认参数。
2. 再跑 `temperature=0` 的稳定版。
3. 比较 `include-context auto` 和 `include-context always`。
4. 再试 `--include-paper-for-other-sources`。
5. 最后再试 `--include-original-table-text`。

为什么这么排：

- 前两步主要测“随机性”。
- 中间两步主要测“文本上下文的帮助”。
- 最后一步会引入额外表格源码信息，不一定算最纯粹的 PNG baseline。

## 11. 你可能会遇到的报错

### 401 / unauthorized

通常是 API key 没设好，或者 key 写错了。

先重新执行：

```powershell
$env:OPENROUTER_API_KEY="你的_openrouter_key"
```

### 402 / payment required 或余额不足

说明 OpenRouter 账户余额不够，先去充值或换模型。

### 429 / rate limit

说明请求太快了。

可以把：

- `--sleep-seconds 0.5`

改大一点，比如：

```powershell
--sleep-seconds 2
```

### 找不到图片

这通常是 `--data-root` 指错了。

一定要让：

- `--data-root`

指向 `data` 目录，而不是仓库根目录。

## 12. 正式提交文件长什么样

最终提交格式是一个 JSON 数组，类似这样：

```json
[
  {
    "claim_id": "val_tab_0001",
    "pred_label": "Supported"
  },
  {
    "claim_id": "val_tab_0002",
    "pred_label": "Refuted"
  }
]
```

这和官方仓库的示例格式是一致的。

## 13. 下一步你最应该做什么

如果你是第一次跑，最推荐你按这个顺序：

1. 把开发集下载到本地。
2. 设置 `OPENROUTER_API_KEY`。
3. 先 `--limit 3` 试跑。
4. 成功后跑完整 dev。
5. 用 `sciclaimeval_task1_eval.py` 看分数。
6. 再决定要不要做 prompt 调优。

## 14. 官方参考资料

- SciClaimEval 官网: [https://sciclaimeval.github.io/](https://sciclaimeval.github.io/)
- 官方开发集: [https://huggingface.co/datasets/alabnii/sciclaimeval-shared-task](https://huggingface.co/datasets/alabnii/sciclaimeval-shared-task)
- 官方评测仓库: [https://github.com/SciClaimEval/sciclaimeval-shared-task](https://github.com/SciClaimEval/sciclaimeval-shared-task)
- OpenRouter Quickstart: [https://openrouter.ai/docs/quick-start](https://openrouter.ai/docs/quick-start)
- OpenRouter Image Inputs: [https://openrouter.ai/docs/guides/overview/multimodal/images](https://openrouter.ai/docs/guides/overview/multimodal/images)
- OpenRouter Parameters: [https://openrouter.ai/docs/api/reference/parameters](https://openrouter.ai/docs/api/reference/parameters)
- Qwen3-VL 官方仓库: [https://github.com/QwenLM/Qwen3-VL](https://github.com/QwenLM/Qwen3-VL)
