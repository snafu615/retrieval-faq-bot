# 中文电商客服检索式问答系统（retrieval_chatbot）

一个**检索式**（非生成式）的中文电商客服问答系统。系统用课程项目自己在 ECD 语料上微调的
`BAAI/bge-small-zh-v1.5` 句向量模型**逐条**编码客户消息，在一个精选的电商客服知识库中按余弦相似度
检索，**原样返回**库中已有的历史客服回复；当最佳相似度低于开发集校准的阈值时明确弃答，不做任何
推测。每条消息独立检索、不拼接历史，因此答不了的追问会诚实弃答、不会继承上一条的答案；纯寒暄
（你好/谢谢/再见等）由前置规则直接回应，不进入检索。整个过程不联网、不生成文本，因此每一条回复
都可溯源、可审计。

## 仓库内容

| 路径 | 作用 |
|---|---|
| `model.py` | 共享句向量编码器（归一化 CLS 池化、左侧截断） |
| `prepare_data.py` / `download_data.py` | ECD 语料获取、规范化与审计 |
| `evaluate.py` | 官方候选协议下的召回/排序评测与冻结—微调对比 |
| `train.py` | 边际排序全参数微调、验证集选点、训练曲线 |
| `faq/` | 知识库构建、检索引擎、弃答阈值校准与独立评测 |
| `app.py` | Gradio 本地中文问答界面（逐条检索、寒暄前置规则、检索诊断） |
| `demo_kb_swap.py` + `demo_kb_swap/` | “知识库替换”演示：同一编码器、不同答案库的前后对比 |
| `ARCHITECTURE.md` | 概念—数学—代码三层架构与示意图蓝图 |
| `DATA_FINDINGS.md` | 语料审计与基线/微调实验记录 |
| `faq/*.md` | 响应库审计、知识库格式、检索评测等报告 |

## 未入库的大型产物

原始语料（`data/`）、预训练权重（`models/`）与实验输出（`results/`，含微调检查点与答案向量缓存）
因体积原因不随仓库分发，均可按下列命令重新获得或重新生成：

```sh
pip install -r requirements.txt
python download_data.py --full --output data/raw/full      # 官方 ECD 压缩包
python prepare_data.py --raw <解压目录> --output data/processed/full
hf download BAAI/bge-small-zh-v1.5 --local-dir models/bge-small-zh-v1.5
python train.py --full --epochs 3 --final-test --output results/finetune-full   # 微调检查点
python faq/build_faq.py --device cuda      # 生成答案向量缓存
python faq/eval_faq.py --tag finetuned     # 校准弃答阈值并评测
```

## 运行演示

```sh
python app.py                 # 本地 http://127.0.0.1:7860，默认 CPU 推理
python demo_kb_swap.py        # 知识库替换前后对比（无需重训练）
```

## 设计不变量

回复一律为知识库原文（逐字返回）；每条客户消息独立编码检索、不拼接历史（`CONTEXT_WINDOW = 1`），
答不了的追问只会弃答、不会继承上一条答案；纯寒暄由确定性前置规则回应，不污染检索空间；余弦相似度
仅作为检索得分记录，绝不渲染为置信度百分比；弃答阈值从开发集校准产物读取，缺失即报错而非回退；测试
集不参与选点。知识库为历史 ECD 客服回复或演示用自编策略，**不代表任何真实店铺的现行政策**。

## 引用

- ECD 语料：Zhang et al., *Modeling Multi-turn Conversation Using Deep Utterance Aggregation*, COLING 2018.
- 句向量模型：BAAI/bge-small-zh-v1.5（Hugging Face 模型卡）。
