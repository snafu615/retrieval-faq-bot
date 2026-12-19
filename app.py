"""Local Gradio front end for the fine-tuned BGE FAQ retrieval engine.

The chatbot is retrieval-based: each customer message is encoded on its own by the
project's own encoder (model.Encoder, imported through faq/retrieval.py) and matched
by cosine similarity against the 38 cached FAQ answer vectors. The stored answer is
returned verbatim, with its category and provenance, or the fixed abstention message
is shown when the best score stays below the development-calibrated threshold.
Messages are deliberately not accumulated into a shared context, so an unanswerable
follow-up abstains instead of inheriting the previous turn's answer. Pure greetings and
acknowledgements ("你好", "谢谢", "好的") are answered by a deterministic pre-filter
before retrieval, since the policy-only knowledge base has no verbatim entry for them.
Nothing is generated, nothing is trained here and no external service is called.

Run with `python app.py`; the interface binds to 127.0.0.1 and is never shared.
"""
import argparse
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault('HF_HUB_OFFLINE', '1')          # runtime must not need the network
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'faq'))

import gradio as gr                                    # noqa: E402  (env set above)

from retrieval import ABSTENTION_MESSAGE, FAQRetriever, MODELS   # noqa: E402

EVAL_DIR = ROOT / 'results/faq/retrieval-eval'
DEFAULT_TAG = 'finetuned'
TAGS = ('finetuned', 'frozen')
MODEL_LABELS = {'finetuned': '微调 BGE（领域自适应，默认）',
                'frozen': '冻结 BGE（预训练基线）'}
MODEL_NOTES = {'finetuned': 'results/finetune-full-cluster-242280/best_model',
               'frozen': 'models/bge-small-zh-v1.5'}
CATEGORY_ZH = {'shipping': '物流发货', 'returns': '退换货', 'refunds': '退款',
               'product': '商品信息', 'payment': '支付方式', 'order': '订单处理',
               'aftersales': '售后服务', 'promotion': '优惠活动'}
TOP_K = 5              # candidates ranked per request, as in the evaluation
DIAGNOSTIC_K = 3       # candidates shown in the optional panel
CONTEXT_WINDOW = 1     # customer turns fed to the encoder: the current message only.
                       # Each question is matched independently against the self-contained
                       # knowledge-base entries. Two earlier designs were rejected after
                       # evaluation (app_window_compare.py / adaptive_check.py):
                       #  (a) echoing the retrieved answer back into the context pinned every
                       #      later retrieval to the previous answer, because a stored answer is
                       #      itself a KB entry;
                       #  (b) concatenating the previous user turn leaked that topic into
                       #      off-topic follow-ups, so an unanswerable question (e.g. "今天天气
                       #      怎么样") was wrongly answered with the previous turn's FAQ.
                       # A false answer on an unanswerable follow-up is worse than abstaining,
                       # so context is deliberately not accumulated. The visible chat history
                       # and the 清空对话 reset are unchanged; only retrieval is per-message.
PREVIEW = 28           # characters of an answer shown in the diagnostic panel
TITLE = '中文电商客服检索式问答系统'
INTRODUCTION = (
    '基于领域自适应句向量的检索式客服问答演示。系统用课程项目自己微调的 '
    'BAAI/bge-small-zh-v1.5 句向量模型逐条编码客户消息，在 38 条精选电商客服知识库中'
    '按余弦相似度检索，并**原样返回**库中已有的历史客服回复；低于校准阈值时明确弃答。'
    '纯寒暄（你好/谢谢/再见等）由前置规则直接回应，不进入检索。'
    '不是生成式大模型，也不联网。')
SCOPE = ('知识库为 38 条历史 ECD 客服回复（已按类目与来源标注），仅用于课程演示：'
         '它们不是任何真实店铺的现行政策，系统也无法查询实时订单、物流、库存或退款状态。')
EXAMPLES = [['我上午十点付款，今天能发货吗'],
            ['买多少钱才包邮'],
            ['你们默认发什么快递'],
            ['发货以后一般几天能到'],
            ['收到货不喜欢可以退吗，运费谁出'],
            ['这个是哪天生产的，保质期多久'],
            ['可以用花呗或者信用卡付款吗'],
            ['已经发货了还能改地址吗'],
            ['优惠券一个月可以领几次'],
            ['收到的时候包装破损漏液了怎么办'],
            ['可以开发票吗'],
            ['帮我查一下我的订单现在到哪个城市了']]


class ModelError(RuntimeError):
    """Raised when a checkpoint, embedding cache or threshold artifact is unusable."""


def category_zh(category):
    return CATEGORY_ZH.get(category, category or '未分类')


# --- Greeting / acknowledgement pre-filter --------------------------------------
# The knowledge base only covers store policy, so a bare "你好" or "谢谢" has no verbatim
# FAQ answer to return. Routing greetings through retrieval either abstained (which reads
# as cold in a live chat) or -- when chitchat entries were added to the knowledge base --
# turned short generic replies into false-answer magnets: off-topic and even junk inputs
# ("538872953711", "我的退款到账了没有，帮我查下") were pulled to a greeting entry above
# threshold (see chat_optimize.py). A deterministic pre-filter answers pure greetings
# directly and leaves the retrieval space untouched, so every real question still gets a
# verbatim answer or an honest abstention.
GREETING_GROUPS = (
    ('farewell', {'再见', '拜拜', '下次见', '回见', 'bye', 'goodbye'},
     '再见，感谢你的咨询，祝你购物愉快！'),
    ('thanks', {'谢谢', '多谢', '感谢', '谢谢你', '谢谢啦', '谢啦', '谢谢您', 'thanks', '3q'},
     '不客气，能帮到你就好，还有其他问题随时找我。'),
    ('hello', {'你好', '您好', '你好呀', '你好啊', '您好呀', '哈喽', '哈罗', '嗨', 'hi', 'hello',
               '在吗', '在么', '在不在', '在呀', '在啊', '有人吗', '有人在吗',
               '早安', '早上好', '中午好', '下午好', '晚上好'},
     '你好，很高兴为你服务，请问有什么可以帮你？'),
    ('ack', {'好的', '好', '嗯', '嗯嗯', '行', '可以', '收到', '明白', '明白了', '知道了',
             '晓得', 'ok', 'okay', '好滴', '好嘞'},
     '好的呢，如果还有其他疑问，随时联系我。'),
)
GREETING_PRIORITY = ('farewell', 'thanks', 'hello', 'ack')   # when a message mixes types
_GREETING_REPLY = {name: reply for name, _, reply in GREETING_GROUPS}
_GREETING_GROUP = {tok: name for name, toks, _ in GREETING_GROUPS for tok in toks}
_GREETING_TOKENS = sorted(_GREETING_GROUP, key=len, reverse=True)   # longest first (greedy)
_GREETING_PUNCT = re.compile(r'[\s，,。.、!！~～?？;；:：…·]+')

GREETING_PANEL = ('**寒暄问候** ｜ 直接回复，未进入向量检索\n\n'
                  '问候、致谢、告别、应答类消息不含店铺政策意图，由前置规则直接回应；'
                  '它们不参与检索，因此既不会污染知识库，也不会被误判成某个政策条目。')


def greeting_reply(text):
    """Return a canned reply if `text` is nothing but a greeting/acknowledgement.

    The whole message must decompose into known greeting tokens (plus punctuation); any
    other character returns None so the message goes to retrieval as usual. This keeps the
    filter precise: a real question such as "你好，请问可以退货吗" is never short-circuited.
    """
    core = _GREETING_PUNCT.sub('', (text or '').strip()).lower()
    if not core:
        return None
    groups, i = set(), 0
    while i < len(core):
        for token in _GREETING_TOKENS:
            if core.startswith(token, i):
                groups.add(_GREETING_GROUP[token])
                i += len(token)
                break
        else:
            return None
    for name in GREETING_PRIORITY:
        if name in groups:
            return _GREETING_REPLY[name]
    return None


def read_threshold(tag):
    """Read the development-calibrated abstention threshold for one encoder.

    The value comes from faq/eval_faq.py's own artifact so the app can never drift
    from the reported experiment; the ECD-derived 0.495/0.260 are not used here.
    """
    path = EVAL_DIR / tag / 'metrics.json'
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise ModelError(f'找不到可用的弃答阈值（{path}）。'
                         f'请先运行：python faq/eval_faq.py --tag {tag}') from exc
    block = payload.get('abstention') or {}
    threshold = block.get('threshold')
    if block.get('split') != 'dev' or not isinstance(threshold, (int, float)):
        raise ModelError(f'{path} 中没有开发集校准的 abstention.threshold')
    return float(threshold)


class ChatEngine:
    """One retriever and one threshold per encoder, each loaded once and reused."""

    def __init__(self, device='cpu', top_k=TOP_K, tags=TAGS, retrievers=None,
                 thresholds=None):
        self.device = device
        self.top_k = top_k
        self.tags = tuple(tags)
        self.lock = threading.Lock()     # serialize inference across Gradio workers
        self.thresholds = dict(thresholds) if thresholds else {}
        self.retrievers = dict(retrievers) if retrievers else {}
        for tag in self.tags:
            if tag not in self.thresholds:
                self.thresholds[tag] = read_threshold(tag)
            if tag not in self.retrievers:
                self.retrievers[tag] = self._build(tag)

    def _build(self, tag):
        checkpoint = Path(MODELS[tag])
        if not (checkpoint / 'config.json').exists():
            raise ModelError(f'{MODEL_LABELS[tag]} 不可用：找不到检查点 {checkpoint}。'
                             f'本演示不会替换成其他模型。')
        try:
            return FAQRetriever(model=checkpoint, device=self.device, tag=tag,
                                rebuild=False)
        except ValueError as exc:      # stale or foreign embedding cache
            raise ModelError(f'{MODEL_LABELS[tag]} 的答案向量缓存不可用：{exc}\n'
                             f'可重新生成：python faq/eval_faq.py --tag {tag} '
                             f'--device {self.device} --rebuild') from exc

    def warm(self):
        """Load both encoders once at startup so the first message is not slow."""
        timings = {}
        for tag in self.tags:
            started = time.perf_counter()
            _ = self.retrievers[tag].encoder
            timings[tag] = time.perf_counter() - started
        return timings

    def status(self, tag):
        retriever = self.retrievers[tag]
        return (f'**当前模型**：{MODEL_LABELS[tag]}\n\n'
                f'- 检查点：`{MODEL_NOTES[tag]}`\n'
                f'- 弃答阈值 θ = {self.thresholds[tag]:.6f}'
                f'（开发集校准的余弦值，不是概率）\n'
                f'- 知识库：{len(retriever.entries)} 条，答案向量缓存 '
                f'`{Path(retriever.cache_path).name}`\n'
                f'- 推理设备：{self.device}\n'
                f'- 检索粒度：逐条客户消息独立编码（不拼接历史），'
                f'左侧截断 {retriever.context_max_length} token')

    def respond(self, message, history, turns, tag, diagnostics=False):
        """Answer one customer message.

        Returns the new visible history, the new retrieval context, the diagnostics
        panel and the cleared input box. Retrieval is per-message: the context holds
        only the customer's current message (CONTEXT_WINDOW = 1), so an unanswerable
        follow-up can never be rescued into a false answer by the previous turn's
        topic. Prior answers are likewise never echoed back into the context, because
        a stored answer is itself a knowledge-base entry and would otherwise pin every
        later retrieval to it. A pure greeting/acknowledgement is answered directly by
        greeting_reply() and never reaches retrieval. The visible history still shows the
        whole conversation.
        """
        text = (message or '').strip()
        if tag not in self.retrievers:
            raise ModelError(f'未知的模型选项 {tag!r}，可选：{list(self.retrievers)}')
        if not text:
            return (history, turns, self.diagnostics_markdown(None, tag), '')
        greeting = greeting_reply(text)
        if greeting is not None:
            # Pure greeting/acknowledgement: answer directly, skip retrieval entirely.
            history = list(history) + [{'role': 'user', 'content': text},
                                       {'role': 'assistant', 'content': greeting}]
            turns = (list(turns) + [text])[-CONTEXT_WINDOW:]
            return (history, turns, GREETING_PANEL, '')
        retriever = self.retrievers[tag]
        threshold = self.thresholds[tag]
        user_turns = list(turns) + [text]         # the customer's own messages only
        context = user_turns[-CONTEXT_WINDOW:]    # current message only (no context leak)
        try:
            with self.lock:
                result = retriever.answer(context, self.top_k, threshold)
                found = (retriever.search(context, self.top_k, threshold)
                         if diagnostics else None)
        except Exception as exc:
            raise ModelError(f'{MODEL_LABELS[tag]} 检索失败：{exc}') from exc

        history = list(history) + [{'role': 'user', 'content': text}]
        turns = user_turns[-CONTEXT_WINDOW:]      # keep the windowed customer turns
        if result['answered']:
            reply = (f"{result['message']}\n\n---\n"
                     f'**分类** {category_zh(result["category"])} ｜ '
                     f'**条目** {result["faq_id"]} ｜ '
                     f'**来源** {result["source"]} · {result["source_id"]}')
        else:
            reply = ABSTENTION_MESSAGE
        history = history + [{'role': 'assistant', 'content': reply}]
        return (history, turns, self.diagnostics_markdown(found, tag, result), '')

    def diagnostics_markdown(self, found, tag, result=None):
        if found is None:
            return '_勾选左侧“显示检索诊断”后，这里会列出前三名候选与原始余弦得分。_'
        threshold = self.thresholds[tag]
        rows = [f'| {r["rank"]} | {r["faq_id"]} | {category_zh(r["category"])} | '
                f'{r["similarity"]:.4f} | {r["answer"][:PREVIEW]}… |'
                for r in found['results'][:DIAGNOSTIC_K]]
        decision = ('已回答' if result is None or result['answered'] else '已弃答')
        return ('**检索诊断**（余弦相似度，检索得分而非概率）\n\n'
                '| 排名 | 条目 | 分类 | 相似度 | 答案预览 |\n'
                '|---|---|---|---:|---|\n' + '\n'.join(rows) + '\n\n'
                f'判定：{decision} ｜ 阈值 θ = {threshold:.6f} ｜ '
                f'送入模型的上下文共 {len(found["context"].splitlines())} 个 turn')

    def reset(self):
        """Clear the visible history and the retrieval context together."""
        return [], [], self.diagnostics_markdown(None, self.tags[0])

    def on_model_change(self, tag):
        """Show the new model's settings and drop the previous model's diagnostics."""
        return self.status(tag), self.diagnostics_markdown(None, tag)


def build_ui(engine, default_tag=DEFAULT_TAG):
    choices = [(MODEL_LABELS[tag], tag) for tag in engine.tags]
    with gr.Blocks(title=TITLE, theme=gr.themes.Soft()) as demo:
        gr.Markdown(f'# {TITLE}\n\n{INTRODUCTION}\n\n> {SCOPE}')
        turns = gr.State([])
        with gr.Row(equal_height=False):
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(type='messages', label='客服对话', height=520,
                                     show_copy_button=True)
                with gr.Row():
                    message = gr.Textbox(label='客户消息', scale=5, lines=1,
                                         placeholder='请输入您的售后、物流、退款等问题，回车发送',
                                         show_label=False)
                    send = gr.Button('发送', variant='primary', scale=1)
                clear = gr.Button('清空对话（同时重置检索上下文）')
                gr.Examples(examples=EXAMPLES, inputs=message, label='示例问题',
                            examples_per_page=6)
                gr.Markdown('回复是知识库中的历史客服原文，按原样返回（ECD 语料本身带分词空格），'
                            '系统不改写也不生成；无可靠匹配时只给出固定的弃答说明。')
            with gr.Column(scale=2):
                tag = gr.Radio(choices=choices, value=default_tag, label='检索模型',
                               info='切换模型只改变检索引擎与阈值，不会混用答案向量')
                show_diagnostics = gr.Checkbox(label='显示检索诊断（前三名候选与原始余弦得分）',
                                               value=False)
                status = gr.Markdown(engine.status(default_tag))
                panel = gr.Markdown(engine.diagnostics_markdown(None, default_tag))
        gr.Markdown('**架构**：客户消息（逐条独立编码，不拼接历史）→ 微调 BGE 句向量 → '
                    '与 38 条答案向量做余弦相似度 → 原样返回库中答案（含分类与来源），'
                    '或低于阈值时弃答。检索实现见 `faq/retrieval.py`，'
                    '评测见 `faq/faq_retrieval_report.md`。')

        outputs = [chatbot, turns, panel, message]
        inputs = [message, chatbot, turns, tag, show_diagnostics]
        send.click(engine.respond, inputs, outputs)
        message.submit(engine.respond, inputs, outputs)
        clear.click(engine.reset, None, [chatbot, turns, panel])
        tag.change(engine.on_model_change, tag, [status, panel])
    return demo


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='cpu', choices=('cpu', 'cuda'),
                   help='默认 CPU 推理，避免笔记本长时间占用 GPU')
    p.add_argument('--host', default='127.0.0.1', help='只绑定本机，不对外共享')
    p.add_argument('--port', type=int, default=7860)
    p.add_argument('--top-k', type=int, default=TOP_K)
    p.add_argument('--lazy', action='store_true',
                   help='不在启动时预加载两个编码器，改为首次提问时加载')
    a = p.parse_args()
    if a.top_k < DIAGNOSTIC_K:
        p.error(f'--top-k must be at least {DIAGNOSTIC_K}')

    try:
        engine = ChatEngine(device=a.device, top_k=a.top_k)
    except ModelError as exc:
        print(f'[启动失败] {exc}', file=sys.stderr)
        return 1
    if not a.lazy:
        timings = engine.warm()
        loaded = '，'.join(f'{MODEL_LABELS[t]} {s:.1f}s' for t, s in timings.items())
        print(f'[启动] 编码器已加载：{loaded}（设备 {a.device}）')
    else:
        print('[启动] 懒加载模式：首次提问时才载入编码器')
    print(f'[启动] 阈值（开发集校准）：' +
          '，'.join(f'{t} {engine.thresholds[t]:.6f}' for t in engine.tags))
    build_ui(engine).launch(server_name=a.host, server_port=a.port, share=False,
                            show_error=True, inbrowser=False)
    return 0


if __name__ == '__main__':
    sys.exit(main())
