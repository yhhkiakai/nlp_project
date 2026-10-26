"""三种分词方式，供 BM25 和词向量检索共用。

  jieba       jieba 默认词典
  jieba-dict  jieba 默认词典 + 药名词典 data/corpus/drug_dict.txt（药名、别名、炮制品名）
  bigram      字符二元组：汉字串按相邻两字切，字母数字串整体保留

输出统一小写，并丢掉纯标点、纯空白的 token。
两种 jieba 各用一个独立的 jieba.Tokenizer 实例，加载药名词典不会影响默认词典那一种。
"""
import logging
import re
from pathlib import Path
from functools import lru_cache

import jieba

jieba.setLogLevel(logging.WARNING)
# jieba 只把 U+4E00~U+9FD5 当汉字，"䗪虫"的"䗪"（U+45EA，扩展 A 区）会被单独切出来，
# 词典里的"䗪虫"根本查不到。把扩展 A 区和基本区剩下的字补进去（cut() 每次调用时读这个模块变量）
jieba.re_han_default = re.compile("([㐀-䶿一-鿿a-zA-Z0-9+#&\\._%\\-]+)", re.U)

ROOT = Path(__file__).resolve().parents[2]  # 项目根目录；默认路径都相对它，在哪个目录下运行脚本都行
DRUG_DICT = str(ROOT / "data/corpus/drug_dict.txt")
NAMES = ("jieba", "jieba-dict", "bigram")

WORD_RE = re.compile(r"\w")
# 䗪（U+45EA）这类扩展 A 区汉字也算汉字
RUN_RE = re.compile(r"[㐀-䶿一-鿿]+|[a-z0-9]+")


@lru_cache(maxsize=None)
def _tokenizer(user_dict: str | None) -> jieba.Tokenizer:
    t = jieba.Tokenizer()
    if user_dict:
        t.load_userdict(user_dict)
    else:
        t.initialize()
    return t


def _jieba(text: str, user_dict: str | None) -> list[str]:
    return [w.lower() for w in _tokenizer(user_dict).cut(text) if WORD_RE.search(w)]


def _bigram(text: str) -> list[str]:
    out = []
    for run in RUN_RE.findall(text.lower()):
        if run.isascii() or len(run) == 1:
            out.append(run)
        else:
            out.extend(run[i:i + 2] for i in range(len(run) - 1))
    return out


def get(name: str, drug_dict: str = DRUG_DICT):
    """按名字返回分词函数 text -> list[str]。"""
    if name == "jieba":
        return lambda text: _jieba(text, None)
    if name == "jieba-dict":
        return lambda text: _jieba(text, drug_dict)
    if name == "bigram":
        return _bigram
    raise ValueError(f"未知分词方式：{name}，可选 {NAMES}")
