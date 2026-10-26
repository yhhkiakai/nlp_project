"""交互式试用检索器：输入问题，打印分词结果和前 k 个检索结果。

用法：
  python -I src/baseline/search.py "人参怎么保存"                         默认 bm25-jieba-dict + 按小节切块
  python -I src/baseline/search.py "䗪虫的功效" --retriever bm25-bigram --corpus entry --k 3
  python -I src/baseline/search.py "人参怎么保存" --compare                4 个检索器各取前 3 名并排对比
  python -I src/baseline/search.py                                        不带问题进入交互模式，空行退出；
                                                                          交互时用 :r :c :k :cmp 切换，:h 看帮助

检索器：bm25-jieba、bm25-jieba-dict、bm25-bigram、w2v-avg；切块：entry、section、fixed。
用到词向量时优先读 data/models/w2v.kv（由 src/baseline/w2v.py 生成），没有就现场训练并存下来（约 15 秒）。
语料重新构建后要删掉 w2v.kv 重新训练。
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # -I 模式下脚本目录不在 sys.path 中

from gensim.models import KeyedVectors  # noqa: E402

import analyzers  # noqa: E402
import w2v  # noqa: E402
from bm25 import BM25  # noqa: E402
from run import CORPORA, load_jsonl  # noqa: E402

RETRIEVERS = ("bm25-jieba", "bm25-jieba-dict", "bm25-bigram", "w2v-avg")
W2V_PATH = analyzers.ROOT / "data/models/w2v.kv"


class Searcher:
    """按需构建检索器并缓存，交互模式下切换问题不用重建索引。"""

    def __init__(self, corpus_dir: Path, corpus: str):
        self.corpus_dir = corpus_dir
        self.chunks = load_jsonl(corpus_dir / f"corpus_{corpus}.jsonl")
        self.drug_dict = str(corpus_dir / "drug_dict.txt")
        self.docs: dict[str, list[list[str]]] = {}
        self.built: dict[str, object] = {}
        self.wv = None

    def analyzer(self, retriever: str) -> str:
        return retriever[len("bm25-"):] if retriever.startswith("bm25-") else "jieba-dict"

    def get(self, retriever: str):
        if retriever not in self.built:
            name = self.analyzer(retriever)
            if name not in self.docs:
                tokenize = analyzers.get(name, self.drug_dict)
                self.docs[name] = [tokenize(c["text"]) for c in self.chunks]
            if retriever.startswith("bm25-"):
                self.built[retriever] = BM25(self.docs[name])
            else:
                self.built[retriever] = w2v.W2VRetriever(self.load_wv(), self.docs[name])
        return self.built[retriever]

    def load_wv(self):
        if self.wv is None:
            if W2V_PATH.exists():
                self.wv = KeyedVectors.load(str(W2V_PATH))
            else:
                print(f"没有 {W2V_PATH}，现场训练 word2vec……", flush=True)
                self.wv = w2v.train(str(self.corpus_dir / "corpus_section.jsonl"), str(W2V_PATH))
        return self.wv

    def search(self, retriever: str, question: str, k: int) -> tuple[list[str], list[tuple[dict, float]]]:
        tokens = analyzers.get(self.analyzer(retriever), self.drug_dict)(question)
        hits = self.get(retriever).search(tokens, k)
        return tokens, [(self.chunks[i], s) for i, s in hits]


def where(c: dict) -> str:
    """块的位置说明：药名（炮制品）【小节】 第几页。"""
    name = f"{c['drug']}（{c['variant']}）" if c["variant"] else c["drug"]
    sec = f"【{c['section']}】" if c["section"] else ""
    return f"{name}{sec} p{c['page']}"


def snippet(text: str, width: int) -> str:
    text = text.replace("\n", " / ")
    return text if len(text) <= width else text[:width] + "……"


def show(s: Searcher, question: str, args) -> None:
    if args.compare:
        for r in RETRIEVERS:
            tokens, hits = s.search(r, question, 3)
            print(f"\n[{r}] 分词：{' / '.join(tokens)}")
            for n, (c, score) in enumerate(hits, 1):
                print(f"  {n}. {score:7.3f}  {where(c)}  {snippet(c['text'], 40)}")
            if not hits:
                print("  （没有结果）")
        return
    tokens, hits = s.search(args.retriever, question, args.k)
    print(f"\n[{args.retriever} / {args.corpus}] 分词：{' / '.join(tokens)}")
    for n, (c, score) in enumerate(hits, 1):
        print(f"{n:>2}. {score:7.3f}  {c['chunk_id']}  {where(c)}\n    {snippet(c['text'], args.width)}")
    if not hits:
        print("（没有结果：问题里的词都不在语料或词表里）")


HELP = """命令（冒号用半角":"或全角"："都行）：
  :r 编号或名字   换检索器，如 :r 3 或 :r bm25-bigram
  :c 切块         换切块，entry / section / fixed
  :k 数字         每次显示几条
  :cmp            打开或关闭对比模式（所有检索器各取前 3 名）
  :h              显示本帮助
  直接输入问题回车检索，空行退出"""


def menu() -> str:
    return "检索器：" + "  ".join(f"{n}={r}" for n, r in enumerate(RETRIEVERS, 1)) + "；切块：" + " / ".join(CORPORA)


def status(args) -> str:
    if args.compare:
        return f"当前：对比模式 / {args.corpus}"
    return f"当前：{args.retriever} / {args.corpus} / 前 {args.k} 条"


def command(line: str, args) -> str:
    """处理交互命令，修改 args，返回给用户看的提示。"""
    cmd, _, arg = line[1:].strip().partition(" ")
    arg = arg.strip()
    if cmd == "r":
        name = RETRIEVERS[int(arg) - 1] if arg.isdigit() and 1 <= int(arg) <= len(RETRIEVERS) else arg
        if name not in RETRIEVERS:
            return f"没有检索器 {arg!r}。{menu()}"
        args.retriever, args.compare = name, False
    elif cmd == "c":
        if arg not in CORPORA:
            return f"没有切块 {arg!r}，可选 {' / '.join(CORPORA)}"
        args.corpus = arg
    elif cmd == "k":
        if not arg.isdigit() or int(arg) < 1:
            return "用法：:k 5"
        args.k = int(arg)
    elif cmd == "cmp":
        args.compare = not args.compare
    elif cmd == "h":
        return f"{HELP}\n{menu()}"
    else:
        return f"不认识的命令 {line!r}，输入 :h 看帮助"
    return status(args)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?")
    ap.add_argument("--retriever", default="bm25-jieba-dict", choices=RETRIEVERS)
    ap.add_argument("--corpus", default="section", choices=CORPORA)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--compare", action="store_true", help="所有检索器各取前 3 名对比")
    ap.add_argument("--width", type=int, default=120, help="每条结果显示多少字")
    ap.add_argument("--corpus-dir", default=str(analyzers.ROOT / "data/corpus"))
    args = ap.parse_args()

    # 每种切块一个 Searcher，切换回来时不用重建索引
    searchers: dict[str, Searcher] = {}

    def get_searcher() -> Searcher:
        if args.corpus not in searchers:
            searchers[args.corpus] = Searcher(Path(args.corpus_dir), args.corpus)
        return searchers[args.corpus]

    if args.question:
        show(get_searcher(), args.question, args)
        return
    print(f"交互模式。{menu()}\n{HELP}\n{status(args)}")
    while line := input("\n问：").strip():
        line = line.replace("：", ":", 1) if line.startswith("：") else line
        if line.startswith(":"):
            print(command(line, args))
        else:
            show(get_searcher(), line, args)


if __name__ == "__main__":
    main()
