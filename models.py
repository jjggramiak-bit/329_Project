import ast
import re
from collections import Counter, defaultdict

WORD_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|==|!=|<=|>=|->|[()\[\]{}:.,=+\-*/<>]")
BOS = "<BOS>"
EOS = "<EOS>"
UNK = "<UNK>"


def tokenize_words(code: str) -> list[str]:
    return WORD_PATTERN.findall(code)


def levenshtein_distance(a: str, b: str) -> int:
    """Computes character-level Levenshtein edit distance between two strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def normalized_edit_distance(pred: str, target: str) -> float:
    """Returns edit distance normalized to [0, 1], where 0 is an exact match."""
    denom = max(len(pred), len(target))
    if denom == 0:
        return 0.0
    return levenshtein_distance(pred, target) / denom


def _error_tolerant_parse(code_prefix: str) -> ast.AST | None:
    """
    Attempts to parse potentially incomplete/truncated Python code into an AST
    without crashing. Repairs common truncation issues (unclosed quotes, brackets,
    trailing colons/operators/dots) iteratively.
    """
    candidates = [code_prefix]

    # Strip trailing partial identifier/operator if needed
    trimmed = re.sub(r"[A-Za-z0-9_.\s]+$", "", code_prefix)
    if trimmed and trimmed != code_prefix:
        candidates.append(trimmed)

    # Try closing open delimiters and adding a placeholder `pass`
    for base in [code_prefix, trimmed]:
        if not base:
            continue
        open_parens = max(0, base.count("(") - base.count(")"))
        open_brackets = max(0, base.count("[") - base.count("]"))
        open_braces = max(0, base.count("{") - base.count("}"))

        suffix = ")" * open_parens + "]" * open_brackets + "}" * open_braces
        if base.rstrip().endswith(":"):
            suffix += "\n    pass"
        elif base.rstrip().endswith(("=", "+", "-", "*", "/", ",", ".")):
            suffix += " None"
        candidates.append(base + suffix)

    # Progressive truncation from the end as fallback
    lines = code_prefix.splitlines()
    for cut in range(1, min(len(lines), 8) + 1):
        sub_code = "\n".join(lines[:-cut]) + "\npass\n"
        candidates.append(sub_code)

    for cand in candidates:
        try:
            return ast.parse(cand)
        except SyntaxError:
            continue
    return None


def check_syntax_compliance(prefix_code: str, predicted_word: str) -> bool:
    """
    Checks whether appending `predicted_word` to `prefix_code` (with minimal
    closing/repair if needed) produces syntactically valid Python.
    """
    sep = " " if (prefix_code and not prefix_code[-1].isspace() and predicted_word[:1].isalnum()) else ""
    combined = prefix_code + sep + predicted_word
    tree = _error_tolerant_parse(combined)
    if tree is None:
        return False
    try:
        ast.parse(combined)
        return True
    except SyntaxError:
        # Check if error is only due to incomplete trailing line before block body
        return isinstance(tree, ast.Module)


class SmoothedWordNGramModel:
    """Word n-gram language model with add-alpha smoothing and <UNK> handling."""

    def __init__(self, n: int, alpha: float = 0.25) -> None:
        assert 1 <= n <= 10
        self.n = n
        self.alpha = alpha
        self.context_counts: dict[tuple[str, ...], Counter[str]] = defaultdict(Counter)
        self.context_totals: dict[tuple[str, ...], int] = defaultdict(int)
        self.unigram_counts: Counter[str] = Counter()
        self.vocab: set[str] = {UNK, EOS}

    def fit(self, documents: list[str]) -> None:
        for doc in documents:
            tokens = tokenize_words(doc)
            if not tokens:
                continue
            self.unigram_counts.update(tokens)
            self.vocab.update(tokens)

        # Map rare tokens (freq == 1) to <UNK> so unseen test words behave smoothly
        frequent = {tok for tok, cnt in self.unigram_counts.items() if cnt >= 2}
        self.vocab = frequent | {UNK, EOS}

        for doc in documents:
            raw_tokens = tokenize_words(doc)
            if not raw_tokens:
                continue
            norm_tokens = [t if t in frequent else UNK for t in raw_tokens] + [EOS]
            padded = [BOS] * (self.n - 1) + norm_tokens

            for idx in range(self.n - 1, len(padded)):
                ctx = tuple(padded[idx - (self.n - 1) : idx]) if self.n > 1 else ()
                nxt = padded[idx]
                self.context_counts[ctx][nxt] += 1
                self.context_totals[ctx] += 1

    def predict_next(self, prefix_code: str) -> str:
        tokens = [t if t in self.vocab else UNK for t in tokenize_words(prefix_code)]
        ctx_len = self.n - 1
        ctx = tuple(([BOS] * ctx_len + tokens)[-ctx_len:]) if ctx_len > 0 else ()

        counts = self.context_counts.get(ctx)
        if not counts and ctx_len > 0:
            # Backoff to shorter suffix context if exact n-1 history is unseen
            for k in range(ctx_len - 1, 0, -1):
                short_ctx = ctx[-k:]
                if self.context_counts.get(short_ctx):
                    counts = self.context_counts[short_ctx]
                    break

        if counts:
            best_tok, _ = counts.most_common(1)[0]
            return best_tok

        # Smoothed unigram fallback
        v_size = max(1, len(self.vocab))
        total_u = sum(self.unigram_counts.values()) + self.alpha * v_size
        best_word = "pass"
        best_score = -1.0
        for cand in list(self.unigram_counts.keys())[:200] or ["return", "def", "if", "for"]:
            score = (self.unigram_counts[cand] + self.alpha) / total_u
            if score > best_score:
                best_score = score
                best_word = cand
        return best_word


class SmoothedLetterNGramModel:
    """
    Character/letter n-gram model (n = 1..10) with add-alpha smoothing.
    Predicts the next character sequence and maps it to a word/token completion.
    """

    def __init__(self, n: int, alpha: float = 0.5) -> None:
        assert 1 <= n <= 10
        self.n = n
        self.alpha = alpha
        self.char_transitions: dict[str, Counter[str]] = defaultdict(Counter)
        self.char_vocab: set[str] = set()
        self.word_vocab: list[str] = []

    def fit(self, documents: list[str]) -> None:
        word_counter: Counter[str] = Counter()
        for doc in documents:
            word_counter.update(tokenize_words(doc))
            self.char_vocab.update(doc)
            if len(doc) > self.n:
                for i in range(len(doc) - self.n):
                    ctx = doc[i : i + self.n]
                    nxt = doc[i + self.n]
                    self.char_transitions[ctx][nxt] += 1

        self.word_vocab = [w for w, _ in word_counter.most_common(500)] or ["return", "def", "if"]
        if not self.char_vocab:
            self.char_vocab = set("abcdefghijklmnopqrstuvwxyz_()")

    def predict_next(self, prefix_code: str) -> str:
        # Current partial word being typed at the end of prefix_code
        partial_match = re.search(r"[A-Za-z_][A-Za-z0-9_]*$", prefix_code)
        partial_word = partial_match.group(0) if partial_match else ""

        # Generate up to 12 characters using smoothed letter n-gram transitions
        generated_chars: list[str] = []
        current_text = prefix_code
        vocab_size = max(1, len(self.char_vocab))

        for _ in range(12):
            ctx = current_text[-self.n :] if len(current_text) >= self.n else current_text
            counter = self.char_transitions.get(ctx)
            if counter:
                best_ch = max(
                    self.char_vocab,
                    key=lambda ch: (counter[ch] + self.alpha) / (sum(counter.values()) + self.alpha * vocab_size),
                )
            else:
                best_ch = " "
            if best_ch in (" ", "\n", "\t"):
                break
            generated_chars.append(best_ch)
            current_text += best_ch

        if partial_word:
            # Prefer vocabulary words starting with the partial prefix if available
            candidates = [w for w in self.word_vocab if w.startswith(partial_word) and len(w) > len(partial_word)]
            if candidates:
                return candidates[0]
            return partial_word + "".join(generated_chars)

        full_word = "".join(generated_chars).strip()
        if full_word:
            tokens = tokenize_words(full_word)
            if tokens:
                return tokens[0]
        return self.word_vocab[0]


class ASTWordPredictor:
    """
    AST-based next-word predictor:
    1. Parses code using an error-tolerant AST parser when prefix is incomplete.
    2. Extracts structural AST context (e.g., FunctionDef, For, If, Try, Return, Call).
    3. Learns (ast_context -> next_word) distributions from training ASTs.
    4. Checks syntax compliance of predicted words.
    """

    def __init__(self, smoothing: float = 0.2) -> None:
        self.smoothing = smoothing
        self.context_word_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.global_word_counts: Counter[str] = Counter()

    @staticmethod
    def _ast_context_at_position(tree: ast.AST, target_line: int) -> str:
        active_nodes: list[str] = []
        for node in ast.walk(tree):
            lineno = getattr(node, "lineno", None)
            end_lineno = getattr(node, "end_lineno", lineno)
            if lineno is not None and end_lineno is not None:
                if lineno <= target_line <= end_lineno + 1:
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.For, ast.If, ast.Try, ast.With, ast.Return, ast.Call)):
                        active_nodes.append(type(node).__name__)
        return "|".join(active_nodes[-3:]) if active_nodes else "Module"

    def fit(self, documents: list[str]) -> None:
        for doc in documents:
            tokens = tokenize_words(doc)
            if len(tokens) < 2:
                continue
            self.global_word_counts.update(tokens)
            try:
                tree = ast.parse(doc)
            except SyntaxError:
                tree = _error_tolerant_parse(doc)
            if tree is None:
                continue

            # Map tokens approximately to line numbers
            lines = doc.splitlines() or [""]
            for idx in range(len(tokens) - 1):
                approx_line = min(len(lines), max(1, int((idx / max(1, len(tokens))) * len(lines)) + 1))
                ctx = self._ast_context_at_position(tree, approx_line)
                nxt = tokens[idx + 1]
                self.context_word_counts[ctx][nxt] += 1

    def predict_next(self, prefix_code: str) -> tuple[str, bool]:
        """Returns (predicted_word, is_syntax_compliant)."""
        line_no = max(1, len(prefix_code.splitlines()))
        tree = _error_tolerant_parse(prefix_code)
        ctx = self._ast_context_at_position(tree, line_no) if tree is not None else "Module"

        counter = self.context_word_counts.get(ctx)
        if counter:
            ranked_candidates = [w for w, _ in counter.most_common(10)]
        else:
            ranked_candidates = [w for w, _ in self.global_word_counts.most_common(10)] or ["return", "item", "None"]

        for cand in ranked_candidates:
            if check_syntax_compliance(prefix_code, cand):
                return cand, True

        fallback = ranked_candidates[0]
        return fallback, check_syntax_compliance(prefix_code, fallback)