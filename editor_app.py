import tkinter as tk
from tkinter import ttk
from pathlib import Path

from corpus_sources import BASE_DIR, ensure_corpus_and_docs, split_train_test
from models import ASTWordPredictor, SmoothedLetterNGramModel, SmoothedWordNGramModel


class MiniCopilotEditor:
    def __init__(self, root: tk.Tk, train_docs: list[str]) -> None:
        self.root = root
        self.root.title("Mini-Copilot Text Editor (Model Swap Demo)")
        self.root.geometry("820x560")

        # Build candidate models for swapping in the editor
        self.models: dict[str, object] = {}
        for n in range(1, 11):
            w = SmoothedWordNGramModel(n=n, alpha=0.25)
            w.fit(train_docs)
            self.models[f"Word-{n}-gram"] = w

            c = SmoothedLetterNGramModel(n=n, alpha=0.5)
            c.fit(train_docs)
            self.models[f"Letter-{n}-gram"] = c

        ast_m = ASTWordPredictor(smoothing=0.2)
        ast_m.fit(train_docs)
        self.models["AST-Context"] = ast_m

        model_names = list(self.models.keys())
        default_primary = "Word-3-gram" if "Word-3-gram" in self.models else model_names[0]
        default_secondary = "AST-Context" if "AST-Context" in self.models else model_names[1]

        # Top control bar: Active Model + Swap Comparison Model
        top_bar = ttk.Frame(root, padding=10)
        top_bar.pack(fill=tk.X)

        ttk.Label(top_bar, text="Active Model:").pack(side=tk.LEFT, padx=(0, 6))
        self.active_var = tk.StringVar(value=default_primary)
        self.active_combo = ttk.Combobox(top_bar, textvariable=self.active_var, values=model_names, state="readonly", width=18)
        self.active_combo.pack(side=tk.LEFT, padx=(0, 16))
        self.active_combo.bind("<<ComboboxSelected>>", lambda _e: self.update_prediction())

        ttk.Label(top_bar, text="Compare / Swap To:").pack(side=tk.LEFT, padx=(0, 6))
        self.compare_var = tk.StringVar(value=default_secondary)
        self.compare_combo = ttk.Combobox(top_bar, textvariable=self.compare_var, values=model_names, state="readonly", width=18)
        self.compare_combo.pack(side=tk.LEFT, padx=(0, 10))
        self.compare_combo.bind("<<ComboboxSelected>>", lambda _e: self.update_prediction())

        ttk.Button(top_bar, text="Swap Models", command=self.swap_models).pack(side=tk.LEFT)

        # Suggestion banner
        banner = ttk.Frame(root, padding=(10, 4))
        banner.pack(fill=tk.X)

        self.suggestion_var = tk.StringVar(value="Next word: —")
        ttk.Label(banner, textvariable=self.suggestion_var, font=("Consolas", 12, "bold")).pack(side=tk.LEFT)

        self.compare_label_var = tk.StringVar(value="Compare model: —")
        ttk.Label(banner, textvariable=self.compare_label_var, font=("Consolas", 10)).pack(side=tk.RIGHT)

        ttk.Button(banner, text="Insert (Tab)", command=self.accept_suggestion).pack(side=tk.RIGHT, padx=(0, 12))

        # Main text editor area
        self.text = tk.Text(root, font=("Consolas", 12), wrap=tk.WORD, undo=True, padx=10, pady=10)
        self.text.pack(fill=tk.BOTH, expand=True, padx=10, pady=6)
        self.text.insert("1.0", "def parse_items(raw_items):\n    results = []\n    for item in ")
        self.text.bind("<KeyRelease>", lambda _e: self.update_prediction())
        self.text.bind("<Tab>", self.on_tab_key)

        # Experience note box at bottom
        notes_frame = ttk.LabelFrame(root, text="Coding Experience Notes (Saved to editor_experience_notes.md)", padding=8)
        notes_frame.pack(fill=tk.X, padx=10, pady=(0, 10))

        self.notes_entry = ttk.Entry(notes_frame)
        self.notes_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))
        ttk.Button(notes_frame, text="Log Note", command=self.save_note).pack(side=tk.RIGHT)

        self.update_prediction()

    def _predict_with(self, model_name: str, prefix: str) -> str:
        m = self.models[model_name]
        if isinstance(m, ASTWordPredictor):
            word, _ = m.predict_next(prefix)
            return word
        return m.predict_next(prefix)

    def update_prediction(self) -> None:
        prefix = self.text.get("1.0", tk.INSERT)
        active_name = self.active_var.get()
        comp_name = self.compare_var.get()

        pred_active = self._predict_with(active_name, prefix)
        pred_comp = self._predict_with(comp_name, prefix)

        self.suggestion_var.set(f"[{active_name}] Next word: {pred_active}")
        self.compare_label_var.set(f"[{comp_name}] suggests: {pred_comp}")

    def accept_suggestion(self) -> None:
        prefix = self.text.get("1.0", tk.INSERT)
        active_name = self.active_var.get()
        pred = self._predict_with(active_name, prefix)

        # If user already typed part of a word at cursor, complete the remainder
        import re
        m = re.search(r"[A-Za-z0-9_]+$", prefix)
        if m and pred.startswith(m.group(0)) and len(pred) > len(m.group(0)):
            insertion = pred[len(m.group(0)) :]
        else:
            sep = " " if (prefix and not prefix[-1].isspace()) else ""
            insertion = sep + pred

        self.text.insert(tk.INSERT, insertion)
        self.update_prediction()

    def on_tab_key(self, _event: tk.Event) -> str:
        self.accept_suggestion()
        return "break"

    def swap_models(self) -> None:
        a = self.active_var.get()
        b = self.compare_var.get()
        self.active_var.set(b)
        self.compare_var.set(a)
        self.update_prediction()

    def save_note(self) -> None:
        note = self.notes_entry.get().strip()
        if not note:
            return
        notes_path = BASE_DIR / "editor_experience_notes.md"
        with notes_path.open("a", encoding="utf-8") as f:
            f.write(f"- **[{self.active_var.get()} vs {self.compare_var.get()}]** {note}\n")
        self.notes_entry.delete(0, tk.END)


def main() -> None:
    corpus = ensure_corpus_and_docs()
    train_items, _ = split_train_test(corpus, train_ratio=0.70)
    train_docs = [code for _, code in train_items]

    root = tk.Tk()
    MiniCopilotEditor(root, train_docs)
    root.mainloop()


if __name__ == "__main__":
    main()