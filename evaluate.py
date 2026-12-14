import json
from pathlib import Path

from corpus_sources import BASE_DIR, ensure_corpus_and_docs, split_train_test
from models import (
    ASTWordPredictor,
    SmoothedLetterNGramModel,
    SmoothedWordNGramModel,
    check_syntax_compliance,
    levenshtein_distance,
    normalized_edit_distance,
    tokenize_words,
)


def evaluate_predictor(
    predict_fn,
    test_items: list[tuple[str, str]],
    is_ast: bool = False,
    max_samples_per_file: int = 25,
) -> dict:
    """
    Simulates next-word prediction by truncating test files to prefixes,
    predicting the next word, and computing Accuracy + Edit Distance.
    """
    exact_matches = 0
    total_preds = 0
    total_edit_dist = 0
    total_norm_edit_dist = 0.0
    syntax_compliant_count = 0

    for _, code in test_items:
        tokens = tokenize_words(code)
        if len(tokens) < 2:
            continue

        # Choose up to `max_samples_per_file` cut points across the file
        indices = list(range(1, len(tokens)))
        if len(indices) > max_samples_per_file:
            step = len(indices) / max_samples_per_file
            indices = [indices[int(i * step)] for i in range(max_samples_per_file)]

        for idx in indices:
            target_word = tokens[idx]
            # Construct prefix up to just before `target_word`
            prefix_tokens = tokens[:idx]
            prefix_code = " ".join(prefix_tokens)

            if is_ast:
                pred_word, compliant = predict_fn(prefix_code)
            else:
                pred_word = predict_fn(prefix_code)
                compliant = check_syntax_compliance(prefix_code, pred_word)

            total_preds += 1
            if pred_word == target_word:
                exact_matches += 1
            if compliant:
                syntax_compliant_count += 1

            total_edit_dist += levenshtein_distance(pred_word, target_word)
            total_norm_edit_dist += normalized_edit_distance(pred_word, target_word)

    denom = max(1, total_preds)
    return {
        "samples": total_preds,
        "accuracy": round(exact_matches / denom, 4),
        "avg_edit_distance": round(total_edit_dist / denom, 4),
        "avg_normalized_edit_distance": round(total_norm_edit_dist / denom, 4),
        "syntax_compliance_rate": round(syntax_compliant_count / denom, 4),
    }


def main() -> None:
    corpus = ensure_corpus_and_docs()
    train_items, test_items = split_train_test(corpus, train_ratio=0.70)
    train_docs = [code for _, code in train_items]

    print(f"Loaded {len(corpus)} projects | Train files: {len(train_items)} | Test files: {len(test_items)}")

    results: list[dict] = []

    # 1. Letter n-grams (n = 1..10)
    for n in range(1, 11):
        char_model = SmoothedLetterNGramModel(n=n, alpha=0.5)
        char_model.fit(train_docs)
        metrics = evaluate_predictor(char_model.predict_next, test_items, is_ast=False)
        results.append({"model": f"Letter-{n}-gram", "family": "letter_ngram", "n": n, **metrics})

    # 2. Word n-grams (n = 1..10)
    for n in range(1, 11):
        word_model = SmoothedWordNGramModel(n=n, alpha=0.25)
        word_model.fit(train_docs)
        metrics = evaluate_predictor(word_model.predict_next, test_items, is_ast=False)
        results.append({"model": f"Word-{n}-gram", "family": "word_ngram", "n": n, **metrics})

    # 3. AST model
    ast_model = ASTWordPredictor(smoothing=0.2)
    ast_model.fit(train_docs)
    ast_metrics = evaluate_predictor(ast_model.predict_next, test_items, is_ast=True)
    results.append({"model": "AST-Context", "family": "ast", "n": None, **ast_metrics})

    # Rank best model by highest Accuracy, breaking ties with lowest normalized edit distance
    best_model = max(results, key=lambda r: (r["accuracy"], -r["avg_normalized_edit_distance"]))

    # Save JSON and Markdown report
    (BASE_DIR / "evaluation_results.json").write_text(
        json.dumps({"best_model": best_model, "results": results}, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# Mini-Copilot Model Evaluation Report",
        "",
        f"- **Projects:** {len(corpus)} documented Python projects",
        f"- **Split:** {len(train_items)} train files (70%) / {len(test_items)} test files (30%)",
        f"- **Best Model:** **{best_model['model']}** (Accuracy: {best_model['accuracy']:.2%}, "
        f"Avg Edit Distance: {best_model['avg_edit_distance']:.3f}, "
        f"Normalized Edit Distance: {best_model['avg_normalized_edit_distance']:.3f})",
        "",
        "| Model | Accuracy | Avg Edit Dist | Norm Edit Dist | Syntax Compliance |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in results:
        lines.append(
            f"| {r['model']} | {r['accuracy']:.2%} | {r['avg_edit_distance']:.3f} | "
            f"{r['avg_normalized_edit_distance']:.3f} | {r['syntax_compliance_rate']:.2%} |"
        )
    (BASE_DIR / "evaluation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n=== Evaluation Summary ===")
    print(f"{'Model':<16} | {'Accuracy':>8} | {'EditDist':>8} | {'NormED':>7} | {'SyntaxOK':>8}")
    print("-" * 60)
    for r in results:
        print(
            f"{r['model']:<16} | {r['accuracy']:>7.2%} | {r['avg_edit_distance']:>8.3f} | "
            f"{r['avg_normalized_edit_distance']:>7.3f} | {r['syntax_compliance_rate']:>7.2%}"
        )
    print(f"\nBest Model: {best_model['model']} (Accuracy={best_model['accuracy']:.2%}, NormED={best_model['avg_normalized_edit_distance']:.3f})")
    print("Saved evaluation_results.json and evaluation_report.md")


if __name__ == "__main__":
    main()