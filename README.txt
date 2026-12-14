====================================================================
Mini-Copilot: Python Next-Word Code Prediction
====================================================================
Overview
This project builds a simple lightweight next-word code predictor for Python paired with a desktop text editor ("editor_app.py") and evaluation script ("evaluate.py"), benchmarking 21 models ("Letter-1..10", "Word-1..10", and "AST-Context") across 10 Python projects using train/test splitting and smoothing.

   Files Included

- "corpus_sources.py": Collects Python source files across 10 projects for training and test evaluation.
- "project_sources.md": Lists the source projects and files included in the dataset.
- "models.py": Implements "Letter-1" through "Letter-10", "Word-1" through "Word-10", and "AST-Context" with "<UNK>" handling and add-alpha smoothing.
- "evaluate.py": Runs train/test evaluation across all 21 models and writes "evaluation_results.json" and "evaluation_report.md".
- "editor_app.py": Desktop text editor showing live next-word suggestions, real-time model swapping, and notes saved to "editor_experience_notes.md".
- "evaluation_results.json": Generated JSON output containing benchmark metrics across all models.
- "evaluation_report.md": Generated summary report of accuracy, normalized edit distance, and syntax compliance.
- "editor_experience_notes.md": Notes recorded while testing predictions and model behavior in "editor_app.py".
- "README": Documentation of included files, execution steps, and known issues.

How to Run:
From the "mini_copilot" project directory (with ".venv" set up), activate the virtual environment and run:

-.\.venv\Scripts\Activate.ps1
-python evaluate.py
-python editor_app.py
====================================================================