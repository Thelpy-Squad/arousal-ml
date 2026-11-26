# uni-ml-project

1. Copy the dataset into `data/raw/` (yourself, in a file manager or terminal).
2. Open the folder in VS Code, open `notebooks/01_privacy_safe_pipeline.ipynb`, pick the `.venv` kernel, fill in cell 0 and run cells top-down.
3. Start Claude here: `cd ~/Work/thelpy/uni-ml-project && claude`. Every command asks for approval; Claude reads only `reports/*.json` and `src/`.

Privacy layers: deny rules in `.claude/settings.json` → guard hook `.claude/hooks/block_data_access.py` → your approval of each command.
Tests on synthetic data: `uv run pytest -q tests`.
Keep Copilot / AI chat in VS Code off for this folder.
