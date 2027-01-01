# uv documentation assistant

A question-answering assistant for [uv](https://github.com/astral-sh/uv), the Python package manager. It answers from 17 pages of the official documentation and says "I don't know" when the pages do not cover the question. A plain LLM without the documentation is included as the baseline.

Live app: https://uv-docs-assistant.streamlit.app (4-bit model on a shared CPU, so answers can take 15 seconds to a minute)

## Run it

You need Python 3.12 and uv. The first run downloads the models (about 3.2 GB with a GPU, 1.2 GB without).

```
uv venv --python 3.12
uv pip install -r requirements.txt
```

`requirements.txt` installs the CPU build of torch, which is what the hosted app uses. To repeat the experiments on an NVIDIA GPU, replace it with a CUDA build:

```
uv pip install torch --reinstall --index-url https://download.pytorch.org/whl/cu130
```

Web app:

```
uv run --no-project streamlit run app.py
```

Command line:

```
uv run --no-project python assistant.py "How do I clear the uv cache only for ruff?"
uv run --no-project python assistant.py --baseline "How do I clear the uv cache only for ruff?"
uv run --no-project python assistant.py
```

The last form is interactive. The command line always uses the 16-bit model, so it is slow without a GPU.

## Repeat the experiments

```
uv run --no-project python test_assistant.py
uv run --no-project python evaluate.py dev
uv run --no-project python evaluate.py dev --model HuggingFaceTB/SmolLM2-1.7B-Instruct
uv run --no-project python evaluate.py test
uv run --no-project python evaluate.py score
```

`dev` scores 16 tuning questions with keyword checks. `test` runs both systems on the 40 held-out questions. `score` builds the results table from the grades in `results/grades.csv`. If you run `test` again and the answers change, grade them again before running `score`.

## Files

| Path | What it is |
|---|---|
| `assistant.py` | chunking, retrieval, prompts, model, command line |
| `app.py` | Streamlit interface |
| `evaluate.py` | experiments and scoring |
| `evaluate_4bit.py` | dev questions on the 4-bit CPU model that the hosted app uses |
| `test_assistant.py` | quick checks that need no model |
| `questions.jsonl` | 16 dev and 40 test questions with reference answers |
| `sources/` | the 17 documentation pages, uv version 0.14.0 |
| `results/` | raw answers, grades and tables |
| `report/` | report and slides |

## Sources and licence

The pages in `sources/` are unmodified copies from the uv repository at tag 0.14.0. uv is licensed under MIT or Apache 2.0; the MIT text is in `sources/LICENSE-MIT`. The pages contain no personal data.
