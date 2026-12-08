# LectureMCQ

Turns a lecture recording (and optional lecturer notes) into a short multiple-choice quiz
that students can take on a phone.

Lecture audio → Whisper transcript → LLM-generated MCQs (validated) → offline HTML quiz

![Pipeline](docs/pipeline.png)

Repository: `<GITHUB_LINK>`

## Requirements
- Python 3.10+
- A Whisper build (e.g. whisper.cpp) for transcription
- Any OpenAI-compatible LLM server (llama.cpp, Ollama, LM Studio, vLLM)

## Setup
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env          # set LLM_BASE_URL, LLM_MODEL, WHISPER_CMD
alias mcq='.venv/bin/python lecturemcq.py'
```

## Usage
```bash
mcq transcribe data/lecture.mp3                         # -> data/out/lecture.whisper.srt
mcq generate --label both --transcript data/out/lecture.whisper.srt --notes data/notes.txt
mcq quiz data/out/mcq_both.json --title "Lecture title"  # -> data/out/mcq_both.html
mcq rubric data/out/mcq_*.json --blind --html            # blind rating sheet
mcq wer --ref data/ref.txt --hyp data/out/lecture.whisper.srt
```
Run `mcq` with no arguments for full help.

No local GPU? Run `./pack.sh`, upload the bundle to Google Drive and open
`colab/LectureMCQ_colab.ipynb` on a T4 runtime.

## Tests
```bash
.venv/bin/python -m pytest -v tests/
```
The LLM is replaced by a mock server, so no GPU or model is needed.

## Layout
| Path | Contents |
|---|---|
| `lecturemcq.py` | CLI: `transcribe`, `text`, `generate`, `quiz`, `rubric`, `wer` |
| `tests/` | Automated tests TC01–TC15 |
| `colab/` | Notebook for generation on a free Colab T4 |
| `tools/` | Google Form builder and ratings summary |
| `data/` | Your inputs and outputs (not committed) |

## AI assistance
The author chose the project and its scope, ran transcription and
generation, and reviewed and is responsible for all content.
Developed with help from Claude Opus 5.5 (Anthropic), used through Claude Code, for code,
tests and documentation. 
