"""Automated tests for lecturemcq.py. Run: .venv/bin/python -m pytest -v tests/
IDs (TC-xx) match the test-case table in the report."""
import json, subprocess, sys, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import lecturemcq as L  # noqa: E402

GOOD_Q = {"stem": "What does a perceptron output?", "options": ["0 or 1", "A real number",
          "A vector", "A probability"], "answer": 0, "explanation": "Step function.", "topic": "p"}


# ---------------------------------------------------------------- transcript input
def test_tc01_srt_to_text(tmp_path):
    f = tmp_path / "a.srt"
    f.write_text("1\n00:00:00,000 --> 00:00:02,000\n Hello everyone\n\n"
                 "2\n00:00:02,000 --> 00:00:04,000\n this is a lecture\n")
    assert L.load_text(f) == "Hello everyone this is a lecture"


def test_tc02_youtube_rolling_captions_deduplicated(tmp_path):
    f = tmp_path / "a.vtt"
    f.write_text("WEBVTT\n\n00:00:00.000 --> 00:00:02.000\nhello <c>everyone</c>\n\n"
                 "00:00:02.000 --> 00:00:04.000\nhello everyone\nneural networks\n")
    assert L.load_text(f) == "hello everyone neural networks"


def test_tc03_minutes_cutoff(tmp_path):
    f = tmp_path / "a.srt"
    f.write_text("1\n00:00:10,000 --> 00:00:20,000\nfirst\n\n"
                 "2\n00:01:30,000 --> 00:01:40,000\nsecond\n")
    assert L.load_text(f, max_minutes=1) == "first"


@pytest.mark.skipif(not (ROOT / "data/out/lecture.whisper.srt").exists(),
                    reason="needs the real Whisper transcript in data/out/")
def test_tc04_real_lecture_transcript_loads():
    text = L.load_text(ROOT / "data/out/lecture.whisper.srt")
    assert 1400 < len(text.split()) < 2000 and "perceptron" in text.lower()


def test_tc05_chunking_preserves_all_words():
    words = " ".join(f"w{i}" for i in range(6000))
    parts = L.chunks(words, 2500)
    assert [len(p.split()) for p in parts] == [2500, 2500, 1000]
    assert " ".join(parts) == words


# ---------------------------------------------------------------- LLM output handling
@pytest.mark.parametrize("raw", [
    json.dumps({"questions": [GOOD_Q]}),                                   # plain
    "```json\n" + json.dumps({"questions": [GOOD_Q]}) + "\n```",           # fenced
    "<think>{reasoning}</think>" + json.dumps({"questions": [GOOD_Q]}),    # Qwen
    "<|channel>thought\n{x}<channel|>" + json.dumps({"questions": [GOOD_Q]}),  # Gemma 4
    "Sure! Here you go:\n" + json.dumps([GOOD_Q]),                         # bare list + chatter
])
def test_tc06_parse_llm_output_formats(raw):
    assert L.parse_json(raw)[0]["stem"] == GOOD_Q["stem"]


@pytest.mark.parametrize("bad", [
    {**GOOD_Q, "options": ["a", "b", "c"]},          # 3 options
    {**GOOD_Q, "answer": 4},                          # key out of range
    {**GOOD_Q, "answer": "A"},                        # key not an index
    {k: v for k, v in GOOD_Q.items() if k != "stem"},  # missing stem
])
def test_tc07_invalid_questions_rejected(bad):
    assert not L.valid(bad) and L.valid(GOOD_Q)


# ---------------------------------------------------------------- generate (mock LLM server)
class _Mock(BaseHTTPRequestHandler):
    replies = []

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        content = _Mock.replies.pop(0) if _Mock.replies else json.dumps({"questions": [GOOD_Q]})
        body = json.dumps({"id": "1", "object": "chat.completion", "created": 0, "model": "m",
                           "choices": [{"index": 0, "finish_reason": "stop",
                                        "message": {"role": "assistant", "content": content}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture
def mock_llm(monkeypatch):
    srv = HTTPServer(("127.0.0.1", 0), _Mock)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("LLM_BASE_URL", f"http://127.0.0.1:{srv.server_port}/v1")
    monkeypatch.setenv("LLM_MODEL", "mock")
    yield _Mock
    srv.shutdown()


def _run(*args, cwd):
    return subprocess.run([sys.executable, str(ROOT / "lecturemcq.py"), *args], cwd=cwd,
                          capture_output=True, text=True, timeout=60)


def test_tc08_generate_end_to_end(mock_llm, tmp_path):
    (tmp_path / "t.txt").write_text("the perceptron outputs zero or one " * 50)
    r = _run("generate", "--label", "t", "--transcript", "t.txt", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    meta = json.loads((tmp_path / "data/out/mcq_t.json").read_text())
    assert meta["questions"][0]["id"] == "t-01" and meta["model"] == "mock"


def test_tc09_generate_retries_after_bad_json(mock_llm, tmp_path):
    mock_llm.replies = ["not json at all", json.dumps({"questions": [{**GOOD_Q, "answer": 9}]})]
    (tmp_path / "n.txt").write_text("notes")
    r = _run("generate", "--label", "r", "--notes", "n.txt", cwd=tmp_path)
    assert r.returncode == 0, r.stderr       # third reply (default) is valid
    assert len(json.loads((tmp_path / "data/out/mcq_r.json").read_text())["questions"]) == 1


def test_tc10_generate_needs_input(mock_llm, tmp_path):
    r = _run("generate", "--label", "x", cwd=tmp_path)
    assert r.returncode != 0 and "transcript" in r.stderr.lower()


# ---------------------------------------------------------------- quiz + rating sheet
def test_tc11_quiz_html_self_contained_and_escaped(tmp_path):
    q = {**GOOD_Q, "stem": "Is <script>alert(1)</script> safe?", "id": "x-01"}
    (tmp_path / "m.json").write_text(json.dumps({"questions": [q]}))
    assert _run("quiz", "m.json", "--title", "T&<b>", cwd=tmp_path).returncode == 0
    html = (tmp_path / "m.html").read_text()
    assert "<script src" not in html and "http" not in html.split("<script>")[1]  # no external deps
    assert "</script>alert" not in html and "T&amp;&lt;b&gt;" in html               # escaped


def test_tc12_rating_sheet_is_blind(tmp_path):
    qs = [{**GOOD_Q, "id": f"audio-{i:02d}", "stem": f"Q{i}"} for i in range(5)]
    (tmp_path / "m.json").write_text(json.dumps({"questions": qs}))
    assert _run("rubric", "m.json", "--blind", "--out", "s.csv", cwd=tmp_path).returncode == 0
    sheet = (tmp_path / "s.csv").read_text()
    assert "audio" not in sheet and len(sheet.strip().splitlines()) == 6
    assert sorted(json.loads((tmp_path / "s.key.json").read_text())) == [q["id"] for q in qs]


# ---------------------------------------------------------------- WER
def test_tc13_wer_known_value(tmp_path):
    (tmp_path / "r.txt").write_text("the mark one perceptron was built at cornell")
    (tmp_path / "h.txt").write_text("The Mach one perceptron, was built at Cornell!")
    out = _run("wer", "--ref", "r.txt", "--hyp", "h.txt", cwd=tmp_path).stdout
    assert "WER 12.5%" in out and "sub 1" in out      # 1 error / 8 words; case+punct ignored


def test_tc14_quiz_feedback_not_colour_only(tmp_path):
    (tmp_path / "m.json").write_text(json.dumps({"questions": [{**GOOD_Q, "id": "x-01"}]}))
    assert _run("quiz", "m.json", cwd=tmp_path).returncode == 0
    html = (tmp_path / "m.html").read_text()
    assert "\u2713" in html and "\u2717" in html            # tick / cross text marks (real characters)
    assert "Answered " in html and "Try again" in html        # progress + restart


def test_tc15_rating_page_self_contained(tmp_path):
    qs = [{**GOOD_Q, "id": f"both-{i:02d}", "stem": f"Question {i}?"} for i in range(3)]
    (tmp_path / "m.json").write_text(json.dumps({"questions": qs}))
    (tmp_path / "n.txt").write_text("slide notes")
    r = _run("rubric", "m.json", "--blind", "--html", "--ref-notes", "n.txt", "--out", "s.csv", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    page = (tmp_path / "s.html").read_text()
    assert page.count('<script id="saved" type="application/json">{}</script>') == 1   # empty store
    assert all(f"Question {i}?" in page for i in range(3)) and "slide notes" in page
    assert "both-" not in page and "<script src" not in page                          # blind, offline
