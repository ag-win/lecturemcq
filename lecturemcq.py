#!/usr/bin/env python3
"""LectureMCQ prototype: lecture audio (+ optional notes) -> MCQs -> phone quiz.

Subcommands:
  transcribe  audio -> SRT via external whisper (WHISPER_CMD in .env)
  text        SRT/VTT -> plain text (optionally first N minutes)
  generate    transcript and/or notes -> MCQ JSON via OpenAI-compatible LLM
  quiz        MCQ JSON -> self-contained HTML quiz
  rubric      MCQ JSON files -> CSV rating sheet for lecturers
  wer         word error rate of hypothesis vs hand-corrected reference
"""
import argparse, csv, html, json, os, re, shlex, subprocess, sys, time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
OUT = Path("data/out")


# ---------------------------------------------------------------- captions
def _ts(s):
    h, m, rest = s.replace(",", ".").split(":")
    return int(h) * 3600 + int(m) * 60 + float(rest)


def read_captions(path, max_minutes=None):
    """Parse SRT or VTT into plain text. Handles YouTube rolling auto-captions."""
    raw = Path(path).read_text(encoding="utf-8", errors="ignore")
    lines_out, cutoff = [], (max_minutes * 60 if max_minutes else None)
    for block in re.split(r"\n\s*\n", raw):
        rows = block.strip().splitlines()
        tline = next((r for r in rows if "-->" in r), None)
        if not tline:
            continue
        start = _ts(tline.split("-->")[0].strip().split()[0])
        if cutoff is not None and start >= cutoff:
            break
        for r in rows[rows.index(tline) + 1:]:
            r = re.sub(r"<[^>]+>", "", r).strip()  # strip VTT inline tags
            if r and (not lines_out or r != lines_out[-1]):
                lines_out.append(r)
    return " ".join(lines_out)


def load_text(path, max_minutes=None):
    if path is None:
        return ""
    p = Path(path)
    if p.suffix.lower() in (".srt", ".vtt"):
        return read_captions(p, max_minutes)
    if p.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return "\n".join(pg.extract_text() or "" for pg in PdfReader(p).pages)
    return p.read_text(encoding="utf-8", errors="ignore")


# ---------------------------------------------------------------- transcribe
def cmd_transcribe(a):
    cmd_t = os.getenv("WHISPER_CMD")
    if not cmd_t:
        sys.exit("Set WHISPER_CMD in .env")
    OUT.mkdir(parents=True, exist_ok=True)
    wav = OUT / (Path(a.audio).stem + ".16k.wav")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", a.audio,
                    "-ar", "16000", "-ac", "1", str(wav)], check=True)
    out = OUT / (Path(a.audio).stem + ".whisper")
    cmd = cmd_t.format(wav=shlex.quote(str(wav)), out=shlex.quote(str(out)))
    print("$", cmd)
    t0 = time.time()
    subprocess.run(cmd, shell=True, check=True)
    print(f"done in {time.time() - t0:.0f}s -> {out}.srt")


def cmd_text(a):
    print(load_text(a.file, a.minutes))


# ---------------------------------------------------------------- generate
SYSTEM = """You write multiple-choice questions (MCQs) for university students to answer
straight after a lecture, as retrieval practice. Rules:
- Ask only about content actually present in the material given. No outside facts.
- Test understanding (why/how/apply/compare), not just recall of a single word.
- Exactly 4 options. One is clearly correct; 3 distractors are plausible
  misconceptions, similar in length and style. No "all/none of the above".
- The transcript comes from speech recognition and may mis-spell technical terms.
  Where notes are given, use their spelling. Never build a question on an
  obviously garbled phrase.
- Give a one-sentence explanation of why the answer is correct.
Return ONLY JSON: {"questions":[{"stem":"...","options":["...","...","...","..."],
"answer":<index 0-3>,"explanation":"...","topic":"<short topic>"}]}"""


def chunks(text, n_words):
    w = text.split()
    return [" ".join(w[i:i + n_words]) for i in range(0, len(w), n_words)] or [""]


def parse_json(s):
    s = re.sub(r"^```(?:json)?|```$", "", s.strip(), flags=re.M).strip()
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S)  # Qwen-style reasoning
    s = re.sub(r"<\|channel>.*?<channel\|>", "", s, flags=re.S).strip()  # Gemma 4
    i = min([x for x in (s.find("{"), s.find("[")) if x >= 0], default=0)
    obj = json.loads(s[i:s.rfind("}" if s[i] == "{" else "]") + 1])
    return obj["questions"] if isinstance(obj, dict) else obj


def valid(q):
    return (isinstance(q.get("stem"), str) and isinstance(q.get("options"), list)
            and len(q["options"]) == 4 and isinstance(q.get("answer"), int)
            and 0 <= q["answer"] < 4)


def ask_llm(client, user, tries=3):
    last = None
    for _ in range(tries):
        try:
            r = client.chat.completions.create(
                model=os.environ["LLM_MODEL"],
                temperature=float(os.getenv("LLM_TEMPERATURE", 0.4)),
                messages=[{"role": "system", "content": SYSTEM},
                          {"role": "user", "content": user}])
            qs = [q for q in parse_json(r.choices[0].message.content) if valid(q)]
            if qs:
                return qs
            last = "no valid questions"
        except Exception as e:  # bad JSON, server error: retry
            last = e
    raise RuntimeError(f"LLM failed after {tries} tries: {last}")


def cmd_generate(a):
    from openai import OpenAI
    client = OpenAI(base_url=os.environ["LLM_BASE_URL"],
                    api_key=os.getenv("LLM_API_KEY", "x"))
    transcript = load_text(a.transcript, a.minutes)
    notes = load_text(a.notes)
    if not transcript and not notes:
        sys.exit("Give --transcript and/or --notes")
    n = a.n or int(os.getenv("MCQ_PER_CHUNK", 10))
    parts = chunks(transcript, int(os.getenv("CHUNK_WORDS", 2500))) if transcript else [""]
    allq, t0 = [], time.time()
    for k, part in enumerate(parts, 1):
        user = f"Write {n} MCQs.\n"
        if notes:
            user += f"\n=== LECTURER'S NOTES ===\n{notes}\n"
        if part:
            user += f"\n=== LECTURE TRANSCRIPT (part {k}/{len(parts)}) ===\n{part}\n"
        print(f"chunk {k}/{len(parts)} ...", file=sys.stderr)
        allq += ask_llm(client, user)
    for i, q in enumerate(allq, 1):
        q["id"] = f"{a.label}-{i:02d}"
    meta = {"label": a.label, "model": os.environ["LLM_MODEL"],
            "transcript": a.transcript, "notes": a.notes, "minutes": a.minutes,
            "seconds": round(time.time() - t0, 1), "questions": allq}
    OUT.mkdir(parents=True, exist_ok=True)
    out = Path(a.out or OUT / f"mcq_{a.label}.json")
    out.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"{len(allq)} questions in {meta['seconds']}s -> {out}")


# ---------------------------------------------------------------- quiz
QUIZ = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title><style>
body{font:16px/1.5 system-ui,sans-serif;max-width:680px;margin:auto;padding:16px;background:#f7f7f5;color:#1f2937}
h1{font-size:1.3rem;color:#0f5c6e}.q{background:#fff;border-radius:10px;padding:14px;margin:14px 0;box-shadow:0 1px 3px #0002}
.q p{font-weight:600;margin:0 0 8px}button.o{display:block;width:100%;text-align:left;margin:6px 0;padding:10px;
border:1px solid #ccc;border-radius:8px;background:#fff;font:inherit;cursor:pointer}
.ok{background:#d1fae5!important;border-color:#059669!important}.bad{background:#fee2e2!important;border-color:#dc2626!important}
.ex{display:none;font-size:.9rem;color:#374151;margin-top:6px}#score{position:sticky;top:0;background:#0f5c6e;color:#fff;
padding:8px 12px;border-radius:8px}.hint{font-size:.9rem;color:#4b5563}#again{display:none;margin:16px 0;padding:10px 16px;
border:0;border-radius:8px;background:#0f5c6e;color:#fff;font:inherit}</style></head><body>
<h1>__TITLE__</h1><p class="hint">Tap one answer per question. Your choice is final; the correct answer and an explanation appear straight away.</p>
<div id="score"></div><div id="qs"></div><button id="again" onclick="location.reload()">Try again</button>
<script>
const Q=__DATA__;let done=0,right=0;const box=document.getElementById('qs');
upd();Q.forEach((q,i)=>{const d=document.createElement('div');d.className='q';
 d.innerHTML='<p>'+(i+1)+'. '+esc(q.stem)+'</p>';
 q.options.forEach((o,j)=>{const b=document.createElement('button');b.className='o';
  b.textContent=String.fromCharCode(65+j)+'. '+o;b.onclick=()=>pick(d,q,j);d.appendChild(b)});
 const e=document.createElement('div');e.className='ex';e.textContent=q.explanation||'';d.appendChild(e);box.appendChild(d)});
function pick(d,q,j){if(d.dataset.done)return;d.dataset.done=1;done++;const bs=d.querySelectorAll('button');
 bs[q.answer].classList.add('ok');bs[q.answer].textContent='\u2713 '+bs[q.answer].textContent;
 if(j===q.answer)right++;else{bs[j].classList.add('bad');bs[j].textContent='\u2717 '+bs[j].textContent}
 d.querySelector('.ex').style.display='block';upd()}
function upd(){document.getElementById('score').textContent='Answered '+done+' of '+Q.length+'  \u00b7  Score '+right+
 (done===Q.length?'  \u00b7  finished':'');if(done===Q.length)document.getElementById('again').style.display='block'}
function esc(s){return s.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}
</script></body></html>"""


def cmd_quiz(a):
    meta = json.loads(Path(a.mcq).read_text())
    title = html.escape(a.title)
    data = json.dumps(meta["questions"], ensure_ascii=False).replace("</", "<\\/")
    out = Path(a.out or Path(a.mcq).with_suffix(".html"))
    out.write_text(QUIZ.replace("__TITLE__", title).replace("__DATA__", data))
    print("->", out)


# ---------------------------------------------------------------- rubric
RATE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Rate the questions</title><style>
:root{--ink:#1f2937;--acc:#0f5c6e;--accl:#e3f0f2;--mut:#6b7280;--ok:#059669}
*{box-sizing:border-box}body{font:15px/1.5 system-ui,sans-serif;margin:0;background:#f7f7f5;color:var(--ink)}
main{max-width:760px;margin:auto;padding:16px}h1{font-size:1.3rem;color:var(--acc);margin:.2em 0}
header{position:sticky;top:0;z-index:5;background:#f7f7f5;padding:8px 0;border-bottom:1px solid #ddd}
.bar{display:flex;gap:8px;flex-wrap:wrap;align-items:center}.prog{flex:1;min-width:140px;height:10px;background:#ddd;border-radius:5px;overflow:hidden}
.prog i{display:block;height:100%;background:var(--acc);width:0}button{font:inherit;border:1px solid var(--acc);background:#fff;color:var(--acc);
border-radius:8px;padding:6px 12px;cursor:pointer}button.p{background:var(--acc);color:#fff}
.help{font-size:.88rem;color:#374151;background:#fff;border-radius:10px;padding:10px 14px;margin:12px 0}
.help b{color:var(--acc)}.card{background:#fff;border-radius:10px;padding:14px;margin:14px 0;box-shadow:0 1px 3px #0002;border-left:5px solid #ddd}
.card.done{border-left-color:var(--ok)}.stem{font-weight:600;margin:0 0 6px}.opt{margin:2px 0;padding:4px 8px;border-radius:6px}
.opt.key{background:#d1fae5;font-weight:600}.opt.key:after{content:"  \u2190 key";color:var(--ok);font-weight:400;font-size:.85em}
.row{display:flex;align-items:center;gap:8px;margin:6px 0;flex-wrap:wrap}.row>span{width:150px;font-size:.9rem}
.seg{display:inline-flex;border:1px solid #ccc;border-radius:8px;overflow:hidden}.seg button{border:0;border-radius:0;color:var(--ink);
min-width:40px;padding:6px 10px;border-right:1px solid #ddd}.seg button:last-child{border-right:0}.seg button.on{background:var(--acc);color:#fff}
textarea{width:100%;font:inherit;border:1px solid #ccc;border-radius:8px;padding:6px;min-height:2.2em}
#ref{position:fixed;inset:0 0 0 auto;width:min(480px,100%);background:#fff;box-shadow:-2px 0 12px #0003;z-index:10;display:none;flex-direction:column}
#ref.on{display:flex}#ref .tabs{display:flex;gap:6px;padding:10px;border-bottom:1px solid #ddd}#ref pre{flex:1;overflow:auto;margin:0;padding:12px;
white-space:pre-wrap;font:14px/1.5 system-ui,sans-serif}#csv{width:100%;height:8em;display:none;font:12px monospace}
.mut{color:var(--mut);font-size:.85rem}#mini{display:none}
@media(max-width:640px){header{position:static}#mini{display:flex;position:fixed;left:0;right:0;bottom:0;z-index:6;gap:8px;
align-items:center;justify-content:space-between;background:var(--acc);color:#fff;padding:8px 12px calc(8px + env(safe-area-inset-bottom,0px))}
#mini button{background:#fff;color:var(--acc);border:0}main{padding-bottom:70px}}</style></head><body>
<main><header><h1>Rate the generated questions</h1><div class="bar"><div class="prog"><i id="pi"></i></div>
<span id="pt" class="mut"></span><button onclick="refOpen()">Reference</button><button class="p" onclick="exportCsv()">Export CSV</button>
<button onclick="copyCsv()">Copy CSV</button><button class="p" onclick="saveCopy()">Save rated copy</button></div>
<div class="bar" style="margin-top:6px"><label class="mut" for="who">Rater:</label><input id="who" placeholder="your name or initials"
 style="font:inherit;border:1px solid #ccc;border-radius:8px;padding:4px 8px;flex:1;max-width:260px"><span id="st" class="mut"></span></div><textarea id="csv" readonly></textarea></header>
<div class="help">Rate each question. Your answers save automatically in this browser. When finished, press <b>Save rated copy</b> and send that file back (it contains your ratings), or press <b>Export CSV</b>.
<br><b>Relevance</b> 1 = not covered in the lecture, 5 = central to it. <b>Clarity</b> 1 = confusing, 5 = clear.
<b>Distractors</b> 1 = obviously wrong, 5 = all plausible. <b>Key correct</b>: is the marked answer right?
<b>Usable</b>: would you give it to students as is? Use <b>Reference</b> for the lecture slides and transcript.</div>
<div id="qs"></div><p class="mut">Ratings are stored only in this browser until you export them.
<button onclick="if(window.confirmReset){reset()}else{window.confirmReset=1;this.textContent='Click again to clear all ratings'}">Clear all ratings</button></p></main>
<div id="mini"><span id="mt"></span><button onclick="saveCopy()">Save rated copy</button></div>
<aside id="ref"><div class="tabs"><button id="t1" class="p" onclick="refTab(0)">Slides</button><button id="t2" onclick="refTab(1)">Transcript</button>
<span style="flex:1"></span><button onclick="refClose()">Close</button></div><pre id="rt"></pre></aside>
<script id="saved" type="application/json">{}</script>
<script>
const SRC='<!doctype html>\\n'+document.documentElement.outerHTML;
const D=__DATA__,K='rate:'+D.sheet+':'+D.rows.length,F=[['relevance_1to5','Relevance',[1,2,3,4,5]],['clarity_1to5','Clarity',[1,2,3,4,5]],
['distractors_plausible_1to5','Distractors',[1,2,3,4,5]],['correct_key_yes_no','Key correct',['yes','no']],['usable_yes_no','Usable',['yes','no']]];
let E={},L={};try{E=JSON.parse(document.getElementById('saved').textContent||'{}')}catch(e){}
try{L=JSON.parse(localStorage.getItem(K)||'{}')}catch(e){}
const B=((L.t||0)>(E.t||0))?L:E;let S=B.S||{};const who=document.getElementById('who');who.value=B.who||'';
if(E.t)document.getElementById('st').textContent='Ratings saved in this file: '+new Date(E.t).toLocaleString();
function save(){try{localStorage.setItem(K,JSON.stringify({t:Date.now(),who:who.value,S}))}catch(e){}prog()}
who.oninput=save;
const box=document.getElementById('qs');
D.rows.forEach((q,i)=>{const c=document.createElement('div');c.className='card';c.id='c'+i;S[i]=S[i]||{};
 const h=document.createElement('p');h.className='stem';h.textContent=(i+1)+'. '+q.stem;c.appendChild(h);
 q.options.forEach((o,j)=>{const d=document.createElement('div');d.className='opt'+(j===q.answer?' key':'');
  d.textContent='ABCD'[j]+'. '+o;c.appendChild(d)});
 F.forEach(([k,lab,vals])=>{const r=document.createElement('div');r.className='row';const l=document.createElement('span');
  l.textContent=lab;r.appendChild(l);const g=document.createElement('div');g.className='seg';
  vals.forEach(v=>{const b=document.createElement('button');b.textContent=v;if(String(S[i][k])===String(v))b.className='on';
   b.onclick=()=>{S[i][k]=v;g.querySelectorAll('button').forEach(x=>x.className='');b.className='on';mark(i);save()};g.appendChild(b)});
  r.appendChild(g);c.appendChild(r)});
 const t=document.createElement('textarea');t.placeholder='Comment (optional)';t.value=S[i].comment||'';
 t.oninput=()=>{S[i].comment=t.value;save()};c.appendChild(t);box.appendChild(c);mark(i)});
function full(i){return F.every(([k])=>S[i][k]!==undefined&&S[i][k]!=='')}
function mark(i){document.getElementById('c'+i).classList.toggle('done',full(i))}
function prog(){const n=D.rows.filter((_,i)=>full(i)).length;document.getElementById('pi').style.width=(100*n/D.rows.length)+'%';
 document.getElementById('pt').textContent=document.getElementById('mt').textContent='Rated '+n+' of '+D.rows.length}
function q(v){v=String(v??'');return /[",\\n]/.test(v)?'"'+v.replace(/"/g,'""')+'"':v}
function csv(){const H=['id','question','A','B','C','D','key',...F.map(f=>f[0]),'comment'];
 return [H.join(',')].concat(D.rows.map((r,i)=>[r.id,r.stem,...r.options,'ABCD'[r.answer],...F.map(f=>S[i][f[0]]),S[i].comment].map(q).join(','))).join('\\r\\n')+'\\r\\n'}
function exportCsv(){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([csv()],{type:'text/csv'}));
 a.download=D.sheet.replace(/\\.csv$/,'')+'_filled.csv';document.body.appendChild(a);a.click();a.remove();showCsv()}
function showCsv(){const t=document.getElementById('csv');t.value=csv();t.style.display='block'}
function copyCsv(){showCsv();const t=document.getElementById('csv');t.select();
 (navigator.clipboard?navigator.clipboard.writeText(t.value):Promise.reject()).catch(()=>document.execCommand('copy'))}
function saveCopy(){const j=JSON.stringify({t:Date.now(),who:who.value,S}).replace(/</g,'\\u003c');
 const h=SRC.replace(/<script id="saved" type="application\\/json">[\\s\\S]*?<\\/script>/,()=>'<script id="saved" type="application/json">'+j+'<\\/script>');
 const n=(who.value||'rater').replace(/[^A-Za-z0-9_-]+/g,'_');const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob([h],{type:'text/html'}));a.download=D.sheet.replace(/\\.csv$/,'')+'_rated_'+n+'.html';
 document.body.appendChild(a);a.click();a.remove();document.getElementById('st').textContent='Saved copy downloaded \u2014 send that file back.'}
function reset(){S={};try{localStorage.removeItem(K)}catch(e){}location.reload()}
const R=[D.notes||'(no notes supplied)',D.transcript||'(no transcript supplied)'];
function refTab(n){document.getElementById('rt').textContent=R[n];document.getElementById('t1').className=n?'':'p';document.getElementById('t2').className=n?'p':''}
function refOpen(){document.getElementById('ref').classList.add('on');refTab(0)}function refClose(){document.getElementById('ref').classList.remove('on')}
prog();
</script></body></html>"""


def cmd_rubric(a):
    rows = []
    for f in a.mcq:
        rows += json.loads(Path(f).read_text())["questions"]
    if a.blind:  # hide which condition produced each question
        import random
        random.Random(42).shuffle(rows)
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "question", "A", "B", "C", "D", "key",
                    "relevance_1to5", "clarity_1to5", "correct_key_yes_no",
                    "distractors_plausible_1to5", "usable_yes_no", "comment"])
        for q in rows:
            w.writerow(["" if a.blind else q["id"], q["stem"], *q["options"],
                        "ABCD"[q["answer"]]] + [""] * 6)
    if a.blind:
        Path(a.out).with_suffix(".key.json").write_text(
            json.dumps([q["id"] for q in rows], indent=1))
    print(f"{len(rows)} rows -> {a.out}")
    if a.html:  # interactive rating page, same row order and CSV columns
        data = {"rows": [{"id": "" if a.blind else q["id"], "stem": q["stem"],
                          "options": q["options"], "answer": q["answer"]} for q in rows],
                "notes": load_text(a.ref_notes), "transcript": load_text(a.ref_transcript),
                "sheet": Path(a.out).name}
        js = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
        out = Path(a.out).with_suffix(".html")
        out.write_text(RATE.replace("__DATA__", js))
        print("->", out)


# ---------------------------------------------------------------- wer
def cmd_wer(a):
    import jiwer
    ref = load_text(a.ref)
    hyp = load_text(a.hyp, a.minutes)
    norm = jiwer.Compose([jiwer.ToLowerCase(), jiwer.RemovePunctuation(),
                          jiwer.RemoveMultipleSpaces(), jiwer.Strip(),
                          jiwer.ReduceToListOfListOfWords()])
    o = jiwer.process_words(ref, hyp, reference_transform=norm, hypothesis_transform=norm)
    n = o.hits + o.substitutions + o.deletions
    print(f"ref words {n} | WER {o.wer:.1%} | sub {o.substitutions} "
          f"del {o.deletions} ins {o.insertions}")
    if a.show:
        print(jiwer.visualize_alignment(o, show_measures=False)[:a.show])


# ---------------------------------------------------------------- cli
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    t = s.add_parser("transcribe"); t.add_argument("audio")
    t.set_defaults(f=cmd_transcribe)
    x = s.add_parser("text"); x.add_argument("file")
    x.add_argument("--minutes", type=float); x.set_defaults(f=cmd_text)
    g = s.add_parser("generate")
    g.add_argument("--transcript"); g.add_argument("--notes")
    g.add_argument("--label", required=True, help="e.g. audio, notes, both")
    g.add_argument("--minutes", type=float, help="use only first N minutes")
    g.add_argument("-n", type=int); g.add_argument("--out")
    g.set_defaults(f=cmd_generate)
    q = s.add_parser("quiz"); q.add_argument("mcq")
    q.add_argument("--title", default="Post-lecture quiz"); q.add_argument("--out")
    q.set_defaults(f=cmd_quiz)
    r = s.add_parser("rubric"); r.add_argument("mcq", nargs="+")
    r.add_argument("--out", default="data/out/rating_sheet.csv")
    r.add_argument("--blind", action="store_true")
    r.add_argument("--html", action="store_true", help="also write an interactive rating page")
    r.add_argument("--ref-notes", help="notes shown as reference on the rating page")
    r.add_argument("--ref-transcript", help="transcript shown as reference on the rating page")
    r.set_defaults(f=cmd_rubric)
    w = s.add_parser("wer"); w.add_argument("--ref", required=True)
    w.add_argument("--hyp", required=True); w.add_argument("--minutes", type=float)
    w.add_argument("--show", type=int, default=0, help="print N chars of alignment")
    w.set_defaults(f=cmd_wer)
    if len(sys.argv) == 1:
        p.print_help(); sys.exit(0)
    a = p.parse_args(); a.f(a)


if __name__ == "__main__":
    main()
