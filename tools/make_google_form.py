"""Write an Apps Script that builds the blind rating Google Form.

Usage (from project root):
  .venv/bin/python tools/make_google_form.py        -> data/out/create_rating_form.gs
Paste the .gs file into a new project at https://script.google.com, choose the
function createRatingForm and press Run. The log prints the form and sheet links.
Questions keep the order of data/out/rating_sheet.csv, so rating_sheet.key.json
still maps them back to their input condition.
"""
import csv, json, re
from pathlib import Path

rows = list(csv.DictReader(open("data/out/rating_sheet.csv", encoding="utf-8")))
notes = Path("data/notes.txt").read_text(encoding="utf-8").strip()
transcript = Path("data/ref_full.txt").read_text(encoding="utf-8").strip()

# transcript in chunks of about 1,500 characters (form help text stays readable)
chunks, cur = [], ""
for s in re.split(r"(?<=[.?!])\s+", transcript):
    if len(cur) + len(s) > 1500:
        chunks.append(cur.strip()); cur = ""
    cur += s + " "
if cur.strip():
    chunks.append(cur.strip())

data = {
    "questions": [{"stem": r["question"], "options": [r["A"], r["B"], r["C"], r["D"]],
                   "key": r["key"]} for r in rows],
    "notes": notes,
    "transcript": chunks,
}

GS = r"""/**
 * LectureMCQ: builds the blind question-rating form and its response sheet.
 *
 * First run: leave FORM_ID empty and run createRatingForm. A new form and
 * response sheet are created; their links are printed in the execution log.
 * To rebuild an existing form and keep its link, paste its ID into FORM_ID
 * (the long code between /d/ and /edit in the edit link) and run again.
 * Rebuilding deletes all items, so do it before any responses arrive.
 */
const FORM_ID = '';
const DATA = __DATA__;

function createRatingForm() {
  let form, ss = null;
  if (FORM_ID) {
    form = FormApp.openById(FORM_ID);
    form.getItems().forEach(it => form.deleteItem(it));
  } else {
    form = FormApp.create('LectureMCQ: rate the generated questions');
    ss = SpreadsheetApp.create('LectureMCQ rating responses');
    form.setDestination(FormApp.DestinationType.SPREADSHEET, ss.getId());
  }
  form.setDescription(
    'These 30 multiple-choice questions were generated automatically from a 10-minute lecture, ' +
    '"Introduction to Neural Networks" (Upskill Uganda, https://www.youtube.com/watch?v=q_i-gSd4ljs). ' +
    'They are in random order, five per page. Rating all of them takes about 20 minutes, ' +
    'but you can stop at the end of any page: choose "I\'m finished: go to the last page", press Next, then Submit. ' +
    'You can also leave any question blank to skip it.\n\n' +
    'Scales:\n' +
    'Relevance: 1 = not covered in the lecture, 5 = central to the lecture.\n' +
    'Clarity: 1 = confusing or ambiguous, 5 = clear.\n' +
    'Distractors plausible: 1 = the wrong options are obviously wrong, 5 = all of them would tempt a student who missed the lecture.\n' +
    'Key correct: is the marked answer right?\n' +
    'Usable as is: would you give the question to students without changes?');
  form.setProgressBar(true);
  form.setCollectEmail(false);
  form.addTextItem().setTitle('Your name or initials').setRequired(true);
  const readFirst = form.addMultipleChoiceItem()
      .setTitle('Read the lecture slides and transcript first?')
      .setHelpText('Useful if you have not watched the lecture. You can skip this.').setRequired(true);

  // Optional reference page (only reached if the rater chooses it)
  const refPage = form.addPageBreakItem().setTitle('Reference: lecture slides and transcript')
      .setHelpText('Optional reading. Press Next to start rating.');
  form.addSectionHeaderItem().setTitle('Slides (used as the lecturer\'s notes)').setHelpText(DATA.notes);
  DATA.transcript.forEach((t, i) =>
    form.addSectionHeaderItem().setTitle('Transcript, part ' + (i + 1) + ' of ' + DATA.transcript.length).setHelpText(t));

  // Question pages, five per page, each ending with continue / submit
  const pages = [], gates = [];
  DATA.questions.forEach((q, i) => {
    const n = i + 1, last = Math.min(n + 4, DATA.questions.length);
    if (i % 5 === 0) {
      pages.push(form.addPageBreakItem().setTitle('Questions ' + n + ' to ' + last)
          .setHelpText('Leave a question blank to skip it.'));
    }
    const help = ['A', 'B', 'C', 'D'].map((l, j) => l + '. ' + q.options[j]).join('\n') +
                 '\n\nAnswer key: ' + q.key;
    form.addGridItem().setTitle('Q' + n + '. ' + q.stem).setHelpText(help)
        .setRows(['Relevance', 'Clarity', 'Distractors plausible'])
        .setColumns(['1', '2', '3', '4', '5']).setRequired(false);
    form.addGridItem().setTitle('Q' + n + ' (check)')
        .setRows(['Key correct', 'Usable as is'])
        .setColumns(['Yes', 'No']).setRequired(false);
    if (n % 5 === 0 || n === DATA.questions.length) {   // end of a page
      gates.push(form.addMultipleChoiceItem().setTitle('Questions ' + n + ' done. Continue, or finish now?'));
    }
  });
  const endPage = form.addPageBreakItem().setTitle('Last page')
      .setHelpText('Add a comment if you like, then press Submit below.');
  form.addParagraphTextItem().setTitle('Any comments? Please mention question numbers.');

  // Navigation (set after all pages exist)
  readFirst.setChoices([
    readFirst.createChoice('No, start rating', pages[0]),
    readFirst.createChoice('Yes, show them first', refPage)]);
  gates.forEach((g, k) => {
    if (k + 1 < pages.length) {
      g.setChoices([g.createChoice('Continue to the next questions', pages[k + 1]),
                    g.createChoice('I\'m finished: go to the last page', endPage)]);
    } else {
      g.setChoices([g.createChoice('Go to the last page', endPage)]);
    }
  });

  Logger.log('Send this link to raters:  ' + form.getPublishedUrl());
  Logger.log('Edit the form:             ' + form.getEditUrl());
  if (ss) Logger.log('Responses sheet:           ' + ss.getUrl());
}
"""

out = Path("data/out/create_rating_form.gs")
out.write_text(GS.replace("__DATA__", json.dumps(data, ensure_ascii=False, indent=1)), encoding="utf-8")
print(f"{len(rows)} questions -> {out} ({out.stat().st_size // 1024} KB)")
