import json
from pathlib import Path
import pymupdf
from docx import Document

root = Path("data/demo")
corpus = root / "corpus"
corpus.mkdir(parents=True, exist_ok=True)

pages = [
    ("NimbusDesk account guide",
     "If a user enters five incorrect passwords within ten minutes, "
     "the account is locked for fifteen minutes. "
     "A password reset does not remove an active lock. "
     "Contact the service administrator only if access is still "
     "blocked after the lock expires."),
    ("NimbusDesk export guide",
     "The CSV export is limited to 5000 records per request. "
     "For a larger dataset, apply a date filter and export several "
     "smaller files. The export is delivered as a UTF-8 file. "
     "The export function is available to workspace editors.")
]
pdf = pymupdf.open()
for title, body in pages:
    p = pdf.new_page()
    p.insert_text((55, 70), title, fontsize=16)
    remaining = p.insert_textbox(
        (55, 100, 540, 750), body, fontsize=12)
    if remaining < 0:
        pdf.close()
        raise ValueError(f"Text does not fit: {title}")
pdf.save(corpus / "guide.pdf")
pdf.close()

doc = Document()
doc.add_heading("NimbusDesk billing FAQ", 0)
doc.add_paragraph(
    "Invoices are issued on the first day of each month. "
    "Only workspace owners can download an invoice. "
    "An invoice is available as a PDF file for the previous "
    "twelve months."
)
doc.add_paragraph(
    "Changing the workspace name does not change past invoices. "
    "For an incorrect billing address, update the profile "
    "before the next invoice is issued."
)
doc.save(corpus / "billing.docx")

(corpus / "troubleshooting.md").write_text(
    "# Troubleshooting\n\n"
    "ERR_SYNC indicates that synchronization was interrupted. "
    "Wait two minutes before retrying synchronization. "
    "If the error repeats twice, send the diagnostic identifier "
    "to technical support. Do not delete the workspace.\n\n"
    "ERR_SAVE indicates that a draft could not be stored. "
    "Copy the draft text locally before reloading the page.\n",
    encoding="utf-8"
)
(corpus / "roles.txt").write_text(
    "Workspace roles\n"
    "Workspace viewers can read records but cannot edit them. "
    "Workspace editors can update records. "
    "Only workspace owners can invite new members. "
    "Workspace owners can also perform all editor actions.\n",
    encoding="utf-8"
)

def ev(source, unit, quote):
    return {"source": source, "unit": unit, "quote": quote}

data = [
    {"id": "d1", "type": "fact",
     "question": "What is the CSV export limit?",
     "facts": ["5000 records per request"],
     "evidence": [
         ev("guide.pdf", "page:2",
            "The CSV export is limited to 5000 records per request.")
     ]},
    {"id": "d2", "type": "paraphrase",
     "question": "How long must I wait before repeating a failed sync?",
     "facts": ["Wait two minutes before retrying synchronization."],
     "evidence": [
         ev("troubleshooting.md", "body",
            "Wait two minutes before retrying synchronization.")
     ]},
    {"id": "d3", "type": "multi",
     "question": "Can workspace editors export data and invite members?",
     "facts": ["Editors can export CSV.",
               "Only owners can invite new members."],
     "evidence": [
         ev("guide.pdf", "page:2",
            "The export function is available to workspace editors."),
         ev("roles.txt", "body",
            "Only workspace owners can invite new members.")
     ]},
    {"id": "d4", "type": "unanswerable",
     "question": "What is the price of the Enterprise subscription?",
     "facts": [], "evidence": []},
]
(root / "questions.json").write_text(
    json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
)
