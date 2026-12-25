import json
from pathlib import Path

LABELS = {
    "A": "Account access: sign-in, password, authentication.",
    "B": "Billing: invoice, payment, refund, subscription charge.",
    "C": "Synchronization: data differs across devices or is delayed.",
    "D": "Export: downloading reports or saving data to a file.",
}

# Each split has distinct, independently phrased requests.
DEMO = {
    "A": {
        "train": [
            "I forgot my password and cannot enter the dashboard.",
            "The login screen rejects my verification code.",
            "My account was locked after several attempts.",
            "How do I change the email used for sign-in?",
            "The reset link expired before I opened it.",
            "I cannot authenticate with my new phone.",
            "The app keeps sending me back to the login screen.",
            "My password works on the web but not on mobile.",
            "Two-step verification is preventing access.",
            "I need to recover access to my profile.",
        ],
        "dev": [
            "The authentication prompt never accepts my credentials.",
            "Where can I request a fresh password reset email?",
        ],
        "test": [
            "I replaced my phone and the security code is unavailable.",
            "Despite successful registration I cannot enter my workspace.",
            "The sign-in page reports too many failed attempts.",
        ],
    },
    "B": {
        "train": [
            "My card was charged twice for the same plan.",
            "Please send the receipt for my last payment.",
            "How can I get a refund for an unused subscription?",
            "The amount on the invoice is incorrect.",
            "My subscription was renewed without the discount.",
            "The payment was declined although my card is active.",
            "I need to update the payment method.",
            "Where can I find the monthly invoice?",
            "Why did the renewal price increase?",
            "A cancelled subscription still appears on my bank statement.",
        ],
        "dev": [
            "The tax charge on my invoice seems wrong.",
            "I paid for the annual plan but was billed monthly.",
        ],
        "test": [
            "The bank shows a second debit after the first succeeded.",
            "Could you return the money collected after cancellation?",
            "Our accounting team needs proof of the latest transaction.",
        ],
    },
    "C": {
        "train": [
            "Notes created on the laptop never arrive on my phone.",
            "Changes made offline disappear on the other device.",
            "My two computers show different task lists.",
            "The app is stuck on synchronizing.",
            "New records are visible only on the device I used.",
            "The cloud copy has not been updated for hours.",
            "Completed tasks return when I switch devices.",
            "The server and local copies contain different values.",
            "My colleague cannot see the edits I just saved.",
            "The document revision on my tablet is outdated.",
        ],
        "dev": [
            "The cloud version does not reflect today's edits.",
            "Items created on my phone take an hour to reach the web app.",
        ],
        "test": [
            "The same workspace has yesterday's values on one computer.",
            "After reconnecting, changes are not propagated to the tablet.",
            "A deleted entry remains visible in the other client.",
        ],
    },
    "D": {
        "train": [
            "The CSV download button produces an empty file.",
            "How do I save this report as a PDF?",
            "I need a spreadsheet containing all records.",
            "The download stops before the archive is complete.",
            "Can I obtain a copy of the table in CSV format?",
            "The exported dates are in the wrong format.",
            "The file generated from my report is unreadable.",
            "I want to save my project data to a local file.",
            "The PDF report is missing the final page.",
            "Where is the option to download the full history?",
        ],
        "dev": [
            "The downloaded spreadsheet lacks several columns.",
            "Can I retrieve the dashboard as a file for printing?",
        ],
        "test": [
            "I need an offline copy of my records in a spreadsheet.",
            "The generated archive cannot be opened after downloading.",
            "Saving a report to PDF removes its charts.",
        ],
    },
}

def main():
    root = Path("data/demo")
    root.mkdir(parents=True, exist_ok=False)
    (root / "labels.json").write_text(
        json.dumps(LABELS, indent=2), encoding="utf-8")
    for split in ("train", "dev", "test"):
        with (root / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for label, splits in DEMO.items():
                for i, message in enumerate(splits[split], 1):
                    row = {"id": f"{split}-{label}-{i:02d}",
                           "text": message, "label": label}
                    f.write(json.dumps(row) + "\n")
    print("Demo: 40 train / 8 dev / 12 test.")

if __name__ == "__main__":
    main()
