"""One-off helper: creates data/security_policy.pdf so the demo includes a PDF.
Run once:  python scripts/make_sample_pdf.py
"""
from pathlib import Path

from fpdf import FPDF

SECTIONS = [
    ("Nimbus Labs Information Security Policy", ""),
    ("1. Passwords",
     "All employee passwords must be at least 14 characters long. Passwords must be "
     "stored in the company password manager, 1Password. Reusing a work password on any "
     "other website is not allowed. Passwords do not need to be rotated on a schedule, but "
     "must be changed immediately if a compromise is suspected."),
    ("2. Multi-Factor Authentication",
     "Multi-factor authentication (MFA) is mandatory for all company accounts. Hardware "
     "security keys (YubiKey) are required for administrators and engineers with production "
     "access. SMS codes are not accepted as a second factor."),
    ("3. Laptops and Devices",
     "Company laptops must have full-disk encryption enabled and must lock automatically "
     "after 5 minutes of inactivity. Operating system security updates must be installed "
     "within 7 days of release. Lost or stolen devices must be reported to the IT security "
     "team within 1 hour at security@nimbuslabs.example."),
    ("4. Data Classification",
     "Data is classified into four levels: Public, Internal, Confidential and Restricted. "
     "Customer files stored in Nimbus Drive are classified as Restricted. Restricted data "
     "must never be copied to personal devices or shared through personal email."),
    ("5. Incident Response",
     "Any suspected security incident must be reported within 1 hour. The security team "
     "classifies incidents as SEV1 (critical), SEV2 (major) or SEV3 (minor). For SEV1 "
     "incidents that affect customer data, affected customers are notified within 72 hours."),
    ("6. Security Training",
     "All employees must complete security awareness training when they join and then once "
     "per year. The company runs phishing simulation exercises every quarter."),
]

pdf = FPDF()
pdf.add_page()
for title, body in SECTIONS:
    pdf.set_font("Helvetica", "B", 16 if not body else 12)
    pdf.multi_cell(0, 10, title, new_x="LMARGIN", new_y="NEXT")
    if body:
        pdf.set_font("Helvetica", "", 11)
        pdf.multi_cell(0, 6, body, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

out = Path(__file__).resolve().parent.parent / "data" / "security_policy.pdf"
pdf.output(str(out))
print(f"Wrote {out}")
