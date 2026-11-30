import random

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

ITEMS = [
    ("99213", "Consultation, established patient", 350),
    ("85025", "Complete blood count", 120),
    ("71046", "Chest X-ray, 2 views", 400),
    ("J1100", "Dexamethasone injection", 90),
    ("97110", "Physiotherapy session", 300),
]


def invoice(path, n, broken=False):
    c = canvas.Canvas(path, pagesize=A4)
    y = 780
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, y, "Al Noor Medical Clinic - Riyadh")
    y -= 24
    c.setFont("Helvetica", 10)
    for line in [
        f"Invoice No: INV-2026-{n:05d}",
        "Date: 2026-10-14",
        f"Member ID: M{random.randint(0, 14999):06d}",
        "Patient: Ahmed Al-Harbi",
        "Diagnosis: J20.9 Acute bronchitis",
    ]:
        c.drawString(50, y, line)
        y -= 16
    y -= 10
    total = 0
    lines = random.sample(ITEMS, 3)
    if broken:
        lines.append(lines[0])  # duplicated line
    for code, desc, price in lines:
        qty = random.randint(1, 3)
        amt = qty * price
        total += amt
        c.drawString(50, y, f"{code}  {desc}")
        c.drawRightString(500, y, f"{qty} x {price} = {amt} SAR")
        y -= 16
    shown = total + (500 if broken else 0)  # wrong total
    c.setFont("Helvetica-Bold", 11)
    c.drawRightString(500, y - 10, f"TOTAL: {shown} SAR")
    c.save()


for i in range(10):
    invoice(f"invoices/invoice_{i}.pdf", i, broken=(i % 3 == 0))
