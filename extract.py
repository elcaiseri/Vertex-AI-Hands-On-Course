from google import genai
from google.genai import types
from pydantic import BaseModel

from config import GEMINI_MODEL, PROJECT_ID


class LineItem(BaseModel):
    code: str
    description: str
    quantity: int
    unit_price: float
    amount: float


class Invoice(BaseModel):
    provider_name: str
    invoice_number: str
    invoice_date: str  # ISO yyyy-mm-dd
    member_id: str
    diagnosis_code: str | None
    line_items: list[LineItem]
    stated_total: float


client = genai.Client(vertexai=True, project=PROJECT_ID, location="global")


def extract(path: str) -> Invoice:
    mime = "application/pdf" if path.endswith(".pdf") else "image/jpeg"
    r = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[
            types.Part.from_bytes(data=open(path, "rb").read(), mime_type=mime),
            "Extract this medical invoice exactly as written. Copy numbers as printed; do not correct them. "
            "Arabic text stays in Arabic.",
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=Invoice,
            temperature=0,
        ),
    )
    return r.parsed


def validate(inv: Invoice) -> list[str]:
    issues = []
    lines_sum = sum(li.amount for li in inv.line_items)
    if abs(lines_sum - inv.stated_total) > 1:
        issues.append(
            f"Total mismatch: lines sum to {lines_sum}, invoice says {inv.stated_total}"
        )
    for li in inv.line_items:
        if abs(li.quantity * li.unit_price - li.amount) > 1:
            issues.append(f"Line {li.code}: qty x price != amount")
    codes = [li.code for li in inv.line_items]
    if len(codes) != len(set(codes)):
        issues.append("Duplicate line items")
    return issues


for i in range(10):
    inv = extract(f"invoices/invoice_{i}.pdf")
    print(inv.invoice_number, validate(inv) or "OK")
