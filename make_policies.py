"""Write synthetic insurance policy documents (EN + AR) to policies/ and upload them to $BUCKET/policies/.

RAG Engine accepts .md/.txt/.pdf/.docx/.html. Markdown keeps Arabic text intact without font/shaping work.
Drop the CHI Unified Health Insurance Policy PDF into policies/ as well before running, if you have it.
"""

from pathlib import Path

from google.cloud import storage

from config import BUCKET, PROJECT_ID

DOCS = {
    "benefits_schedule_en.md": """# Al Noor Health Insurance — Table of Benefits (Gold Plan)

Policy class: Gold. Network: Riyadh, Jeddah, Dammam. Annual maximum limit: SAR 500,000 per member per policy year.

## Outpatient benefits
- Consultation (GP or specialist): covered, co-pay 20% capped at SAR 50 per visit.
- Laboratory tests and radiology (X-ray, ultrasound): covered in full when ordered by a network physician.
- MRI and CT scans: covered, pre-approval required.
- Prescribed medicines: covered, co-pay 10%, generic substitution applies where available.

## Physiotherapy
- Physiotherapy is covered when prescribed by an orthopaedic, neurology, or rheumatology specialist.
- Maximum 12 physiotherapy sessions per member per policy year.
- Pre-approval is required before the first session. Approval is granted in blocks of 6 sessions; a progress report from the treating physician is required to approve the next block.
- Sessions for relaxation, general massage, or fitness are not covered.
- Co-pay: 20% per session, capped at SAR 75 per session.

## Dental
- Dental treatment covered up to SAR 3,000 per policy year (scaling, fillings, extractions).
- Cosmetic dental work, implants and orthodontics are not covered.

## Maternity
- Maternity covered up to SAR 15,000 per pregnancy after a waiting period of 270 days from the policy start date.

## Optical
- One eye examination and one pair of glasses per policy year, up to SAR 500.
""",
    "exclusions_en.md": """# Al Noor Health Insurance — General Exclusions

The following are not covered under any plan class:

1. Cosmetic or plastic surgery unless required to correct damage from an accident covered under this policy.
2. Treatment for obesity, including bariatric surgery, unless BMI is 40 or above with documented comorbidities and pre-approval is granted.
3. Infertility treatment, IVF, and related diagnostics.
4. Injuries from participation in professional or dangerous sports (motor racing, skydiving).
5. Experimental or unproven treatments not approved by the Saudi Food and Drug Authority (SFDA).
6. Vitamins, supplements, and cosmetic products, even when prescribed.
7. Hearing aids and contact lenses.
8. Treatment received outside the Kingdom of Saudi Arabia, except emergency treatment while travelling, up to SAR 50,000.
9. Self-inflicted injuries and treatment for substance abuse.

## Waiting periods
- Pre-existing and chronic conditions declared at enrolment: covered after 90 days from policy start.
- Any non-emergency claim filed within 7 days of policy start is subject to manual review.
""",
    "preapproval_rules_en.md": """# Al Noor Health Insurance — Pre-Approval (Pre-Authorization) Rules

Providers must obtain pre-approval through the insurer portal before delivering the services below. Claims submitted without required pre-approval are rejected.

## Services requiring pre-approval
- All inpatient admissions (except emergencies; emergencies must be notified within 24 hours).
- Day-case surgery.
- MRI, CT, and PET scans.
- Physiotherapy (before the first session, then every 6 sessions).
- Any single outpatient claim above SAR 5,000.
- Medicines on the specialty drug list (biologics, oncology drugs).
- Maternity admission and caesarean section.

## Turnaround times
- Routine requests: decision within 60 minutes during working hours.
- Urgent requests: decision within 15 minutes.
- Emergencies: no pre-approval needed; treat first and notify within 24 hours.

## Required documents
- Diagnosis with ICD-10 code, procedure codes (CPT), estimated cost, and the treating physician's report.
""",
    "benefits_schedule_ar.md": """# تأمين النور الصحي — جدول المنافع (الفئة الذهبية)

فئة الوثيقة: ذهبية. الشبكة: الرياض، جدة، الدمام. الحد الأقصى السنوي: 500,000 ريال سعودي لكل مؤمَّن له في السنة التأمينية.

## منافع العيادات الخارجية
- الاستشارة (طبيب عام أو استشاري): مغطاة، نسبة التحمل 20% بحد أقصى 50 ريالاً لكل زيارة.
- التحاليل المخبرية والأشعة (السينية والموجات فوق الصوتية): مغطاة بالكامل عند طلبها من طبيب ضمن الشبكة.
- الرنين المغناطيسي والأشعة المقطعية: مغطاة، وتتطلب موافقة مسبقة.
- الأدوية الموصوفة: مغطاة، نسبة التحمل 10%، ويُطبَّق صرف البديل الجنيس عند توفره.

## العلاج الطبيعي
- العلاج الطبيعي مغطى عند وصفه من استشاري عظام أو مخ وأعصاب أو روماتيزم.
- الحد الأقصى 12 جلسة علاج طبيعي لكل مؤمَّن له في السنة التأمينية.
- تُشترط الموافقة المسبقة قبل الجلسة الأولى. تُمنح الموافقة على دفعات من 6 جلسات، ويلزم تقرير متابعة من الطبيب المعالج للموافقة على الدفعة التالية.
- جلسات الاسترخاء أو التدليك العام أو اللياقة غير مغطاة.
- نسبة التحمل: 20% لكل جلسة بحد أقصى 75 ريالاً للجلسة.

## الأسنان
- علاج الأسنان مغطى حتى 3,000 ريال في السنة التأمينية (التنظيف، الحشوات، الخلع).
- التجميل والزراعة وتقويم الأسنان غير مغطاة.

## الأمومة
- الأمومة مغطاة حتى 15,000 ريال لكل حمل بعد فترة انتظار 270 يوماً من تاريخ بدء الوثيقة.

## البصريات
- فحص نظر واحد ونظارة واحدة في السنة التأمينية بحد أقصى 500 ريال.
""",
    "exclusions_preapproval_ar.md": """# تأمين النور الصحي — الاستثناءات وقواعد الموافقة المسبقة

## الاستثناءات العامة
1. العمليات التجميلية إلا لإصلاح ضرر ناتج عن حادث مغطى بهذه الوثيقة.
2. علاج السمنة بما فيها جراحات السمنة، إلا إذا كان مؤشر كتلة الجسم 40 فأكثر مع أمراض مصاحبة موثقة وموافقة مسبقة.
3. علاج العقم وأطفال الأنابيب والفحوصات المتعلقة بها.
4. الإصابات الناتجة عن الرياضات الاحترافية أو الخطرة.
5. العلاجات التجريبية غير المعتمدة من الهيئة العامة للغذاء والدواء.
6. الفيتامينات والمكملات ومستحضرات التجميل حتى لو كانت موصوفة.
7. السماعات الطبية والعدسات اللاصقة.
8. العلاج خارج المملكة العربية السعودية، باستثناء الطوارئ أثناء السفر بحد أقصى 50,000 ريال.

## فترات الانتظار
- الحالات المزمنة والسابقة المُفصح عنها عند التسجيل: تُغطى بعد 90 يوماً من بدء الوثيقة.
- أي مطالبة غير طارئة تُقدَّم خلال 7 أيام من بدء الوثيقة تخضع لمراجعة يدوية.

## الخدمات التي تتطلب موافقة مسبقة
- جميع حالات التنويم (عدا الطوارئ، ويجب الإبلاغ عنها خلال 24 ساعة).
- جراحات اليوم الواحد.
- الرنين المغناطيسي والأشعة المقطعية والمسح الذري.
- العلاج الطبيعي (قبل الجلسة الأولى ثم كل 6 جلسات).
- أي مطالبة خارجية تتجاوز 5,000 ريال.
- الأدوية التخصصية (الأدوية الحيوية وأدوية الأورام).

## مدة الرد
- الطلبات الاعتيادية: خلال 60 دقيقة في أوقات العمل.
- الطلبات العاجلة: خلال 15 دقيقة.
- الطوارئ: لا تحتاج موافقة مسبقة؛ يُعالج المريض أولاً ثم يُبلَّغ خلال 24 ساعة.
""",
}


def main():
    out = Path("policies")
    out.mkdir(exist_ok=True)
    for name, text in DOCS.items():
        (out / name).write_text(text, encoding="utf-8")

    bucket = storage.Client(project=PROJECT_ID).bucket(BUCKET.removeprefix("gs://"))
    for f in sorted(out.iterdir()):
        if f.suffix.lower() in {".md", ".txt", ".pdf", ".docx", ".html"}:
            bucket.blob(f"policies/{f.name}").upload_from_filename(str(f))
            print(f"uploaded {BUCKET}/policies/{f.name}")


if __name__ == "__main__":
    main()
