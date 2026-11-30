"""Generate the 'distractor' PDFs used to make retrieval harder (needs: pip install reportlab).

    python scripts/make_distractor_docs.py

Each document repeats the vocabulary of an existing one (plans, leave, security) with different,
clearly scoped numbers, so retrieval can return close-but-wrong chunks.
"""
import sys

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import ListFlowable, ListItem, PageBreak, Paragraph, SimpleDocTemplate
except ImportError:
    sys.exit("reportlab is required: pip install reportlab")

from selfrag.core.config import PROJECT_ROOT

OUT = PROJECT_ROOT / "data"
T = ParagraphStyle("t", fontName="Helvetica-Bold", fontSize=18, spaceAfter=14)
H = ParagraphStyle("h", fontName="Helvetica-Bold", fontSize=14, spaceBefore=14, spaceAfter=6)
P = ParagraphStyle("p", fontName="Helvetica", fontSize=10.5, leading=15, spaceAfter=8)


def build(filename, title, sections):
    """sections: (heading, [paragraphs], [bullets]); heading 'PAGEBREAK' starts a new page."""
    story = [Paragraph(title, T)]
    for heading, paras, bullets in sections:
        if heading == "PAGEBREAK":
            story.append(PageBreak())
            continue
        story.append(Paragraph(heading, H))
        story += [Paragraph(p, P) for p in paras]
        if bullets:
            story.append(ListFlowable([ListItem(Paragraph(b, P)) for b in bullets], bulletType="bullet", start="•"))
    SimpleDocTemplate(str(OUT / filename), pagesize=A4, title=title, author="NexaAI Solutions").build(story)


build("Education_and_Nonprofit_Program.pdf", "NexaAI Solutions – Education & Nonprofit Program", [
    ("Program Overview", [
        "NexaAI offers a discounted program for universities, schools, and registered nonprofit organizations. "
        "The program has its own plan, which is separate from the Starter, Growth, and Enterprise plans."], []),
    ("Campus Plan", [
        "The Campus Plan is designed for educational institutions that want a knowledge assistant for students and staff."], [
        "Price: INR 1,499 per user per month",
        "Minimum purchase: 50 users",
        "Access to NexaChat core features only",
        "Up to 10,000 queries per month",
        "Email support with first response within 72 hours",
        "Audit logs retained for 6 months"]),
    ("Nonprofit Discount", [], [
        "Registered nonprofits receive 40 percent off the Growth Plan list price",
        "The nonprofit discount cannot be combined with the annual billing discount",
        "Proof of registration is required and is reviewed within 10 business days"]),
    ("PAGEBREAK", [], []),
    ("Eligibility", [], [
        "Government-recognised universities, colleges, and schools",
        "Nonprofits registered under the Indian Societies Registration Act or an equivalent law",
        "Programs are renewed every year after an eligibility review"]),
    ("Onboarding for Institutions", [
        "Campus Plan customers are onboarded in about 5 business days. "
        "A single online training session of 2 hours is included for administrators."], []),
])

build("Legacy_Plans_Archive.pdf", "NexaAI Solutions – Legacy Plans Archive (Discontinued)", [
    ("About This Document", [
        "This archive records plans that NexaAI stopped selling on 31 December 2023. These plans are no longer "
        "available to new customers. Existing customers were migrated to the current plans by 31 March 2024."], []),
    ("Basic Plan (Discontinued)", [], [
        "Price: INR 1,999 per user per month",
        "Access to NexaChat only",
        "Up to 3,000 queries per month",
        "Email support with first response within 72 hours",
        "Shared cloud infrastructure"]),
    ("Pro Plan (Discontinued)", [], [
        "Price: INR 4,499 per user per month",
        "Access to NexaChat and NexaInsight",
        "Email and chat support with first response within 24 hours",
        "Slack integration only",
        "Audit logs were not offered"]),
    ("Migration Notes", [
        "Basic Plan customers were migrated to the Starter Plan. Pro Plan customers were migrated to the Growth Plan. "
        "Customers kept their legacy price for their first renewal term."], []),
])

build("Europe_Regional_Addendum.pdf", "NexaAI Solutions – Europe Regional Addendum", [
    ("Scope", [
        "This addendum applies to customers contracted through the Amsterdam office. Where it differs from the "
        "global documents, this addendum applies to European customers."], []),
    ("Pricing in Euros", [], [
        "Starter Plan: EUR 29 per user per month",
        "Growth Plan: EUR 69 per user per month",
        "Enterprise Plan: custom pricing, quoted in euros",
        "Prices exclude VAT, which is charged as per the customer's country"]),
    ("Data Residency and Privacy", [], [
        "All European customer data is stored in the Frankfurt region only",
        "NexaAI acts as a data processor under GDPR and signs a data processing agreement with every European customer",
        "The Data Protection Officer can be contacted through the customer portal"]),
    ("PAGEBREAK", [], []),
    ("Incident Notification", [
        "For European customers, a confirmed personal data breach is notified within 48 hours, "
        "which is shorter than the global standard."], []),
    ("Support Hours in Europe", [], [
        "Support is available from 9 AM to 6 PM CET, Monday to Friday, for all plans",
        "Enterprise customers keep 24x7 support for Severity 1 and Severity 2 incidents"]),
])

build("Intern_and_Contractor_Policy.pdf", "NexaAI Solutions – Intern & Contractor Policy", [
    ("Interns", [
        "Interns are students or recent graduates engaged for a fixed term of 3 to 6 months."], [
        "Stipend: paid monthly as per the offer letter",
        "Annual leave: 12 working days per year, pro-rated for the internship term",
        "Sick leave: 6 working days per year",
        "Work from home: up to 3 days per week",
        "Notice period: 15 days",
        "Interns are not covered by the group health insurance"]),
    ("Contractors", [
        "Contractors are engaged through a services agreement and are not employees."], [
        "No paid annual, sick, or casual leave",
        "Invoices are submitted monthly and paid within 30 days",
        "Notice period: 30 days by either party",
        "Contractors must follow the same confidentiality and information security rules as employees"]),
    ("PAGEBREAK", [], []),
    ("Conversion to Full-Time", [
        "High-performing interns may be offered a full-time role. Converted employees start a new 6-month "
        "probation period and receive the full employee leave entitlements."], []),
])

build("Employee_IT_Security_Policy.pdf", "NexaAI Solutions – Employee IT Security Policy", [
    ("Purpose", [
        "This policy tells NexaAI employees how to protect company systems and data. "
        "It applies to everyone who uses a company device or account."], []),
    ("Passwords and Authentication", [], [
        "Passwords must be at least 14 characters long",
        "Passwords must be changed every 90 days",
        "Multi-factor authentication is mandatory for all employee accounts",
        "Password reuse across work and personal accounts is prohibited"]),
    ("Devices", [], [
        "All company laptops use full-disk encryption",
        "Laptops lock automatically after 5 minutes of inactivity",
        "USB storage devices are blocked by default and need approval from the CTO's team",
        "Lost or stolen devices must be reported within 4 hours"]),
    ("PAGEBREAK", [], []),
    ("Reporting Security Incidents", [], [
        "Employees must report a suspected security incident to the security team within 24 hours",
        "Phishing emails should be forwarded to the security mailbox and not opened",
        "Retaliation against anyone reporting an incident in good faith is prohibited"]),
    ("Remote Work", [
        "Employees working from home must use the company VPN when accessing internal systems. "
        "Public Wi-Fi may be used only through the VPN."], []),
])
print("wrote 5 documents to", OUT)
