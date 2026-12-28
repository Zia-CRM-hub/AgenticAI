"""Document store and keyword retrieval.

The documents below are SYNTHETIC stand-ins (fictional companies/patients) for
financial and healthcare records. Swap `_build_documents()` for a real loader.
"""
import re
from typing import Dict, List, Optional

_DOCS = [
    {"id": "FIN-001", "type": "financial", "title": "Acme Corp Q3 2024 Earnings Report",
     "content": (
         "Acme Corp Q3 2024 Earnings Report. Total revenue: $12,500,000 (Q2 2024: $11,000,000). "
         "Cost of goods sold: $7,200,000. Operating expenses: $2,800,000, of which R&D was $1,100,000 "
         "and sales & marketing $1,000,000. Net income: $1,900,000. Cash and equivalents: $4,300,000. "
         "Total debt: $6,000,000. Total shareholder equity: $15,000,000. Diluted shares outstanding: "
         "5,000,000. Management guidance: Q4 2024 revenue expected between $13,000,000 and $14,000,000. "
         "Risks: supply chain delays and rising interest rates.")},
    {"id": "FIN-002", "type": "financial", "title": "Invoice INV-2024-0457",
     "content": (
         "Invoice INV-2024-0457 issued 2024-09-15 by Northwind Supplies to Acme Corp. Payment terms: net 30. "
         "Line items: 120 units of Widget A at $45.50 each; 40 units of Widget B at $112.25 each; "
         "shipping flat fee $250.00. Sales tax rate: 8%, applied to goods only (not shipping). "
         "Early-payment discount: 2% of the pre-tax goods subtotal if paid within 10 days.")},
    {"id": "FIN-003", "type": "financial", "title": "Personal Loan Statement - J. Rivera",
     "content": (
         "Loan statement for J. Rivera, account ending 4821. Original principal: $25,000.00. "
         "Annual interest rate: 6.5% simple interest. Term: 5 years. Monthly payment: $489.15. "
         "Payments made to date: 18. Current outstanding principal: $19,120.40. "
         "No late fees assessed. Next payment due 2024-11-01.")},
    {"id": "HLT-001", "type": "healthcare", "title": "Patient Visit Summary - Maria Lopez",
     "content": (
         "Patient: Maria Lopez, age 54. Visit date: 2024-08-20. Chief complaint: fatigue and increased thirst. "
         "Vitals: blood pressure 138/88 mmHg, heart rate 78 bpm, weight 82 kg, height 1.65 m. "
         "Assessment: suspected type 2 diabetes mellitus and stage 1 hypertension. "
         "Plan: start metformin 500 mg twice daily; lifestyle counselling on diet and exercise; "
         "repeat labs in 3 months; follow-up visit in 4 weeks.")},
    {"id": "HLT-002", "type": "healthcare", "title": "Laboratory Results - Maria Lopez",
     "content": (
         "Lab results for Maria Lopez collected 2024-08-20. Fasting glucose: 142 mg/dL (reference 70-99). "
         "HbA1c: 7.2% (reference below 5.7%). Total cholesterol: 224 mg/dL (desirable below 200). "
         "LDL: 148 mg/dL. HDL: 46 mg/dL. Triglycerides: 150 mg/dL. Creatinine: 0.9 mg/dL (normal). "
         "Interpretation: HbA1c and fasting glucose in the diabetic range; LDL elevated.")},
    {"id": "HLT-003", "type": "healthcare", "title": "Insurance Claim EOB - Claim 88231",
     "content": (
         "Explanation of Benefits, claim 88231, member Maria Lopez, date of service 2024-08-20. "
         "Billed charges: office visit $250.00; laboratory panel $180.00; HbA1c test $60.00. "
         "Plan allowed amount: $310.00 total. Insurer paid: $248.00. Patient copay: $30.00; "
         "remaining deductible applied: $32.00. Annual deductible: $1,500, of which $900 has been met "
         "before this claim.")},
]


class DocumentRetriever:
    """Tiny in-memory keyword retriever over the document set."""

    def __init__(self, documents: Optional[List[Dict]] = None):
        self.documents = {d["id"]: d for d in (documents or _DOCS)}

    @staticmethod
    def _tokens(text: str) -> set:
        return set(re.findall(r"[a-z0-9]+", text.lower()))

    def get_document_by_id(self, doc_id: str) -> Optional[Dict]:
        return self.documents.get(doc_id.strip().upper())

    def list_documents(self) -> List[Dict]:
        return [{"id": d["id"], "type": d["type"], "title": d["title"]} for d in self.documents.values()]

    def search(self, query: str, max_results: int = 3) -> List[Dict]:
        q = self._tokens(query)
        scored = []
        for d in self.documents.values():
            body = self._tokens(d["title"] + " " + d["content"] + " " + d["type"])
            title = self._tokens(d["title"] + " " + d["id"])
            score = len(q & body) + 3 * len(q & title)
            if score:
                scored.append((score, d))
        scored.sort(key=lambda s: s[0], reverse=True)
        return [d for _, d in scored[:max_results]]
