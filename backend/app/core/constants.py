from typing import Dict, Tuple

# Authoritative mapping for the 6 supplied FinBase knowledge-base PDFs.
# Used as fallback/canonical metadata when a PDF filename matches.
DOCUMENT_REGISTRY: Dict[str, Dict[str, str]] = {
    "sample_1.pdf": {
        "category": "fixed_deposits_wealth",
        "category_label": "Fixed Deposits & Wealth",
        "short_title": "Fixed Deposits & Wealth Products Master Guidelines",
    },
    "sample_2.pdf": {
        "category": "payments_upi",
        "category_label": "Payments & UPI",
        "short_title": "Payments, UPI & Refund Settlement SOP",
    },
    "sample_3.pdf": {
        "category": "credit_cards",
        "category_label": "Credit Cards",
        "short_title": "Credit Cards Handbook & Cardholder Agreement",
    },
    "sample_4.pdf": {
        "category": "savings_banking",
        "category_label": "Savings Accounts",
        "short_title": "Digital Savings Accounts & Banking Operations Manual",
    },
    "sample_5.pdf": {
        "category": "personal_loans",
        "category_label": "Personal Loans",
        "short_title": "Personal Loans Master Policy & Operational Manual",
    },
    "sample_6.pdf": {
        "category": "kyc_security",
        "category_label": "KYC & Security",
        "short_title": "KYC Verification, Compliance & Security Master Document",
    },
}

CATEGORY_LABELS: Dict[str, str] = {
    info["category"]: info["category_label"] for info in DOCUMENT_REGISTRY.values()
}

# Lightweight keyword cues used only for optional soft category boosting
# (never hard-excluding cross-document queries).
CATEGORY_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "fixed_deposits_wealth": (
        "fixed deposit", "fd", "senior citizen", "premature", "liquidation",
        "tds", "15g", "15h", "sip", "mutual fund", "digital gold", "mmtc",
        "dicgc", "crypto", "bitcoin", "ethereum", "agricultural", "farmland",
        "intraday", "chit fund", "swp", "sgb",
    ),
    "payments_upi": (
        "upi", "cooling period", "pin reset", "auto-reversal", "reversal",
        "failed transaction", "failed debit", "u69", "u16", "u30", "u88",
        "chargeback", "provisional credit", "merchant dispute", "utr",
        "npci", "tat", "pos card", "atm cash not dispensed", "recurring mandate",
    ),
    "credit_cards": (
        "credit card", "neo", "luxe", "metal", "annual fee", "joining fee",
        "fee waiver", "cashback", "lounge", "priority pass", "forex markup",
        "foreign currency markup", "grace period", "minimum amount due", "mad",
        "over-limit", "card replacement", "late payment fee", "cash advance",
        "contactless", "cvv",
    ),
    "savings_banking": (
        "savings account", "zero balance", "zero-balance", "mab", "minimum average balance",
        "interest slab", "quarterly", "imps", "neft", "rtgs", "atm withdrawal",
        "partner atm", "virtual debit", "physical debit", "account closure",
        "sweep-in", "nominee", "dbts", "savings",
    ),
    "personal_loans": (
        "personal loan", "foreclosure", "part-prepayment", "prepayment",
        "emi", "bounce", "penal interest", "processing fee", "cibil", "experian",
        "foir", "pl-micro", "pl-core", "pl-prime", "pl-executive", "noc",
        "salaried", "self-employed", "nach", "e-nach", "loan tenure",
        "loan cancellation", "cooling period",
    ),
    "kyc_security": (
        "kyc", "video kyc", "v-kyc", "ovd", "aadhaar", "pan card", "passport",
        "driving license", "voter id", "minimum kyc", "full kyc", "inactive",
        "dormant", "reactivat", "zero liability", "limited liability", "fraud",
        "helpline", "1800", "2fa", "two-factor", "aes-256", "tls 1.3", "freeze",
    ),
}

ABSTENTION_MESSAGE = (
    "I could not find enough information in the provided FinBase knowledge base "
    "to answer this question accurately. Please contact FinBase customer support "
    "at support@finbase.com or call 1800-FIN-BASE (1800-346-2273) for assistance."
)
