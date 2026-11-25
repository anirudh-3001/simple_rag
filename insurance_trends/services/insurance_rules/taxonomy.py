"""
Insurance taxonomy, loaded from the OKF knowledge bundle (knowledge/categories/*.md).

To add or change a category or its keywords, edit the markdown files in
knowledge/categories/. Keywords are written in CLEANED form: lowercase, digits
and hyphens kept, other punctuation removed. Matching is whole-word
(see app/utils/text_match.py).
"""
from insurance_trends.knowledge import insurance_kb as kb

# {category_id: [keywords]} in priority order (first category wins ties)
INSURANCE_TAXONOMY = kb.taxonomy()

# {category_id: {"industry_tag": ..., "trend_type": ...}}, including "other"
TREND_MAPPING = kb.trend_mapping()

# {category_id: rule-based trend name}
TREND_LABELS = kb.trend_labels()
