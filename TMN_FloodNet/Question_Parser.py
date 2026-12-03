"""Rule-based question -> program parser for the 7 FloodNet question templates.

Returns (program_string, question_type). Program strings match the format used in
Data/Questions/*_Questions_Programs.json, so DataLoader's encoding can be reused.
No heavy dependencies (pure Python).
"""
import re

SUPPORTED = [
    "How many buildings are in this image?",
    "How many buildings are flooded?",
    "How many buildings are non flooded?",
    "What is the overall condition of the given image?",
    "What is the condition of the road in this image?",
    "Is the entire road flooded?",
    "Is the entire road non flooded?",
]


def parse_question(question):
    q = question.lower().replace("?", " ").replace("-", " ").replace("_", " ")
    q = re.sub(r"\s+", " ", q).strip()
    non = "non flooded" in q or "not flooded" in q or "unflooded" in q
    flooded = ("flooded" in q or "flood" in q) and not non
    has_road = "road" in q
    has_bld = "building" in q or "house" in q

    if q.startswith("how many") and has_bld:
        if non:
            return "Filter(Buildings, Non_Flooded) & Count", "Complex_Counting"
        if flooded:
            return "Filter(Buildings, Flooded) & Count", "Complex_Counting"
        return "Filter(Buildings) & Count", "Simple_Counting"
    if q.startswith("is") and has_road and (non or flooded):
        if non:
            return "Filter(Road, Non_Flooded) & Exists", "Yes_No"
        return "Filter(Road, Flooded) & Exists", "Yes_No"
    if "condition" in q:
        if has_road:
            return "Filter(Road) & Condition", "Condition_Recognition"
        return "Filter(All) & Condition", "Condition_Recognition"
    raise ValueError(
        "Unsupported question: %r. The model only supports these templates:\n  - %s"
        % (question, "\n  - ".join(SUPPORTED)))
