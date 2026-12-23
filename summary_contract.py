"""Offline validation and response handling for CogniAzure's single-document requests."""


def sentence_count(raw):
    """Match the toolkit form. Omission uses its default of three."""
    if raw is None:
        return 3
    value = str(raw).strip()
    if value not in {str(i) for i in range(1, 11)}:
        raise ValueError("Choose a whole number of sentences from 1 to 10.")
    return int(value)


def read_summary(pages, kind):
    """Return the first usable result, keeping SDK error details out of user history."""
    expected, field = {
        "extractive": ("ExtractiveSummarization", "sentences"),
        "abstractive": ("AbstractiveSummarization", "summaries"),
    }[kind]
    for page in pages:
        for result in page:
            if getattr(result, "is_error", False) or getattr(result, "error", None):
                return {"error": "Azure could not summarise this document."}
            if getattr(result, "kind", None) != expected:
                continue
            parts = (getattr(item, "text", None) for item in getattr(result, field, None) or ())
            text = " ".join(p.strip() for p in parts if isinstance(p, str) and p.strip())
            if text:
                return {"summary": text}
    return {"error": "No summary returned. Try a longer passage."}
