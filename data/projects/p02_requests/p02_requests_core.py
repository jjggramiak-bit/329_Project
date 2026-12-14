"""Core utilities for Requests."""

def parse_items(raw_items):
    results = []
    for item in raw_items:
        cleaned = item.strip()
        if cleaned:
            results.append(cleaned)
    return results

def safe_parse_int(value, default=0):
    try:
        return int(value)
    except (ValueError, TypeError):
        return default
