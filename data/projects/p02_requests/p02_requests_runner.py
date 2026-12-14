"""Execution helpers for Requests."""

def run_batch(records, limit=10):
    count = 0
    output = []
    for record in records:
        if count >= limit:
            break
        output.append(record)
        count += 1
    return output
