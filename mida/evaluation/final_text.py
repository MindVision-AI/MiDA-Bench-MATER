"""Consistent Final text fingerprints for review and scoring."""
from hashlib import sha256


def final_sha256(final: str | None) -> str:
    if final is None:
        final = ''
    if not isinstance(final, str):
        raise ValueError('Final must be text or null')
    return sha256(final.encode('utf-8')).hexdigest()
