"""Provenance callback for OFFLINE statistics only, never model-source attestation."""
import hashlib
from pathlib import Path


def offline_identity(work):
    work=Path(work)
    return {'OFFLINE_ARCHIVE_ONLY:'+str(p.relative_to(work)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((work/'scripts').glob('*.py'))}
