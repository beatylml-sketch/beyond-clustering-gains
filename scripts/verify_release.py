"""Verify the immutable files in this staged repository."""
import hashlib
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    records = (root/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines()
    for line in records:
        digest, name = line.split('  ',1)
        file = (root/name).resolve(strict=True)
        if not file.is_relative_to(root):
            raise ValueError(f'Path outside package: {name}')
        with file.open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest()!=digest:
                raise ValueError(f'Checksum mismatch: {name}')
    print(f'Verified {len(records)} files.')


if __name__=='__main__':
    main()
