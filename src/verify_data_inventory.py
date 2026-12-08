"""Check the approved inventory against every tracked file in its release scope."""
import csv
import hashlib
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATHS = (
    'simulators/AIConfigurator_supplement/data/',
    'simulators/Analytics/calibration.json',
    'simulators/Analytics/systems/',
)


def release_files():
    if not (ROOT / '.git').exists():
        files = set()
        for entry in DATA_PATHS:
            base = ROOT / entry
            paths = base.rglob('*') if base.is_dir() and not base.is_symlink() else (base,)
            files.update(p.relative_to(ROOT).as_posix() for p in paths
                         if p.is_symlink() or p.is_file())
        return files
    files = subprocess.check_output(
        ['git', 'ls-files', '-z', '--', *DATA_PATHS], cwd=ROOT
    ).decode().split('\0')
    return set(filter(None, files))


def main():
    expected = release_files()
    seen = set()
    errors = []
    with (ROOT / 'docs/data/inventory.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            name = row['path']
            if name in seen:
                errors.append(f'Duplicate entry: {name}')
            seen.add(name)
            if name not in expected:
                errors.append(f'Outside tracked data scope: {name}')
                continue
            if row['license'] != 'MIT' or not re.fullmatch(
                r'approved_by_project_owner_\d{4}-\d{2}-\d{2}', row['approval_status']
            ):
                errors.append(f'Check release approval and license: {name}')
            path = ROOT / name
            if path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
                errors.append(f'Data inventory mismatch: {name}')
    errors.extend(f'Missing inventory entry: {name}' for name in sorted(expected - seen))
    if not seen:
        errors.append('Empty data inventory')
    for error in errors:
        print(error, file=sys.stderr)
    print(f'Checked {len(seen)} data files, {len(errors)} mismatches')
    return int(bool(errors))


if __name__ == '__main__':
    sys.exit(main())
