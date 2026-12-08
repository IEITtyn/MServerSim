"""Regenerate runtime/build hash locks from reviewed constraints and PyPI metadata."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
CONSTRAINTS = (ROOT / "constraints/runtime.txt", ROOT / "constraints/build.txt")


def release_hashes(requirement):
    name, version = requirement.split("==")
    url = f"https://pypi.org/pypi/{name}/{version}/json"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                release = json.load(response)
            hashes = sorted({
                artifact["digests"]["sha256"]
                for artifact in release["urls"]
                if not artifact.get("yanked")
            })
            if not hashes:
                raise ValueError(f"No non-yanked release artifacts for {requirement}")
            print(f"Retrieved hashes for {requirement}", flush=True)
            return requirement, hashes
        except (urllib.error.URLError, TimeoutError):
            if attempt == 2:
                raise


def main():
    requirements = {
        path: [line for line in path.read_text().splitlines()
               if line and not line.startswith("#")]
        for path in CONSTRAINTS
    }
    versions = sorted({
        line.split(";")[0].strip()
        for lines in requirements.values()
        for line in lines
    })
    with ThreadPoolExecutor(max_workers=8) as executor:
        hashes = dict(executor.map(release_hashes, versions))
    for path, lines in requirements.items():
        output = [
            "# Generated from exact constraints and PyPI SHA-256 release metadata.",
            "# Includes non-yanked release artifacts across platforms.",
        ]
        for line in lines:
            output.append(line + " \\")
            values = hashes[line.split(";")[0].strip()]
            for index, value in enumerate(values):
                continuation = " \\" if index < len(values) - 1 else ""
                output.append("    --hash=sha256:" + value + continuation)
        path.with_suffix(".lock").write_text("\n".join(output) + "\n")
    print(f"Generated hash locks for {len(versions)} package versions")


if __name__ == "__main__":
    main()
