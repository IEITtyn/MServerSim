"""Query OSV for an installed Python environment and retain the request/results."""
import argparse
import json
from pathlib import Path
import subprocess
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", required=True, help="Installed environment interpreter")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    command = [args.python, "-c", (
        "import importlib.metadata as m,json; "
        "print(json.dumps([{'name':d.metadata['Name'],'version':d.version} "
        "for d in m.distributions()]))"
    )]
    packages = json.loads(subprocess.check_output(command, text=True))
    # The local vendored component has its own commit/blob provenance check.
    packages = sorted(
        (package for package in packages if package["name"].lower() != "aiconfigurator"),
        key=lambda package: package["name"].lower(),
    )
    request = {"queries": [
        {"package": {"name": package["name"], "ecosystem": "PyPI"},
         "version": package["version"]}
        for package in packages
    ]}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "request.json").write_text(json.dumps(request, indent=2) + "\n")
    query = urllib.request.Request(
        "https://api.osv.dev/v1/querybatch",
        data=json.dumps(request).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(query, timeout=60) as response:
        result = json.load(response)
    (args.output_dir / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    if len(result["results"]) != len(packages):
        raise ValueError("OSV result count differs from the submitted package count")
    affected = [
        {**package, "advisories": [item["id"] for item in match.get("vulns", [])]}
        for package, match in zip(packages, result["results"])
        if match.get("vulns")
    ]
    (args.output_dir / "summary.json").write_text(json.dumps(affected, indent=2) + "\n")
    print(f"Queried {len(packages)} PyPI packages, {len(affected)} affected packages")
    return int(bool(affected))


if __name__ == "__main__":
    raise SystemExit(main())
