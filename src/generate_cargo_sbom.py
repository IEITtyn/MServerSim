"""Generate a CycloneDX 1.6 inventory of all packages in a Cargo lockfile."""
import argparse
import hashlib
import json
from pathlib import Path
import tomllib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lockfile", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    packages = tomllib.loads(args.lockfile.read_text())["package"]
    refs = {}
    for package in packages:
        name, version = package["name"], package["version"]
        reference = f"pkg:cargo/{name}@{version}"
        refs[f"{name} {version}"] = reference
        if sum(item["name"] == name for item in packages) == 1:
            refs[name] = reference
    components, dependencies = [], []
    for package in packages:
        reference = refs[f"{package['name']} {package['version']}"]
        component = {
            "type": "library", "bom-ref": reference,
            "name": package["name"], "version": package["version"], "purl": reference,
        }
        if package.get("checksum"):
            component["hashes"] = [{"alg": "SHA-256", "content": package["checksum"]}]
        components.append(component)
        dependencies.append({
            "ref": reference,
            "dependsOn": [refs[item] for item in package.get("dependencies", [])],
        })
    bom = {
        "bomFormat": "CycloneDX", "specVersion": "1.6", "version": 1,
        "metadata": {
            "component": {"type": "application", "bom-ref": "mserversim-cargo-lock-inventory",
                          "name": "MServerSim vendored Rust lock inventory"},
            "properties": [
                {"name": "mserversim:source-lockfile", "value": str(args.lockfile)},
                {"name": "mserversim:source-sha256",
                 "value": hashlib.sha256(args.lockfile.read_bytes()).hexdigest()},
                {"name": "mserversim:scope", "value": "All locked packages, including development and target-specific dependencies; not an installed or reachable runtime inventory."},
            ],
        },
        "components": components, "dependencies": dependencies,
    }
    args.output.write_text(json.dumps(bom, indent=2) + "\n")


if __name__ == "__main__":
    main()
