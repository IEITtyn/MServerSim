#!/usr/bin/env python3
"""Check project placement against an explicit pre-task directory baseline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO_ROOT=Path(__file__).resolve().parents[3]
INPUT_KEYS=('serving_config','context_reference_json','generation_reference_json','workload_json','topology_config','simulation_config')


def projects(repo: Path) -> set[str]:
    return {p.name for p in (repo/'sim_projects').iterdir() if p.is_dir()}


def inspect(repo: Path, project: Path, baseline: dict, indexes: list[Path]) -> list[str]:
    errors=[]
    if Path(baseline['project_root']).resolve()!=project.resolve():
        errors.append('Baseline belongs to a different project')
    if Path(baseline['repo_root']).resolve()!=repo.resolve():
        errors.append('Baseline belongs to a different repository')
    new=projects(repo)-set(baseline['projects'])-{project.name}
    errors.extend(f'New sibling project requires review: sim_projects/{name}' for name in sorted(new))
    for index in indexes:
        if not index.resolve().is_relative_to(project.resolve()):
            errors.append(f'Index leaves selected project: {index}');continue
        payload=json.loads(index.read_text())
        if isinstance(payload,list):rows=payload
        elif isinstance(payload,dict):rows=payload.get('tasks',payload.get('cases',[payload] if 'case_id' in payload else []))
        else:
            errors.append(f'Index must contain an object or list: {index}');continue
        if not isinstance(rows,list):
            errors.append(f'Index must contain a tasks/cases list: {index}');continue
        for row in rows:
            if not isinstance(row,dict):errors.append(f'Invalid index row: {index}');continue
            for key in INPUT_KEYS:
                if not row.get(key):continue
                path=Path(row[key]);path=(repo/path).resolve() if not path.is_absolute() else path.resolve()
                if not path.is_file() or not path.is_relative_to((project/'inputs').resolve()):
                    errors.append(f"{row.get('id','case')} {key} is missing or outside project inputs: {path}")
            if row.get('result_json'):
                path=Path(row['result_json']);path=(repo/path).resolve() if not path.is_absolute() else path.resolve()
                if not path.is_file() or not path.is_relative_to((project/'outputs').resolve()):
                    errors.append(f'Result missing or outside project outputs: {path}')
            for artifact in row.get('artifacts',[]):
                path=Path(artifact);path=(repo/path).resolve() if not path.is_absolute() else path.resolve()
                if not path.is_file() or not path.is_relative_to(project.resolve()):
                    errors.append(f'Case artifact missing or outside selected project: {path}')
    return errors


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root',required=True,type=Path)
    parser.add_argument('--baseline',required=True,type=Path)
    parser.add_argument('--write-baseline',action='store_true',help='Record current project names before work; refuses to overwrite a baseline')
    parser.add_argument('--index',action='append',default=[],type=Path)
    args=parser.parse_args()
    project=(REPO_ROOT/args.project_root).resolve() if not args.project_root.is_absolute() else args.project_root.resolve()
    if project.parent!=(REPO_ROOT/'sim_projects').resolve() or not project.is_dir():
        parser.error('--project-root must be an existing sim_projects/<project_id>')
    baseline=(REPO_ROOT/args.baseline).resolve() if not args.baseline.is_absolute() else args.baseline.resolve()
    if args.write_baseline:
        baseline.parent.mkdir(parents=True,exist_ok=True)
        with baseline.open('x') as f:json.dump({'repo_root':str(REPO_ROOT),'project_root':str(project),'projects':sorted(projects(REPO_ROOT))},f,indent=2)
        print(f'Baseline recorded: {baseline}');return
    if not baseline.is_file():parser.error('Capture a baseline before work; do not create one after a violation to exempt it')
    indexes=[(REPO_ROOT/p).resolve() if not p.is_absolute() else p.resolve() for p in args.index]
    errors=inspect(REPO_ROOT,project,json.loads(baseline.read_text()),indexes)
    print(json.dumps({'status':'invalid' if errors else 'valid','project_root':str(project),'errors':errors},indent=2))
    if errors:raise SystemExit(1)


if __name__=='__main__':main()
