#!/usr/bin/env python3
"""Build a new case inside an existing project using the existing exporter."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import re
import sys
from pathlib import Path

REPO_ROOT=Path(__file__).resolve().parents[3]


def project_path(repo: Path, value: str | Path) -> Path:
    path=Path(value).expanduser()
    path=(repo/path).resolve() if not path.is_absolute() else path.resolve()
    if path.parent!=(repo/'sim_projects').resolve() or not path.is_dir():
        raise ValueError('project_root must be an existing sim_projects/<project_id> directory')
    return path


def component(value: str) -> str:
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',value) or value in {'.','..'}:
        raise ValueError(f'Expected a single case/series name, got {value!r}')
    return value


def build_case(args: argparse.Namespace, *, repo: Path=REPO_ROOT, exporter=None) -> dict:
    repo=repo.resolve()
    project=project_path(repo,args.project_root)
    series,case=component(args.series),component(args.case_id)
    source=Path(args.simulation_config).expanduser() if args.simulation_config else project/'inputs/simulation_config.json'
    source=(repo/source).resolve() if not source.is_absolute() else source.resolve()
    if not source.is_file() or not source.is_relative_to((project/'inputs').resolve()):
        raise ValueError('simulation_config must exist inside this project inputs directory')
    payload=json.loads(source.read_text())
    if not isinstance(payload,dict):raise ValueError('simulation_config must contain an object')
    for key in ('generation_stride','isl','osl'):
        value=payload.get(key,32 if key=='generation_stride' else 1)
        if isinstance(value,bool) or not isinstance(value,int) or value<1:
            raise ValueError(f'simulation_config.{key} must be a positive integer')
    paths={
        'workload':project/'inputs/workload_configs'/series/case,
        'topology':project/'inputs/topology_configs'/series/case,
        'serving':project/'inputs/serving_configs'/series/case,
        'metadata':project/'inputs/case_configs'/series/case,
        'graphs':project/'outputs/workload_dependency_graphs'/series/case,
    }
    for path in paths.values():
        if not path.resolve().is_relative_to(project) or path.exists():
            raise ValueError(f'Case path already exists or leaves project: {path}; choose a new case_id')
    # Claim the case before creating other directories; never reuse old inputs.
    paths['metadata'].parent.mkdir(parents=True,exist_ok=True)
    paths['metadata'].mkdir(exist_ok=False)
    snapshot=paths['metadata']/'simulation_config.json'
    snapshot.write_bytes(source.read_bytes())
    build_args=dict(model_path=args.model_path,system=args.system,backend_name=args.backend,
        tp_size=args.tp_size,pp_size=args.pp_size,attention_dp_size=args.attention_dp_size,
        moe_tp_size=args.moe_tp_size,moe_ep_size=args.moe_ep_size,enable_wideep=args.enable_wideep,
        isl=payload.get('isl',1),osl=payload.get('osl',1),stride=payload.get('generation_stride',32),
        workload_output_dir=paths['workload'],topology_output_dir=paths['topology'],
        serving_output_dir=paths['serving'],graph_output_dir=paths['graphs'])
    for phase in ('context','generation'):
        overrides={key:getattr(args,f'{phase}_{key}') for key in
            ('tp_size','pp_size','attention_dp_size','moe_tp_size','moe_ep_size')
            if getattr(args,f'{phase}_{key}') is not None}
        if overrides:build_args[f'{phase}_parallelism']=overrides
    model_overrides = getattr(args, 'model_config_overrides', None)
    if model_overrides:
        override_path = Path(model_overrides).resolve()
        if not override_path.is_relative_to((project/'inputs').resolve()):
            raise ValueError('model_config_overrides must be inside project inputs')
        overrides = json.loads(override_path.read_text())
        if 'ops_template' in overrides:
            model_config = overrides['model_config']
            precision_fields = (
                'gemm_quant_mode', 'moe_quant_mode', 'kvcache_quant_mode',
                'fmha_quant_mode', 'comm_quant_mode', 'operator_quantization',
                'moe_dispatch_dtype', 'moe_combine_dtype', 'attention_compute_dtype',
            )
            overrides = {key: model_config[key] for key in precision_fields
                         if model_config.get(key) is not None}
        build_args['model_config_overrides'] = overrides
    status={'project_root':str(project),'project_id':project.name,'case_id':case,'series':series,
        'simulation_config':str(snapshot),'simulation_config_source':str(source),
        'simulation_config_sha256':hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        'build_parameters':{k:str(v) if isinstance(v,Path) else v for k,v in build_args.items()},
        'status':'building'}
    index=paths['metadata']/'case.json'
    index.write_text(json.dumps(status,indent=2)+'\n')
    try:
        for key,path in paths.items():
            if key!='metadata':path.mkdir(parents=True,exist_ok=False)
        if exporter is None:
            sys.path.insert(0,str(repo))
            from src.utils.workload_graph_extractor import export_aiconfigurator_dependency_graphs
            from aiconfigurator.sdk.models.helpers import check_is_moe
            if build_args['moe_tp_size'] is None and build_args['moe_ep_size'] is None and check_is_moe(args.model_path):
                build_args['moe_ep_size']=1
                status['build_parameters']['moe_ep_size']=1
            exporter=export_aiconfigurator_dependency_graphs
        with (paths['graphs']/'build.log').open('x') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
            artifacts=exporter(**build_args)
        for path in artifacts:
            if not Path(path).resolve().is_relative_to(project):raise ValueError(f'Exporter returned an out-of-project artifact: {path}')
        status.update(status='built',artifacts=[str(p) for p in artifacts])
    except Exception as error:
        status.update(status='failed',error=f'{type(error).__name__}: {error}')
        index.write_text(json.dumps(status,indent=2)+'\n')
        raise
    index.write_text(json.dumps(status,indent=2)+'\n')
    return status


def parser():
    result=argparse.ArgumentParser(description=__doc__)
    result.add_argument('--project-root',required=True)
    result.add_argument('--case-id',required=True)
    result.add_argument('--series',default='cases')
    result.add_argument('--model-path',required=True)
    result.add_argument('--simulation-config')
    result.add_argument('--model-config-overrides', help='Project-local precision overrides JSON or a workload graph containing model_config')
    result.add_argument('--system',default='',help='Supported native system to also generate minimal topology/serving; empty builds graphs only')
    result.add_argument('--backend',default='trtllm')
    result.add_argument('--tp-size',type=int,default=1)
    result.add_argument('--pp-size',type=int,default=1)
    result.add_argument('--attention-dp-size',type=int,default=1)
    result.add_argument('--moe-tp-size',type=int)
    result.add_argument('--moe-ep-size',type=int)
    result.add_argument('--enable-wideep',action='store_true')
    for phase in ('context','generation'):
        for key in ('tp-size','pp-size','attention-dp-size','moe-tp-size','moe-ep-size'):
            result.add_argument(f'--{phase}-{key}',type=int)
    return result


if __name__=='__main__':
    cli=parser()
    try:print(json.dumps(build_case(cli.parse_args()),indent=2))
    except (ValueError,OSError) as error:cli.exit(2,f'{error}\n')
