"""Validate the eight new case-3 inputs, then run one request per layout."""
import json
import os
from pathlib import Path
import shlex
import subprocess
from tempfile import TemporaryDirectory
import time

ROOT = Path(__file__).resolve().parents[3]
os.chdir(ROOT)
PROJECT = Path('sim_projects/supernode')
OUT = PROJECT/'outputs/simulation_results'/f'{time.strftime("%Y%m%d-%H%M%S")}__supernode_smoke'
OUT.mkdir(parents=True,exist_ok=False)
commands = [shlex.split(line.strip()) for line in (PROJECT/'scripts/run_generated_serving_configs_supernode_dsv3.sh').read_text().splitlines()
            if './MServerSim sim --serving-config' in line]
results=[]
for command in commands:
    serving=Path(command[command.index('--serving-config')+1])
    log=OUT/(serving.stem+'_validator.log')
    with log.open('x') as f:
        subprocess.run(['./MServerSim','-m','src.validation.validate_simulation_inputs',*command[2:]],stdout=f,stderr=subprocess.STDOUT,check=True)
    results.append(dict(command=command,validation_log=str(log),status='validated'))
print('Validated all eight serving scenarios',flush=True)
with TemporaryDirectory(prefix='.smoke-', dir=PROJECT/'inputs/serving_configs') as directory:
    for case in ('p16_d32','p16_d48'):
        source=next(r['command'] for r in results if case in ' '.join(r['command']))
        command=list(source)
        source_path = Path(source[source.index('--serving-config') + 1])
        config = json.loads(source_path.read_text())
        config['name'] = f'{case}_smoke'
        config['request_profile'].update(num_requests=1, max_inflight_requests=1, osl=2)
        smoke = Path(directory) / f'{case}.json'
        smoke.write_text(json.dumps(config, indent=2) + '\n')
        command[command.index('--serving-config')+1]=str(smoke)
        # Explicit validator before sim; sim repeats this guard internally.
        with (OUT/(case+'_smoke_validator.log')).open('x') as f:
            subprocess.run(['./MServerSim','-m','src.validation.validate_simulation_inputs',*command[2:]],stdout=f,stderr=subprocess.STDOUT,check=True)
        env=dict(os.environ,MSERVER_SIM_OUTPUT_ROOT=str(ROOT/OUT),MSERVER_SIM_RUN_ID=case+'_supernode_smoke')
        with (OUT/(case+'_smoke.log')).open('x') as f:
            subprocess.run(command,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
        results.append(dict(command=command, source_serving_config=str(source_path), serving_config=config, status='smoke_complete'))
        print('Smoke complete',case,flush=True)
(OUT/'checks.json').write_text(json.dumps(results,indent=2)+'\n')
print(OUT,flush=True)
