#!/usr/bin/env python3
"""Install a checkout-aware global skill entry; preserve the previous entry."""
import argparse
import os
import shutil
from datetime import datetime
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target',type=Path,default=Path.home()/'.codex/skills/mserversim-development')
    parser.add_argument('--apply',action='store_true')
    args=parser.parse_args()
    # Do not resolve target: replacing a link must never edit its referent.
    target=args.target.expanduser().absolute()
    source=Path(__file__).resolve().parents[1]/'assets/repository-router.SKILL.md'
    print(f'Router source: {source}')
    print(f'Global entry: {target}')
    print(f'Existing symlink target: {os.readlink(target) if target.is_symlink() else "not a symlink"}')
    if not args.apply:
        print('Dry run: no files changed');return
    stamp=datetime.now().strftime('%Y%m%dT%H%M%S')+f'-{os.getpid()}'
    backup=target.parent/'.backups'/f'{target.name}-{stamp}'
    stage=target.parent/f'.{target.name}-router-{stamp}'
    stage.mkdir(parents=True,exist_ok=False)
    try:
        (stage/'SKILL.md').write_bytes(source.read_bytes())
        metadata=target/'agents/openai.yaml'
        if metadata.is_file():
            (stage/'agents').mkdir();shutil.copy2(metadata,stage/'agents/openai.yaml')
        if target.exists() or target.is_symlink():
            backup.parent.mkdir(parents=True,exist_ok=True)
            target.rename(backup)
        try:stage.rename(target)
        except Exception:
            if backup.exists() or backup.is_symlink():backup.rename(target)
            raise
    except Exception:
        if stage.exists():shutil.rmtree(stage)
        raise
    assert not target.is_symlink() and (target/'SKILL.md').read_bytes()==source.read_bytes()
    print(f'Installed router: {target / "SKILL.md"}')
    print(f'Previous entry preserved: {backup}')


if __name__=='__main__':main()
