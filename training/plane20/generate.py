"""Write seeded datasets with independent train, validation and test scenes."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np


def add_generation_arguments(p):
    p.add_argument('--profile', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--train', type=int, default=64)
    p.add_argument('--val', type=int, default=8)
    p.add_argument('--test', type=int, default=8)
    p.add_argument('--seed', type=int, default=20261113)
    p.add_argument('--workers', type=int, default=8)


def generate_dataset(args, worker, profile_policy):
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = []
    for split, count in [('train', args.train), ('val', args.val), ('test', args.test)]:
        (args.output/split).mkdir()
        for i in range(count):
            # Global index keeps all splits seed-disjoint.
            seed = int(np.random.SeedSequence([args.seed, len(jobs)]).generate_state(1, dtype=np.uint64)[0])
            jobs.append((split, i, seed, str(args.output)))
    config = vars(args) | dict(profile_sha256=hashlib.sha256(args.profile.read_bytes()).hexdigest(), profile_policy=profile_policy)
    (args.output/'config.json').write_text(json.dumps(config, default=str, indent=2)+'\n')
    with ProcessPoolExecutor(max_workers=args.workers) as pool, (args.output/'manifest.jsonl').open('w') as manifest:
        for row in pool.map(partial(worker, profile_path=args.profile), jobs):
            manifest.write(json.dumps(row)+'\n'); manifest.flush()
            print(json.dumps(row), flush=True)
    (args.output/'COMPLETE').write_text(f'{len(jobs)} scenes\n')
