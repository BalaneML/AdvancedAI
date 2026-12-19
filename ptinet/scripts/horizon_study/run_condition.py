"""Run one cell with the preflight's exact observation ordering."""
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from preflight import CONDITIONS, CACHES, OUT, ROOT, window_digest
sys.path.insert(0, str(ROOT / 'scripts/rawflow'))
from worker import run

def main():
    output, condition, seed = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    assert output in (30, 45) and condition in CONDITIONS and seed in (0, 1, 2)
    preflight = json.loads((OUT / 'preflight.json').read_text())
    assert not any(preflight['missing'].values())
    protocol = preflight['windows'][str(output)]

    def check(split, data):
        assert len(data) == protocol[split]['windows']
        assert window_digest(data.data.imagefolderpath.tolist()) == protocol[split]['windows_sha256']
        if split == 'train':
            assert [Path(p).stem for p in data.source_files] == preflight['train_videos']

    cfg = {'output': output, 'jaad_horizon_study': True}
    if condition == 'raft426':
        cfg['flow_png_root'] = str(CACHES[condition])
    run(condition, seed, report=OUT, study_step='step12', extra_config=cfg,
        expected_val=protocol['val']['windows'], validate_windows=check)

if __name__ == '__main__':
    main()
