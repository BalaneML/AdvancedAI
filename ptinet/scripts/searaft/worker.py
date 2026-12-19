"""Train and evaluate a new flow estimator/resolution cell."""
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/rawflow'))
from worker import run

if __name__ == '__main__':
    variant, seed = sys.argv[1], int(sys.argv[2])
    assert variant in ('raft426', 'sea960', 'sea426') and seed in (0, 1, 2)
    report = ROOT / 'reports/flow_study/step11_searaft'
    cache = ROOT / 'data/JAAD/searaft_step11' / variant
    generation = json.loads((report / f'{variant}_generation.json').read_text())
    assert generation['frame_count'] == 9826
    run(variant, seed, report=report, study_step='step11',
        extra_config={'flow_png_root': str(cache),
                      'flow_scope': generation['frame_list_sha256'],
                      'flow_weight_sha256': generation['weight_sha256']})
