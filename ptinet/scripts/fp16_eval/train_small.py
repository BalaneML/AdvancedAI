"""Train the small image/LCF no-flow reference with existing epoch resume."""
import ast
import csv
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from protocol import COUNT, ROOT, OUT, c
sys.path.insert(0, str(ROOT/'scripts/rawflow'))
from worker import run
sys.path.insert(0, str(ROOT/'scripts/horizon_study'))
from preflight import window_digest

def main():
    output, seed = map(int,sys.argv[1:3])
    assert output in COUNT and seed in (0,1,2)
    pinned = json.loads((OUT/'preflight.json').read_text())['train_videos']
    reference = json.loads((c.OUT/'step12_horizons/preflight.json').read_text())['windows']

    def verify(split,data):
        if split=='train':
            assert [Path(x).stem for x in data.source_files]==pinned
        windows=data.data.imagefolderpath.tolist()
        if output==15:
            source=ROOT/'runs/jaad_small_trajectory_flow_out15_s0'/f'jaad_{split}_16_15_16.csv'
            with source.open() as stream:
                assert windows==[ast.literal_eval(row['imagefolderpath']) for row in csv.DictReader(stream)]
        else:
            expected=reference[str(output)][split]
            assert len(windows)==expected['windows'] and window_digest(windows)==expected['windows_sha256']

    run('image_noflow',seed,report=OUT,study_step='fp16accuracy',
        extra_config={'output':output,'use_image':True,'use_attribute':True,'use_opticalflow':False},
        validate_windows=verify,expected_val=COUNT[output],evaluate_after_training=False)

if __name__=='__main__':
    main()
