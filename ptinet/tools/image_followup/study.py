"""Fixed job matrix and data contract for the full JAAD image follow-up."""
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'scripts/image_use'))
from design import c, CACHE, prior_windows, control_name, name as group_name

OUT = ROOT/'reports/proposal2_image_followup'
PREVIOUS = ROOT/'reports/proposal2_image_use'
FACTORIAL = ROOT/'reports/proposal2_image_factorial'
NEW_CACHE = ROOT/'data/JAAD/image_followup_views'
PARENT = '000729fbd74ee21ba5d05aa1f91532efb624dfaf'
COUNTS = {15: 616, 30: 571, 45: 531}
TRAJ, MOBILE, MOBILE_LCF = 'trajectory', 'mobile_latest', 'mobile_latest_lcf'
OLD_LCF, CONV = 'mobile_oldest_lcf', 'convlstm_oldest_lcf'
LCF = 'trajectory_lcf'
CELLS = (TRAJ, MOBILE, MOBILE_LCF, OLD_LCF, CONV, LCF)
STAGES = {
    'B': [(15, cell, s) for s in range(3, 8) for cell in (TRAJ, MOBILE)],
    'C': [(out, cell, s) for out in (30, 45) for s in range(3) for cell in (TRAJ, MOBILE, MOBILE_LCF)],
    'A': [(15, cell, s) for cell, seeds in [(MOBILE_LCF, range(3)), (OLD_LCF, range(3)), (CONV, (1,2))]
          for s in seeds],
}
METRICS = ('ADE', 'FDE', 'F1', 'Accuracy', 'PR_AUC')


@dataclass(frozen=True)
class Job:
    output: int
    cell: str
    seed: int

    @property
    def prior(self):
        if self.output != 15 or self.seed > 2:
            return None
        if self.cell == TRAJ:
            return FACTORIAL, control_name(self.seed)
        if self.cell == LCF:
            return FACTORIAL, f'jaad_full_lcf_out15_s{self.seed}_imagefactorial'
        if self.cell == MOBILE:
            return PREVIOUS, group_name(1,self.seed)
        if self.cell == CONV and self.seed == 0:
            return FACTORIAL, 'jaad_corr_noflow_out15_s0'
        return None

    @property
    def run(self):
        return self.prior[1] if self.prior else f'jaad_followup_{self.cell}_out{self.output}_s{self.seed}'

    @property
    def run_dir(self):
        return ROOT/'runs'/self.run

    @property
    def checkpoint(self):
        return self.run_dir/'model_best0.001_512.pkl'

    @property
    def evaluation(self):
        return ((self.prior[0] if self.prior else OUT)/self.run)

    def config(self):
        reference = self.run_dir if self.prior else ROOT/'runs'/group_name(1,0)
        cfg = json.loads((reference/'launch.json').read_text())['config']
        if self.prior:
            return cfg
        for key in ('log_name','out_dir','study_report','study_role','study_title'):
            cfg.pop(key,None)
        trajectory = self.cell in (TRAJ, LCF)
        latest = self.cell in (MOBILE, MOBILE_LCF)
        cfg.update(output=self.output,seed=self.seed,use_image=not trajectory,
                   use_attribute=self.cell in (MOBILE_LCF, OLD_LCF, CONV, LCF),
                   image_study_frames=None if trajectory else 5,image_study_latest=latest,
                   image_study_cache=None if trajectory else str(CACHE if latest and self.output==15 else NEW_CACHE),
                   image_latency_variant=None if trajectory or self.cell==CONV else 'mobile',
                   image_latency_frames=5,image_latency_latest=latest)
        return cfg


def window_signature(data):
    encoded = json.dumps(data.data.imagefolderpath.tolist(), separators=(',',':')).encode()
    return {'N':len(data), 'sha256':hashlib.sha256(encoded).hexdigest()}


def plan():
    assert c.commit() == json.loads((OUT/'preflight.json').read_text())['commit']
    return json.loads((OUT/'preflight.json').read_text())


def verify(data, output, split, prepared):
    assert window_signature(data) == prepared['windows'][str(output)][split], (output,split)
