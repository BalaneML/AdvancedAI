"""Durable sequential queue, with per-epoch training resume and stage reports."""
import argparse
import fcntl
import os
import subprocess
import sys
from pathlib import Path

from study import MOBILE, MOBILE_LCF, OLD_LCF, OUT, STAGES, Job, c


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify-only',action='store_true')
    args = parser.parse_args()
    os.environ.setdefault('HSA_ENABLE_DXG_DETECTION','1')
    os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
    here = Path(__file__).resolve().parent
    done = []
    current = dict(stage='preflight',step='contract',run=None)
    jobs = [job for stage in STAGES.values() for job in stage]
    assert len(jobs)==len(set(jobs))==36 and all(not Job(*job).prior for job in jobs)

    def status(state, **extra):
        c.atomic(OUT/'status.json',dict(state=state,updated_at=c.now(),
                 completed_training=sum((Job(*job).run_dir/'complete.json').is_file() for job in jobs),
                 completed_evaluation=sum((Job(*job).evaluation/'complete.json').is_file() for job in jobs),
                 total_training=len(jobs),ready_reports=done,**current,**extra))

    def call(script,*args):
        with (OUT/(current['run']+'.'+current['step']+'.log' if current['run'] else script+'.log')).open('a') as log:
            print(c.now(),script,*args,file=log,flush=True)
            subprocess.run([sys.executable,str(here/(script+'.py')),*map(str,args)],
                           env={**os.environ,'PYTHONUNBUFFERED':'1'},stdout=log,stderr=subprocess.STDOUT,check=True)

    def update(stage,step,job=None):
        current.update(stage=stage,step=step,run=job.run if job else None)
        status('running')

    with (OUT/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        started=c.now()
        try:
            if not (OUT/'preflight.json').exists():
                update('preflight','contract')
                call('preflight')
            from study import plan
            plan()
            if args.verify_only:
                status('verified')
                return
            update('D','pipeline')
            call('pipeline')
            for seed in range(3):
                job=Job(15,MOBILE,seed)
                update('D','precision',job)
                call('worker','precision',job.output,job.cell,job.seed)
            update('D','report')
            call('build_report','D')
            done.append('D')
            for stage,matrix in STAGES.items():
                for parameters in matrix:
                    job=Job(*parameters)
                    if not (job.run_dir/'complete.json').exists():
                        update(stage,'train',job)
                        call('worker','train',*parameters)
                    update(stage,'eval',job)
                    call('worker','eval',*parameters)
                    if stage=='A' and job.cell in (MOBILE_LCF,OLD_LCF):
                        update(stage,'precision',job)
                        call('worker','precision',*parameters)
                update(stage,'report')
                call('build_report',stage)
                done.append(stage)
            update('final','bundle')
            call('build_report','final')
            done.append('final')
            status('complete',current_queue_started_at=started)
        except (Exception,KeyboardInterrupt) as error:
            status('interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',error=str(error))
            raise


if __name__=='__main__':
    main()
