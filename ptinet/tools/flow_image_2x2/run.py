"""Resumable Part 1 queue. No Part 2 branch is scheduled."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from study import OUT,JOBS, c, contract, evaluate, plan, run_name, train


def launch():
    os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
    os.environ.setdefault('HSA_ENABLE_DXG_DETECTION','1')
    current={'phase':'preflight','run':None}
    start=c.now()

    def status(state,**extra):
        c.atomic(OUT/'status.json',dict(state=state,started_at=start,updated_at=c.now(),part=1,**current,**extra,
          total_new_runs=len(JOBS),
          training_complete=sum((c.ROOT/'runs'/run_name(*j)/'complete.json').exists() for j in JOBS),
          evaluation_complete=sum((OUT/run_name(*j)/'complete.json').exists() for j in JOBS)))

    def call(file,*args,log=None):
        script=Path(__file__).with_name(file)
        with (OUT/(log or script.stem+'.log')).open('a') as stream:
            print(c.now(),file,*args,file=stream,flush=True)
            subprocess.run([sys.executable,'-u',str(script),*map(str,args)],
                           stdout=stream,stderr=subprocess.STDOUT,check=True)

    OUT.mkdir(exist_ok=True)
    with (OUT/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            status('running')
            if not (OUT/'preflight.json').exists():
                call('run.py','preflight',log='preflight.log')
            plan()
            for job in JOBS:
                run=run_name(*job)
                if not (c.ROOT/'runs'/run/'complete.json').exists():
                    current.update(phase='train',run=run)
                    status('running')
                    call('run.py','train',*job,log=run+'.train.log')
                current.update(phase='eval',run=run)
                status('running')
                call('run.py','eval',*job,log=run+'.eval.log')
                if job==JOBS[0]:
                    first=json.loads((OUT/run/'complete.json').read_text())
                    c.atomic(OUT/'first_run.json',first)
            current.update(phase='timing',run=None)
            status('running')
            if not (OUT/'latency_protocol.json').exists():
                call('measure.py')
            current.update(phase='report')
            status('running')
            call('build_report.py')
            status('awaiting_part_2')
        except (Exception,KeyboardInterrupt) as e:
            status('interrupted' if isinstance(e,KeyboardInterrupt) else 'failed',error=str(e))
            raise


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('step',nargs='?',default='launch',choices=['launch','preflight','train','eval'])
    parser.add_argument('cell',nargs='?')
    parser.add_argument('seed',nargs='?',type=int)
    args=parser.parse_args()
    if args.step=='launch':
        launch()
    elif args.step=='preflight':
        contract()
    elif args.step=='train':
        train(args.cell,args.seed)
    else:
        evaluate(args.cell,args.seed)
