"""Queue the frozen JAAD test protocol and stop after producing its report."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys

from final_test import OUT,c,evaluate,fill_cache,plan,preflight


def launch():
    OUT.mkdir(exist_ok=True)
    os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
    os.environ.setdefault('HSA_ENABLE_DXG_DETECTION','1')
    started=c.now()
    current={'phase':'preflight','run':None,'completed':0}

    def status(state,**extra):
        c.atomic(OUT/'status.json',dict(state=state,started_at=started,updated_at=c.now(),
                                      total=18,**current,**extra))

    def call(step,*args,log=None):
        script=Path(__file__).resolve() if step!='report' else Path(__file__).with_name('build_report.py')
        command=[sys.executable,'-u',str(script)]
        if step!='report':
            command.extend([step,*args])
        with (OUT/(log or step+'.log')).open('a') as f:
            print(c.now(),step,*args,file=f,flush=True)
            subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,check=True)

    with (OUT/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            status('running')
            if not (OUT/'plan.json').exists():
                call('preflight')
            planned=plan()
            current['phase']='cache'
            status('running')
            call('cache')
            current['phase']='evaluate'
            for record in planned['records']:
                run=record['run']
                current['run']=run
                if not (OUT/run/'complete.json').exists():
                    status('running')
                    call('eval',run,log=run+'.eval.log')
                current['completed']+=1
            current.update(phase='report',run=None)
            status('running')
            call('report')
            status('complete')
        except (Exception,KeyboardInterrupt) as e:
            status('interrupted' if isinstance(e,KeyboardInterrupt) else 'failed',error=str(e))
            raise


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('step',nargs='?',default='launch',choices=['launch','preflight','cache','eval'])
    p.add_argument('run',nargs='?')
    args=p.parse_args()
    if args.step=='eval':
        evaluate(args.run)
    else:
        {'launch':launch,'preflight':preflight,'cache':fill_cache}[args.step]()
