"""Resumable training queue for the 0.5/1.0/1.5-second JAAD comparison."""
import argparse
import fcntl
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

from horizons import (OUT,ROOT,GUARD,HORIZONS,JOBS,c,evaluation,fill_cache,name,
                      original_config,plan,preflight,read,run_path,validate_windows)


class Anomaly(RuntimeError):
    """A completed epoch or loss check needs review before the queue proceeds."""


def check_epoch(epoch,loss,history,audit,peers,hooks=GUARD):
    prior=[row['train_loss'] for row in audit if row['epoch']<epoch]
    k=hooks['diverging_epochs']
    if len(prior)>=k+1:
        recent=[*prior[-k+1:],loss]
        if (min(recent)>hooks['diverging_loss_factor']*min(prior[:-k+1])
                and all(x<y for x,y in zip(recent,recent[1:]))):
            return 'Training loss rose across three epochs and stayed above 5× its earlier minimum'
    if peers and epoch>=hooks['minimum_epoch_for_peer_check']:
        k=hooks['peer_epochs']
        factor=hooks['peer_ade_factor']
        ade=[r[5] for r in history]
        poor_best=min(ade)>factor*max(min(peer[:epoch]) for peer in peers)
        poor_curve=all(ade[e]>factor*max(peer[e] for peer in peers) for e in range(epoch-k,epoch))
        if poor_best and poor_curve:
            return 'Best ADE and each of the last five epochs were >1.5× the same-horizon peer envelope'
    return None


def do_train(output,seed):
    import pandas as pd
    version=c.setup()
    prepared=plan()
    run=name(output,seed)
    cfg=original_config(output,seed)
    audit_path=OUT/run/'epoch_guard.json'
    audit=read(audit_path) if audit_path.exists() else []
    peer_curves=[]
    import train as engine
    for peer_seed in range(seed):
        peer=run_path(name(output,peer_seed))
        assert (peer/'complete.json').exists()
        peer_curves.append(pd.read_csv(peer/'data_final0.001_512.csv').ade.tolist())

    def audit_epoch(epoch,loss,history):
        # Rewrite from this epoch if a stopped process replays a trailing record.
        audit[:]=[entry for entry in audit if entry['epoch']<epoch]
        audit.append(dict(epoch=epoch,train_loss=loss,val_ADE=history[-1][5]))
        c.atomic(audit_path,audit)
        error=check_epoch(epoch,loss,history,audit,peer_curves)
        if error:
            raise Anomaly(error)

    original_train=engine.train
    def guarded(args,train,val):
        args.horizon_epoch_check=audit_epoch
        return original_train(args,train,val)

    spec=importlib.util.spec_from_file_location('shared_train_job',ROOT/'scripts/rawflow/worker.py')
    shared=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shared)
    engine.train=guarded
    try:
        shared.run('flow_conv',seed,report=OUT,extra_config=cfg,run_name=run,
                   validate_windows=lambda split,data:validate_windows(data,output,split,prepared),
                   evaluate_after_training=False)
    except (Anomaly,ValueError) as error:
        if isinstance(error,Anomaly) or 'non-finite' in str(error).lower():
            c.atomic(OUT/'anomaly.json',dict(run=run,output=output,seed=seed,error=str(error),
                     epoch=audit[-1]['epoch'] if audit else None,commit=version,updated_at=c.now()))
        raise
    finally:
        engine.train=original_train


def launch():
    os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
    os.environ.setdefault('HSA_ENABLE_DXG_DETECTION','1')
    started=c.now()
    current=dict(phase='preflight',run=None,output=None,seed=None)
    OUT.mkdir(exist_ok=True)

    def status(state,**extra):
        c.atomic(OUT/'status.json',dict(state=state,started_at=started,updated_at=c.now(),part=2,**current,
             total_new_runs=len(JOBS),
             completed_training=sum((run_path(name(o,s))/'complete.json').exists() for o,s in JOBS),
             completed_evaluation=sum((OUT/name(o,s)/'complete.json').exists() for o,s in JOBS),
             reused_training=6,**extra))

    def call(step,*args,log=None):
        command=[sys.executable,'-u',str(Path(__file__)) if step!='report' else
                 str(Path(__file__).with_name('build_report.py'))]
        if step!='report':
            command.extend([step,*map(str,args)])
        with (OUT/(log or f'{step}.log')).open('a') as stream:
            print(c.now(),step,*args,file=stream,flush=True)
            subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,check=True)

    with (OUT/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'anomaly.json').exists():
            status('stopped_anomaly',anomaly=read(OUT/'anomaly.json'))
            return
        try:
            status('running')
            if not (OUT/'preflight.json').exists():
                call('preflight')
            prepared=plan()
            current.update(phase='reuse_final_scheme')
            status('running')
            for output,seed in JOBS:
                run=name(output,seed,True)
                if not prepared['reused'][run]['evaluation_reused']:
                    current.update(run=run,output=output,seed=seed)
                    status('running')
                    call('refresh',output,seed,log=run+'.eval.log')
            current.update(phase='flow_cache',run=None,output=None,seed=None)
            status('running')
            call('cache')
            for output,seed in JOBS:
                run=name(output,seed)
                current.update(phase='train',run=run,output=output,seed=seed)
                if not (run_path(run)/'complete.json').exists():
                    status('running')
                    call('train',output,seed,log=run+'.train.log')
                current.update(phase='eval')
                status('running')
                call('eval',output,seed,log=run+'.eval.log')
            current.update(phase='report',run=None,output=None,seed=None)
            status('running')
            call('report')
            status('complete')
        except (Exception,KeyboardInterrupt) as error:
            if (OUT/'anomaly.json').exists():
                status('stopped_anomaly',anomaly=read(OUT/'anomaly.json'))
            else:
                status('interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',error=str(error))
            raise


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('step',nargs='?',default='launch',
                        choices=['launch','preflight','cache','train','eval','refresh'])
    parser.add_argument('output',nargs='?',type=int,choices=HORIZONS)
    parser.add_argument('seed',nargs='?',type=int,choices=range(3))
    args=parser.parse_args()
    if args.step in ('launch','preflight','cache'):
        {'launch':launch,'preflight':preflight,'cache':fill_cache}[args.step]()
    elif args.step=='train':
        do_train(args.output,args.seed)
    else:
        evaluation(args.output,args.seed,mobile=args.step=='refresh')
