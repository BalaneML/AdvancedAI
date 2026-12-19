import time
import os
import argparse
import math
import random
import shutil
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
# import torchvision
# import torchvision.transforms as transforms
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel

import yaml
import json
import numpy as np
import pandas as pd
from sklearn.metrics import recall_score, accuracy_score, average_precision_score, precision_score,f1_score
import datetime
import time
import datasets
# import network_trans as network
import model.network_image as network
# import network_attri
import utils
from utils import data_loader,calculate_score
from torch.utils.tensorboard import SummaryWriter
import visualization.display as viz

def str2bool(v):
    # [patch] argparse type=str2bool treats any non-empty string (incl. "False") as True
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ('1', 'true', 'yes', 'y')


def parse_config_file(file_path):
    with open(file_path, 'r') as file:
        config = yaml.safe_load(file)
    return config
    


# Arguments
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Train PTINet network')
    
    parser.add_argument('--data_dir', type=str,
                        default='data/JAAD/PN_ego/',
                        required=False)
    parser.add_argument('--dataset', type=str, 
                        default='pie',
                        required=False)
    parser.add_argument('--out_dir', type=str, 
                        default='runs',
                        required=False)  
    
    # data configuration
    parser.add_argument('--input', type=int,
                        default=16,
                        required=False)
    parser.add_argument('--output', type=int, 
                        default=32,
                        required=False)
    parser.add_argument('--stride', type=int, 
                        default=16,
                        required=False)  
    parser.add_argument('--skip', type=int, default=1)  
  

    # data loading / saving           
    parser.add_argument('--dtype', type=str, default='train')
    parser.add_argument("--from_file", type=str2bool, default=False)       
    parser.add_argument('--save', type=str2bool, default=True)
    parser.add_argument('--log_name', type=str, default='')
    parser.add_argument('--loader_workers', type=int, default=16)
    parser.add_argument('--loader_shuffle', type=str2bool, default=True)
    parser.add_argument('--pin_memory', type=str2bool, default=False)
    parser.add_argument('--prefetch_factor', type=int, default=3)

    # training
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--raw_flow', type=str2bool, default=False)
    parser.add_argument('--raw_flow_root', default=None)
    parser.add_argument('--raw_flow_scale', type=float, default=None)
    parser.add_argument('--resume_epochs', type=str2bool, default=False)
    parser.add_argument('--part1_image_factorial', type=str2bool, default=False)
    parser.add_argument('--jaad_horizon_study', type=str2bool, default=False)
    parser.add_argument('--flow_image_factorial', type=str2bool, default=False)
    parser.add_argument('--n_epochs', type=int, default=100)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--train_video_fraction', type=float, default=1.0)
    parser.add_argument('--image_resize_width', type=int, default=240)
    parser.add_argument('--image_resize_height', type=int, default=426)
    parser.add_argument('--skip_test', type=str2bool, default=True,
                        help='Skip post-training test construction and evaluation')
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--lr_scheduler', type=str2bool, default=False)
    parser.add_argument('--local-rank', type=int, default=0)

    # network
    parser.add_argument('--hidden_size', type=int, default=512)
    parser.add_argument('--hardtanh_limit', type=int, default=100)
    parser.add_argument('--use_image', type=str2bool, default=False,
                        help='Use input image as a feature',
                        required=False)
    parser.add_argument('--image_network', type=str, default='resnet50',
                        help='select backbone',
                        required=False)
    parser.add_argument('--use_attribute', type=str2bool, default=True,
                        help='Use input attribute as a feature',
                        required=False)
    parser.add_argument('--use_opticalflow', type=str2bool, default=True,
                        help='Use input emdedding as a feature',
                        required=False)
    
    args = parser.parse_args(argv)

    return args



def train(args, train, val):
    if getattr(args, 'flow_image_factorial', False) and (
            args.dataset != 'jaad' or args.output != 15 or not args.skip_test
            or not args.resume_epochs or not args.use_opticalflow or not args.use_attribute
            or not args.use_image or getattr(args, 'raw_flow', False)):
        raise ValueError("Flow/image factorial requires JAAD output 15, RGB, RGBA flow, LCF and validation-only resume")
    if getattr(args, 'part1_image_factorial', False):
        if (args.dataset != 'jaad' or args.output != 15 or args.use_opticalflow
                or not args.skip_test or not args.resume_epochs):
            raise ValueError("Part 1 requires JAAD output 15, no flow, validation only and epoch resume")
    if getattr(args, 'jaad_horizon_study', False):
        if (args.dataset != 'jaad' or args.output not in (30, 45) or
                not args.skip_test or not args.resume_epochs):
            raise ValueError("JAAD horizon study requires output 30 or 45, validation only, and epoch resume")
    print('='*100)
    print('Training ...')
    print('Learning rate: ' + str(args.lr))
    print('Number of epochs: ' + str(args.n_epochs))
    print('Hidden layer size: ' + str(args.hidden_size) + '\n')


    # [patch] original code always used torch.distributed + NCCL + CUDA (needs torchrun and an NVIDIA GPU).
    # Now: use DDP only when launched with torchrun on CUDA; otherwise plain single-process on args.device (CPU OK).
    DEV = torch.device(args.device)
    distributed = DEV.type == 'cuda' and 'LOCAL_RANK' in os.environ
    torch.manual_seed(args.seed)
    if distributed:
        dist.init_process_group(backend='nccl')
        local_rank=int(os.environ['LOCAL_RANK'])
        torch.cuda.set_device(local_rank)
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.benchmark = True
        net = network.PTINet(args).cuda()
        net = DistributedDataParallel(net, device_ids=[local_rank],find_unused_parameters=True)
    else:
        net = network.PTINet(args).to(DEV)
    os.makedirs(os.path.join(args.out_dir, args.log_name), exist_ok=True)


    # Enable Tensor Core operations
    # torch.set_default_tensor_type(torch.cuda.HalfTensor)


    optimizer = optim.Adam(net.parameters(), lr=args.lr,weight_decay=1e-7)
 

    if args.lr_scheduler:
        # scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=15, 
        #                                                 threshold = 1e-8, verbose=True)
        scheduler = optim.lr_scheduler.StepLR(optimizer, 30, 0.5)
    train_sampler = DistributedSampler(train) if distributed else None
    dataloader_train = torch.utils.data.DataLoader(train, batch_size=args.batch_size,pin_memory=args.pin_memory, num_workers=args.loader_workers, drop_last=True,sampler=train_sampler, shuffle=(train_sampler is None))#,prefetch_factor=args.prefetch_factor)
    # init values
    mse = nn.MSELoss()
    # huber = torch.nn.HuberLoss(reduction='sum', delta=1.0)
    bce = nn.BCELoss()
    data = []
    best_ade=float('inf')
    writer = SummaryWriter()

    first_epoch = 0
    best_file = None
    horizon_check = getattr(args, 'horizon_epoch_check', None)
    resume_enabled = getattr(args, 'resume_epochs', False)
    run_dir = Path(args.out_dir) / args.log_name
    resume_path = run_dir / 'resume_epoch.pt'
    if resume_enabled and distributed:
        raise ValueError("Epoch resume supports single-device training")
    if resume_enabled and resume_path.exists():
        state = torch.load(resume_path, map_location='cpu', weights_only=False)
        net.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        if args.lr_scheduler:
            scheduler.load_state_dict(state['scheduler'])
        first_epoch, data, best_ade, best_file = (
            state['next_epoch'], state['history'], state['best_ade'], state['best_file'])
        assert len(data) == first_epoch and (run_dir / best_file).is_file()
        random.setstate(state['python_rng'])
        np.random.set_state(state['numpy_rng'])
        torch.set_rng_state(state['torch_rng'])
        if DEV.type == 'cuda':
            torch.cuda.set_rng_state(state['cuda_rng'], DEV)
        del state
        print('Resuming at epoch', first_epoch, flush=True)

    for epoch in range(first_epoch, args.n_epochs):
        start = time.time()
        
        avg_epoch_train_s_loss = 0
        avg_epoch_val_s_loss   = 0
        avg_epoch_train_c_loss = 0
        avg_epoch_val_c_loss   = 0
        avg_epoch_train_t_loss = 0
        avg_epoch_val_v_loss   = 0
        
        ade  = 0
        fde  = 0
        aiou = 0
        fiou = 0
        avg_acc = 0
        avg_rec = 0
        avg_pre = 0
        mAP = 0
        
        counter = 0
        for idx, inputs in enumerate(dataloader_train):
            counter += 1
            speed    = inputs['speed'].to(DEV, non_blocking=True)#obs_s
            future_speed = inputs['future_speed'].to(DEV, non_blocking=True) #target_s
            pos    = inputs['pos'].to(DEV, non_blocking=True) # obs_p
            future_pos = inputs['future_pos'].to(DEV, non_blocking=True) #target_p
            future_cross = inputs['future_cross'].to(DEV, non_blocking=True) #target_c
            optical=inputs['optical'].to(DEV, non_blocking=True)  
            ped_behavior = inputs['ped_behavior'].to(DEV, non_blocking=True) 
            images = inputs['image'].to(DEV, non_blocking=True) 
            label_c=inputs['cross_label'].to(DEV, non_blocking=True)
            ped_attribute = inputs['ped_attribute'].to(DEV, non_blocking=True) 
            scene_attribute = inputs['scene_attribute'].to(DEV, non_blocking=True)
            
            net.zero_grad()
            mloss,speed_preds, crossing_preds = net(speed=speed, pos=pos,ped_attribute=ped_attribute,ped_behavior=ped_behavior,scene_attribute=scene_attribute,images=images,optical=optical,average=False)
            # speed_preds, crossing_preds = net(image_list=images, velocity=speed, position=pos,average=False)
            # intentions=0
            # visual.show_frame()
            # visual.show_sequence(save=True)

            # speed_loss  = huber(speed_preds, future_speed)
            speed_loss  = mse(speed_preds, future_speed)/100

            crossing_loss = 0
            for i in range(future_cross.shape[1]):
                crossing_loss += bce(crossing_preds[:,i], future_cross[:,i])
                
            crossing_loss /= future_cross.shape[1]
            
            loss = speed_loss + crossing_loss + mloss
            if horizon_check is not None:
                loss_value = float(loss.detach())
                if not math.isfinite(loss_value):
                    raise ValueError(f"Non-finite training loss at epoch {epoch + 1}, batch {idx + 1}")
            loss.backward()
            optimizer.step()
            
            avg_epoch_train_s_loss += float(speed_loss)
            avg_epoch_train_c_loss += float(crossing_loss)
            avg_epoch_train_t_loss += float(loss) if horizon_check is None else loss_value
            if DEV.type == 'cuda': torch.cuda.synchronize()
        if args.save:
            print('\nSaving ...')
            file = '{}_{}'.format(str(args.lr), str(args.hidden_size)) 
            if args.lr_scheduler:
                filename = 'data_' + file + '_scheduler.csv'
                modelname = 'model_best' + file + '_scheduler.pkl'
            else:
                filename = 'data_' + file + '_last.csv'
                modelname = 'model_last' + file + '.pkl'  # [patch] was one checkpoint file per epoch

            # df.to_csv(os.path.join(args.out_dir, args.log_name, filename), index=False)
            torch.save(net.state_dict(), os.path.join(args.out_dir, args.log_name, modelname))
            
            print('Training data and model saved to {}\n'.format(os.path.join(args.out_dir, args.log_name)))

            
        avg_epoch_train_s_loss /= counter
        avg_epoch_train_c_loss /= counter
        avg_epoch_train_t_loss /= counter
        writer.add_scalar("Loss_speed/train", avg_epoch_train_s_loss, epoch)
        writer.add_scalar("Loss_crossing/train", avg_epoch_train_c_loss, epoch)
        writer.add_scalar("Loss/train", avg_epoch_train_t_loss, epoch)
        



        net.eval()
        val_sampler = DistributedSampler(val) if distributed else None
        dataloader_val = torch.utils.data.DataLoader(val, batch_size=args.batch_size,pin_memory=args.pin_memory, num_workers=args.loader_workers, drop_last=True,sampler=val_sampler)#,prefetch_factor=args.prefetch_factor)

        counter=0
        state_preds = []
        state_targets = []
        intent_preds = []
        intent_targets = []
        f1_sc=[]
        pre=[]
        recall_sc=[]
        acc=[]


        for idx, val_in in enumerate(dataloader_val):
            counter+=1

            speed    = val_in['speed'].to(DEV, non_blocking=True) #obs_s
            future_speed = val_in['future_speed'].to(DEV, non_blocking=True) #target_s
            pos    = val_in['pos'].to(DEV, non_blocking=True) # obs_p
            future_pos = val_in['future_pos'].to(DEV, non_blocking=True) #target_p
            future_cross = val_in['future_cross'].to(DEV, non_blocking=True) #target_c
            ped_attribute = val_in['ped_attribute'].to(DEV, non_blocking=True)
            scene_attribute = val_in['scene_attribute'].to(DEV, non_blocking=True)
            optical=val_in['optical'].to(DEV, non_blocking=True) 
            ped_behavior = val_in['ped_behavior'].to(DEV, non_blocking=True)
            images = val_in['image'].to(DEV, non_blocking=True)
            label_c= val_in['cross_label'].to(DEV, non_blocking=True)
            
            with torch.no_grad():
                vloss,speed_preds, crossing_preds, intentions = net(speed=speed, pos=pos,ped_attribute=ped_attribute,ped_behavior=ped_behavior,scene_attribute=scene_attribute,images=images,optical=optical,average=True)
                # speed_loss    = huber(speed_preds, future_speed)
                # speed_preds, crossing_preds, intentions = net(image_list=images, velocity=speed, position=pos,average=True)
                speed_loss_v    = mse(speed_preds, future_speed)/100
                
                crossing_loss_v = 0
                for i in range(future_cross.shape[1]):
                    crossing_loss_v += bce(crossing_preds[:,i], future_cross[:,i])
                crossing_loss_v /= future_cross.shape[1]
                
                avg_epoch_val_s_loss += float(speed_loss_v)
                avg_epoch_val_c_loss += float(crossing_loss_v)
                avg_epoch_val_v_loss += float(vloss)
                
                preds_p = utils.speed2pos(speed_preds, pos)
                ade += float(utils.ADE(preds_p, future_pos))
                fde += float(utils.FDE(preds_p, future_pos))
                aiou += float(utils.AIOU(preds_p, future_pos))
                fiou += float(utils.FIOU(preds_p, future_pos))
                
                future_cross = future_cross[:,:,1].view(-1).cpu().numpy()
                crossing_preds = np.argmax(crossing_preds.view(-1,2).detach().cpu().numpy(), axis=1)
                precision,recall,f1,accuracy=calculate_score(crossing_preds,future_cross)
                pre.append(precision)
                recall_sc.append(recall)
                f1_sc.append(f1)
                acc.append(accuracy)
                
                label_c = label_c.view(-1).cpu().numpy()
                intentions = intentions.view(-1).detach().cpu().numpy()

             
                

                state_preds.extend(crossing_preds)
                state_targets.extend(future_cross)
                intent_preds.extend(intentions)
                intent_targets.extend(label_c)
                if DEV.type == 'cuda': torch.cuda.synchronize()

            
        net.train()
        avg_epoch_val_s_loss /= counter
        avg_epoch_val_c_loss /= counter
        
        ade  /= counter
        fde  /= counter     
        aiou /= counter
        fiou /= counter

        v_loss= avg_epoch_val_s_loss + avg_epoch_val_c_loss + avg_epoch_val_v_loss

        writer.add_scalar("Loss_speed/val", avg_epoch_val_s_loss, epoch)
        writer.add_scalar("Loss_crossing/val", avg_epoch_val_c_loss, epoch)
        # writer.add_scalar("Loss/val", v_loss, epoch)


        pre_int,recall_int,f1_intt,acc_int=calculate_score(np.array(intent_preds),np.array(intent_targets))
        pre=np.sum(pre)/counter
        recall_sc=np.sum(recall_sc)/counter
        f1_sc=np.sum(f1_sc)/counter
        acc=np.sum(acc)/counter

        avg_acc = accuracy_score(state_targets, state_preds)
        f1_state = f1_score(state_targets, state_preds)
        avg_rec = recall_score(state_targets, state_preds, average='binary', zero_division=1)
        avg_pre = precision_score(state_targets, state_preds, average='binary', zero_division=1)
        mAP = average_precision_score(state_targets, state_preds, average=None)
        intent_acc = accuracy_score(intent_targets, intent_preds)
        f1_int = f1_score(intent_targets, intent_preds)
        intent_mAP = average_precision_score(intent_targets, intent_preds, average=None)
        
        data.append([epoch, avg_epoch_train_s_loss, avg_epoch_val_s_loss, \
                    avg_epoch_train_c_loss, avg_epoch_val_c_loss, \
                    ade, fde, aiou, fiou, intent_acc])

        if args.lr_scheduler:
            scheduler.step(avg_epoch_train_t_loss)

        previous_best_file = best_file
        if resume_enabled and not np.isfinite(data[-1] + [avg_epoch_train_t_loss, v_loss]).all():
            raise ValueError(f"Non-finite training or validation metric at epoch {epoch + 1}")
        if ade < best_ade:
            best_ade = ade
            file = '{}_{}'.format(str(args.lr), str(args.hidden_size)) 
            if args.lr_scheduler:
                 modelname = 'model_best' + file + '_scheduler.pkl'
            else:
                 modelname = 'model_best' + file + '.pkl'   
            #  print(modelname)
            if resume_enabled:
                best_file = f'best_epoch_{epoch + 1}.pkl'
                best_temp = run_dir / 'best_epoch.partial'
                torch.save(net.state_dict(), best_temp)
                best_temp.replace(run_dir / best_file)
            else:
                torch.save(net.state_dict(), os.path.join(args.out_dir, args.log_name, modelname))

        if resume_enabled:
            state = {
                'next_epoch': epoch + 1, 'history': data, 'best_ade': best_ade,
                'best_file': best_file, 'model': net.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict() if args.lr_scheduler else None,
                'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
                'torch_rng': torch.get_rng_state(),
                'cuda_rng': torch.cuda.get_rng_state(DEV) if DEV.type == 'cuda' else None,
            }
            temp = resume_path.with_suffix('.partial')
            torch.save(state, temp)
            temp.replace(resume_path)
            del state
            if previous_best_file and previous_best_file != best_file:
                (run_dir / previous_best_file).unlink(missing_ok=True)

        print('e:', epoch, 
             '| ade: %.4f'% ade, 
            '| fde: %.4f'% fde, '| aiou: %.4f'% aiou, '| fiou: %.4f'% fiou, '| state_acc: %.4f'% avg_acc,acc, 
            '| intention_acc: %.4f'% intent_acc,acc_int, '| f1_int: %.4f'%f1_int,f1_intt, '| f1_state: %.4f'% f1_state,f1_sc, '| pre: %.4f'% pre, '| recall_sc: %.4f'% recall_sc,'| pre_int: %.4f'% pre_int, '| recall_int: %.4f'% recall_int,
            )
        if horizon_check is not None:
            horizon_check(epoch + 1, avg_epoch_train_t_loss, data)
   

    if resume_enabled:
        suffix = '_scheduler' if args.lr_scheduler else ''
        best_name = run_dir / f'model_best{args.lr}_{args.hidden_size}{suffix}.pkl'
        temp = run_dir / 'best_final.partial'
        temp.unlink(missing_ok=True)
        try:
            os.link(run_dir / best_file, temp)
        except OSError:
            # Some filesystems do not permit hard links; retain atomic publication.
            shutil.copyfile(run_dir / best_file, temp)
        temp.replace(best_name)

    df = pd.DataFrame(data, columns =['epoch', 'train_loss_s', 'val_loss_s', 'train_loss_c', 'val_loss_c',\
                'ade', 'fde', 'aiou', 'fiou', 'intention_acc']) 

    if args.save:
        print('\nSaving ...')
        file = '{}_{}'.format(str(args.lr), str(args.hidden_size)) 
        if args.lr_scheduler:
            filename = 'data_final' + file + '_scheduler.csv'
            modelname = 'model_final' + file + '_scheduler.pkl'
        else:
            filename = 'data_final' + file + '.csv'
            modelname = 'model_final' + file + '.pkl'

        df.to_csv(os.path.join(args.out_dir, args.log_name, filename), index=False)
        torch.save(net.state_dict(), os.path.join(args.out_dir, args.log_name, modelname))
        
        print('Training data and model saved to {}\n'.format(os.path.join(args.out_dir, args.log_name)))

    print('='*100)
    print('Done !')
    return net




def evaluate(net, dataset, args):
    """[patch] Added: evaluate a trained model on a split (the repo's test.py is broken:
    it builds network.PV_LSTM, which does not exist). Metric code copied from the validation loop."""
    DEV = torch.device(args.device)
    net.eval()
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, num_workers=args.loader_workers, drop_last=False)
    ade = fde = aiou = fiou = 0.0
    n = 0
    state_preds, state_targets, intent_preds, intent_targets = [], [], [], []
    with torch.no_grad():
        for b in loader:
            t = {k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in b.items()}
            _, speed_preds, crossing_preds, intentions = net(speed=t['speed'], pos=t['pos'], ped_attribute=t['ped_attribute'],
                ped_behavior=t['ped_behavior'], scene_attribute=t['scene_attribute'], images=t['image'], optical=t['optical'], average=True)
            preds_p = utils.speed2pos(speed_preds, t['pos'])
            bs = t['pos'].shape[0]
            ade += float(utils.ADE(preds_p, t['future_pos'])) * bs
            fde += float(utils.FDE(preds_p, t['future_pos'])) * bs
            aiou += float(utils.AIOU(preds_p, t['future_pos'])) * bs
            fiou += float(utils.FIOU(preds_p, t['future_pos'])) * bs
            n += bs
            state_targets.extend(t['future_cross'][:, :, 1].reshape(-1).cpu().numpy())
            state_preds.extend(np.argmax(crossing_preds.reshape(-1, 2).cpu().numpy(), axis=1))
            intent_preds.extend(intentions.reshape(-1).cpu().numpy())
            intent_targets.extend(t['cross_label'].reshape(-1).cpu().numpy())
    res = {
        'n_samples': n,
        'ADE': ade / n, 'FDE': fde / n, 'AIOU': aiou / n, 'FIOU': fiou / n,
        'state_acc': float(accuracy_score(state_targets, state_preds)),
        'state_f1': float(f1_score(state_targets, state_preds, zero_division=0)),
        'intent_acc': float(accuracy_score(intent_targets, intent_preds)),
        'intent_f1': float(f1_score(intent_targets, intent_preds, zero_division=0)),
        'intent_positive_ratio': float(np.mean(intent_targets)),
    }
    # [patch] also report the author's utils.calculate_score, which is what the training log prints.
    # NOTE: it is NOT the standard F1 (TP counts all correct predictions, FN double-counts misses).
    _, _, f1_author, _ = utils.calculate_score(np.array(intent_preds), np.array(intent_targets))
    res['intent_f1_author_formula'] = float(f1_author)
    return res


if __name__ == '__main__':

    print("Date and time:",datetime.datetime.now())

    args = parse_args()
    # [patch] config path was hard-coded to the author's machine; now relative to this file (or --config)
    cfg_path = os.environ.get('PTINET_CONFIG', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.yml'))
    config = parse_config_file(cfg_path)
    if config.get('use_argument_parser')== False:
    # Override command-line arguments with values from the configuration file
        for arg, value in config.items():
            setattr(args, arg, value)
    from tools.runtime import normalize_modalities
    normalize_modalities(vars(args))
    # [patch] fall back to CPU when CUDA is not available
    if str(args.device).startswith('cuda') and not torch.cuda.is_available():
        args.device = 'cpu'
    print(args)

    def make_split(dtype):
        return eval('datasets.' + args.dataset)(
                data_dir=args.data_dir,
                out_dir=os.path.join(args.out_dir, args.log_name),
                dtype=dtype,
                input=args.input,
                output=args.output,
                stride=args.stride,
                skip=args.skip,
                from_file=args.from_file,
                save=args.save,
                use_images=args.use_image,
                use_attribute=args.use_attribute,
                use_opticalflow=args.use_opticalflow,
                **({'image_resize': [args.image_resize_width, args.image_resize_height],
                    'train_video_fraction': args.train_video_fraction}
                   if args.dataset == 'jaad' else {}),
                **({'raw_flow': True, 'raw_flow_root': args.raw_flow_root,
                    'raw_flow_scale': args.raw_flow_scale} if args.raw_flow else {}),
                **({key: getattr(args, key) for key in ('flow_png_root', 'image_study_frames',
                    'image_study_latest', 'image_study_crop', 'image_study_cache')
                    if hasattr(args, key)} if args.dataset == 'jaad' else {})
                )

    os.makedirs(os.path.join(args.out_dir, args.log_name), exist_ok=True)
    # [patch] original code loaded dtype='val' for BOTH the training set and the validation set
    train_set = make_split('train')
    val_set = make_split('val')
    print('samples  train: %d | val: %d' % (len(train_set), len(val_set)))

    if os.environ.get('PTINET_EVAL_ONLY') == '1':
        # [patch] skip training; evaluate the saved best checkpoint only
        net = network.PTINet(args).to(torch.device(args.device))
    else:
        net = train(args, train_set, val_set)

    if args.skip_test:
        print('SKIP_TEST: test dataset was not constructed or evaluated')
    else:
        # [patch] added: evaluate the best-on-val checkpoint on the test split and save results
        test_set = make_split('test')
        print('samples  test: %d' % len(test_set))
        best = os.path.join(args.out_dir, args.log_name, 'model_best{}_{}.pkl'.format(str(args.lr), str(args.hidden_size)))
        if os.path.exists(best):
            net.load_state_dict(torch.load(best, map_location=args.device))
        res = evaluate(net, test_set, args)
        res.update({'input': args.input, 'output': args.output, 'stride': args.stride,
                    'n_train': len(train_set), 'n_val': len(val_set), 'n_test': len(test_set)})
        print('TEST:', json.dumps(res, indent=2))
        with open(os.path.join(args.out_dir, args.log_name, 'test_results_in{}_out{}.json'.format(args.input, args.output)), 'w') as f:
            json.dump(res, f, indent=2)
