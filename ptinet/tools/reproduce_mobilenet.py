"""Train or score one published JAAD configuration."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True
import runtime

VAE_STREAMS = ('speed_encoder', 'pos_encoder', 'ped_behavior_encoder',
               'scene_attribute_encoder')
EXPECTED = {15: (616, 416), 30: (571, 373), 45: (531, 337)}


def dataset(config, split):
    from datasets.jaad import JAAD

    return JAAD(
        data_dir=config['data_dir'], out_dir=config['out_dir'], dtype=split,
        input=config['input'], output=config['output'], stride=config['stride'],
        skip=config['skip'], from_file=False, save=False,
        use_images=config['use_image'], use_attribute=config['use_attribute'],
        use_opticalflow=config['use_opticalflow'],
        image_resize=[config['image_resize_width'], config['image_resize_height']],
        train_video_fraction=config['train_video_fraction'],
        image_study_frames=config.get('image_study_frames'),
        image_study_latest=config.get('image_study_latest', False),
        image_study_crop=config.get('image_study_crop', 0),
    )


def train(config):
    import train as training

    runtime.setup(config)
    target = Path(config['out_dir']) / config['log_name']
    target.mkdir(parents=True, exist_ok=False)
    (target / 'launch.json').write_text(json.dumps(config, indent=2) + '\n')
    train_data = dataset(config, 'train')
    validation_data = dataset(config, 'val')
    assert len(validation_data) == EXPECTED[config['output']][0], 'JAAD validation window count mismatch'
    os.chdir(target)
    training.train(SimpleNamespace(**config), train_data, validation_data)


def evaluate(config, split, checkpoint):
    import numpy as np
    from sklearn.metrics import accuracy_score, average_precision_score, f1_score
    import torch
    import utils

    if split == 'val':
        runtime.setup(config)
    else:
        torch.set_num_threads(1)
        utils.DEVICE = config['device']
    data = dataset(config, split)
    assert len(data) == EXPECTED[config['output']][split == 'test'], 'JAAD window count mismatch'
    loader = torch.utils.data.DataLoader(
        data, batch_size=2, num_workers=config['loader_workers'], shuffle=False, drop_last=False,
    )
    torch.manual_seed(0)
    net = runtime.model(config, checkpoint).float().eval()
    generators = [torch.Generator(device='cpu').manual_seed(i) for i in range(len(VAE_STREAMS))]
    digest = hashlib.sha256()
    rows = []
    with torch.no_grad():
        for batch in loader:
            inputs = runtime.inputs(batch, config)
            for key, generator in zip(VAE_STREAMS, generators):
                vae = getattr(net, key)
                noise = torch.randn((len(inputs['pos']), vae.latent_size),
                                    generator=generator, dtype=torch.float32)
                digest.update(noise.numpy().tobytes())
                vae.paired_eval_noise = noise.to(config['device'])
            output = runtime.forward(net, inputs)
            position = utils.speed2pos(output[1].float(), inputs['pos'])
            target = batch['future_pos'].to(config['device'])
            distance = (position[:, :, :2] - target[:, :, :2]).square().sum(dim=2).sqrt()
            score = output[2][:, :, 1].float().max(dim=1).values
            assert torch.isfinite(distance).all() and torch.isfinite(score).all()
            rows.extend(zip(distance.mean(1).tolist(), distance[:, -1].tolist(),
                            score.tolist(), batch['cross_label'].reshape(-1).tolist()))
    ade, fde, score, labels = np.asarray(rows).T
    return dict(ADE=float(ade.mean()), FDE=float(fde.mean()), N=len(data),
                F1=f1_score(labels, score > .5, zero_division=0),
                Accuracy=accuracy_score(labels, score > .5),
                PR_AUC=average_precision_score(labels, score),
                split=split, evaluation_seed=0, noise_sha256=digest.hexdigest(),
                training_seed=config['seed'], checkpoint_sha256=runtime.sha(checkpoint))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('train', 'evaluate'))
    parser.add_argument('--config', required=True)
    parser.add_argument('--split', choices=('val', 'test'), default='val')
    parser.add_argument('--checkpoint')
    args = parser.parse_args()
    config = runtime.config(args.config)
    if args.action == 'train':
        if args.checkpoint or args.split != 'val':
            parser.error('Training only uses train and validation with a fresh run folder.')
        train(config)
    else:
        if not args.checkpoint:
            parser.error('Evaluation requires a validation-selected checkpoint.')
        print(json.dumps(evaluate(config, args.split, runtime.path(args.checkpoint)), indent=2))


if __name__ == '__main__':
    main()
