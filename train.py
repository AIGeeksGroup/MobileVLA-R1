"""Offline GRPO. A local dataset enables single-GPU sampling, reference and training."""
import argparse
import json
import os
import random
import time
import uuid
from pathlib import Path


def arguments():
    from gen_worker import sampling_arguments, validate_sampling
    parser = argparse.ArgumentParser()
    sampling_arguments(parser, required=False)
    parser.add_argument('--model-path', default=os.getenv('MODEL_PATH'), required=not bool(os.getenv('MODEL_PATH')))
    parser.add_argument('--output-dir', default='./checkpoints/grpo')
    parser.add_argument('--updates', default='./model_updates')
    parser.add_argument('--server', default='http://localhost:59875')
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--gradient-accumulation', type=int, default=5, help='Prompts per update')
    parser.add_argument('--microbatch', type=int, default=1, help='Answers per backward pass')
    parser.add_argument('--update-every', type=int, default=1, choices=[1])
    parser.add_argument('--save-every', type=int, default=50)
    parser.add_argument('--learning-rate', type=float, default=1e-6)
    parser.add_argument('--beta', type=float, default=0.04)
    parser.add_argument('--clip', type=float, default=0.2)
    parser.add_argument('--local_rank', '--local-rank', type=int, default=0)
    args = parser.parse_args()
    validate_sampling(args)
    if min(args.steps, args.gradient_accumulation, args.microbatch, args.save_every) < 1:
        parser.error('Steps, batch sizes and intervals must be positive')
    if not (args.learning_rate > 0 and args.beta >= 0 and 0 < args.clip < 1):
        parser.error('Invalid learning rate, KL coefficient or clipping range')
    return args


def publish(model, directory, run_id, version, model_id):
    import torch
    from mobilevla.grpo import policy_update
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    snapshot = directory / 'latest_model.pt'
    temporary = directory / 'latest_model.pt.tmp'
    torch.save({'state_dict': policy_update(model), 'run_id': run_id, 'version': version}, temporary)
    os.replace(temporary, snapshot)
    manifest = directory / 'latest.json.tmp'
    manifest.write_text(json.dumps({'run_id': run_id, 'version': version, 'model_id': model_id}))
    os.replace(manifest, directory / 'latest.json')


def receive(args, run_id, version, model_id):
    import requests
    from mobilevla.grpo import loads
    while True:
        response = requests.get(args.server + '/get', params={'run_id': run_id, 'version': version}, timeout=120)
        response.raise_for_status()
        if response.status_code == 204:
            time.sleep(1)
            continue
        batch = loads(response.content)
        if (batch['run_id'], batch['policy_version'], batch['model_id']) != (run_id, version, model_id):
            raise ValueError('Received group from a different policy/run')
        return batch


def main():
    args = arguments()
    if int(os.getenv('WORLD_SIZE', '1')) != 1:
        raise ValueError('The GRPO trainer uses one rank')
    import torch
    from inference import NaVILAImageInference
    from gen_worker import make_samples, make_group, validate_sources
    from mobilevla.checkpoints import require_auxiliary_checkpoint
    from mobilevla.grpo import attach_policy, backward_group, score_group

    torch.cuda.set_device(args.local_rank)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    samples = make_samples(args) if args.dataset else None
    runner = NaVILAImageInference(args.model_path, device=f'cuda:{args.local_rank}',
                                  depth_scale=args.depth_scale, pointcloud_points=args.point_count)
    model = runner.model
    require_auxiliary_checkpoint(model)
    if samples is not None:
        validate_sources(model, args)
    policy = attach_policy(model)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=0.0)
    run_id, model_id = uuid.uuid4().hex, str(Path(args.model_path).resolve())
    for version in range(args.steps):
        if samples is None:
            publish(model, args.updates, run_id, version, model_id)
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(args.gradient_accumulation):
            if samples is not None:
                batch = make_group(runner, random.choice(samples), args, (run_id, version), model_id)
                with policy.disable_adapter():
                    batch['ref_logps'] = score_group(model, batch)
            else:
                batch = receive(args, run_id, version, model_id)
            if len(batch['completion_ids']) != args.group_size:
                raise ValueError('Trainer and worker group-size must agree')
            total += backward_group(model, batch, args.gradient_accumulation, args.beta, args.clip, args.microbatch)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        optimizer.step()
        completed = version + 1
        print(f'Optimizer step {completed}: loss={total:.6f}', flush=True)
        directory = Path(args.output_dir) / f'step_{completed}'
        if completed == args.steps:
            policy.merge_and_unload(safe_merge=True).save_pretrained(str(directory))
        elif completed % args.save_every == 0:
            policy.save_pretrained(str(directory), save_embedding_layers=False)
            import copy
            config = copy.deepcopy(model.config)
            config.grpo_adapter = True
            config.save_pretrained(str(directory))


if __name__ == '__main__':
    main()
