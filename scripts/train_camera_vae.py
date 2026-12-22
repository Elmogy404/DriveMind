"""Collect MetaDrive camera frames and train the v5 front-camera VAE."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from environments.rl_v5_env import RLV5Env
from metadrive.policy.idm_policy import IDMPolicy
from vision.vae import VAE, save_vae, vae_loss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=10_000)
    parser.add_argument("--episodes", type=int, default=80)
    parser.add_argument("--max-steps-per-episode", type=int, default=300)
    parser.add_argument("--start-seed", type=int, default=4101)
    parser.add_argument("--num-scenarios", type=int, default=10_000)
    parser.add_argument("--map-region-size", type=int, default=1024)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--beta", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("checkpoints/vae_metadrive/vae.pt"),
    )
    return parser.parse_args()


def collect_frames(args: argparse.Namespace) -> np.ndarray:
    rng = np.random.default_rng(args.seed)
    IDMPolicy.NORMAL_SPEED = 25
    env = RLV5Env(
        {
            "num_scenarios": args.num_scenarios,
            "start_seed": args.start_seed,
            "map_region_size": args.map_region_size,
            "horizon": args.max_steps_per_episode,
            "agent_policy": IDMPolicy,
        },
        reward_version="v3",
    )
    frames: list[np.ndarray] = []
    started = time.time()
    try:
        for episode in range(args.episodes):
            if len(frames) >= args.frames:
                break
            scenario_index = int(rng.integers(0, args.num_scenarios))
            obs, _info = env.reset(
                seed=args.start_seed + scenario_index,
                options={"scenario_index": scenario_index},
            )
            for _ in range(args.max_steps_per_episode):
                frames.append(obs["image"][:, :, :, 0].copy())
                if len(frames) >= args.frames:
                    break
                obs, _r, terminated, truncated, _info = env.step(
                    np.zeros(2, dtype=np.float32)
                )
                if terminated or truncated:
                    break
            if (episode + 1) % 10 == 0 or len(frames) >= args.frames:
                print(
                    f"collected {len(frames)}/{args.frames} frames "
                    f"({episode + 1} episodes, {time.time() - started:.1f}s)",
                    flush=True,
                )
    finally:
        env.close()
    return np.asarray(frames[: args.frames], dtype=np.uint8)


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = (
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    print(f"VAE device: {device}", flush=True)
    frames = collect_frames(args)
    print(f"Collected frame tensor: {frames.shape} {frames.dtype}", flush=True)

    data = torch.from_numpy(frames).float().div_(255.0).permute(0, 3, 1, 2)
    dataset = TensorDataset(data)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device == "cuda"),
    )
    model = VAE(latent_dim=args.latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    started = time.time()
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for (batch,) in loader:
            batch = batch.to(device, non_blocking=(device == "cuda"))
            recon, mu, logvar = model(batch)
            loss, recon_loss, kl = vae_loss(
                recon, batch, mu, logvar, beta=args.beta
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append((float(loss.item()), float(recon_loss.item()), float(kl.item())))
        avg = tuple(float(np.mean([x[i] for x in losses])) for i in range(3))
        history.append(avg)
        print(
            f"epoch {epoch}/{args.epochs} loss={avg[0]:.3f} "
            f"recon={avg[1]:.3f} kl={avg[2]:.3f}",
            flush=True,
        )

    model.eval()
    path = save_vae(
        args.output,
        model,
        metadata={
            "frames": int(len(frames)),
            "epochs": int(args.epochs),
            "beta": float(args.beta),
            "device": device,
            "history": history,
            "wall_time_s": time.time() - started,
        },
    )
    print(f"Saved VAE to {path}", flush=True)


if __name__ == "__main__":
    main()
