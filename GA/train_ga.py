#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher

def make_bounds():
    import numpy as np

    lb, ub = [], []

    # A1_base -> hip/base
    lb += [0.10]
    ub += [0.35]

    # A2_base -> knee/shoulder (más protagonista)
    lb += [0.30]
    ub += [1.00]

    # A3_base -> ankle/elbow (más pequeño)
    lb += [0.03]
    ub += [0.20]

    # offsets
    lb += [-0.16, -0.42, -1.60, -0.05]   # hip0, knee0, ankle0, hip_spread
    ub += [ 0.04, 0.16, -1.18,  0.05]

    # frecuencia
    lb += [4.0, 4.8]   # omega_min, omega_max
    ub += [5.2, 7.0]

    # gains
    lb += [0.0, 0.0, 0.0, 0.0]   # k_stride, k_turn, k_lift, phi_skew_max
    ub += [0.20, 0.10, 0.35, 0.08]

    return np.array(lb, np.float64), np.array(ub, np.float64)


def vec_to_dict(x):
    import numpy as np

    return {
        "alpha": 30.0,
        "mu": 1.0,
        "delta": 0.5,
        "theta": float(np.pi),
        "A1_base": float(x[0]),
        "A2_base": float(x[1]),
        "A3_base": float(x[2]),
        "hip0": float(x[3]),
        "knee0": float(x[4]),
        "ankle0": float(x[5]),
        "hip_spread": float(x[6]),
        "omega_min": float(x[7]),
        "omega_max": float(x[8]),
        "k_stride": float(x[9]),
        "k_turn": float(x[10]),
        "k_lift": float(x[11]),
        "phi_skew_max": float(x[12]),
    }


def build_population_tensor(solutions, episodes: int, device: str):
    import numpy as np
    import torch

    pop = []
    for x in solutions:
        x = np.asarray(x, dtype=np.float32)
        for _ in range(episodes):
            pop.append(x)
    arr = np.stack(pop, axis=0)
    return torch.tensor(arr, dtype=torch.float32, device=device)


def aggregate_scores(result: dict, popsize: int, episodes: int):
    score = result["score"].numpy().reshape(popsize, episodes)
    return score.mean(axis=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gens", type=int, default=40)
    parser.add_argument("--popsize", type=int, default=16)
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--sigma0", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outdir", type=str, default="./ga_results_isaaclab")

    parser.add_argument("--g", type=float, default=0.5)
    parser.add_argument("--tau", type=float, default=0.0)
    parser.add_argument("--lift", type=float, default=0.25)
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print con los debugueos adicionales. Útil para entender el flujo de la evaluación en el entorno.",
    )
    # args estándar de Isaac Lab / Isaac Sim
    AppLauncher.add_app_launcher_args(parser)

    args = parser.parse_args()

    # Lanzar app ANTES de importar isaaclab.sim / envs / pxr dependientes
    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    import numpy as np
    import torch
    import cma

    from hexapod_ga_env_cfg import HexapodGAEnvCfg
    from hexapod_ga_env import HexapodGAEnv

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    lb, ub = make_bounds()
    x0 = (lb + ub) / 2.0
    rng = ub - lb
    sigma0 = float(args.sigma0 * np.mean(rng))
    scale = rng / max(np.mean(rng), 1e-9)

    num_envs = args.popsize * args.episodes

    cfg = HexapodGAEnvCfg()
    cfg.scene.num_envs = num_envs
    cfg.scene.env_spacing = 3.0

    env = HexapodGAEnv(cfg, render_mode=None)

    opts = {
        "bounds": [lb.tolist(), ub.tolist()],
        "popsize": int(args.popsize),
        "seed": int(args.seed),
        "verb_disp": 1,
        "CMA_elitist": True,
        "CMA_stds": scale.tolist(),
        "tolfunhist": 1e-12,
        "tolx": 1e-8,
    }
    es = cma.CMAEvolutionStrategy(x0.tolist(), sigma0, opts)

    log_csv = outdir / "log.csv"
    if not log_csv.exists():
        log_csv.write_text("gen,ind,fitness,score_mean\n", encoding="utf-8")

    best_global_x = None
    best_global_fit = float("+inf")

    try:
        for gen in range(args.gens):
            solutions = es.ask()
            solutions = [np.clip(np.asarray(x, np.float64), lb, ub) for x in solutions]

            try:
                print(f"[DEBUG] Gen {gen}: solutions listas") if args.debug else None
                print(f"[DEBUG] len(solutions) = {len(solutions)}") if args.debug else None
                print(f"[DEBUG] primer solution shape = {np.asarray(solutions[0]).shape}")  if args.debug else None
                print(f"[DEBUG] env.device = {env.device}") if args.debug else None

                genomes_t = build_population_tensor(solutions, args.episodes, env.device)

                print(f"[DEBUG] Gen {gen}: genomes_t creado") if args.debug else None
                print(f"[DEBUG] genomes_t.shape = {tuple(genomes_t.shape)}")if args.debug else None
                print(f"[DEBUG] genomes_t.device = {genomes_t.device}")if args.debug else None

                print(f"[DEBUG] Gen {gen}: antes de evaluate_genomes")if args.debug else None
                result = env.evaluate_genomes(
                    genomes=genomes_t,
                    g=args.g,
                    tau=args.tau,
                    lift=args.lift,
                    steps=args.steps,
                    debug=args.debug,
                )
                print(f"[DEBUG] Gen {gen}: despues de evaluate_genomes")if args.debug else None

            except Exception:
                import traceback
                print("[ERROR] Fallo en bloque de generacion")
                traceback.print_exc()
                raise

            scores_mean = aggregate_scores(result, args.popsize, args.episodes)
            fitnesses = -scores_mean

            for i, fit in enumerate(fitnesses):
                with open(log_csv, "a", encoding="utf-8") as f:
                    f.write(f"{gen},{i},{fit:.6f},{scores_mean[i]:.6f}\n")

            es.tell([x.tolist() for x in solutions], fitnesses.tolist())

            idx = int(np.argmin(fitnesses))
            gen_best_fit = float(fitnesses[idx])
            gen_best_x = np.asarray(solutions[idx], dtype=np.float64)

            (outdir / f"gen_{gen:03d}.json").write_text(
                json.dumps(vec_to_dict(gen_best_x), indent=2),
                encoding="utf-8",
            )

            if gen_best_fit < best_global_fit:
                best_global_fit = gen_best_fit
                best_global_x = gen_best_x.copy()
                (outdir / "best_genome.json").write_text(
                    json.dumps(vec_to_dict(best_global_x), indent=2),
                    encoding="utf-8",
                )

            print(
                f"[Gen {gen+1:03d}/{args.gens:03d}] "
                f"best_fit={gen_best_fit:.6f} "
                f"global_fit={best_global_fit:.6f}"
            )

    finally:
        env.close()
        simulation_app.close()

    if best_global_x is not None:
        print(f"\nBest genome guardado en: {outdir / 'best_genome.json'}")
    else:
        print("\nNo se encontró best genome.")


if __name__ == "__main__":
    main()