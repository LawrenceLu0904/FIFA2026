#!/usr/bin/env python3
"""Command-line entry point for the FIFA World Cup 2026 prediction model.

Usage
-----
    python main.py all                 # download -> train -> evaluate -> predict
    python main.py download            # fetch the raw historical data
    python main.py train               # build Elo + train the goal model
    python main.py evaluate            # back-test vs the Elo baseline
    python main.py predict --sims 50000

Run ``python main.py <command> -h`` for per-command options.
"""

from __future__ import annotations

import argparse
import os

from fifa2026 import config, data, elo, features, evaluate
from fifa2026 import model as model_mod
from fifa2026 import tournament, simulate, report


def cmd_download(args):
    print("[1/?] Downloading historical data")
    data.download(force=args.force)
    df = data.load_results(pre_tournament_only=True)
    data.coverage_report(df)


def cmd_train(args):
    print("[train] Loading pre-tournament results")
    df = data.load_results(pre_tournament_only=True)
    data.coverage_report(df)

    print("[train] Computing Elo ratings over full history")
    df_elo, ratings = elo.compute(df)

    print("[train] Building feature frame")
    frame, final_form = features.build_training_frame(df_elo)
    frame = frame[frame["date"].dt.year >= config.TRAIN_FROM_YEAR]
    print(f"[train] training rows: {len(frame):,} "
          f"(from {config.TRAIN_FROM_YEAR})")

    print("[train] Fitting gradient-boosted Poisson goal model")
    gm = model_mod.GoalModel().fit(frame)
    gm.final_form = final_form
    gm.final_elo = ratings
    gm.save()
    print(f"[train] saved model -> {os.path.relpath(config.MODEL_PATH, config.ROOT_DIR)}")


def cmd_evaluate(args):
    evaluate.backtest(cutoff=args.cutoff)


def cmd_predict(args):
    if not os.path.exists(config.MODEL_PATH):
        print("[predict] no trained model found; training first")
        cmd_train(args)

    print("[predict] Loading model and seeding 2026 strengths")
    gm = model_mod.GoalModel.load()
    teams = tournament.Teams(config.all_teams())
    elo_arr = tournament.effective_elo(gm.final_elo, teams)

    print("[predict] Pre-computing 48x48 expected-goals matrix")
    lam = tournament.build_lambda_matrix(gm, elo_arr, teams)

    print(f"[predict] Simulating {args.sims:,} tournaments")
    table = simulate.simulate(lam, elo_arr, teams, n_sims=args.sims)

    out_csv = os.path.join(config.OUTPUTS_DIR, "predictions.csv")
    table.to_csv(out_csv, index=False)
    report.print_summary(table)
    print(f"\n[predict] full table -> {os.path.relpath(out_csv, config.ROOT_DIR)}")

    if not args.no_plot:
        try:
            png = report.plot_top(table)
            if png:
                print(f"[predict] chart -> {os.path.relpath(png, config.ROOT_DIR)}")
        except Exception as exc:  # plotting is optional
            print(f"[predict] (plot skipped: {exc})")


def cmd_all(args):
    cmd_download(args)
    cmd_train(args)
    cmd_evaluate(args)
    cmd_predict(args)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    pd_ = sub.add_parser("download", help="fetch raw historical data")
    pd_.add_argument("--force", action="store_true", help="re-download even if cached")
    pd_.set_defaults(func=cmd_download)

    pt = sub.add_parser("train", help="build Elo + train the goal model")
    pt.add_argument("--force", action="store_true")
    pt.set_defaults(func=cmd_train)

    pe = sub.add_parser("evaluate", help="back-test against the Elo baseline")
    pe.add_argument("--cutoff", default="2022-01-01",
                    help="train/test split date (default 2022-01-01)")
    pe.set_defaults(func=cmd_evaluate)

    pp = sub.add_parser("predict", help="simulate the 2026 tournament")
    pp.add_argument("--sims", type=int, default=config.DEFAULT_N_SIMS)
    pp.add_argument("--force", action="store_true")
    pp.add_argument("--no-plot", action="store_true")
    pp.set_defaults(func=cmd_predict)

    pa = sub.add_parser("all", help="download + train + evaluate + predict")
    pa.add_argument("--force", action="store_true")
    pa.add_argument("--cutoff", default="2022-01-01")
    pa.add_argument("--sims", type=int, default=config.DEFAULT_N_SIMS)
    pa.add_argument("--no-plot", action="store_true")
    pa.set_defaults(func=cmd_all)

    return p


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
