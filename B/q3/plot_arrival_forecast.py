"""Draw ten-held-out-heat overlays for the selected Q3 arrival model."""

import argparse
import json
from pathlib import Path

from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from B.q3.arrival_forecast import FULL_OUT, MODELS, common_target_grid, point_metrics
from B.q3.evaluate import csv_rows, plt


MODEL = "affine_spread"
MEASURED_COLOR = "#1d4665"
PREDICTED_COLOR = "#c65332"


def read_curves(source, seed):
    heats = sorted(json.loads((source / "run.json").read_text(encoding="utf-8"))["parameters"])
    if len(heats) != 10:
        raise ValueError("Expected the ten official heats")
    expected = {(r["heat"], r["gas"]): r for r in csv_rows(source / "per_heat.csv")
                if r["seed"] == str(seed) and r["model"] == MODEL and r["protocol"] == "aligned_target"}
    curves = {}
    for heat in heats:
        joined = {name: {} for name in MODELS}
        for row in csv_rows(source / f"seed{seed}" / "folds" / heat / "predictions.csv"):
            if float(row["last_input_s"]) > float(row["issue_s"]) or float(row["issue_s"]) > float(row["target_s"]):
                raise ValueError(f"Causal input or output order failed in {heat}")
            matched = joined[row["model"]]
            target = float(row["target_s"])
            if target not in matched or float(row["issue_s"]) > float(matched[target]["issue_s"]):
                matched[target] = row
        measured = [joined["current"][t] for t in sorted(joined["current"])]
        predicted = common_target_grid(joined)[MODEL]
        for gas in ("CO", "CO2"):
            metrics = point_metrics(predicted, gas)
            reference = expected[heat, gas]
            if metrics["n"] != int(reference["n"]) or not np.isclose(metrics["wape_pct"], float(reference["wape_pct"])):
                raise ValueError(f"Plot data differ from the published scoring rows for {heat}/{gas}")
        curves[heat] = (measured, predicted)
    return curves


def plot_points(rows, field):
    times = np.array([float(r["target_s"]) for r in rows])
    values = np.array([float(r[field]) for r in rows])
    gaps = np.flatnonzero(np.diff(times) > .500001) + 1
    return np.insert(times, gaps, np.nan), np.insert(values, gaps, np.nan)


def draw(curves, gas, label, seed, output):
    upper = max(max(float(row[gas]) for row in actual) for actual, _ in curves.values())
    upper = max(upper, max(max(float(row[f"{gas}_pred"]) for row in guess) for _, guess in curves.values()))
    fig, axes = plt.subplots(5, 2, figsize=(13.2, 13.4), sharey=True)
    fig.subplots_adjust(left=.076, right=.976, top=.894, bottom=.073, wspace=.14, hspace=.48)
    fig.text(.075, .966, f"十炉留一验证｜{label} 预测与实测", fontsize=24, weight="bold", color="#142637")
    fig.text(.075, .938, f"仿射变时滞＋10 秒展开＋双组全谱 · 种子 {seed}", fontsize=12, color="#43596c")
    handles = [Line2D([0], [0], color=MEASURED_COLOR, lw=2, label="实测"),
               Line2D([0], [0], color=PREDICTED_COLOR, lw=2, ls="--", label="预测")]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.982, .943), ncol=2, frameon=False, fontsize=12)
    for ax, (heat, (actual, forecast)) in zip(axes.flat, curves.items(), strict=True):
        ax.plot(*plot_points(actual, gas), color=MEASURED_COLOR, lw=1.65, solid_capstyle="round")
        ax.plot(*plot_points(forecast, f"{gas}_pred"), color=PREDICTED_COLOR, lw=1.65, ls="--", dash_capstyle="round")
        ax.set_title(heat, loc="left", fontsize=12, weight="bold", pad=6)
        ax.set(xlim=(0, float(actual[-1]["target_s"]) + 5), ylim=(0, upper * 1.05))
        ax.xaxis.set_major_locator(MaxNLocator(8, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis="y", lw=.65, color="#e2e9ef")
        ax.tick_params(labelsize=9, length=3, colors="#42576b")
        for edge in ("top", "right"):
            ax.spines[edge].set_visible(False)
        for edge in ("left", "bottom"):
            ax.spines[edge].set_color("#9cafbd")
    fig.supylabel(f"{label} 体积流量（m³/s）", x=.023, fontsize=13)
    fig.supxlabel("烟气目标时刻（秒）", y=.043, fontsize=13)
    fig.text(.075, .014, "预测线覆盖共同评分时刻。", fontsize=9, color="#526578")
    fig.savefig(output, dpi=190, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=FULL_OUT)
    parser.add_argument("--seed", type=int, choices=(17, 41), default=17)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--font", type=Path, default=Path("C:/Windows/Fonts/msyh.ttc"))
    args = parser.parse_args()
    if args.font.is_file():
        font_manager.fontManager.addfont(args.font)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=args.font).get_name()
    else:
        plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Microsoft YaHei", "DejaVu Sans"]
    curves = read_curves(args.source, args.seed)
    out = args.out or args.source / "figures" / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    for gas, label in (("CO", "CO"), ("CO2", "CO$_2$")):
        destination = out / f"{gas.lower()}_predicted_vs_measured.png"
        draw(curves, gas, label, args.seed, destination)
        print(destination.name)
    print(f"Verified {len(curves)} heats and {sum(len(guess) for _, guess in curves.values())} common target points")


if __name__ == "__main__":
    main()
