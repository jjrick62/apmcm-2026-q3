"""Figures use physical coordinates and explicit display sampling."""

from pathlib import Path
import gc

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

from .io import write_json
from .outliers import Quality
from .reconstruct import ContinuousSpectrum

plt.rcParams.update({"font.size": 9, "axes.unicode_minus": False})


def selected_frames(heat):
    x = heat.intensity
    integral = np.trapezoid(x, heat.wavelength_nm, axis=1)
    rows = sorted(set([0, len(x)//4, len(x)//2, 3*len(x)//4, len(x)-1,
                       int(np.argmax(integral)), int(np.argmax(np.abs(np.diff(integral))))]))
    columns = sorted(set([0, len(heat.wavelength_nm)//4, len(heat.wavelength_nm)//2,
                          3*len(heat.wavelength_nm)//4, len(heat.wavelength_nm)-1,
                          int(np.argmax(x.max(axis=0)))]))
    return rows, columns


def diagnostics(heat, folder, repaired=None, quality=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    x, time, wave = heat.intensity, heat.time_s, heat.wavelength_nm
    rows, columns = selected_frames(heat)
    write_json(folder/f"{heat.heat_id}_selections.json", {
        "row_indices": rows, "time_s": time[rows].tolist(),
        "column_indices": columns, "wavelength_nm": wave[columns].tolist()})
    panels = 1 if repaired is None else 3
    fig, axes = plt.subplots(panels, 1, figsize=(12, 3.4*panels), squeeze=False,
                              constrained_layout=True)
    datasets = [(x, "Raw intensity (full native grid)")]
    if repaired is not None:
        datasets += [(repaired, "Repaired intensity (full native grid)")]
        # Mutually prioritised colours are for display only; persisted flags can overlap.
        classes = np.zeros(x.shape, dtype=np.uint8)
        classes[(quality & int(Quality.DUPLICATE)) != 0] = 1
        classes[(quality & int(Quality.STRUCTURE)) != 0] = 2
        classes[(quality & (int(Quality.REPAIRED_TIME) | int(Quality.REPAIRED_WAVELENGTH))) != 0] = 3
        classes[(quality & int(Quality.CEILING)) != 0] = 4
        classes[(quality & int(Quality.UNRESOLVED)) != 0] = 5
        datasets += [(classes, "Quality: 0 observed / 1 duplicate / 2 suspect / 3 repaired / 4 ceiling / 5 unavailable")]
    for k, (values, title) in enumerate(datasets):
        ax = axes[k, 0]
        kwargs = {"vmin": 0, "vmax": 5, "cmap": "tab10"} if k == 2 else {
            "vmin": 0, "vmax": 65535, "cmap": "viridis"}
        m = ax.pcolormesh(wave, time, values, shading="nearest", rasterized=True, **kwargs)
        fig.colorbar(m, ax=ax, label="Class" if k == 2 else "Intensity (W/cm²)")
        ax.set(xlabel="Wavelength (nm)", ylabel="Relative time (s)",
               title=f"{heat.heat_id} | {title}")
    fig.savefig(folder/f"{heat.heat_id}_heatmap.png", dpi=130)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4), constrained_layout=True)
    integral = np.trapezoid(x, wave, axis=1)
    axes[0].plot(time, integral, label="Raw band integral")
    if repaired is not None:
        axes[0].plot(time, np.trapezoid(repaired, wave, axis=1), "--", label="Repaired")
    axes[0].set(xlabel="Time (s)", ylabel="Band integral (W nm/cm²)")
    axes[0].legend()
    for row in rows:
        axes[1].plot(wave, x[row], alpha=.65, lw=.7, label=f"{time[row]:g} s")
    axes[1].set(xlabel="Wavelength (nm)", ylabel="Intensity (W/cm²)")
    axes[1].legend(fontsize=6)
    for column in columns:
        axes[2].plot(time, x[:, column], alpha=.7, lw=.7, label=f"{wave[column]:g} nm")
    axes[2].set(xlabel="Time (s)", ylabel="Intensity (W/cm²)")
    axes[2].legend(fontsize=6)
    fig.suptitle(f"{heat.heat_id} | Native-coordinate diagnostic slices")
    fig.savefig(folder/f"{heat.heat_id}_slices.png", dpi=140)
    plt.close(fig)
    gc.collect()


def local_evidence(heat, repaired, quality, folder):
    masks = {
        "outlier": (quality & int(Quality.OUTLIER)) != 0,
        "ceiling": (quality & int(Quality.CEILING)) != 0,
        "structure": (quality & int(Quality.STRUCTURE)) != 0,
    }
    selection = []
    for kind, mask in masks.items():
        locations = np.argwhere(mask)
        if len(locations):
            # Largest residual is reproducible, but not a manually confirmed anomaly.
            if kind == "outlier":
                error = np.abs(heat.intensity[mask] - repaired[mask])
                index = np.nanargmax(error) if np.isfinite(error).any() else 0
            else:
                index = len(locations)//2
            i, j = locations[index]
            selection.append((kind, int(i), int(j)))
    profile = np.median(heat.intensity, axis=0)
    contrast = profile - .5*(np.roll(profile, 5)+np.roll(profile, -5))
    contrast[:5] = contrast[-5:] = -np.inf
    contrast[np.mean(heat.intensity == 65535, axis=0) > .01] = -np.inf
    peak_j = int(np.argmax(contrast))
    peak_i = int(np.argmin(np.abs(heat.intensity[:, peak_j]-profile[peak_j])))
    change_i = int(np.argmax(np.abs(np.diff(np.median(heat.intensity, axis=1)))))
    selection.extend([("persistent_peak_candidate", peak_i, peak_j),
                      ("process_change_candidate", change_i, peak_j)])
    fig, axes = plt.subplots(len(selection), 2, figsize=(12, 2.6*len(selection)),
                              squeeze=False, constrained_layout=True)
    for row, (kind, i, j) in enumerate(selection):
        a, b = max(0, i-12), min(len(heat.time_s), i+13)
        c, d = max(0, j-20), min(len(heat.wavelength_nm), j+21)
        for ax, coords, raw, clean, center, name in [
            (axes[row, 0], heat.time_s[a:b], heat.intensity[a:b, j], repaired[a:b, j],
             heat.time_s[i], "Time (s)"),
            (axes[row, 1], heat.wavelength_nm[c:d], heat.intensity[i, c:d], repaired[i, c:d],
             heat.wavelength_nm[j], "Wavelength (nm)")]:
            ax.plot(coords, raw, ".-", label="Raw", lw=.8)
            ax.plot(coords, clean, "x--", label="Repaired", lw=.8, ms=4)
            ax.axvline(center, color="grey", lw=.7)
            ax.set(xlabel=name, ylabel="Intensity (W/cm²)", title=kind)
            ax.legend(fontsize=7)
    fig.suptitle(f"{heat.heat_id} | Automatically selected evidence; human review pending")
    fig.savefig(Path(folder)/f"{heat.heat_id}_local_evidence.png", dpi=145)
    plt.close(fig)
    write_json(Path(folder)/f"{heat.heat_id}_local_evidence.json", [
        {"kind": kind, "row_index": i, "column_index": j,
         "excel_row": i+2, "excel_column": j+2} for kind, i, j in selection])


def surface_grid(heat, repaired, quality, config):
    nt, nw = config["plot_time_points"], config["plot_wavelength_points"]
    strongest_rows = np.argsort(np.nanmax(repaired, axis=1))[-12:]
    strongest_columns = np.argsort(np.nanmax(repaired, axis=0))[-32:]
    t = np.unique(np.r_[np.linspace(heat.time_s[0], heat.time_s[-1], nt),
                        heat.time_s[strongest_rows]])
    w = np.unique(np.r_[np.linspace(heat.wavelength_nm[0], heat.wavelength_nm[-1], nw),
                        heat.wavelength_nm[strongest_columns]])
    tt, ww = np.meshgrid(t, w, indexing="ij")
    model = ContinuousSpectrum(heat.time_s, heat.wavelength_nm, repaired, quality,
                               config.get("surface_method", "pchip" if config["method"] == "M2" else "linear"))
    values, q = model.evaluate(tt, ww)
    return tt, ww, values, q


def draw_surface(ax, tt, ww, values, title, small=False):
    # Explicit strides override plot_surface's implicit display downsampling.
    ax.plot_surface(tt, ww, values, rstride=1, cstride=1, cmap="viridis",
                    norm=Normalize(0, 65535), linewidth=0, antialiased=False, rasterized=True)
    ax.set(xlabel="Time (s)", ylabel="Wavelength (nm)", zlabel="Intensity (W/cm²)",
           zlim=(0, 65535), title=title)
    ax.view_init(elev=27, azim=-125)
    ax.tick_params(labelsize=6 if small else 8)


def surface(heat, repaired, quality, config, folder):
    grid = surface_grid(heat, repaired, quality, config)
    tt, ww, values, _ = grid
    fig = plt.figure(figsize=(10, 6.5), constrained_layout=True)
    ax = fig.add_subplot(111, projection="3d")
    draw_surface(ax, tt, ww, values, f"{heat.heat_id} | {config['method']} | Offline continuous reconstruction")
    fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 65535), cmap="viridis"),
                 ax=ax, shrink=.55, label="Intensity (W/cm²)")
    fig.text(.01, .01, "Native domain; ceiling values retained; unresolved areas remain gaps.", fontsize=8)
    fig.savefig(Path(folder)/f"{heat.heat_id}_surface.png", dpi=165)
    plt.close(fig)
    np.savez_compressed(Path(folder)/f"{heat.heat_id}_display_grid.npz",
                        time_s=tt[:, 0], wavelength_nm=ww[0], intensity=values,
                        quality=grid[3])
    return grid


def overview(grids, folder):
    fig = plt.figure(figsize=(24, 10), constrained_layout=True)
    for k, (heat_id, (tt, ww, values, _)) in enumerate(grids, 1):
        # The small overview uses an explicit coarse mesh; full figures accompany it.
        ax = fig.add_subplot(2, 5, k, projection="3d")
        draw_surface(ax, tt[::3, ::3], ww[::3, ::3], values[::3, ::3], heat_id, small=True)
    fig.suptitle("Ten heats | Offline continuous spectra | Common intensity scale 0–65535")
    fig.savefig(Path(folder)/"all_heats_overview.png", dpi=140)
    plt.close(fig)
