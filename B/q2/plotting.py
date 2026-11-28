"""Ten-heat physical curves and evidence, with no cosmetic removal of pulses."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .common import OUT,REPORT

plt.rcParams.update({"font.size":9,"axes.unicode_minus":False})
COLORS=("#237096","#bb592a","#658740")


def six_panels(p):
    folder=OUT/"figures"; folder.mkdir(parents=True,exist_ok=True)
    fine=np.linspace(p.time[0],p.time[-1],max(2,len(p.time)*5))
    fig,axes=plt.subplots(3,2,figsize=(13,9),sharex=True,constrained_layout=True)
    axes=axes.ravel()
    axes[0].plot(fine,p.signals[0](fine,1),color="#9ba8ad",lw=.6,label="dQ PCHIP (offline)")
    axes[0].plot(p.time,p.q_offline,color=COLORS[0],lw=1.1,label=f"{p.span_s:g}s centered increment")
    axes[0].set_ylabel("Oxygen-lance flow q (m³/s)")
    items=[(1,0,"Cumulative oxygen Q (m³)"),(2,1,"CO₂ flow g₂ (m³/s)"),(3,2,"CO flow g₁ (m³/s)")]
    for axis,k,label in items:
        axes[axis].plot(p.time,p.raw[:,k],".",ms=1.2,color="#9ba8ad",label="Raw observations")
        axes[axis].plot(fine,p.signals[k](fine),color=COLORS[min(k,2)],lw=1,label="Offline PCHIP")
        repair=p.repaired[:,k]
        axes[axis].plot(p.time[repair],p.clean[repair,k],"x",color="red",label=f"Repaired ({repair.sum()})")
        axes[axis].set_ylabel(label)
    for k,gas in enumerate(("CO₂","CO")):
        axes[k+4].plot(fine,p.signals[k+1].integral(fine),color=COLORS[k+1],label="Analytic integral; E(0)=0")
        axes[k+4].set_ylabel(f"Cumulative {gas} E (m³)")
    for ax in axes:
        ax.grid(alpha=.18); ax.legend(loc="best",fontsize=7); ax.set_xlabel("Relative record time (s)")
    note=" | ALL-ZERO GAS: source conflict; integrals are formal only" if np.all(p.raw[:,1:]==0) else " | offline reconstruction; no automatic repairs"
    fig.suptitle(f"Heat {p.heat_id} - six required curves{note}",fontsize=12)
    fig.savefig(folder/f"{p.heat_id}_curves.png",dpi=150)
    plt.close(fig)


def relationship(p):
    fig,axes=plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
    x=p.clean[:,0]-p.clean[0,0]
    for ax,y,label in zip(axes.ravel(),[p.clean[:,1],p.clean[:,2],p.emissions[:,0],p.emissions[:,1]],
                          ["CO₂ flow (m³/s)","CO flow (m³/s)","Cumulative CO₂ (m³)","Cumulative CO (m³)"]):
        points=ax.scatter(x,y,c=p.time,s=3,cmap="viridis",rasterized=True)
        ax.set_xlabel("Observed oxygen increment ΔQ (m³)");ax.set_ylabel(label);ax.grid(alpha=.15)
    fig.colorbar(points,ax=axes,label="Relative record time (s)",shrink=.8)
    fig.suptitle(f"Heat {p.heat_id} - same measurement time; descriptive, no causal claim")
    fig.savefig(OUT/f"figures/{p.heat_id}_relationships.png",dpi=150);plt.close(fig)


def overview(processed):
    fig,axes=plt.subplots(5,2,figsize=(13,13),constrained_layout=True)
    for ax,p in zip(axes.ravel(),processed):
        ax.plot(p.time,p.q_offline,color=COLORS[0],lw=.7,label=f"q ({p.span_s:g}s increment)")
        ax.set_ylabel("q (m³/s)",color=COLORS[0]);ax.set_xlabel("Record time (s)")
        twin=ax.twinx()
        for k,gas in enumerate(("CO₂","CO")):
            twin.plot(p.time,p.raw[:,k+1],color=COLORS[k+1],lw=.7,label=gas)
        twin.set_ylabel("Gas (m³/s)")
        ax.set_title(p.heat_id+(" - unverified all-zero gas" if np.all(p.raw[:,1:]==0) else ""))
        lines=ax.get_lines()+twin.get_lines()
        ax.legend(lines,[l.get_label() for l in lines],fontsize=6,loc="upper left")
    fig.suptitle("All ten heats - observed process signals (gas axes shown separately)")
    fig.savefig(OUT/"figures/all_heats_overview.png",dpi=140)
    fig.savefig(REPORT/"overview.png",dpi=140);plt.close(fig)


def delay_figures(processed,curves,cfg,window_rows,window_curves):
    fig,axes=plt.subplots(5,2,figsize=(12,12),sharex=True,sharey=True,constrained_layout=True)
    lag=np.arange(curves.shape[-1])*cfg["delay_step_s"]
    for ax,p,score in zip(axes.ravel(),processed,curves):
        for k,gas in enumerate(("CO₂","CO")):
            ax.plot(lag,score[k],color=COLORS[k+1],label=gas)
        ax.axhline(0,color="grey",lw=.5);ax.set_ylim(-1,1)
        ax.set_title(p.heat_id);ax.set_xlabel("Positive input-to-gas lag τ (s)");ax.set_ylabel("Detrended correlation")
        ax.legend(fontsize=7)
    fig.suptitle("Full-heat descriptive correlation - peaks are not transport-delay estimates")
    fig.savefig(OUT/"figures/full_heat_delay_scores.png",dpi=140)
    fig.savefig(REPORT/"delay_scores.png",dpi=140);plt.close(fig)
    # Deterministic highest absolute peak examples include failed candidates.
    examples=sorted([r for r in window_rows if r.get("peak_score") is not None],key=lambda r:r["peak_score"],reverse=True)[:6]
    fig,axes=plt.subplots(3,2,figsize=(12,9),constrained_layout=True)
    for ax,row in zip(axes.ravel(),examples):
        score=window_curves[row["curve_id"]]
        ax.plot(np.arange(len(score))*.5,score,color=COLORS[0]);ax.set_ylim(-1,1)
        ax.set_title(f"{row['heat_id']} {row['gas']} W={row['window_s']}s, start={row['start_s']:g}s\n{row['status']} (sign {row['sign']:+})",fontsize=9)
        ax.set_xlabel("Lag τ (s)");ax.set_ylabel("Detrended correlation");ax.grid(alpha=.2)
    fig.suptitle("Strongest local peaks - all candidates retained, including rejected ones")
    fig.savefig(OUT/"figures/local_delay_examples.png",dpi=140);plt.close(fig)


def flow_figures(processed):
    p=processed[1]
    fig,axes=plt.subplots(2,1,figsize=(12,6),constrained_layout=True)
    for q,label in ((p.q_raw,"0.5s raw backward increment"),(p.q_display,"PCHIP derivative"),
                    (p.q_offline,f"{p.span_s:g}s centered increment"),(p.q_causal,f"{p.span_s:g}s causal increment")):
        axes[0].plot(p.time,q,label=label,lw=.8)
        axes[1].plot(p.time,q,label=label,lw=1)
    axes[1].set_xlim(100,125)
    for ax in axes:
        ax.set_xlabel("Relative record time (s)");ax.set_ylabel("Oxygen-lance flow (m³/s)");ax.legend(fontsize=8);ax.grid(alpha=.15)
    fig.suptitle(f"Heat {p.heat_id} - repeated cumulative readings change the inferred flow")
    fig.savefig(OUT/"figures/flow_definition_sensitivity.png",dpi=150);plt.close(fig)


def cross_validation(rows):
    fig,axes=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
    for ax,gas in zip(axes,("CO2","CO")):
        valid=[r for r in rows if r["gas"]==gas and r["mode"]=="offline" and r["method"]=="unaligned" and r["status"]=="scored"]
        ids=[r["heat_id"] for r in valid];index=np.arange(len(ids))
        for method,delta,color in (("unaligned",-.18,COLORS[0]),("predictive_fixed",.18,COLORS[1])):
            data={r["heat_id"]:r for r in rows if r["gas"]==gas and r["mode"]=="offline" and r["method"]==method and r["status"]=="scored"}
            ax.bar(index+delta,[data[i]["mae_m3_s"] for i in ids],width=.35,label=method,color=color)
        ax.set_xticks(index,ids,rotation=50,ha="right");ax.set_ylabel("Held-out heat MAE (m³/s)");ax.set_title(gas);ax.legend(fontsize=8)
    fig.suptitle("Nested LOHO, identical raw gas targets - prediction lag is not physical-delay truth")
    fig.savefig(REPORT/"cross_validation.png",dpi=150);plt.close(fig)
