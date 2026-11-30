"""Publication figures from the archived roads and 350-step trace of the first run."""

import csv
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import patheffects as pe, pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LightSource, LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

from .budget_experiment import geographic_scenarios
from .network import Network, trace_mask
from .report import cells_xy, extent
from .resilience import RoadGraph


def plot_budget(experiment, output):
    protocol = json.loads((output/"protocol.json").read_text())
    budget, seed = protocol["budget_km"][0], protocol["first_seed"]
    s, prepared = experiment.base, experiment.prepared
    bounds = extent(prepared)
    ink, green, blue, red = "#19343a", "#09684e", "#24557e", "#ad3349"
    halo = [pe.withStroke(linewidth=2.3, foreground="white")]
    dem = prepared.arrays["dem_m"].copy()
    dem[~np.isfinite(dem)] = np.nanmedian(dem)
    shade = LightSource(azdeg=315, altdeg=40).hillshade(dem, vert_exag=2.6, dx=s.cell, dy=s.cell)
    lo, hi = np.percentile(shade, [2,98])
    relief = .87+.13*np.clip((shade-lo)/(hi-lo),0,1)
    stations = dict(zip([t["id"] for t in s.terminals], cells_xy(prepared, s.nodes)))
    offsets = {"B":(4,4),"M":(-10,-8),"V1":(-15,-9),"V2":(3,5),"C":(-9,5),"A":(4,-8)}
    def panel(ax, title, box, scale, labels=stations):
        ax.imshow(relief, extent=bounds, origin="upper", cmap="gray", vmin=0, vmax=1)
        ax.set(xlim=box[:2], ylim=box[2:], xticks=[], yticks=[], aspect="equal")
        for spine in ax.spines.values():
            spine.set(color="#a6b1ae",linewidth=.6)
        ax.set_title(title, loc="left", fontsize=10.5, color=ink, fontweight="semibold", pad=4)
        for name in labels:
            xy = stations[name]
            ax.scatter(*xy,s=21,marker="s" if name=="B" else "o",edgecolors=ink,
                       facecolors="white",linewidth=1,zorder=7)
            ax.annotate(name,xy,xytext=offsets.get(name,(3,3)),textcoords="offset points",
                        color=ink,fontsize=8,fontweight="bold",path_effects=halo,zorder=8)
        x, y = box[0]+.045*(box[1]-box[0]), box[2]+.054*(box[3]-box[2])
        ax.plot([x,x+scale],[y,y],color=ink,linewidth=1.5,path_effects=halo,zorder=9)
        ax.annotate(f"{scale} км",(x+scale/2,y),xytext=(0,3),textcoords="offset points",
                    fontsize=7,ha="center",color=ink,path_effects=halo,zorder=9)
    def lines(ax, edges, color, lw):
        ax.add_collection(LineCollection(cells_xy(prepared,edges),colors=color,linewidths=lw,zorder=3))
    def print_figure(fig,name):
        fig.savefig(output/(name+".png"),dpi=300,bbox_inches="tight",pad_inches=.04,facecolor="white")
        plt.close(fig)
    def box_around(points, ratio, margin):
        low, high = points.min(axis=0), points.max(axis=0)
        w = max(high[0]-low[0]+2*margin, (high[1]-low[1]+2*margin)*ratio)
        x,y = (low+high)/2
        return x-w/2,x+w/2,y-w/(2*ratio),y+w/(2*ratio)
    def trace(ax, field):
        mask = trace_mask(s,field,logarithmic=True)
        ax.imshow(np.ma.masked_where(~mask,np.log1p(field)),extent=bounds,origin="upper",
                  cmap=cmap,vmin=vmin,vmax=vmax,interpolation="nearest",zorder=2)
    cmap=LinearSegmentedColormap.from_list("trail",["#cce9d8","#67b493","#166c58"])
    with np.load(output/"example.npz") as example, np.load(output/"networks.npz") as archive:
        fields = [example[m+"_skeleton_trace"] for m in ("global","local")]
        intensities = np.concatenate([np.log1p(f[trace_mask(s,f,True)]) for f in fields])
        vmin,vmax = np.percentile(intensities,[0,99.5]) if intensities.size else (0,1)
        fig, axes = plt.subplots(1,2,figsize=(7.4,3.25))
        fig.subplots_adjust(wspace=.065,left=.01,right=.99)
        for ax,field,label in zip(axes,fields,("а   Старт по всей карте","б   Локальный старт и штраф")):
            panel(ax,label,bounds,40)
            trace(ax,field)
        print_figure(fig,"growth")

        keys = [f"physarum_{seed}_{budget:g}",f"astar__{budget:g}",f"mst__{budget:g}",f"kmb__{budget:g}"]
        if not all(key in archive for key in keys):
            return
        box = box_around(np.array(list(stations.values())),1.28,14)
        fig, axes=plt.subplots(2,2,figsize=(7.35,5.5))
        fig.subplots_adjust(left=.012,right=.99,top=.95,bottom=.015,wspace=.10,hspace=.19)
        same_trees=np.array_equal(archive[keys[2]],archive[keys[3]])
        names=("а   След и его осевые линии","б   Дороги по скелету","в   Дороги по сети A*",
               "г   Дороги по MST и KMB" if same_trees else "г   Дороги по MST")
        for i,(ax,name) in enumerate(zip(axes.flat,names)):
            panel(ax,name,box,25)
            if i==0:
                trace(ax,fields[1])
                lines(ax,example["local_skeleton"],"#4e7368",.42)
            else:
                lines(ax,archive[keys[i-1]],green if i==1 else blue,1.05)
        print_figure(fig,"networks")
        upper_budget = max(protocol["budget_km"])
        pair = [(f"physarum_{seed}_{upper_budget:g}", "а   По скелету", green),
                (f"terrain__{upper_budget:g}", "б   Только по рельефу", blue)]
        if all(key in archive for key, _, _ in pair):
            with (output/"area_centres.csv").open() as f:
                first = next(csv.DictReader(f))
            centres = np.array([[int(first[f"cell_{i}"]) for i in (1, 2, 3)]])
            side = protocol["square_side_cells"] * s.cell / 1000
            fig, axes = plt.subplots(1, 2, figsize=(7.35, 2.95))
            fig.subplots_adjust(left=.012, right=.99, top=.90, bottom=.015, wspace=.10)
            for ax, (key, title, color) in zip(axes, pair):
                edges = archive[key]
                network = Network(set(map(tuple, edges.tolist())), set(s.nodes))
                scenarios = geographic_scenarios(
                    RoadGraph(s, network), s.w, centres, (), (protocol["square_side_cells"] - 1) // 2)
                sample = next(distances for _, cuts, distances, *_ in scenarios if cuts == 3)
                panel(ax, f"{title} · {np.isfinite(sample).sum()} из {sample.size} пар", box, 25)
                lines(ax, edges, color, 1.05)
                for x, y in cells_xy(prepared, centres[0]):
                    ax.add_patch(Rectangle((x-side/2, y-side/2), side, side, zorder=5,
                                           edgecolor=red, facecolor="#d7626b50", linewidth=1.5))
            print_figure(fig, "shared_squares")
        if not protocol.get("example"):
            return
        before,after,closed=(example[k] for k in ("ca_before","ca_after","ca_closed"))
        box=box_around(cells_xy(prepared,np.concatenate((before,after,closed))),1.32,4)
        fig,axes=plt.subplots(1,2,figsize=(7.35,3.24))
        fig.subplots_adjust(left=.01,right=.99,bottom=.15,top=.92,wspace=.075)
        for ax,path,color,title in zip(axes,(before,after),(blue,green),("а   Исходный путь","б   Объезд")):
            panel(ax,title,box,5,("C","A"))
            lines(ax,archive[keys[0]],"#76898c",.85)
            ax.plot(*cells_xy(prepared,path).T,color=color,lw=2.3,zorder=5,path_effects=halo)
        axes[1].plot(*cells_xy(prepared,closed).T,color=red,lw=2,ls=(0,(2,1.6)),
                     zorder=6,path_effects=[pe.withStroke(linewidth=3,foreground="white")])
        handles=[Line2D([],[],color=c,ls=ls,lw=2.3,label=label) for c,ls,label in
                 [(blue,"-","До закрытия"),(green,"-","После закрытия"),(red,(0,(2,1.6)),"Закрытая дорога")]]
        fig.legend(handles=handles,loc="lower center",ncol=3,frameon=False,fontsize=9,
                   columnspacing=1.4,bbox_to_anchor=(.5,-.01))
        print_figure(fig,"detour")
