"""Integrated interactive H01 C3 spatial-density and neuron-network explorer.

Neuron coordinates are synapse-location centroid proxies, not soma positions.
Connection segments join those proxies; they are not reconstructed neurites.
"""
from __future__ import annotations
import argparse, csv, json, math
from pathlib import Path
from itertools import islice

def _rows(path: Path, limit: int):
    if limit < 0: raise ValueError("render limits must be non-negative")
    if not path.is_file(): return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(islice(csv.DictReader(handle), limit))

def _number(row, key):
    value = float(row[key])
    if not math.isfinite(value): raise ValueError(f"{key} must be finite")
    return value

def build_h01_integrated_visualization(density_dir, network_dir, output_html, *,
        max_density_cells=10000, max_neurons=25000, max_edges=7000, max_sample_points=0):
    limits = (max_density_cells, max_neurons, max_edges, max_sample_points)
    if any(v < 0 for v in limits): raise ValueError("render limits must be non-negative")
    density, network = Path(density_dir), Path(network_dir)
    bins_path, report_path = density/"spatial_density_bins.csv", density/"spatial_density_report.json"
    if not bins_path.is_file() or not report_path.is_file():
        raise FileNotFoundError("Density input requires spatial_density_bins.csv and spatial_density_report.json")
    density_report = json.loads(report_path.read_text(encoding="utf-8"))
    grid = density_report.get("grid", {})
    dims, lo, hi = grid.get("bins"), grid.get("coordinate_min"), grid.get("coordinate_max")
    if not (isinstance(dims,list) and len(dims)==3 and isinstance(lo,list) and len(lo)==3 and isinstance(hi,list) and len(hi)==3):
        raise ValueError("Density report must include 3D grid bins and coordinate bounds")
    bx, by, bz, counts = [], [], [], []
    for row in _rows(bins_path, max_density_cells):
        ix, iy, iz = (int(row[k]) for k in ("bin_x","bin_y","bin_z"))
        if not (0 <= ix < dims[0] and 0 <= iy < dims[1] and 0 <= iz < dims[2]):
            raise ValueError("Density bin outside declared grid")
        count = int(row["synapse_count"])
        if count < 0: raise ValueError("Synapse counts must be non-negative")
        c = [float(lo[a]) if hi[a] == lo[a] else float(lo[a])+(idx+.5)*(float(hi[a])-float(lo[a]))/int(dims[a]) for a,idx in enumerate((ix,iy,iz))]
        bx.append(c[0]); by.append(c[1]); bz.append(c[2]); counts.append(count)
    neurons = _rows(network/"neuron_spatial_centroids.csv", max_neurons)
    nx,ny,nz,nids=[],[],[],[]
    for r in neurons:
        nx.append(_number(r,"centroid_x")); ny.append(_number(r,"centroid_y")); nz.append(_number(r,"centroid_z")); nids.append(r["neuron_id"])
    edges = _rows(network/"neuron_spatial_connections.csv", max_edges)
    ex,ey,ez=[],[],[]
    for r in edges:
        a=tuple(_number(r,"pre_centroid_"+k) for k in "xyz")
        b=tuple(_number(r,"post_centroid_"+k) for k in "xyz")
        ex.extend([a[0],b[0],None]); ey.extend([a[1],b[1],None]); ez.extend([a[2],b[2],None])
    samples=_rows(density/"spatial_point_sample.csv",max_sample_points)
    sx,sy,sz=[],[],[]
    for r in samples:
        try: sx.append(_number(r,"x")); sy.append(_number(r,"y")); sz.append(_number(r,"z"))
        except (KeyError,ValueError): continue
    try:
        import plotly.graph_objects as go
    except ImportError as exc: raise RuntimeError("Plotly is required; install it with: pip install plotly") from exc
    fig=go.Figure()
    if bx: fig.add_trace(go.Scatter3d(x=bx,y=by,z=bz,mode="markers",
        marker={"size":[max(3,min(16,2+math.sqrt(c))) for c in counts],"color":counts,"colorscale":"Viridis","opacity":.72,"showscale":True,"colorbar":{"title":"Synapses / cell"}},
        customdata=counts,name="Spatial density cells",hovertemplate="Grid cell center<br>Synapses: %{customdata}<extra></extra>"))
    if nx: fig.add_trace(go.Scatter3d(x=nx,y=ny,z=nz,mode="markers",marker={"size":2.2,"color":"#ff8c42","opacity":.65},
        text=nids,name="Neuron centroid proxies",hovertemplate="Neuron ID: %{text}<extra></extra>"))
    if ex: fig.add_trace(go.Scatter3d(x=ex,y=ey,z=ez,mode="lines",line={"color":"#55a7ff","width":2},name="Directed pre→post proxy segments",hoverinfo="skip"))
    if sx: fig.add_trace(go.Scatter3d(x=sx,y=sy,z=sz,mode="markers",marker={"size":1.5,"color":"#e85d9e","opacity":.25},name="Sampled synapse locations"))
    fig.update_layout(title="H01 C3 — Integrated spatial density & neuron network<br><sup>Toggle layers in the legend; coordinates remain in source units</sup>",
        template="plotly_dark",height=900,scene={"xaxis_title":"X (source units)","yaxis_title":"Y (source units)","zaxis_title":"Z (source units)","aspectmode":"data"},
        legend={"orientation":"h","y":-.08},annotations=[{"text":"Neuron points are synapse-location centroid proxies, not soma positions. Lines connect proxies, not anatomical paths. Grid cells are geometric bins.",
        "xref":"paper","yref":"paper","x":0,"y":-.14,"showarrow":False,"align":"left"}],margin={"l":10,"r":10,"t":90,"b":100})
    dest=Path(output_html); dest.parent.mkdir(parents=True,exist_ok=True)
    fig.write_html(str(dest),include_plotlyjs=True,full_html=True)
    report={"schema_version":"1.0","dataset_id":"h01-c3-human-cortex","output_html":str(dest),
      "rendered":{"density_cells":len(bx),"neuron_centroid_proxies":len(nx),"directed_connection_segments":len(edges),"sampled_synapse_points":len(sx)},
      "limits":{"density_cells":max_density_cells,"neurons":max_neurons,"edges":max_edges,"sample_points":max_sample_points},
      "coordinate_units":"H01 source units; no conversion or atlas registration",
      "limitations":["H01 C3 is an approximately 1 mm3 tissue sample, not a whole-brain connectome.",
      "Neuron coordinates are means of observed synapse locations, not soma positions or morphology centroids.",
      "One synapse location is reused for each known endpoint; separate pre/post compartment positions are unavailable.",
      "Connection lines join centroid proxies and are not reconstructed axons, dendrites, or functional activity.",
      "Density cells are geometric bins, not anatomical regions.","Source synapse type is not interpreted as excitatory/inhibitory polarity."]}
    dest.with_name("integrated_report.json").write_text(json.dumps(report,indent=2,sort_keys=True),encoding="utf-8")
    return report

def main(argv=None):
    p=argparse.ArgumentParser(description="Build the integrated H01 C3 3D spatial explorer")
    p.add_argument("--density-input",required=True); p.add_argument("--network-input",required=True); p.add_argument("--output",required=True)
    p.add_argument("--max-density-cells",type=int,default=10000); p.add_argument("--max-neurons",type=int,default=25000)
    p.add_argument("--max-edges",type=int,default=7000); p.add_argument("--max-sample-points",type=int,default=0)
    a=p.parse_args(argv)
    print(json.dumps(build_h01_integrated_visualization(a.density_input,a.network_input,a.output,max_density_cells=a.max_density_cells,max_neurons=a.max_neurons,max_edges=a.max_edges,max_sample_points=a.max_sample_points),indent=2))
    return 0
if __name__=="__main__": raise SystemExit(main())
