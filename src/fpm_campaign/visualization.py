from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from .util import load_json


def payloads(aggregate_paths: list[Path]) -> list[dict[str, Any]]:
    output = []
    for path in aggregate_paths:
        aggregate = load_json(path)
        for phase in ("prefill", "decode"):
            points = []
            for result in aggregate.get("results") or []:
                point = result["point"]
                if point["point_type"] != phase:
                    continue
                length = (
                    point["suffix_length"]
                    if phase == "prefill"
                    else point["prefix_length"]
                )
                points.append(
                    {
                        "b": int(point["local_batch_size"]),
                        "l": int(length),
                        "z": 1000.0 * float(result["topology_stats"]["median_seconds"]),
                    }
                )
            if points:
                output.append(
                    {
                        "id": f"chart-{len(output)}",
                        "title": f"{aggregate['candidate_id']} · {aggregate['stage']} · {phase}",
                        "phase": phase,
                        "length_label": "S (fresh tokens)"
                        if phase == "prefill"
                        else "P (past KV tokens)",
                        "points": points,
                    }
                )
    return output


def render(payload: list[dict[str, Any]]) -> str:
    if not payload:
        return "<p>No formal latency surface is available yet.</p>"
    cards = "".join(
        f'<section class="chart-card"><h3>{html.escape(item["title"])}</h3><canvas id="{item["id"]}" width="900" height="520"></canvas><p>Raw linear axes: B, {html.escape(item["length_label"])}, latency (ms). Drag to rotate; move over a point for exact values.</p></section>'
        for item in payload
    )
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    script = r"""
<script>
const FPM_CHARTS = __DATA__;
function mountChart(spec) {
  const canvas = document.getElementById(spec.id), ctx = canvas.getContext('2d');
  let yaw = -0.65, pitch = 0.55, drag = false, lastX = 0, lastY = 0, hover = null;
  const xs=spec.points.map(p=>p.b), ys=spec.points.map(p=>p.l), zs=spec.points.map(p=>p.z);
  const bounds={xmin:Math.min(...xs),xmax:Math.max(...xs),ymin:Math.min(...ys),ymax:Math.max(...ys),zmin:Math.min(...zs),zmax:Math.max(...zs)};
  const norm=(v,a,b)=>b===a?0.5:(v-a)/(b-a);
  function project(p){
    const x=norm(p.b,bounds.xmin,bounds.xmax)-.5, y=norm(p.l,bounds.ymin,bounds.ymax)-.5, z=norm(p.z,bounds.zmin,bounds.zmax);
    const xr=x*Math.cos(yaw)-y*Math.sin(yaw), yr=x*Math.sin(yaw)+y*Math.cos(yaw);
    return {x:canvas.width*.5+xr*620, y:canvas.height*.78+(yr*Math.cos(pitch)-z*Math.sin(pitch))*330, depth:yr*Math.sin(pitch)+z*Math.cos(pitch), p};
  }
  function line(a,b,color='#b7c3d0'){ctx.strokeStyle=color;ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.stroke();}
  function draw(){
    ctx.clearRect(0,0,canvas.width,canvas.height);ctx.fillStyle='#fbfcfe';ctx.fillRect(0,0,canvas.width,canvas.height);
    const origin=project({b:bounds.xmin,l:bounds.ymin,z:bounds.zmin}), bx=project({b:bounds.xmax,l:bounds.ymin,z:bounds.zmin}), ly=project({b:bounds.xmin,l:bounds.ymax,z:bounds.zmin}), lz=project({b:bounds.xmin,l:bounds.ymin,z:bounds.zmax});
    line(origin,bx,'#52606d');line(origin,ly,'#52606d');line(origin,lz,'#52606d');
    const projected=spec.points.map(project);
    const byB=new Map(); for(const q of projected){const k=q.p.b; if(!byB.has(k))byB.set(k,[]);byB.get(k).push(q)}
    for(const values of byB.values()){values.sort((a,b)=>a.p.l-b.p.l);for(let i=1;i<values.length;i++)line(values[i-1],values[i],'#c9d6e2')}
    projected.sort((a,b)=>a.depth-b.depth);
    for(const q of projected){const t=norm(q.p.z,bounds.zmin,bounds.zmax);ctx.fillStyle=`hsl(${215-185*t} 78% 48%)`;ctx.beginPath();ctx.arc(q.x,q.y,hover===q.p?7:4.5,0,Math.PI*2);ctx.fill()}
    ctx.fillStyle='#243447';ctx.font='13px system-ui';ctx.fillText(`B: ${bounds.xmin} → ${bounds.xmax}`,bx.x-90,bx.y+24);ctx.fillText(`${spec.length_label}: ${bounds.ymin} → ${bounds.ymax}`,ly.x-80,ly.y+24);ctx.fillText(`latency: ${bounds.zmin.toFixed(3)} → ${bounds.zmax.toFixed(3)} ms`,lz.x+8,lz.y);
    if(hover){ctx.fillStyle='rgba(20,30,40,.9)';ctx.fillRect(18,18,255,58);ctx.fillStyle='white';ctx.fillText(`B=${hover.b}, L=${hover.l}`,30,42);ctx.fillText(`latency=${hover.z.toFixed(4)} ms`,30,64)}
    canvas._projected=projected;
  }
  canvas.addEventListener('mousedown',e=>{drag=true;lastX=e.offsetX;lastY=e.offsetY});window.addEventListener('mouseup',()=>drag=false);
  canvas.addEventListener('mousemove',e=>{if(drag){yaw+=(e.offsetX-lastX)*.008;pitch=Math.max(.15,Math.min(1.2,pitch+(e.offsetY-lastY)*.006));lastX=e.offsetX;lastY=e.offsetY;hover=null;draw();return}let best=null,dist=144;for(const q of canvas._projected||[]){const d=(q.x-e.offsetX)**2+(q.y-e.offsetY)**2;if(d<dist){dist=d;best=q.p}}hover=best;draw()});
  draw();
}
FPM_CHARTS.forEach(mountChart);
</script>
""".replace("__DATA__", data)
    return cards + script
