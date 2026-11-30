"""Custom HTML/CSS shell and a JavaScript ECG viewer for the local app.

Uploaded data is passed to the component as structured values, never as HTML.
The browser interactions inspect the actual model input; they do not change it.
"""
from html import escape
import base64
import math

import streamlit as st


_MARK = '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40" fill="none"><rect width="40" height="40" rx="12" fill="#d1f58b"/><path d="M7 21h7l3-9 5 17 3-8h8" stroke="#173e32" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>'''
PULSE = '<img alt="" aria-hidden="true" src="data:image/svg+xml;base64,'+base64.b64encode(_MARK.encode()).decode()+'">'

APP_CSS = """
<style>
:root { --pulse-ink:#17362d; --pulse-muted:#6e7e76; --pulse-accent:#d1f58b; }
.stApp { background:#f4f6f1; }
[data-testid="stHeader"] { background:transparent; }
[data-testid="stToolbar"] { visibility:hidden; }
[data-testid="stSidebarCollapsedControl"],
[data-testid="stSidebarCollapsedControl"] button,
button[aria-label="Expand sidebar"],button[aria-label="Open sidebar"] { visibility:visible !important; }
[data-testid="stMainBlockContainer"] { max-width:1400px; padding:2rem 2.5rem 3rem; }
.stApp, .stApp button, .stApp input, .stApp select, .stApp textarea {
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
}
h1 { color:#17362d !important; font-size:2.65rem !important; letter-spacing:-1.6px !important;
     line-height:1.12 !important; font-weight:650 !important; padding-bottom:.25rem !important; }
h2,h3 { color:#17362d !important; letter-spacing:-.45px !important; }
h3 { font-size:1.16rem !important; font-weight:620 !important; }
[data-testid="stCaptionContainer"] { color:#6b7a72; }
[data-testid="stCaptionContainer"] p { color:#697b6e !important; }
.pulse-topbar { display:flex; align-items:center; justify-content:space-between; margin:0 0 22px; gap:12px; }
.pulse-wordmark { display:flex; align-items:center; gap:11px; color:#173e32; font-size:16px; font-weight:750; letter-spacing:-.3px; }
.pulse-wordmark img { width:34px; height:34px; }
.pulse-wordmark small { font-size:11px; font-weight:500; color:#78867e; margin-left:8px; letter-spacing:.4px; }
.pulse-local { display:inline-flex; align-items:center; gap:7px; border:1px solid #dce4d9; border-radius:30px;
  color:#52705f; padding:7px 11px; font-size:11px; white-space:nowrap; background:#fff; }
.pulse-dot { width:6px; height:6px; background:#58a27b; border-radius:50%; display:inline-block; }
.pulse-kicker { font-size:10px; font-weight:700; letter-spacing:1.5px; text-transform:uppercase; color:#7d8e80; margin:0 0 9px; }
.pulse-stat-grid { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:12px; margin:10px 0 6px; }
.pulse-stat { padding:18px 19px; border:1px solid #e0e6db; border-radius:16px; background:#fff; }
.pulse-stat label { display:block; font-size:11px; color:#728178; margin-bottom:10px; }
.pulse-stat strong { font-size:28px; line-height:1; letter-spacing:-.8px; font-weight:650; color:#17362d; }
.pulse-stat small { display:block; font-size:10px; color:#809084; margin-top:9px; }
.pulse-stat.featured { background:#173e32; border-color:#173e32; }
.pulse-stat.featured label,.pulse-stat.featured small { color:#b2c4b7; }
.pulse-stat.featured strong { color:#d1f58b; }
.pulse-stat-note { color:#809084; font-size:10px; margin:6px 2px 13px; }
.st-key-heartbeat_source { margin-bottom:7px; }
.st-key-heartbeat_source button { border-radius:9px !important; font-size:12px !important; font-weight:550 !important; }
.st-key-input_panel, .st-key-analysis_panel, .st-key-results_panel {
  background:#fff; border:1px solid #e0e7dd !important; border-radius:19px !important;
  padding:21px 22px !important; box-shadow:0 4px 20px #173e3204;
}
.st-key-input_panel [data-testid="stFileUploaderDropzone"] {
  border:1.5px dashed #b8cbb8; border-radius:13px; background:#f7f9f3; padding:22px 13px;
}
.st-key-input_panel [data-testid="stFileUploaderDropzone"] small { color:#7c8c80; }
.st-key-input_panel [data-testid="stFileUploaderDropzone"] button {
  border-radius:8px; background:white; border:1px solid #d1ddcc; font-size:12px;
}
.st-key-input_panel [data-testid="stBaseButton-primary"] {
  min-height:46px; border-radius:11px; background:#173e32; border-color:#173e32;
  font-size:13px; font-weight:600; box-shadow:0 3px 7px #173e3212;
}
.st-key-input_panel [data-testid="stBaseButton-primary"]:hover { background:#285742; border-color:#285742; }
.st-key-input_panel [data-testid="stBaseButton-primary"]:disabled { background:#e7ece3; border-color:#e7ece3; color:#8b9a8e; box-shadow:none; }
.st-key-input_panel [data-testid="stExpander"] { border:0; background:#f7f9f4; border-radius:10px; }
.st-key-analysis_panel [data-testid="stMetricValue"] { color:#173e32; font-size:2rem; letter-spacing:-1px; }
.st-key-analysis_panel [data-testid="stAlert"] { border-radius:11px; }
.pulse-empty { min-height:160px; display:grid; place-items:center; text-align:center; background:#f7f9f4;
  border-radius:13px; padding:25px; margin:6px 0; overflow:hidden; }
.pulse-empty img { width:230px; height:74px; }
.pulse-empty p { margin:8px 0 0; color:#7d8e80; font-size:12px; }
[data-testid="stSidebar"] { background:#15382e; border-right:0; }
[data-testid="stSidebar"] [data-testid="stSidebarContent"] { padding-top:1.3rem; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color:#abc0b1; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color:#abc0b1 !important; }
[data-testid="stSidebar"] p { color:#d8e5d9; }
[data-testid="stSidebar"] a { color:#d6e6cf; text-decoration:none; }
.pulse-side-brand { display:flex; align-items:center; gap:11px; font-weight:650; font-size:19px; color:white; margin:8px 0 35px; }
.pulse-side-brand img { width:39px; height:39px; }
.pulse-side-brand small { display:block; font-weight:400; font-size:10px; color:#a3baa8; margin-top:3px; letter-spacing:1.7px; }
.pulse-side-label { color:#8fae9c; font-size:9px; font-weight:600; letter-spacing:1.6px; margin-bottom:12px; }
.pulse-nav { display:block; padding:13px 14px; border-radius:10px; margin:6px 0; font-size:12px; color:#bdd1c0 !important; }
.pulse-nav.active { background:#d1f58b; color:#15382e !important; font-weight:650; }
.pulse-nav span { opacity:.6; float:right; }
.pulse-side-model { border-top:1px solid #416052; padding-top:22px; margin-top:44px; }
.pulse-side-model strong { display:block; color:#f1f7ed; font-size:12px; font-weight:550; line-height:1.6; }
.pulse-side-model p { font-size:10px; color:#a8c0ad !important; line-height:1.8; margin-top:7px; }
.pulse-research { margin-top:30px; padding:13px; border:1px solid #42604e; border-radius:11px; color:#abc3af; font-size:10px; line-height:1.7; }
.pulse-research b { display:block; color:#d6e8cf; margin-bottom:4px; font-weight:550; }
.pulse-probs { display:grid; gap:12px; margin:10px 0 14px; }
.pulse-prob-row { display:grid; grid-template-columns:28px 1fr 58px; gap:11px; align-items:center; }
.pulse-prob-code { height:27px; display:grid; place-items:center; border-radius:7px; background:#f0f4eb; color:#789077; font-size:11px; font-weight:650; }
.pulse-prob-row.winner .pulse-prob-code { background:#d1f58b; color:#173e32; }
.pulse-prob-label { font-size:11px; color:#6e7f70; margin-bottom:5px; }
.pulse-prob-track { height:5px; border-radius:9px; overflow:hidden; background:#edf1e8; }
.pulse-prob-fill { height:100%; background:#a8baa0; border-radius:9px; }
.pulse-prob-row.winner .pulse-prob-fill { background:#2d7152; }
.pulse-prob-score { text-align:right; color:#40604a; font-size:12px; font-weight:550; font-variant-numeric:tabular-nums; }
[data-testid="stExpander"] { border-color:#e0e7dd; border-radius:13px; background:#fff; }
[data-testid="stExpander"] summary { font-size:12px; }
[data-testid="stDataFrame"] { border-radius:12px; overflow:hidden; }
@media(max-width:900px) {
  [data-testid="stMainBlockContainer"] { padding:1.4rem 1.1rem 2rem; }
  h1 { font-size:2.1rem !important; }
  .pulse-stat-grid { gap:8px; } .pulse-stat { padding:14px 12px; }
  .pulse-stat strong { font-size:23px; }
}
@media(max-width:560px) {
  [data-testid="stMainBlockContainer"] { padding-top:3.8rem; }
  .pulse-stat-grid { grid-template-columns:repeat(2,minmax(0,1fr)); }
  .pulse-wordmark small { display:none; } .pulse-topbar { margin-bottom:15px; }
  .st-key-input_panel,.st-key-analysis_panel,.st-key-results_panel { padding:17px !important; }
}
</style>
"""


def apply_design():
    st.html(APP_CSS)


def brand_header():
    st.html(f'''<div class="pulse-topbar"><div class="pulse-wordmark">{PULSE}Pulse Studio <small>ECG SIGNAL RESEARCH</small></div><div class="pulse-local"><i class="pulse-dot"></i>Local workspace</div></div><div id="workspace" class="pulse-kicker">SIGNAL ANALYSIS / WORKSPACE</div>''')


def sidebar(model_name, available):
    with st.sidebar:
        st.html(f'''<div class="pulse-side-brand">{PULSE}<div>Pulse Studio<small>HEARTBEAT RESEARCH</small></div></div>
<div class="pulse-side-label">YOUR WORKSPACE</div>
<a class="pulse-nav active" href="#workspace" target="_self">Signal analysis <span>↗</span></a>
<a class="pulse-nav" href="#model-evaluation" target="_self">Model performance <span>↗</span></a>
<div class="pulse-side-model"><div class="pulse-side-label">MODEL ENGINE</div><strong>{escape(model_name)}</strong><p>{'Available for local inference' if available else 'Checkpoint unavailable'}<br/>187 samples · 5 categories</p></div>
<div class="pulse-research"><b>A research workspace</b>Explore prepared ECG heartbeats. Predictions are educational and do not diagnose a patient.</div>''')
        if available:
            st.caption(f"Active model: {model_name} · five-category heartbeat classifier.")
        else:
            st.caption(f"Configured model: {model_name} · checkpoint unavailable.")


def benchmark_strip(benchmark):
    if benchmark is None:
        return
    _, result = benchmark
    average = result.get("per_class", {}).get("macro avg", {})
    items = [("Test accuracy", result.get("accuracy"), False),
             ("Macro F1", result.get("macro_f1"), True),
             ("Macro precision", average.get("precision"), False),
             ("Macro recall", average.get("recall"), False)]
    cards = []
    for label, value, featured in items:
        value = float(value) if isinstance(value, (int, float)) else float("nan")
        number = (f"{value:.4f}" if label == "Macro F1" else f"{value:.2%}") if math.isfinite(value) else "—"
        description = "Equal weight to all 5 classes" if featured else "Existing ECG test benchmark"
        cards.append(f'<div class="pulse-stat {"featured" if featured else ""}"><label>{label}</label><strong>{number}</strong><small>{description}</small></div>')
    st.html('<div class="pulse-stat-grid">'+''.join(cards)+'</div><p class="pulse-stat-note">Saved model evaluation · Prepared ECG signals · These figures do not measure accuracy on patient photos.</p>')


def empty_waveform():
    svg='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 80" fill="none"><path d="M0 45h62l10-5 9 5h24l12-31 15 58 15-37 8 10h30l10-10 13 10h92" stroke="#a6c49a" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>'
    source='data:image/svg+xml;base64,'+base64.b64encode(svg.encode()).decode()
    st.html(f'<div class="pulse-empty"><div><img src="{source}" alt="Decorative ECG waveform placeholder"><p>Import your signal to explore the actual waveform.</p></div></div>')


def probability_bars(probabilities, predicted_index):
    from ecg_pipeline import CLASS_CODES, CLASS_NAMES
    rows=[]
    for index,(code,name,score) in enumerate(zip(CLASS_CODES,CLASS_NAMES,probabilities)):
        score=float(score)
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Model scores must be finite probabilities.")
        winner=' winner' if index==predicted_index else ''
        rows.append(f'<div class="pulse-prob-row{winner}" data-category="{code}" data-score="{score:.9f}" aria-label="{escape(name)}, score {score:.2%}"><span class="pulse-prob-code">{code}</span><div><div class="pulse-prob-label">{escape(name)}</div><div class="pulse-prob-track"><div class="pulse-prob-fill" style="width:{score*100:.5f}%"></div></div></div><span class="pulse-prob-score">{score:.1%}</span></div>')
    st.html('<div class="pulse-probs">'+''.join(rows)+'</div>')


WAVE_HTML = """
<div class="wave-shell">
  <div class="wave-toolbar"><span><i></i>MODEL INPUT · NORMALIZED ECG</span><button class="grid-toggle" type="button" aria-pressed="true">Grid on</button></div>
  <div class="wave-stage"><canvas tabindex="0" role="img" aria-label="ECG waveform. Use left and right arrow keys to inspect samples."></canvas><div class="wave-tooltip" hidden></div></div>
  <div class="wave-bottom"><span class="wave-sample">Hover to inspect a sample</span><span>187 samples · full prepared heartbeat</span></div>
</div>
"""
WAVE_CSS = """
.wave-shell {font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;background:#f8faf6;border:1px solid #e5ebe0;border-radius:13px;overflow:hidden;color:#284638;}
.wave-toolbar,.wave-bottom {display:flex;align-items:center;justify-content:space-between;gap:8px;padding:12px 15px;}
.wave-toolbar span {font-size:9px;letter-spacing:1px;font-weight:650;color:#7d9080;display:flex;align-items:center;gap:7px;}
.wave-toolbar i {height:5px;width:5px;background:#3d8861;border-radius:50%;}
.grid-toggle {background:#fff;border:1px solid #e0e8dc;border-radius:6px;padding:5px 8px;font-size:10px;color:#5e7865;cursor:pointer;}
.grid-toggle:focus-visible,canvas:focus-visible {outline:2px solid #326c50;outline-offset:-2px;}
.wave-stage {position:relative;height:224px;min-width:0;}
canvas {display:block;width:100%;height:224px;touch-action:pan-y;cursor:crosshair;}
.wave-bottom {font-size:9px;color:#8c9b8c;border-top:1px solid #e5ebe0;min-height:15px;flex-wrap:wrap;}
.wave-sample {color:#486c52;font-variant-numeric:tabular-nums;}
.wave-tooltip {position:absolute;pointer-events:none;background:#173e32;color:#eef7e7;padding:7px 9px;font-size:10px;border-radius:7px;box-shadow:0 3px 12px #173e3222;white-space:nowrap;}
@media(max-width:500px){.wave-toolbar span{font-size:8px;letter-spacing:.4px}.wave-toolbar,.wave-bottom{padding:10px}.wave-bottom{font-size:8px}}
"""
WAVE_JS = """
export default function(component) {
  const {data, parentElement} = component;
  const canvas=parentElement.querySelector('canvas');
  const stage=parentElement.querySelector('.wave-stage');
  const tooltip=parentElement.querySelector('.wave-tooltip');
  const sample=parentElement.querySelector('.wave-sample');
  const button=parentElement.querySelector('.grid-toggle');
  const values=(data?.signal || []).map(Number);
  if(!canvas || values.length!==187 || values.some(v=>!Number.isFinite(v))) return;
  const controller=new AbortController();
  const ctx=canvas.getContext('2d');
  let active=-1, grid=true, width=0;
  const height=224, left=36, right=18, top=17, bottom=28;
  function point(index){return [left+index/(values.length-1)*(width-left-right),top+(1-values[index])*(height-top-bottom)];}
  function draw(){
    width=Math.max(180,stage.clientWidth);
    const dpr=window.devicePixelRatio||1;
    canvas.width=Math.round(width*dpr);canvas.height=Math.round(height*dpr);
    ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,width,height);
    if(grid){
      ctx.lineWidth=1;ctx.strokeStyle='#e5eddf';
      for(let i=0;i<=180;i+=10){const x=point(i)[0];ctx.beginPath();ctx.moveTo(x,top);ctx.lineTo(x,height-bottom);ctx.stroke();}
      for(let i=0;i<=10;i++){const y=top+i/10*(height-top-bottom);ctx.beginPath();ctx.moveTo(left,y);ctx.lineTo(width-right,y);ctx.stroke();}
    }
    ctx.fillStyle='#63795f';ctx.font='9px -apple-system, BlinkMacSystemFont, sans-serif';ctx.textAlign='right';
    [0,.5,1].forEach(v=>ctx.fillText(v.toFixed(1),left-8,top+(1-v)*(height-top-bottom)+3));
    ctx.textAlign='center';[0,50,100,150,186].forEach(i=>ctx.fillText(String(i),point(i)[0],height-9));
    ctx.beginPath();values.forEach((v,i)=>{const [x,y]=point(i);i?ctx.lineTo(x,y):ctx.moveTo(x,y);});
    ctx.lineTo(point(186)[0],height-bottom);ctx.lineTo(left,height-bottom);ctx.closePath();
    const gradient=ctx.createLinearGradient(0,top,0,height-bottom);gradient.addColorStop(0,'#7ab38d28');gradient.addColorStop(1,'#7ab38d02');ctx.fillStyle=gradient;ctx.fill();
    ctx.beginPath();values.forEach((v,i)=>{const [x,y]=point(i);i?ctx.lineTo(x,y):ctx.moveTo(x,y);});
    ctx.lineWidth=2;ctx.strokeStyle='#246c51';ctx.lineJoin='round';ctx.lineCap='round';ctx.stroke();
    if(active>=0){
      const [x,y]=point(active);ctx.setLineDash([3,4]);ctx.lineWidth=1;ctx.strokeStyle='#8eaa8a';ctx.beginPath();ctx.moveTo(x,top);ctx.lineTo(x,height-bottom);ctx.stroke();ctx.setLineDash([]);
      ctx.beginPath();ctx.arc(x,y,4,0,Math.PI*2);ctx.fillStyle='#244e38';ctx.fill();ctx.strokeStyle='#fff';ctx.lineWidth=2;ctx.stroke();
      const label=`Sample ${active} · ${values[active].toFixed(4)}`;
      sample.textContent=label;tooltip.textContent=label;tooltip.hidden=false;
      tooltip.style.left=`${Math.max(5,Math.min(width-145,x+12))}px`;tooltip.style.top=`${Math.max(0,y-34)}px`;
    }else{tooltip.hidden=true;sample.textContent='Hover to inspect a sample';}
  }
  function move(e){const bounds=canvas.getBoundingClientRect();active=Math.max(0,Math.min(186,Math.round((e.clientX-bounds.left-left)/(width-left-right)*186)));draw();}
  canvas.addEventListener('pointermove',move,{signal:controller.signal});
  canvas.addEventListener('pointerleave',()=>{active=-1;draw();},{signal:controller.signal});
  canvas.addEventListener('keydown',e=>{if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();active=Math.max(0,Math.min(186,(active<0?0:active)+(e.key==='ArrowRight'?1:-1)));draw();}},{signal:controller.signal});
  button.addEventListener('click',()=>{grid=!grid;button.textContent=grid?'Grid on':'Grid off';button.setAttribute('aria-pressed',String(grid));draw();},{signal:controller.signal});
  const observer=new ResizeObserver(draw);observer.observe(stage);draw();
  return ()=>{controller.abort();observer.disconnect();};
}
"""

def interactive_waveform(signal, renderer):
    renderer(data={"signal": [float(value) for value in signal]}, key="pulse_waveform_view", height=310)
