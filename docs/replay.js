"use strict";

// 两列来自同一训练种子、初态和规划随机流。只读仿真记录，无网络请求。
const cases = {
  main: {
    moment: 43, label: ["80% · 预选样本", "80% · Preset pair"],
    title: ["能快几步立稳？", "How much sooner does it settle?"],
    story: ["两根摆杆都两次经过最低点。橙色摆杆在第 72 步立稳，绿色摆杆在第 67 步就做到了。",
            "Both pendulums pass the bottom twice. Orange reaches the stability target at step 72. Green gets there at step 67."],
    note: ["这个例子事先选定。全部 40 对里，修正组有 39 对得分更高，但回报差的中位数只有 +0.16。",
           "This pair was chosen in advance. Correction helped in 39 of 40 pairs, but the median gain was just +0.16."]
  },
  turn: {
    moment: 64, label: ["80% · 少一次回落", "80% · One less swing"],
    title: ["一次回落，差了多少分？", "What does one extra swing cost?"],
    story: ["第 64 步，绿色摆杆离竖直只差 2°。橙色摆杆又经过一次最低点，晚了 40 步才立稳。",
            "At step 64, green is just 2° from upright. Orange is falling back. It swings through the bottom once more and settles 40 steps later."],
    note: ["这是 40 对里改善最大的一对，贡献了净提升的 85%。全部样本的平均提升为 +3.91，中位数仅 +0.16。",
           "This is the largest gain in 40 pairs. It accounts for 85% of the net gain. The mean was +3.91 and the median just +0.16."]
  },
  stress: {
    moment: 162, label: ["60% · 先稳后倒", "60% · Losing balance"],
    title: ["立稳后还能一直稳住吗？", "Can it stay upright?"],
    story: ["两组在第 20 步都达标。橙色摆杆稳了 140 步，随后倒下，两次经过最低点。绿色摆杆从头到尾都很稳。",
            "Both qualify at step 20. Orange stays balanced for 140 steps, then falls and crosses the bottom twice. Green stays upright throughout."],
    note: ["这是更弱电机下的压力测试。最后 50 步全程稳定的回合，原版有 13/40，修正组有 40/40。",
           "In this weaker-motor stress test, the original stayed stable for the final 50 steps in 13 of 40 runs. The corrected version did so in all 40."]
  },
  loss: {
    moment: 30, label: ["80% · 修正略输", "80% · A small loss"],
    title: ["有时，修正也帮不上忙", "Sometimes correction falls short"],
    story: ["两组都只经过一次最低点，又都在第 47 步立稳。修正组最后略低了 0.06 分。",
            "Both pass the bottom once and reach the target at step 47. Green finishes about 0.06 points behind."],
    note: ["这是 40 对中唯一的负差。只更换规划时的随机数再测一次，这一对的差值变成了 +0.03。",
           "This was the only loss in 40 pairs. Changing just the planner’s random draws turned this pair into a +0.03 gain."]
  },
  block: {
    moment: 50, label: ["分块变化 · 跟得上", "Blocks · Tracking helps"],
    title: ["电机恢复前，差距已出现", "A lead before the switch"],
    story: ["前 50 步只有 60% 力矩。电机即将恢复时，绿色摆杆已接近竖直，橙色摆杆已经回落。此后每 50 步切换一次。",
            "The motor starts at 60%. By step 50, just before full power returns, green is nearly upright while orange is falling. Power alternates every 50 steps."],
    note: ["这个例子收益很大。分块实验里，历史估计平均多得 6.46 分。四对避开一次回落的样本都来自初态 4105。",
           "This is a large gain. Tracking added 6.46 points on average in blocks. All four cases of avoiding a bottom crossing used initial state 4105."]
  },
  mix: {
    moment: 76, label: ["打乱变化 · 追错了", "Shuffled · Extra swing"],
    title: ["跟着过去走，反而更慢", "When tracking slows it down"],
    story: ["把 100 步全力和 100 步六成力打乱。绿色摆杆在第 82 步再次经过最低点，晚了 51 步才立稳。",
            "Shuffle 100 full-power steps with 100 weak ones. Green passes the bottom again at step 82 and settles 51 steps later."],
    note: ["这是打乱实验中历史估计输得最多的一对。平均而言，它比固定补偿低 3.28 分，仍比原版高 17.29 分。",
           "This is the largest loss under shuffling. Tracking averaged 3.28 points below the fixed setting but still beat the original by 17.29."]
  }
};

const copy = {
  heading: ["电机变弱，摆杆还能立住吗？", "Can a weaker motor keep the pendulum upright?"],
  intro: ["拖动时间轴，回放同一起点的两次单摆仿真。哪根摆杆先立稳？",
          "Drag the timeline to replay two simulations from the same starting state. Which pendulum settles first?"],
  report: ["技术报告 ↗", "Report (ZH) ↗"],
  chooseText: ["切换案例", "Choose a case"],
  actualLabel: ["实际力矩系数", "Actual gain"],
  stepLabel: ["步数", "Step"],
  plotLabel: ["偏离竖直的角度 · 0–180°", "Tilt from upright · 0–180°"],
  scrubHint: ["拖动曲线看回放", "Drag to scrub"],
  compareLabel: ["全程回报 · 越高越好", "Final return · higher is better"],
  guideTitle: ["怎么看这两根摆杆？", "What am I looking at?"],
  source: ["实测回放 · Gymnasium Pendulum-v1 仿真。每步 0.05 秒，共 200 步。显示最近一步的力矩系数。网页只回放记录，不训练模型。",
           "Recorded Gymnasium Pendulum-v1 simulation. Each run has 200 steps of 0.05 s. Gains refer to the last action. No model runs in your browser."],
  zh: ["中文","中文"], en: ["EN","EN"]
};
const styles = {
  B: ["原版 PETS", "Original PETS"],
  R: ["残差触发修正", "Error-triggered"],
  M: ["固定补偿", "Fixed gain"],
  A: ["历史估计", "Rolling estimate"]
};
const explanations = [
  ["橙色 B 始终按电机能出全力来规划。绿色 R 在过去 10 步的预测误差超过阈值时，根据实际反应估计电机能出几成力，再调整计划。",
   "Orange B always plans for full power. If prediction errors over the last 10 steps cross a threshold, green R uses the observed motion to estimate motor strength and replan."],
  ["橙色 M 提前知道平均力矩系数为 80%。绿色 A 根据过去 10 步的实际反应更新估计。前 10 步两者都按全力规划，切换时都不提前收到提示。",
   "Orange M knows the average gain is 80%. Green A estimates it from the previous 10 steps. Both assume full power for the first 10 steps and neither gets advance notice of a switch."]
];

const $ = id => document.getElementById(id);
const params = new URLSearchParams(location.search);
let en = params.get("lang") === "en";
let tag = Object.hasOwn(cases, params.get("case")) ? params.get("case") : "turn";
let step = cases[tag].moment;
let playing = false, lastTime = 0, partial = 0, request = 0;
let dials = [];
const local = options => options[en ? 1 : 0];
const number = (x, signed=false) => (signed && x>0 ? "+" : "") + x.toFixed(2).replace("-","−");

function updateURL() {
  const query = new URLSearchParams({lang: en ? "en" : "zh", case: tag});
  if (location.protocol !== "file:") history.replaceState(null,"","?"+query.toString());
}
function polar(deg,r) {
  const a = deg * Math.PI / 180;
  return [-r * Math.sin(a), -r * Math.cos(a)];
}
function makeDial(code) {
  const node = document.createElement("div");
  node.className = "dial";
  const ticks = Array.from({length:60}, (_,i) =>
    '<path transform="rotate('+ (i*6) +')" d="M0 -98V-'+(i%5 ? 95:91)+'"/>').join("");
  const terms = en ? ["Tilt","Plan gain","Return"] : ["偏角","规划系数","累计回报"];
  node.innerHTML = '<h3>'+code+' · '+local(styles[code])+'</h3>'+
    '<svg viewBox="-106 -106 212 212" aria-hidden="true">'+
      '<g stroke="#89aab9" stroke-width="1" opacity=".60">'+ticks+'</g>'+
      '<circle r="84" stroke="#95b9c63d" fill="none"/>'+
      '<path d="M-84 0H84 M0 -84V84" stroke="#8dabb347" stroke-dasharray="3 5"/>'+
      '<path d="M-23 -86 A89 89 0 0 1 23 -86" stroke="#f4fffc" opacity=".66" stroke-width="2" fill="none"/>'+
      '<path class="trail" stroke="currentColor" opacity=".34" stroke-width="4" fill="none" stroke-linejoin="round" stroke-linecap="round"/>'+
      '<g class="rod"><rect x="-5" y="-86" width="10" height="90" rx="5" fill="currentColor"/>'+
      '<circle cy="-84" r="8.5" fill="currentColor" stroke="#0c2735" stroke-width="2"/></g>'+
      '<circle r="8" fill="#f7fdfd" stroke="#0c2735" stroke-width="2"/><circle r="3" fill="#214459"/>'+
    '</svg><dl>'+terms.map(s=>'<div><dt>'+s+'</dt><dd></dd></div>').join("")+'</dl>';
  $("dials").append(node);
  return {record:traces[tag][code], rod:node.querySelector(".rod"), trail:node.querySelector(".trail"), readings:node.querySelectorAll("dd")};
}

const y = angle => 94-88*Math.abs(angle)/180;

function show(t) {
  step = t;
  $("step").textContent = t;
  $("scrub").value = t;
  $("actual").textContent = t ? traces[tag].g[t-1]+"%" : "—";
  $("cursor").style.left = (t/2)+"%";
  dials.forEach(({record,rod,trail,readings},j)=>{
    const angle = record.angle[t];
    rod.setAttribute("transform","rotate("+(-angle)+")");
    const points=record.angle.slice(Math.max(0,t-8),t+1).map(a=>polar(a,84));
    trail.setAttribute("d","M"+points.join(" L"));
    readings[0].textContent = Math.abs(angle).toFixed(1)+"°";
    readings[1].textContent = t ? record.h[t-1]+"%" : "—";
    readings[2].textContent = number(record.score[t]);
    $("cursor").children[j].style.top = y(angle)+"%";
  });
  if (step===200) stop();
}
function render() {
  const item = cases[tag], trace=traces[tag];
  const extra = Boolean(trace.A);
  const names = extra ? ["M","A"] : ["B","R"];
  document.documentElement.lang = en ? "en" : "zh-CN";
  document.title = en ? "PETS · Pendulum replay" : "PETS · 单摆实验";
  for (const [id,text] of Object.entries(copy)) $(id).textContent=local(text);
  $("zh").setAttribute("aria-pressed",!en);
  $("en").setAttribute("aria-pressed",en);
  $("choice").replaceChildren(...Object.keys(cases).map(k=>new Option(local(cases[k].label),k)));
  $("choice").value=tag;
  $("restart").querySelector("span").textContent=en ? "Restart":"从头播放";
  $("moment").textContent=en ? "Key step "+item.moment : "看第 "+item.moment+" 步";
  const labels={
    prev:["上一个案例","Previous case"],next:["下一个案例","Next case"],
    restart:["从头播放","Play from start"],scrub:["选择回放步数","Select step"],
    speed:["播放速度","Playback speed"],stage:["配对回放","Paired replay"]
  };
  for(const [id,title] of Object.entries(labels)) $(id).setAttribute("aria-label",local(title));
  const kind=extra ? (en?"Exploratory":"拓展实验") : tag==="stress" ? (en?"Stress test":"压力测试") : (en?"Main test":"主实验");
  $("meta").textContent=kind+"  ·  "+(en?"Model ":"模型 ")+trace.seed+"  /  "+(en?"Reset ":"初态 ")+trace.reset;
  $("question").textContent=local(item.title);
  $("story").textContent=local(item.story);
  $("context").textContent=local(item.note);
  $("guideText").textContent=local(explanations[+extra])+(en ?
    " Plan gain is the motor strength assumed by the controller. Stability requires 20 consecutive steps within 15° and at most 1 rad/s. Return penalizes tilt, speed and commanded torque." :
    " 规划系数指控制器假设的电机出力比例。偏角不超过 15° 且角速度绝对值不超过 1 rad/s，连续 20 步才算立稳。偏角、转速和指令力矩都会扣分。");
  $("dials").replaceChildren();
  dials=names.map(makeDial);
  const scores=names.map(code=>trace[code].score[200]);
  names.forEach((code,j)=>{
    $("name"+j).textContent=code+" · "+local(styles[code]);
    $("final"+j).textContent=number(scores[j]);
    $("path"+j).setAttribute("points", trace[code].angle.map((a,t)=>[4*t,y(a)]).join(" "));
  });
  const gap=scores[1]-scores[0];
  $("gap").textContent=number(gap,true);
  $("gap").classList.toggle("negative",gap<0);
  $("diffLabel").textContent=(en?"Gap":"回报差")+"  "+names[1]+" − "+names[0];
  refreshPlay();
  show(step);
}

function refreshPlay(){
  $("playIcon").toggleAttribute("hidden",playing);
  $("pauseIcon").toggleAttribute("hidden",!playing);
  $("play").querySelector("span").textContent=playing ? (en?"Pause":"暂停") : (en?"Play":"播放");
}
function stop(){
  playing=false;
  cancelAnimationFrame(request);
  refreshPlay();
}
function tick(time){
  if(!playing) return;
  partial += (time-lastTime) * Number($("speed").value) / 50;
  lastTime = time;
  const advance=Math.floor(partial);
  partial-=advance;
  if(advance>0) show(Math.min(200,step+advance));
  if(playing) request=requestAnimationFrame(tick);
}
function play(){
  if (playing) return;
  if (step===200) show(0);
  playing=true;
  lastTime=performance.now();
  partial=0;
  refreshPlay();
  request=requestAnimationFrame(tick);
}
function selectCase(key){
  stop();
  tag=key;
  step=cases[tag].moment;
  render();
  updateURL();
}
function cycle(direction){
  const list=Object.keys(cases);
  selectCase(list[(list.indexOf(tag)+direction+list.length)%list.length]);
}

$("play").onclick=()=>playing ? stop() : play();
$("restart").onclick=()=>{stop();show(0);play()};
$("moment").onclick=()=>{stop();show(cases[tag].moment)};
$("scrub").oninput=e=>{stop();show(Number(e.target.value))};
$("scrub").onpointerdown=stop;
$("prev").onclick=()=>cycle(-1);
$("next").onclick=()=>cycle(1);
$("choice").onchange=e=>selectCase(e.target.value);
for (const lang of ["en","zh"]) {
  $(lang).onclick=()=>{en=lang==="en";render();updateURL()};
}
document.addEventListener("visibilitychange",()=>{if(document.hidden) stop()});
render();
