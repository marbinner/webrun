const e=[`Moons`,`Circles`,`Spirals`,`XOR`,`Teacher`],t=[`MLP`,`Residual`,`Linear`,`Deep linear`,`CNN`,`Transformer`,`Custom`],n=[`Tanh`,`ReLU`,`SiLU`,`Sigmoid`,`Sin`,`Identity`],r=[`SGD`,`AdamW`,`RMSProp`,`AdaGrad`,`Custom`],i=[`FP32`,`BF16`,`FP16`,`FP8 E4M3`,`FP8 E5M2`,`INT8`,`FP64`],a={dataset:{title:`Dataset`,options:e},model:{title:`Architecture`,options:t},width:{title:`Width`,min:1,max:4096,int:!0},depth:{title:`Hidden layers`,min:1,max:16,int:!0},activation:{title:`Activation`,options:n},optimizer:{title:`Optimizer`,options:r},lr:{title:`Learning rate`,min:1e-8,max:100},momentum:{title:`Momentum`,min:0,max:.99999},steps:{title:`Steps`,min:1,max:1e4,int:!0},batch:{title:`Batch size`,min:1,max:4096,int:!0},seed:{title:`Seed`,min:0,max:99999999,int:!0},precision:{title:`Precision`,options:i},decay:{title:`Weight decay`,min:0,max:1},noise:{title:`Noise`,min:0,max:1},size:{title:`Training samples`,min:16,max:4096,int:!0},dataSeed:{title:`Data seed`,min:0,max:99999999,int:!0},init:{title:`Initialization`,options:[`Xavier`,`He`,`Normal`]},scale:{title:`Init scale`,min:.001,max:10},loss:{title:`Objective`,options:[`Cross-entropy`,`MSE`,`Custom`]},schedule:{title:`Schedule`,options:[`Constant`,`Cosine`,`Linear`]},backend:{title:`Device`,options:[`Auto`,`WASM`,`WebGPU`]},record:{title:`Recording`,options:[`Auto`,`Full`,`Checkpoints`,`Replay`]},probe:{title:`Hessian every`,min:0,max:1e4,int:!0},iters:{title:`Lanczos iterations`,min:2,max:24,int:!0},probeSize:{title:`Probe samples`,min:0,max:4096,int:!0},valid:{title:`Validate every`,min:1,max:1e4,int:!0},actFormat:{title:`Activation storage`,options:i.slice(0,-1)},gradFormat:{title:`Adjoint storage`,options:i.slice(0,-1)},probeFormat:{title:`Probe arithmetic`,options:[`Same`,`FP32`,`FP64`]}},o={dataset:`Moons`,model:`MLP`,width:32,depth:2,activation:`Tanh`,optimizer:`AdamW`,lr:.012,momentum:.9,steps:300,batch:64,seed:7,precision:`FP32`,decay:0,noise:.14,size:512,dataSeed:17,init:`Xavier`,scale:1,loss:`Cross-entropy`,schedule:`Constant`,backend:`Auto`,record:`Auto`,probe:25,iters:8,probeSize:128,valid:10,actFormat:`FP32`,gradFormat:`FP32`,probeFormat:`Same`,graph:`h1 = tanh(dense(x, 32))
h2 = tanh(dense(h1, 32))
out = dense(h2, 1)`,objective:`square(add(sigmoid(out), neg(y)))`,update:`lr * (g + decay * w)`};function s(e){if(!e||typeof e!=`object`||Array.isArray(e))throw Error(`Expected an experiment object`);let t={...o,...e};for(let e of Object.keys(t)){if(!Object.hasOwn(o,e))throw Error(`Unknown field `+e);let n=t[e],r=a[e];if(!r){if(typeof n!=`string`||n.length>8e3)throw Error(`Invalid `+e)}else if(`options`in r){if(!r.options.includes(n))throw Error(`Invalid `+r.title)}else if(typeof n!=`number`||!Number.isFinite(n)||n<r.min||n>r.max||`int`in r&&!Number.isInteger(n))throw Error(`${r.title} must be ${r.min}–${r.max}${`int`in r?` (integer)`:``}`)}if(t.precision===`FP64`&&(t.actFormat!==`FP32`||t.gradFormat!==`FP32`))throw Error(`FP64 uses full precision throughout. Reset the activation and adjoint overrides.`);if(t.batch>t.size)throw Error(`Batch size exceeds training set`);if(t.probe&&t.probeSize>t.size)throw Error(`Probe samples exceed training set. Set 0 for full data.`);return t}function c(e,t){let n=t/e.steps;return e.lr*(e.schedule===`Cosine`?(1+Math.cos(Math.PI*n))/2:e.schedule===`Linear`?1-n:1)}function l(e){let t=e|0;return()=>{t=t+0x6d2b79f5|0;let e=Math.imul(t^t>>>15,1|t);return(((e^=e+Math.imul(e^e>>>7,61|e))^e>>>14)>>>0)/4294967296}}function u(e,t=!1){let n=l(e.dataSeed+(t?79219:0)),r=()=>Math.sqrt(-2*Math.log(1-n()))*Math.cos(2*Math.PI*n()),i=[];for(let t=0;t<e.size;t++){let a=t%2,o=a?1:-1,s=0,c=0,l=n(),u=l*Math.PI;if(e.dataset===`Moons`&&(s=(Math.cos(u)-.5)*o,c=(Math.sin(u)-.25)*o*1.35),e.dataset===`Circles`){let e=a?1.36:.65;s=Math.cos(u*2)*e,c=Math.sin(u*2)*e}if(e.dataset===`Spirals`&&(u=l*1.45*Math.PI+a*Math.PI,s=Math.cos(u)*(.12+1.5*l),c=Math.sin(u)*(.12+1.5*l)),e.dataset===`XOR`||e.dataset===`Teacher`){s=3.2*l-1.6,c=3.2*n()-1.6;let t=e.dataset===`XOR`?s*c:Math.tanh(3*s-2*c)+Math.tanh(-4*s-c+1.1)+Math.tanh(4*c-.7);a=Number(t>0)}i.push([s+r()*e.noise,c+r()*e.noise,a])}return i}const d=/* @__PURE__ */ new WeakMap;function f(e,t){let n=e.batch*t,r=[],i=Math.floor(n/e.size),a=n%e.size;for(;r.length<e.batch;){let t=d.get(e);if(!t||t.epoch!==i){let n=Array.from({length:e.size},(e,t)=>t),r=l(e.seed+1337+Math.imul(i,0x9e3779b9));if(e.batch!==e.size)for(let t=e.size-1;t>0;t--){let e=Math.floor(r()*(t+1));[n[t],n[e]]=[n[e],n[t]]}t={epoch:i,order:n},d.set(e,t)}r.push(...t.order.slice(a,a+e.batch-r.length)),a=0,i++}return r}e.slice(0,3),Array.from({length:6},(e,t)=>.001*1e3**(t/5)),{...o};const p=[`Input`,`Parameter`,`MatMul`,`Add`,`Multiply`,`Tanh`,`ReLU`,`Sigmoid`,`SiLU`,`Sin`,`Identity`,`Layer norm`,`Softmax`,`Scaled QKᵀ`,`Attention × V`,`Mean pool`,`1D patches`,`Logit BCE`,`Square`,`Mean`,`Negate`,`Exp`,`Log`];function m(e){let t=[],r=[],i=0,a=0;function o(e,n,o,s,...c){if(!Number.isInteger(s)||s<1||s>16384||t.length>300)throw Error(`Invalid tensor shape or graph too large`);let l={id:t.length,name:e,op:n,rows:o,cols:s,from:c.map(e=>e.id),layer:a,offset:i};return n===1&&(r.push(l),i+=o*s),t.push(l),l}let s=(e,t,n=p[e])=>o(n,e,t.rows,t.cols,t);function c(e,t,n){if(t.rows!==n.rows||t.cols!==n.cols)throw Error(p[e]+` expects matching shapes`);return o(p[e],e,t.rows,t.cols,t,n)}function l(e,t,n=`Dense `+(a+1)){a++;let r=o(`W`+a,1,e.cols,t),i=o(n,2,e.rows,t,e,r),s=o(`b`+a,1,1,t);return o(`Bias `+a,3,e.rows,t,i,s)}function u(t){return s(n.indexOf(e.activation)+5,t)}let d=o(`Features`,0,1,2),f=o(`Labels`,0,1,1),m=/* @__PURE__ */ new Map([[`x`,d]]);function h(e){let t=e.match(/[a-zA-Z_]\w*|\d+|[^\s]/g)??[],n=0;function r(r){if(t[n++]!==r)throw Error(`Expected `+r+` in `+e)}function i(e){if(e>40)throw Error(`Expression nesting exceeds 40`);let a=t[n++],o=m.get(a);if(o)return o;r(`(`);let u=i(e+1),d;if(a===`dense`){r(`,`);let e=Number(t[n++]);if(e>4096)throw Error(`Maximum layer width is 4096`);d=l(u,e)}else if(a===`add`||a===`mul`)r(`,`),d=c(a===`add`?3:4,u,i(e+1));else{let e=[`tanh`,`relu`,`sigmoid`,`silu`,`sin`,`identity`,`norm`,`softmax`].indexOf(a),t=e>=0?5+e:{neg:20,square:18,exp:21,log:22}[a];if(!Number.isInteger(t))throw Error(`Unknown function `+a);d=s(t,u)}return r(`)`),d}let a=i(0);if(n!==t.length)throw Error(`Unexpected token `+t[n]);return a}let g=d;if(e.model===`Custom`){for(let t of e.graph.split(`
`).map(e=>e.trim()).filter(Boolean)){let e=t.match(/^([A-Za-z_]\w*)\s*=\s*(.+)$/);if(!e||m.has(e[1])||e[1]===`y`)throw Error(`Invalid or repeated name in `+t);let n=h(e[2]);m.set(e[1],n),n!==d&&(n.name=e[1])}if(!m.has(`out`))throw Error(`End the model with out = dense(…, 1)`);g=m.get(`out`)}else{(e.model===`CNN`||e.model===`Transformer`)&&(g=o(`2 tokens`,10,2,1,d)),e.model===`Transformer`&&(g=l(g,e.width,`Embedding`),g=o(`Position`,3,2,e.width,g,o(`Position table`,1,2,e.width)));for(let t=0;t<e.depth&&e.model!==`Linear`;t++){let n=g;if(e.model===`Transformer`){let t=s(11,g),r=l(t,e.width,`Query`),i=l(t,e.width,`Key`),a=l(t,e.width,`Value`),d=s(12,o(`Scaled QKᵀ`,13,2,2,r,i)),f=c(3,n,l(o(`Attention`,14,2,e.width,d,a),e.width,`Projection`));g=c(3,f,l(u(l(s(11,f),2*e.width,`Expand`)),e.width,`Contract`))}else e.model===`CNN`&&(g=o(`1D patches`,16,2,g.cols*3,g)),g=l(g,e.width),e.model!==`Deep linear`&&(g=u(g)),e.model===`Residual`&&t>0&&(g=c(3,g,n))}g.rows>1&&(g=o(`Token mean`,15,1,g.cols,g)),g=l(g,1,`Readout`)}if(g.rows!==1||g.cols!==1||!i)throw Error(`Expected a scalar output with at least one trainable layer`);let _=g.id;g.name=`Logits`,m.set(`out`,g),m.set(`y`,f);let v=e.loss===`Custom`?h(e.objective):e.loss===`MSE`?s(18,c(3,s(7,g),s(20,f))):c(17,g,f);if(v.cols!==1||v.rows!==1)throw Error(`Objective must return one value per example`);o(`Mean loss`,19,1,1,v);let y=Math.max(512,e.size),b=e.precision===`FP64`?8:4,x=t.reduce((e,t)=>e+t.rows*t.cols*(t.op===1?4:t.op===19?2:2*y),0),S=x*b,C=e.probeFormat===`Same`?b:e.probeFormat===`FP64`?8:4,w=e.probe?x*C*(C===b?2:3)+i*8*(e.iters+3):0,T=i*b*3*(e.steps+1);if(S+w>125e7)throw Error(`Graph and probes exceed 1.25 GB. Lower width, depth, samples or Lanczos iterations.`);if(e.record===`Full`&&T>256e6)throw Error(`Full history exceeds 256 MB. Choose checkpoints or replay.`);return{nodes:t,params:r,count:i,output:_,layers:a,bytes:S,traceBytes:T,probeBytes:w}}let h;async function g(e){return h??=fetch(self.location.origin+`/webrun/engine.wasm`).then(async e=>{if(!e.ok)throw Error(`Missing engine.wasm. Run npm run wasm.`);return WebAssembly.compile(await e.arrayBuffer())}),new v(e,(await WebAssembly.instantiate(await h)).exports)}function _(e,t){if(e.record===`Full`)return 1;if(e.record===`Replay`)return e.steps;let n=t.traceBytes/(e.steps+1);return e.record===`Auto`&&t.traceBytes<32e6?1:Math.max(10,Math.ceil(e.steps/Math.max(1,Math.floor(64e6/n)-1)))}var v=class{c;w;graph;train;test;Array;format;custom;probeEngine;constructor(e,t){this.c=e,this.w=t,this.graph=m(e),this.Array=e.precision===`FP64`?Float64Array:Float32Array,this.format=Math.max(0,i.slice(0,-1).indexOf(e.precision)),this.train=u(e),this.test=u(e,!0),e.optimizer===`Custom`&&(this.custom=function(e){let t=e.match(/\d*\.?\d+(?:e[+-]?\d+)?|[a-z]+|[^\s]/gi)??[];if(t.length>100)throw Error(`Update expression too long`);let n=0;function r(e=0){let i=t[n++],a;if(i===`(`){if(a=r(),t[n++]!==`)`)throw Error(`Missing )`)}else if(i===`-`){let e=r(3);a=t=>-e(t)}else if([`lr`,`g`,`w`,`m`,`decay`,`t`,`beta`].includes(i))a=e=>e[i];else if(Number.isFinite(Number(i)))a=()=>Number(i);else throw Error(`Expected lr, g, w, m, decay, beta, t or number`);for(;n<t.length;){let i=t[n],o=[`+`,`-`].includes(i)?1:[`*`,`/`].includes(i)?2:0;if(o<=e)break;n++;let s=a,c=r(o);a=e=>i===`+`?s(e)+c(e):i===`-`?s(e)-c(e):i===`*`?s(e)*c(e):s(e)/c(e)}return a}let i=r();if(n!==t.length)throw Error(`Unexpected token in update`);return i}(e.update)),t.reset(+(this.Array===Float64Array),i.indexOf(e.actFormat),i.indexOf(e.gradFormat));for(let n of this.graph.nodes)t.node(n.op,n.from[0]??0,n.from[1]??0,n.rows,n.cols,Math.max(512,e.size));this.load(function(e,t){let n=new(e.precision===`FP64`?Float64Array:Float32Array)(t.count*3),r=l(e.seed);for(let i of t.params){if(i.name.startsWith(`b`))continue;let t=e.scale*Math.sqrt(6/(i.rows+(e.init===`Xavier`?i.cols:0)));for(let a=0;a<i.rows*i.cols;a++)n[i.offset+a]=e.init===`Normal`?e.scale*Math.sqrt(-2*Math.log(1-r())/i.rows)*Math.cos(2*Math.PI*r()):(r()*2-1)*t}return{t:0,buf:n}}(e,this.graph)),t.round_weights(this.format)}view(e,t=0,n=1){return new this.Array(this.w.memory.buffer,this.w.ptr(e.id,t),e.rows*e.cols*(e.op===1||e.op===19?1:n))}state(e){let t=this.graph.count,n=new this.Array(t*3);for(let e of this.graph.params)for(let[r,i]of[0,2,3].entries())n.set(this.view(e,i),e.offset+r*t);return{t:e,buf:n}}load({buf:e}){let t=this.graph.count;if(e.length!==3*t)throw Error(`Incompatible checkpoint`);for(let n of this.graph.params)for(let[r,i]of[0,2,3].entries()){let a=n.offset+r*t;this.view(n,i).set(e.subarray(a,a+n.rows*n.cols))}}feed(e,t){let n=t?.length??e.length,r=this.view(this.graph.nodes[0],0,n),i=this.view(this.graph.nodes[1],0,n);for(let a=0;a<n;a++){let[n,o,s]=e[t?t[a]:a];r[a*2]=n,r[a*2+1]=o,i[a]=s}}grad(e){let t=f(this.c,e);return this.feed(this.train,t),this.w.run(t.length,this.graph.nodes.length-1,1)}update(e){let t=this.c,n=c(t,e);if(!this.custom)return this.w.step(r.indexOf(t.optimizer),n,t.momentum,t.decay,e+1,this.format);let i=0,a=0,o={w:0,m:0,g:0,beta:t.momentum,t:e,decay:t.decay,lr:n};for(let e of this.graph.params){let t=this.view(e),n=this.view(e,1),r=this.view(e,2),i=this.view(e,3);for(let e=0;e<t.length;e++){o.w=t[e],o.g=n[e],o.m=r[e];let s=this.custom(o);i[e]=s===0?NaN:t[e],r[e]=o.beta*r[e]+n[e],t[e]-=s,s!==0&&a++}}this.w.round_weights(this.format);for(let e of this.graph.params){let t=this.view(e),n=this.view(e,3);for(let e=0;e<t.length;e++)n[e]===t[e]&&i++;n.fill(0)}return i/Math.max(1,a)}row(e,t){let n=this.grad(e),r=Array(this.graph.layers).fill(0),i=0;for(let e of this.graph.params)r[e.layer-1]+=this.w.sumsq(e.id,1,1),i+=this.w.sumsq(e.id,0,1);return{t:e,loss:n,grad:Math.sqrt(r.reduce((e,t)=>e+t,0)),layers:r.map(Math.sqrt),weight:Math.sqrt(i),stalled:t}}async extra(e){let{c:t,graph:n}=this;if(e.t%t.valid===0||e.t===t.steps){this.feed(this.test),e.val=this.w.run(t.size,n.nodes.length-1,0);let r=0,i=this.view(n.nodes[n.output],0,t.size);for(let e=0;e<t.size;e++)r+=Number(+(i[e]>0)===this.test[e][2]);e.acc=r/t.size}if(t.probe&&(e.t%t.probe===0||e.t===t.steps)){let n=t.probeSize||t.size,r=t.probeFormat===`FP64`||t.probeFormat===`Same`&&t.precision===`FP64`,i=this;r!==(this.Array===Float64Array)&&(i=this.probeEngine??=await g({...t,precision:r?`FP64`:`FP32`,actFormat:`FP32`,gradFormat:`FP32`,record:`Replay`}),i.load(this.state(e.t))),i.feed(i.train);let a=i.w.curvature(n,t.iters),[o,s,c]=new Float64Array(i.w.memory.buffer,a,3);Object.assign(e,{lambda:o,residual:s,iters:c})}}inspect(e,t,n,r,i,a){this.load(e);for(let n=e.t;n<t;n++)this.grad(n),this.update(n);let{c:o,graph:s}=this,c=s.count>1e6?18:s.count>15e4?38:s.count>2e4?64:104,l;if(i){l=new Float32Array(c*c);for(let e=0;e<l.length;e+=512){let t=Math.min(l.length-e,512),n=this.view(s.nodes[0],0,t);for(let r=0;r<t;r++)n[2*r]=4.4*((e+r)%c/(c-1)-.5),n[2*r+1]=4.4*(.5-Math.floor((e+r)/c)/(c-1));this.w.run(t,s.output,0);let r=this.view(s.nodes[s.output],0,t);for(let n=0;n<t;n++)l[e+n]=1/(1+Math.exp(-r[n]))}}let u=this.grad(t),d=s.nodes[n]??s.nodes[0],p=o.batch,m={t,surface:l,side:c,loss:u,ids:f(o,t),node:d.id,v:this.view(d,0,p).slice(),g:this.view(d,1,p).slice(),stats:s.nodes.map(e=>{let t=this.view(e,0,p).length;return{v:Math.sqrt(this.w.sumsq(e.id,0,p)/t),g:Math.sqrt(this.w.sumsq(e.id,1,p)/t)}}),edges:[],from:e.t,source:r};if(a&&d.op===2){let e=d.from.map(e=>this.view(s.nodes[e],0,p));e.reduce((e,t)=>e+t.length,0)<=1e6&&(m.operands=e.map(e=>e.slice()))}if(d.op===1&&(m.m=this.view(d,2).slice(),m.s=this.view(d,3).slice()),a)for(let e of s.nodes)e.from.forEach((t,n)=>{if(t!==d.id)return;let r=this.w.edge(e.id,n,p);m.edges.push({id:e.id,side:n,value:new this.Array(this.w.memory.buffer,r,m.g.length).slice()})});return m}},y=`// One z slice per independent model. Offsets are in words except for the
// dynamic uniform offset. One slot describes one step in the submitted chunk.
struct Command {
  batch: u32, lanes: u32, params: u32, features: u32,
  inputs: u32, outputs: u32, x: u32, y: u32,
  param: u32, layer: u32, depth: u32, activation: u32,
  slot: u32, bf16: u32, adam: u32, loss: u32,
}

struct Settings {
  rate: f32, beta: f32, decay: f32, correction1: f32, correction2: f32,
}

@group(0) @binding(0) var<uniform> c: Command;
@group(0) @binding(1) var<storage, read_write> state: array<f32>;
@group(0) @binding(2) var<storage, read_write> signal: array<f32>;
@group(0) @binding(3) var<storage, read_write> delta: array<f32>;
@group(0) @binding(4) var<storage, read> samples: array<f32>;
@group(0) @binding(5) var<storage, read> config: array<Settings>;
@group(0) @binding(6) var<storage, read_write> scratch: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> metrics: array<vec4f>;

fn roundWeight(x: f32) -> f32 {
  if c.bf16 == 0u { return x; }
  // Bias by half a BF16 unit minus one plus the retained low bit for ties to even.
  let v = bitcast<u32>(x);
  return bitcast<f32>((v + 32767u + ((v >> 16u) & 1u)) & 0xffff0000u);
}

fn sigmoid(x: f32) -> f32 { return 1. / (1. + exp(-x)); }

fn activation(x: f32) -> f32 {
  switch c.activation {
    case 0u: { return tanh(x); }
    case 1u: { return max(0., x); }
    case 3u: { return sigmoid(x); }
    default: { return x; }
  }
}

fn derivative(y: f32) -> f32 {
  switch c.activation {
    case 0u: { return 1. - y * y; }
    case 1u: { return select(0., 1., y > 0.); }
    case 3u: { return y * (1. - y); }
    default: { return 1.; }
  }
}

fn feature(lane: u32, b: u32) -> u32 {
  return (lane * c.batch + b) * c.features;
}

fn inputSlot(lane: u32, b: u32) -> u32 {
  return ((c.slot * c.lanes + lane) * c.batch + b) * 3u;
}

@compute @workgroup_size(8, 8)
fn forward(@builtin(global_invocation_id) id: vec3u) {
  let j = id.x;
  let b = id.y;
  let lane = id.z;
  if j >= c.outputs || b >= c.batch { return; }

  let offset = lane * c.params * 3u + c.param;
  let f = feature(lane, b);
  let t = inputSlot(lane, b);
  var z = state[offset + c.inputs * c.outputs + j];
  for (var i = 0u; i < c.inputs; i++) {
    var x = signal[f + c.x + i];
    if c.layer == 0u { x = samples[t + i]; }
    z += x * state[offset + i * c.outputs + j];
  }

  if c.layer + 1u == c.depth {
    let label = samples[t + 2u];
    let y = sigmoid(z);
    var cost = max(z, 0.) - label * z + log(1. + exp(-abs(z)));
    var grad = y - label;
    if c.loss == 1u {
      cost = grad * grad;
      grad *= 2. * y * (1. - y);
    }
    signal[f + c.y] = cost;
    delta[f + c.y] = grad / f32(c.batch);
  } else {
    signal[f + c.y + j] = activation(z);
  }
}

// The preceding layer needs its adjoint before update can overwrite this layer.
@compute @workgroup_size(8, 8)
fn backward(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  let b = id.y;
  let lane = id.z;
  if i >= c.inputs || b >= c.batch { return; }

  let f = feature(lane, b);
  let w = lane * 3u * c.params + c.param + i * c.outputs;
  var g = 0.;
  for (var j = 0u; j < c.outputs; j++) {
    g += delta[f + c.y + j] * state[w + j];
  }
  delta[f + c.x + i] = g * derivative(signal[f + c.x + i]);
}

// One invocation per parameter. Biases follow the weight matrix contiguously.
@compute @workgroup_size(128)
fn update(@builtin(global_invocation_id) id: vec3u) {
  let k = id.x;
  let lane = id.z;
  if k >= (c.inputs + 1u) * c.outputs { return; }

  let i = k / c.outputs;
  let j = k % c.outputs;
  var grad = 0.;
  for (var b = 0u; b < c.batch; b++) {
    let f = feature(lane, b);
    var x = 1.;
    if i < c.inputs {
      if c.layer == 0u { x = samples[inputSlot(lane, b) + i]; }
      else { x = signal[f + c.x + i]; }
    }
    grad += delta[f + c.y + j] * x;
  }

  let idx = lane * c.params * 3u + c.param + k;
  let opt = config[c.slot * c.lanes + lane];
  let w = state[idx];
  let old = state[idx + c.params];
  var change = 0.;
  if c.adam == 1u {
    let m = old * opt.beta + grad * (1. - opt.beta);
    let v = state[idx + c.params * 2u] * 0.999 + 0.001 * grad * grad;
    state[idx + c.params] = m;
    state[idx + c.params * 2u] = v;
    change = opt.rate * (m / opt.correction1 / (sqrt(v / opt.correction2) + 1e-8) + opt.decay * w);
  } else {
    let m = old * opt.beta + grad + opt.decay * w;
    state[idx + c.params] = m;
    change = opt.rate * m;
  }
  let newW = roundWeight(w - change);
  state[idx] = newW;
  scratch[lane * c.params + c.param + k] = vec4f(
    grad * grad, w * w,
    select(0., 1., change != 0. && newW == w),
    select(0., 1., change != 0.)
  );
}

// Each layer emits four scalars per run. A final reduction stores batch loss.
var<workgroup> tmp: array<vec4f, 128>;
@compute @workgroup_size(128)
fn reduce(@builtin(local_invocation_index) i: u32, @builtin(workgroup_id) group: vec3u) {
  let lane = group.z;
  var v = vec4f(0.);
  if c.layer == c.depth {
    for (var j = i; j < c.batch; j += 128u) {
      v.x += signal[feature(lane, j) + c.y] / f32(c.batch);
    }
  } else {
    for (var k = i; k < (c.inputs + 1u) * c.outputs; k += 128u) {
      v += scratch[lane * c.params + c.param + k];
    }
  }

  tmp[i] = v;
  workgroupBarrier();
  for (var s = 64u; s > 0u; s = s / 2u) {
    if i < s { tmp[i] += tmp[i + s]; }
    workgroupBarrier();
  }
  if i == 0u {
    metrics[(c.slot * c.lanes + lane) * (c.depth + 1u) + c.layer] = tmp[0];
  }
}
`;function b(e){return[`MLP`,`Linear`,`Deep linear`].includes(e.model)&&[`FP32`,`BF16`].includes(e.precision)&&e.actFormat===`FP32`&&e.gradFormat===`FP32`&&[`SGD`,`AdamW`].includes(e.optimizer)&&e.loss!==`Custom`&&(e.model!==`MLP`||[0,1,3,5].includes(n.indexOf(e.activation)))}function x(e,t){let n=t.count*48+e.batch*(16+8*e.width*e.depth+192);return Math.min(32,Math.floor(12e7/n))}async function S(){let e=await navigator.gpu?.requestAdapter();if(!e)throw Error(`WebGPU is unavailable on this browser or device.`);let t=await e.requestDevice(),n=t.createShaderModule({code:y}),r=(await n.getCompilationInfo()).messages.filter(e=>e.type===`error`);if(r.length)throw Error(r.map(e=>e.lineNum+` `+e.message).join(`; `));let i=t.createBindGroupLayout({entries:Array.from({length:8},(e,t)=>({binding:t,visibility:GPUShaderStage.COMPUTE,buffer:t===0?{hasDynamicOffset:!0,type:`uniform`}:{type:t===4||t===5?`read-only-storage`:`storage`}}))}),a=t.createPipelineLayout({bindGroupLayouts:[i]});return{dev:t,pipes:await Promise.all([`forward`,`backward`,`update`,`reduce`].map(e=>t.createComputePipelineAsync({layout:a,compute:{module:n,entryPoint:e}}))),group:i}}var C=class{ctx;configs;graph;resources=[];buffers;bindings;sets=[];plan=[];samples;stateSize;metricSize;read;stateRead;constructor(e,t,r,i){this.ctx=e,this.configs=t,this.graph=r;let{dev:a,group:o}=e,s=t[0],c=t.length,{layers:l,count:d}=r,f=s.batch,p=3+(l-1)*s.width;this.stateSize=d*c*3,this.metricSize=c*(l+1)*4,this.samples=t.map(e=>u(e));let m=Math.max(256,a.limits.minUniformBufferOffsetAlignment),h=GPUBufferUsage,g=(e,t=h.STORAGE|h.COPY_SRC|h.COPY_DST)=>{let n=a.createBuffer({size:e*4,usage:t});return this.resources.push(n),n},_=new Uint32Array(16*(l+1)*m/4);for(let e=0;e<16;e++)for(let t=0;t<=l;t++){let i=Math.min(l-1,t),a=r.params[2*i],o=i===0?0:2+(i-1)*s.width,u=(e*(l+1)+t)*m;_.set([f,c,d,p,a.rows,a.cols,o,o+a.rows,a.offset,t,l,s.model===`MLP`?n.indexOf(s.activation):5,e,+(s.precision===`BF16`),+(s.optimizer===`AdamW`),+(s.loss===`MSE`)],u/4),e===0&&this.sets.push(u)}for(let e=0;e<l;e++){let t=r.params[2*e];this.plan.push({pipe:0,x:Math.ceil(t.cols/8),y:Math.ceil(f/8),offset:this.sets[e]})}for(let e=l-1;e>=0;e--){let t=r.params[2*e];e>0&&this.plan.push({pipe:1,x:Math.ceil(t.rows/8),y:Math.ceil(f/8),offset:this.sets[e]}),this.plan.push({pipe:2,x:Math.ceil((t.rows+1)*t.cols/128),y:1,offset:this.sets[e]}),this.plan.push({pipe:3,x:1,y:1,offset:this.sets[e]})}this.plan.push({pipe:3,x:1,y:1,offset:this.sets[l]}),this.buffers=[g(_.length,h.UNIFORM|h.COPY_DST),g(this.stateSize),g(f*c*p),g(f*c*p),g(f*3*c*16),g(5*c*16),g(d*4*c),g(this.metricSize*16)],this.read=g(this.metricSize*16,h.MAP_READ|h.COPY_DST),this.stateRead=g(this.stateSize,h.MAP_READ|h.COPY_DST),this.bindings=a.createBindGroup({layout:o,entries:this.buffers.map((e,t)=>({binding:t,resource:{buffer:e,size:t===0?64:void 0}}))}),a.queue.writeBuffer(this.buffers[0],0,_),i.forEach(({buf:e},t)=>a.queue.writeBuffer(this.buffers[1],t*d*12,e))}async advance(e,t,n){let{dev:r,pipes:i}=this.ctx,a=this.configs,o=a.length,s=a[0].batch,l=new Float32Array(s*3*t*o),u=new Float32Array(5*t*o),d=r.createCommandEncoder(),p=d.beginComputePass();for(let n=0;n<t;n++){a.forEach((t,r)=>{let i=n*o+r,a=f(t,e+n);for(let e=0;e<s;e++)l.set(this.samples[r][a[e]],(i*s+e)*3);u.set([c(t,e+n),t.momentum,t.decay,1-t.momentum**(e+n+1),1-.999**(e+n+1)],i*5)});for(let e of this.plan)p.setPipeline(i[e.pipe]),p.setBindGroup(0,this.bindings,[n*(this.sets.at(-1)+this.sets[1])+e.offset]),p.dispatchWorkgroups(e.x,e.y,o)}p.end();let m=this.metricSize*t*4;d.copyBufferToBuffer(this.buffers[7],0,this.read,0,m),n&&d.copyBufferToBuffer(this.buffers[1],0,this.stateRead,0,this.stateSize*4),r.queue.writeBuffer(this.buffers[4],0,l),r.queue.writeBuffer(this.buffers[5],0,u),r.queue.submit([d.finish()]),await Promise.all([this.read.mapAsync(GPUMapMode.READ,0,m),n?this.stateRead.mapAsync(GPUMapMode.READ):void 0]);let h=new Float32Array(this.read.getMappedRange(0,m)),g=n?new Float32Array(this.stateRead.getMappedRange()):null,_=a.map((n,r)=>{let i=[];for(let n=0;n<t;n++){let t=0,a=0,s=0,c=0,l=[],u=(n*o+r)*(this.graph.layers+1)*4;for(let e=0;e<this.graph.layers;e++,u+=4)l.push(Math.sqrt(h[u])),t+=h[u],a+=h[u+1],s+=h[u+2],c+=h[u+3];i.push({t:e+n,loss:h[u],grad:Math.sqrt(t),layers:l,weight:Math.sqrt(a),stalled:s/Math.max(1,c)})}let a=this.graph.count*3;return{rows:i,state:g?{t:e+t,buf:g.slice(r*a,(r+1)*a)}:null}});return this.read.unmap(),g&&this.stateRead.unmap(),_}destroy(){for(let e of this.resources)e.destroy()}};const w=(e,t=[])=>self.postMessage(e,{transfer:t}),T=(e=0)=>new Promise(t=>setTimeout(t,e));let E=!1,D,O=!1,k=0;async function A(){for(await T();E;)await T(35)}function j(e){return Number.isFinite(e.loss)&&Number.isFinite(e.grad)&&Number.isFinite(e.val??0)&&Number.isFinite(e.weight??0)}async function M({id:e,c:t},n,r){let i=await g(t);r&&i.load(r);let a=_(t,i.graph),o=r?.t??0,s=performance.now(),c=s,l=[],u=[],d=0,f=t.precision===`FP64`?`WASM · FP64`:`WASM`;for(let r=o;r<=t.steps;r++){n||r!==o&&r!==t.steps&&r%a!==0||u.push(i.state(r));let p=i.row(r,d);j(p)&&await i.extra(p),l.push(p);let m=!j(p),h=m||r===t.steps;if(h||(d=i.update(r)),(h||performance.now()-c>50||!n&&r===o)&&((h||!n)&&(w({type:`progress`,id:e,rows:l,states:u,path:f,done:h,divergent:m,ms:performance.now()-s},u.map(e=>e.buf.buffer)),l=[],u=[]),await A(),c=performance.now()),h)break}}async function N(e,t,n){let r=e[0].c,i=performance.now(),a=await Promise.all(e.map(e=>g(e.c))),o=a.map(e=>n??e.state(0)),s=new C(D,e.map(e=>e.c),a[0].graph,o),c=o[0].t,l=r.record===`Full`?1:Math.max(8,_(r,a[0].graph)),u=e.map(()=>[]),d=/* @__PURE__ */ new Set,f=e.map(()=>0),p=e.map(()=>({}));try{for(;c<=r.steps;){let m=c===r.steps||c%l===0||c===(n?.t??0);for(let[e,t]of a.entries())if(!d.has(e)&&(c===r.steps||c%r.valid===0||r.probe&&c%r.probe===0)){t.load(o[e]);let n=c===r.steps?t.row(c,f[e]):{t:c};await t.extra(n),p[e]=n}let h=Math.min(r.steps,c+16),g=e=>e===r.steps||e%r.valid===0||r.probe&&e%r.probe===0||!t&&e%l===0;for(let e=c+1;e<h;e++)if(g(e)){h=e;break}let _=c<r.steps?await s.advance(c,h-c,!!g(h)):null;for(let[n,a]of e.entries()){if(d.has(n))continue;let s=_?_[n].rows:[p[n]];if(_&&Object.assign(s[0],p[n]),p[n]={},_)for(let e of s){let t=e.stalled;e.stalled=f[n],f[n]=t}let l=s.findIndex(e=>!j(e));l!==-1&&(s.splice(l+1),d.add(n));let h=c===r.steps||l!==-1,g=!t&&m?[o[n]]:[];u[n].push(...s),(h||!t)&&(w({type:`progress`,id:a.id,rows:u[n],states:g,path:`WebGPU`,done:h,divergent:l!==-1,ms:performance.now()-i,lanes:e.length},g.map(e=>e.buf.buffer)),u[n]=[]),_?.[n].state&&(o[n]=_[n].state)}if(c===r.steps||d.size===e.length)break;c=h,await A()}}finally{s.destroy()}}async function P(e,t,n,r=!0){let i=/* @__PURE__ */ new Map;for(let n of e){let e=s(n.c);n.c=t?{...e,record:`Replay`}:e;let r=JSON.stringify([e.backend,e.model,e.depth,e.width,e.activation,e.batch,e.steps,e.precision,e.loss,e.optimizer,e.probe,e.valid,e.size,e.iters,e.probeFormat,e.gradFormat,e.actFormat]);i.has(r)||i.set(r,[]),i.get(r).push(n)}for(let e of i.values()){let r=e[0].c;try{let i=m(r),a=Math.min(x(r,i),Math.max(1,Math.floor(2e8/(i.bytes+i.probeBytes)))),o=b(r)&&a>0;if(r.backend===`WebGPU`&&!o)throw Error(`WebGPU supports dense FP32/BF16 models with SGD or AdamW, standard loss and Tanh, ReLU, Sigmoid or Identity. Choose Auto for WASM fallback.`);let s=o&&(r.backend===`WebGPU`||r.backend===`Auto`&&(e.length>=4||i.count>=8192));if(s&&!D&&!O)try{D=await S(),D.dev.lost.then(()=>{D=void 0,O=!0})}catch(e){if(O=!0,w({type:`fallback`,message:String(e)}),r.backend===`WebGPU`)throw e}if(r.backend===`WebGPU`&&!D)throw Error(`WebGPU unavailable. Select Auto or WASM.`);for(;e.length;){let i=e.splice(0,s&&D?a:1);await A(),w({type:`active`,ids:i.map(e=>e.id)});try{s&&D?await N(i,t,n):await M(i[0],t,n)}catch(e){if(s&&r.backend===`Auto`){O=!0,D=void 0,w({type:`fallback`,message:String(e)});for(let e of i)w({type:`restart`,id:e.id}),await M(e,t,n)}else w({type:`error`,ids:i.map(e=>e.id),message:String(e)})}}}catch(t){w({type:`error`,ids:e.map(e=>e.id),message:String(t)})}}r&&w({type:`end`})}let F;self.onmessage=async({data:e})=>{if(e.type===`pause`)E=e.value;else if(e.type===`view`||e.type===`fork`){let t=++k;try{let n=JSON.stringify(e.c);if(F&&F.key===n||(F={key:n,m:await g(s(e.c))}),t!==k)return;let r=F.m,i=e.start??r.state(0),a=r.inspect(i,e.t,e.id,e.path,e.surface,e.edges);if(e.type===`fork`)w({type:`fork`,state:r.state(e.t),key:e.key});else{let t=[a.v,a.g,a.m,a.s,a.surface,...a.operands??[],...a.edges.map(e=>e.value)];w({type:`view`,result:a,key:e.key},t.flatMap(e=>e?[e.buffer]:[]))}}catch(t){w({type:`inspectError`,message:String(t),key:e.key})}}else try{E=!1,e.prioritize&&await P(e.list.slice(0,48),e.sweep,e.start,!1),await P(e.prioritize?e.list.slice(48):e.list,e.sweep,e.start)}catch(t){w({type:`error`,ids:e.list.map(e=>e.id),message:String(t)}),w({type:`end`})}};