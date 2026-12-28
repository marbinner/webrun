const e=[`Moons`,`Circles`,`Spirals`,`XOR`,`Teacher`],t=[`MLP`,`Residual`,`Linear`,`Deep linear`,`CNN`,`Transformer`,`Custom`],n=[`Tanh`,`ReLU`,`SiLU`,`Sigmoid`,`Sin`,`Identity`],r=[`SGD`,`AdamW`,`RMSProp`,`AdaGrad`,`Custom`],i=[`FP32`,`BF16`,`FP16`,`FP8 E4M3`,`FP8 E5M2`,`INT8`,`FP64`],a=[...i,`BF16 + master`,`BF16 stochastic`,`FP16 + master`,`FP8 E4M3 + master`,`FP8 E5M2 + master`],o=e=>e.endsWith(` + master`),s={dataset:{title:`Dataset`,options:e},model:{title:`Architecture`,options:t},width:{title:`Width`,min:1,max:4096,int:!0},depth:{title:`Hidden layers`,min:1,max:16,int:!0},activation:{title:`Activation`,options:n},optimizer:{title:`Optimizer`,options:r},lr:{title:`Learning rate`,min:1e-8,max:100},momentum:{title:`Momentum`,min:0,max:.99999},steps:{title:`Steps`,min:1,max:1e4,int:!0},batch:{title:`Batch size`,min:1,max:4096,int:!0},seed:{title:`Seed`,min:0,max:99999999,int:!0},precision:{title:`Precision`,options:a},decay:{title:`Weight decay`,min:0,max:1},noise:{title:`Noise`,min:0,max:1},size:{title:`Training samples`,min:16,max:4096,int:!0},dataSeed:{title:`Data seed`,min:0,max:99999999,int:!0},init:{title:`Initialization`,options:[`Xavier`,`He`,`Normal`]},scale:{title:`Init scale`,min:.001,max:10},loss:{title:`Objective`,options:[`Cross-entropy`,`MSE`,`Custom`]},schedule:{title:`Schedule`,options:[`Constant`,`Cosine`,`Linear`]},backend:{title:`Device`,options:[`Auto`,`WASM`,`WebGPU`]},record:{title:`Recording`,options:[`Auto`,`Full`,`Checkpoints`,`Replay`]},probe:{title:`Hessian every`,min:0,max:1e4,int:!0},iters:{title:`Lanczos iterations`,min:2,max:24,int:!0},probeSize:{title:`Probe samples`,min:0,max:4096,int:!0},valid:{title:`Validate every`,min:1,max:1e4,int:!0},actFormat:{title:`Activation storage`,options:i.slice(0,-1)},gradFormat:{title:`Adjoint storage`,options:i.slice(0,-1)},probeFormat:{title:`Probe arithmetic`,options:[`Same`,`FP32`,`FP64`]}},c={dataset:`Moons`,model:`MLP`,width:32,depth:2,activation:`Tanh`,optimizer:`AdamW`,lr:.012,momentum:.9,steps:300,batch:64,seed:7,precision:`FP32`,decay:0,noise:.14,size:512,dataSeed:17,init:`Xavier`,scale:1,loss:`Cross-entropy`,schedule:`Constant`,backend:`Auto`,record:`Auto`,probe:25,iters:8,probeSize:128,valid:10,actFormat:`FP32`,gradFormat:`FP32`,probeFormat:`Same`,graph:`h1 = tanh(dense(x, 32))
h2 = tanh(dense(h1, 32))
out = dense(h2, 1)`,objective:`square(add(sigmoid(out), neg(y)))`,update:`lr * (g + decay * w)`};function l(e){if(!e||typeof e!=`object`||Array.isArray(e))throw Error(`Expected an experiment object`);let t={...c,...e};for(let e of Object.keys(t)){if(!Object.hasOwn(c,e))throw Error(`Unknown field `+e);let n=t[e],r=s[e];if(!r){if(typeof n!=`string`||n.length>8e3)throw Error(`Invalid `+e)}else if(`options`in r){if(!r.options.includes(n))throw Error(`Invalid `+r.title)}else if(typeof n!=`number`||!Number.isFinite(n)||n<r.min||n>r.max||`int`in r&&!Number.isInteger(n))throw Error(`${r.title} must be ${r.min}–${r.max}${`int`in r?` (integer)`:``}`)}if(t.precision===`FP64`&&(t.actFormat!==`FP32`||t.gradFormat!==`FP32`))throw Error(`FP64 uses full precision throughout. Reset the activation and adjoint overrides.`);if(t.batch>t.size)throw Error(`Batch size exceeds training set`);if(t.probe&&t.probeSize>t.size)throw Error(`Probe samples exceed training set. Set 0 for full data.`);return t}function u(e,t){let n=t/e.steps;return e.lr*(e.schedule===`Cosine`?(1+Math.cos(Math.PI*n))/2:e.schedule===`Linear`?1-n:1)}function d(e){let t=e|0;return()=>{t=t+0x6d2b79f5|0;let e=Math.imul(t^t>>>15,1|t);return(((e^=e+Math.imul(e^e>>>7,61|e))^e>>>14)>>>0)/4294967296}}function f(e,t=!1){let n=d(e.dataSeed+(t?79219:0)),r=()=>Math.sqrt(-2*Math.log(1-n()))*Math.cos(2*Math.PI*n()),i=[];for(let t=0;t<e.size;t++){let a=t%2,o=a?1:-1,s=0,c=0,l=n(),u=l*Math.PI;if(e.dataset===`Moons`&&(s=(Math.cos(u)-.5)*o,c=(Math.sin(u)-.25)*o*1.35),e.dataset===`Circles`){let e=a?1.36:.65;s=Math.cos(u*2)*e,c=Math.sin(u*2)*e}if(e.dataset===`Spirals`&&(u=l*1.45*Math.PI+a*Math.PI,s=Math.cos(u)*(.12+1.5*l),c=Math.sin(u)*(.12+1.5*l)),e.dataset===`XOR`||e.dataset===`Teacher`){s=3.2*l-1.6,c=3.2*n()-1.6;let t=e.dataset===`XOR`?s*c:Math.tanh(3*s-2*c)+Math.tanh(-4*s-c+1.1)+Math.tanh(4*c-.7);a=Number(t>0)}i.push([s+r()*e.noise,c+r()*e.noise,a])}return i}const p=/* @__PURE__ */ new WeakMap;function m(e,t){let n=e.batch*t,r=[],i=Math.floor(n/e.size),a=n%e.size;for(;r.length<e.batch;){let t=p.get(e);if(!t||t.epoch!==i){let n=Array.from({length:e.size},(e,t)=>t),r=d(e.seed+1337+Math.imul(i,0x9e3779b9));if(e.batch!==e.size)for(let t=e.size-1;t>0;t--){let e=Math.floor(r()*(t+1));[n[t],n[e]]=[n[e],n[t]]}t={epoch:i,order:n},p.set(e,t)}r.push(...t.order.slice(a,a+e.batch-r.length)),a=0,i++}return r}e.slice(0,3),Array.from({length:6},(e,t)=>.001*1e3**(t/5)),{...c};const h=[`Input`,`Parameter`,`MatMul`,`Add`,`Multiply`,`Tanh`,`ReLU`,`Sigmoid`,`SiLU`,`Sin`,`Identity`,`Layer norm`,`Softmax`,`Scaled QKᵀ`,`Attention × V`,`Mean pool`,`1D patches`,`Logit BCE`,`Square`,`Mean`,`Negate`,`Exp`,`Log`];function g(e){let t=[],n=[],r=0,i=0;function a(e,a,o,s,...c){if(!Number.isInteger(s)||s<1||s>16384||t.length>300)throw Error(`Invalid tensor shape or graph too large`);let l={id:t.length,name:e,op:a,rows:o,cols:s,from:c.map(e=>e.id),layer:i,offset:r};return a===1&&(n.push(l),r+=o*s),t.push(l),l}let s=(e,t,n=h[e])=>a(n,e,t.rows,t.cols,t);function c(e,t,n){if(t.rows!==n.rows||t.cols!==n.cols)throw Error(h[e]+` expects matching shapes`);return a(h[e],e,t.rows,t.cols,t,n)}function l(e,t,n=`Dense `+(i+1)){i++;let r=a(`W`+i,1,e.cols,t),o=a(n,2,e.rows,t,e,r),s=a(`b`+i,1,1,t);return a(`Bias `+i,3,e.rows,t,o,s)}function u(t){return s(h.indexOf(e.activation),t)}let d=a(`Features`,0,1,2),f=a(`Labels`,0,1,1),p=/* @__PURE__ */ new Map([[`x`,d]]);function m(e){let t=e.match(/[a-zA-Z_]\w*|\d+|[^\s]/g)??[],n=0;function r(r){if(t[n++]!==r)throw Error(`Expected `+r+` in `+e)}function i(e){if(e>40)throw Error(`Expression nesting exceeds 40`);let a=t[n++],o=p.get(a);if(o)return o;r(`(`);let u=i(e+1),d;if(a===`dense`){r(`,`);let e=Number(t[n++]);if(e>4096)throw Error(`Maximum layer width is 4096`);d=l(u,e)}else if(a===`add`||a===`mul`)r(`,`),d=c(a===`add`?3:4,u,i(e+1));else{let e=[`tanh`,`relu`,`sigmoid`,`silu`,`sin`,`identity`,`norm`,`softmax`].indexOf(a),t=e>=0?5+e:{neg:20,square:18,exp:21,log:22}[a];if(!Number.isInteger(t))throw Error(`Unknown function `+a);d=s(t,u)}return r(`)`),d}let a=i(0);if(n!==t.length)throw Error(`Unexpected token `+t[n]);return a}let g=d;if(e.model===`Custom`){for(let t of e.graph.split(`
`).map(e=>e.trim()).filter(Boolean)){let e=t.match(/^([A-Za-z_]\w*)\s*=\s*(.+)$/);if(!e||p.has(e[1])||e[1]===`y`)throw Error(`Invalid or repeated name in `+t);let n=m(e[2]);p.set(e[1],n),n!==d&&(n.name=e[1])}if(!p.has(`out`))throw Error(`End the model with out = dense(…, 1)`);g=p.get(`out`)}else{(e.model===`CNN`||e.model===`Transformer`)&&(g=a(`2 tokens`,10,2,1,d)),e.model===`Transformer`&&(g=l(g,e.width,`Embedding`),g=a(`Position`,3,2,e.width,g,a(`Position table`,1,2,e.width)));for(let t=0;t<e.depth&&e.model!==`Linear`;t++){let n=g;if(e.model===`Transformer`){let t=s(11,g),r=l(t,e.width,`Query`),i=l(t,e.width,`Key`),o=l(t,e.width,`Value`),d=s(12,a(`Scaled QKᵀ`,13,2,2,r,i)),f=c(3,n,l(a(`Attention`,14,2,e.width,d,o),e.width,`Projection`));g=c(3,f,l(u(l(s(11,f),2*e.width,`Expand`)),e.width,`Contract`))}else e.model===`CNN`&&(g=a(`1D patches`,16,2,g.cols*3,g)),g=l(g,e.width),e.model!==`Deep linear`&&(g=u(g)),e.model===`Residual`&&t>0&&(g=c(3,g,n))}g.rows>1&&(g=a(`Token mean`,15,1,g.cols,g)),g=l(g,1,`Readout`)}if(g.rows!==1||g.cols!==1||!r)throw Error(`Expected a scalar output with at least one trainable layer`);let _=g.id;g.name=`Logits`,p.set(`out`,g),p.set(`y`,f);let v=e.loss===`Custom`?m(e.objective):e.loss===`MSE`?s(18,c(3,s(7,g),s(20,f))):c(17,g,f);if(v.cols!==1||v.rows!==1)throw Error(`Objective must return one value per example`);a(`Mean loss`,19,1,1,v);let y=Math.max(512,e.size),b=e.precision===`FP64`?8:4,x=t.reduce((e,t)=>e+t.rows*t.cols*(t.op===1?4:t.op===19?2:2*y),0),S=(x+(o(e.precision)?r:0))*b,C=e.probeFormat===`Same`?b:e.probeFormat===`FP64`?8:4,w=e.probe?x*C*(C===b?2:3)+r*8*(e.iters+3):0,T=r*b*(o(e.precision)?4:3)*(e.steps+1);if(S+w>125e7)throw Error(`Graph and probes exceed 1.25 GB. Lower width, depth, samples or Lanczos iterations.`);if(e.record===`Full`&&T>256e6)throw Error(`Full history exceeds 256 MB. Choose checkpoints or replay.`);return{nodes:t,params:n,count:r,output:_,layers:i,bytes:S,traceBytes:T,probeBytes:w}}let _;async function v(e){return _??=fetch(self.location.origin+`/webrun/engine.wasm`).then(async e=>{if(!e.ok)throw Error(`Missing engine.wasm. Run npm run wasm.`);return WebAssembly.compile(await e.arrayBuffer())}),new b(e,(await WebAssembly.instantiate(await _)).exports)}function y(e,t){if(e.record===`Full`)return 1;if(e.record===`Replay`)return e.steps;let n=t.traceBytes/(e.steps+1);return e.record===`Auto`&&t.traceBytes<32e6?1:Math.max(10,Math.ceil(e.steps/Math.max(1,Math.floor(64e6/n)-1)))}var b=class{c;w;graph;train;test;Array;format;kinds;custom;probeEngine;constructor(e,t){this.c=e,this.w=t,this.graph=g(e),this.Array=e.precision===`FP64`?Float64Array:Float32Array,this.format=(e=>Math.max(0,i.slice(0,-1).indexOf(e.replace(/( \+ master| stochastic)$/,``))))(e.precision),this.kinds=o(e.precision)?[0,2,3,4]:[0,2,3],this.train=f(e),this.test=f(e,!0),e.optimizer===`Custom`&&(this.custom=function(e){let t=e.match(/\d*\.?\d+(?:e[+-]?\d+)?|[a-z]+|[^\s]/gi)??[];if(t.length>100)throw Error(`Update expression too long`);let n=0;function r(e=0){let i=t[n++],a;if(i===`(`){if(a=r(),t[n++]!==`)`)throw Error(`Missing )`)}else if(i===`-`){let e=r(3);a=t=>-e(t)}else if([`lr`,`g`,`w`,`m`,`decay`,`t`,`beta`].includes(i))a=e=>e[i];else if(Number.isFinite(Number(i)))a=()=>Number(i);else throw Error(`Expected lr, g, w, m, decay, beta, t or number`);for(;n<t.length;){let i=t[n],o=[`+`,`-`].includes(i)?1:[`*`,`/`].includes(i)?2:0;if(o<=e)break;n++;let s=a,c=r(o);a=e=>i===`+`?s(e)+c(e):i===`-`?s(e)-c(e):i===`*`?s(e)*c(e):s(e)/c(e)}return a}let i=r();if(n!==t.length)throw Error(`Unexpected token in update`);return i}(e.update)),t.reset(+(this.Array===Float64Array),i.indexOf(e.actFormat),i.indexOf(e.gradFormat)),t.precision(o(e.precision)?1:e.precision===`BF16 stochastic`?2:0,e.seed);for(let n of this.graph.nodes)t.node(n.op,n.from[0]??0,n.from[1]??0,n.rows,n.cols,Math.max(512,e.size));this.load(function(e,t){let n=new(e.precision===`FP64`?Float64Array:Float32Array)(t.count*(o(e.precision)?4:3)),r=d(e.seed);for(let i of t.params){if(i.name.startsWith(`b`))continue;let t=e.scale*Math.sqrt(6/(i.rows+(e.init===`Xavier`?i.cols:0)));for(let a=0;a<i.rows*i.cols;a++)n[i.offset+a]=e.init===`Normal`?e.scale*Math.sqrt(-2*Math.log(1-r())/i.rows)*Math.cos(2*Math.PI*r()):(r()*2-1)*t}return{t:0,buf:n}}(e,this.graph)),t.round_weights(this.format)}view(e,t=0,n=1){return new this.Array(this.w.memory.buffer,this.w.ptr(e.id,t),e.rows*e.cols*(e.op===1||e.op===19?1:n))}state(e){let t=this.graph.count,n=new this.Array(t*this.kinds.length);for(let e of this.graph.params)for(let[r,i]of this.kinds.entries())n.set(this.view(e,i),e.offset+r*t);return{t:e,buf:n}}load({buf:e}){let t=this.graph.count;if(e.length!==this.kinds.length*t&&(this.kinds.length!==3||e.length!==4*t))throw Error(`Incompatible checkpoint`);for(let n of this.graph.params)for(let[r,i]of this.kinds.entries()){let a=n.offset+r*t;this.view(n,i).set(e.subarray(a,a+n.rows*n.cols))}}feed(e,t){let n=t?.length??e.length,r=this.view(this.graph.nodes[0],0,n),i=this.view(this.graph.nodes[1],0,n);for(let a=0;a<n;a++){let[n,o,s]=e[t?t[a]:a];r[a*2]=n,r[a*2+1]=o,i[a]=s}}grad(e){let t=m(this.c,e);return this.feed(this.train,t),this.w.run(t.length,this.graph.nodes.length-1,1)}update(e){let t=this.c,n=u(t,e);if(!this.custom)return this.w.step(r.indexOf(t.optimizer),n,t.momentum,t.decay,e+1,this.format);let i={w:0,m:0,g:0,beta:t.momentum,t:e,decay:t.decay,lr:n};for(let e of this.graph.params){let n=this.view(e,o(t.precision)?4:0),r=this.view(e,1),a=this.view(e,2),s=this.view(e,3);for(let e=0;e<n.length;e++)i.w=n[e],i.g=r[e],i.m=a[e],s[e]=this.custom(i)}return this.w.step(4,n,t.momentum,t.decay,e+1,this.format)}row(e,t){let n=this.grad(e),r=Array(this.graph.layers).fill(0),i=0;for(let e of this.graph.params)r[e.layer-1]+=this.w.sumsq(e.id,1,1),i+=this.w.sumsq(e.id,0,1);return{t:e,loss:n,grad:Math.sqrt(r.reduce((e,t)=>e+t,0)),layers:r.map(Math.sqrt),weight:Math.sqrt(i),stalled:t}}async extra(e,t=!1,n,r=!1){let{c:i,graph:a}=this;if(r||e.t%i.valid===0||e.t===i.steps){let t=performance.now();this.feed(this.test),e.val=this.w.run(i.size,a.nodes.length-1,0);let r=0,o=this.view(a.nodes[a.output],0,i.size);for(let e=0;e<i.size;e++)r+=Number(+(o[e]>0)===this.test[e][2]);e.acc=r/i.size,n&&(n.validate+=performance.now()-t)}if(!t&&i.probe&&(r||e.t%i.probe===0||e.t===i.steps)){let t=performance.now(),r=i.probeSize||i.size,a=i.probeFormat===`FP64`||i.probeFormat===`Same`&&i.precision===`FP64`,o=this;a!==(this.Array===Float64Array)&&(o=this.probeEngine??=await v({...i,precision:a?`FP64`:`FP32`,actFormat:`FP32`,gradFormat:`FP32`,record:`Replay`}),o.load(this.state(e.t))),o.feed(o.train);let s=o.w.curvature(r,i.iters),[c,l,u]=new Float64Array(o.w.memory.buffer,s,3);n&&(n.probe+=performance.now()-t,n.probePath=`WASM`),Object.assign(e,{lambda:c,residual:l,iters:u,probePath:`WASM`})}}inspect(e,t,n,r,i,a){this.load(e);for(let n=e.t;n<t;n++)this.grad(n),this.update(n);let{c:s,graph:c}=this,l=c.count>1e6?18:c.count>15e4?38:c.count>2e4?64:104,u;if(i){u=new Float32Array(l*l);for(let e=0;e<u.length;e+=512){let t=Math.min(u.length-e,512),n=this.view(c.nodes[0],0,t);for(let r=0;r<t;r++)n[2*r]=4.4*((e+r)%l/(l-1)-.5),n[2*r+1]=4.4*(.5-Math.floor((e+r)/l)/(l-1));this.w.run(t,c.output,0);let r=this.view(c.nodes[c.output],0,t);for(let n=0;n<t;n++)u[e+n]=1/(1+Math.exp(-r[n]))}}let d=this.grad(t),f=c.nodes[n]??c.nodes[0],p=s.batch,h={t,surface:u,side:l,loss:d,ids:m(s,t),node:f.id,v:this.view(f,0,p).slice(),g:this.view(f,1,p).slice(),stats:c.nodes.map(e=>{let t=this.view(e,0,p).length;return{v:Math.sqrt(this.w.sumsq(e.id,0,p)/t),g:Math.sqrt(this.w.sumsq(e.id,1,p)/t)}}),edges:[],from:e.t,source:r};if(a&&f.op===2){let e=f.from.map(e=>this.view(c.nodes[e],0,p));e.reduce((e,t)=>e+t.length,0)<=1e6&&(h.operands=e.map(e=>e.slice()))}if(f.op===1&&(o(s.precision)&&(h.master=this.view(f,4).slice()),h.m=this.view(f,2).slice(),h.s=this.view(f,3).slice()),a)for(let e of c.nodes)e.from.forEach((t,n)=>{if(t!==f.id)return;let r=this.w.edge(e.id,n,p);h.edges.push({id:e.id,side:n,value:new this.Array(this.w.memory.buffer,r,h.g.length).slice()})});return h}};function x(e,t,n,r,i){return{setup:0,train:0,validate:0,probe:0,record:0,wall:0,lanes:t,threads:n,reason:r,probePath:`Off`,memory:(e.bytes+e.probeBytes)*t,calibration:i}}function S(e){return[e.loss,e.grad,e.val??0,e.weight??0].every(Number.isFinite)}function C(){let e=navigator.deviceMemory??4;return Math.min(384,Math.max(64,e*48))*1e6}function w(e){return Math.max(1,Math.min(4,(navigator.hardwareConcurrency||2)-1,Math.floor(C()/(e.bytes+e.probeBytes+e.count*16+4e6))))}async function T({id:e,c:t,keep:n},r,i,a,o,s,c,l,u=()=>!1){let d=performance.now(),f=await v(t);c&&f.load(c);let p=y(t,f.graph),m=c?.t??0,h=x(f.graph,1,s,o,l);h.setup=performance.now()-d;let g=d,_=[],b=[],C=0,w=t.precision===`FP64`?`WASM · FP64`:`WASM`;for(let o=m;o<=t.steps;o++){let s=u()&&o<t.steps,c=performance.now();(r?n&&(o===m||o===t.steps):s||o===m||o===t.steps||o%p===0)&&b.push(f.state(o)),h.record+=performance.now()-c,c=performance.now();let l=f.row(o,C);h.train+=performance.now()-c,S(l)&&await f.extra(l,!1,h,s),c=performance.now(),_.push(l);let v=!S(l),y=v||s||o===t.steps;if(y||(C=f.update(o)),h.train+=performance.now()-c,h.wall=performance.now()-d,(y||performance.now()-g>50||!r&&o===m)&&((y||!r)&&(i({type:`progress`,profile:h,id:e,rows:_,states:b,path:w,done:y,cancelled:s,divergent:v,ms:performance.now()-d},b.map(e=>e.buf.buffer)),_=[],b=[]),await a(),g=performance.now()),y)break}}var E=`// Forward-over-reverse HVP. Every pair stores (primal, directional derivative).
// Parameter directions and the entire Krylov basis remain on the GPU.
// The small tridiagonal projection is solved by the same WASM routine as CPU probes.
struct Command {
  batch: u32, lanes: u32, params: u32, features: u32,
  inputs: u32, outputs: u32, x: u32, y: u32,
  param: u32, layer: u32, depth: u32, activation: u32,
  iter: u32, blocks: u32, iters: u32, loss: u32,
}
@group(0) @binding(0) var<uniform> c: Command;
@group(0) @binding(1) var<storage, read_write> state: array<f32>;
@group(0) @binding(2) var<storage, read_write> signal: array<vec2f>;
@group(0) @binding(3) var<storage, read_write> adj: array<vec2f>;
@group(0) @binding(4) var<storage, read> samples: array<f32>;
@group(0) @binding(6) var<storage, read_write> basis: array<f32>;
@group(0) @binding(7) var<storage, read_write> coeff: array<f32>;

fn q(lane:u32, i:u32) -> u32 { return (i*c.lanes + lane)*c.params; }
fn feature(lane:u32, b:u32) -> u32 { return (lane*c.batch+b)*c.features; }
fn weight(lane:u32, k:u32) -> vec2f {
  return vec2f(state[lane*c.params*c.blocks+c.param+k],basis[q(lane,c.iter)+c.param+k]);
}
fn inputAt(lane:u32, b:u32, i:u32) -> vec2f {
  if i == c.inputs { return vec2f(1.,0.); }
  if c.layer == 0u { return vec2f(samples[(lane*c.batch+b)*3u+i],0.); }
  return signal[feature(lane,b)+c.x+i];
}
fn mul(a:vec2f,b:vec2f) -> vec2f {
  return vec2f(a.x*b.x,a.x*b.y+a.y*b.x);
}
fn activation(z:vec2f) -> vec2f {
  if c.activation==0u { let y=tanh(z.x); return vec2f(y,z.y*(1.-y*y)); }
  if c.activation==1u { return select(vec2f(0.),z,z.x>0.); }
  if c.activation==3u { let y=1./(1.+exp(-z.x)); return vec2f(y,z.y*y*(1.-y)); }
  return z;
}
fn derivative(y:vec2f) -> vec2f {
  if c.activation==0u {return vec2f(1.-y.x*y.x,-2.*y.x*y.y);}
  if c.activation==1u {return vec2f(select(0.,1.,y.x>0.),0.);}
  if c.activation==3u {return vec2f(y.x*(1.-y.x),y.y*(1.-2.*y.x));}
  return vec2f(1.,0.);
}

// Matrix products on a dual-valued tile. Each mode changes orientation and epilogue.
var<workgroup> a:array<vec2f,256>;
var<workgroup> b:array<vec2f,256>;
fn product(id:vec3u, local:vec3u, mode:u32) {
  let row=id.y;
  let col=id.x;
  let lane=id.z;
  let u=local.x;
  let v=local.y;
  let idx=v*16u+u;
  let inner=select(select(c.inputs,c.outputs,mode==1u),c.batch,mode==2u);
  let height=select(c.batch,c.inputs+1u,mode==2u);
  let width=select(c.outputs,c.inputs,mode==1u);
  var sum=vec2f(0.);
  if mode==0u && col<width { sum=weight(lane,c.inputs*c.outputs+col); }
  for(var start=0u; start<inner; start+=16u) {
    let k=start+u;
    let j=start+v;
    var x=vec2f(0.);
    var y=vec2f(0.);
    if row<height && k<inner {
      if mode==0u {x=inputAt(lane,row,k);}
      else if mode==1u {x=adj[feature(lane,row)+c.y+k];}
      else {x=inputAt(lane,k,row);}
    }
    if col<width && j<inner {
      if mode==0u {y=weight(lane,j*c.outputs+col);}
      else if mode==1u {y=weight(lane,col*c.outputs+j);}
      else {y=adj[feature(lane,j)+c.y+col];}
    }
    a[idx]=x;
    b[idx]=y;
    workgroupBarrier();
    for(var z=0u; z<16u; z++) { sum+=mul(a[v*16u+z],b[z*16u+u]); }
    workgroupBarrier();
  }
  if row>=height || col>=width {return;}
  let f=feature(lane,row);
  if mode==2u {
    basis[q(lane,c.iter+1u)+c.param+row*c.outputs+col]=sum.y;
  } else if mode==1u {
    adj[f+c.x+col]=mul(sum,derivative(signal[f+c.x+col]));
  } else if c.layer+1u==c.depth {
    let y=1./(1.+exp(-sum.x));
    let error=y-samples[(lane*c.batch+row)*3u+2u];
    let slope=y*(1.-y);
    var g=vec2f(error,slope*sum.y);
    if c.loss==1u {
      g=2.*slope*vec2f(error,(slope+error*(1.-2.*y))*sum.y);
    }
    adj[f+c.y]=g/f32(c.batch);
  } else {signal[f+c.y+col]=activation(sum);}
}
@compute @workgroup_size(16,16)
fn forward(@builtin(global_invocation_id) id:vec3u,@builtin(local_invocation_id) l:vec3u){product(id,l,0u);}
@compute @workgroup_size(16,16)
fn backward(@builtin(global_invocation_id) id:vec3u,@builtin(local_invocation_id) l:vec3u){product(id,l,1u);}
@compute @workgroup_size(16,16)
fn hvp(@builtin(global_invocation_id) id:vec3u,@builtin(local_invocation_id) l:vec3u){product(id,l,2u);}

fn offset(lane:u32) -> u32 { return (lane*c.iters+c.iter)*2u; }
fn projections(lane:u32) -> u32 {return (2u*c.lanes+lane)*c.iters;}
var<workgroup> tmp:array<f32,256>;
fn dotProduct(lane:u32, i:u32, j:u32) -> f32 {
  let x=q(lane,c.iter+1u);
  let y=q(lane,j);
  var sum=0.;
  for(var k=i;k<c.params;k+=256u){sum+=basis[x+k]*basis[y+k];}
  tmp[i]=sum;
  workgroupBarrier();
  for(var s=128u;s>0u;s/=2u){
    if i<s { tmp[i]+=tmp[i+s]; }
    workgroupBarrier();
  }
  return tmp[0];
}
@compute @workgroup_size(256)
fn project(@builtin(local_invocation_index) i:u32,@builtin(workgroup_id) group:vec3u) {
  let d=dotProduct(group.z,i,group.x);
  if i==0u {
    coeff[projections(group.z)+group.x]=d;
    if group.x==c.iter {coeff[offset(group.z)]=d;}
  }
}
@compute @workgroup_size(256)
fn subtract(@builtin(global_invocation_id) id:vec3u) {
  if id.x>=c.params {return;}
  let k=q(id.z,c.iter+1u)+id.x;
  var v=basis[k];
  for(var j=0u;j<=c.iter;j++){v-=coeff[projections(id.z)+j]*basis[q(id.z,j)+id.x];}
  basis[k]=v;
}
@compute @workgroup_size(256)
fn lengthOfVector(@builtin(local_invocation_index) i:u32,@builtin(workgroup_id) group:vec3u) {
  let d=dotProduct(group.z,i,c.iter+1u);
  if i==0u {coeff[offset(group.z)+1u]=sqrt(d);}
}
@compute @workgroup_size(256)
fn normalizeVector(@builtin(global_invocation_id) id:vec3u) {
  if id.x<c.params {
    basis[q(id.z,c.iter+1u)+id.x]/=max(1e-20,coeff[offset(id.z)+1u]);
  }
}
`;function D(e,t){if(!e.probe||e.probeFormat===`FP64`)return 0;let n=e.probeSize||e.size;return 16*n*(3+(t.layers-1)*e.width)+12*n+4*t.count*(1+Math.min(e.iters,t.count))}async function O(e){let{dev:t,group:n}=e,r=t.createShaderModule({code:E}),i=(await r.getCompilationInfo()).messages.filter(e=>e.type===`error`);if(i.length)throw Error(i.map(e=>e.lineNum+` `+e.message).join(` `));let a=t.createPipelineLayout({bindGroupLayouts:[n]});return Promise.all([`forward`,`backward`,`hvp`,`project`,`subtract`,`lengthOfVector`,`normalizeVector`].map(e=>t.createComputePipelineAsync({layout:a,compute:{module:r,entryPoint:e}})))}const k=/* @__PURE__ */ new WeakMap;async function A(e,t,r,i){let{dev:a}=e,s=t[0],c=t.length,l=s.probeSize||s.size,u=r.layers,d=r.count,p=Math.min(s.iters,d),m=3+(u-1)*s.width,h=Math.max(256,a.limits.minUniformBufferOffsetAlignment);k.has(a)||k.set(a,O(e));let g=await k.get(a),_=[],v=GPUBufferUsage;function y(e,t=v.STORAGE|v.COPY_DST){let n=a.createBuffer({size:e*4,usage:t});return _.push(n),n}let b=new Uint32Array(p*u*h/4),x=[],S=e=>Math.ceil(e/16);for(let e=0;e<p;e++){let t=t=>(e*u+t)*h;for(let i=0;i<u;i++){let a=r.params[2*i],f=i===0?0:2+(i-1)*s.width;b.set([l,c,d,m,a.rows,a.cols,f,f+a.rows,a.offset,i,u,s.model===`MLP`?n.indexOf(s.activation):5,e,o(s.precision)?4:3,p,+(s.loss===`MSE`)],t(i)/4),x.push([0,S(a.cols),S(l),t(i)])}for(let e=u-1;e>=0;e--){let n=r.params[2*e];e>0&&x.push([1,S(n.rows),S(l),t(e)]),x.push([2,S(n.cols),S(n.rows+1),t(e)])}let i=Math.ceil(d/256);x.push([3,e+1,1,t(0)],[4,i,1,t(0)],[5,1,1,t(0)]),e+1<p&&x.push([6,i,1,t(0)])}let C=2*c*p,w=[y(b.length,v.UNIFORM|v.COPY_DST),i,y(l*c*m*2),y(l*c*m*2),y(l*c*3),y(1),y(d*(p+1)*c),y(C+c*p,v.STORAGE|v.COPY_SRC)],T=y(C,v.MAP_READ|v.COPY_DST),E=a.createBindGroup({layout:e.group,entries:w.map((e,t)=>({binding:t,resource:{buffer:e,size:t===0?64:void 0}}))});a.queue.writeBuffer(w[0],0,b);let D=new Float32Array(c*l*3);t.forEach((e,t)=>f(e).slice(0,l).forEach((e,n)=>D.set(e,3*(t*l+n)))),a.queue.writeBuffer(w[4],0,D);let A=1729,j=0,M=new Float32Array(d);for(let e=0;e<d;e++){A=Math.imul(1664525,A)+0x3c6ef35f>>>0;let t=A/4294967296-.5;j+=t*t,M[e]=t}j=Math.sqrt(j);for(let e=0;e<d;e++)M[e]/=j;for(let e=0;e<c;e++)a.queue.writeBuffer(w[6],e*d*4,M);return{destroy(){for(let e of _)e.destroy()},async run(e){let n=a.createCommandEncoder(),r=n.beginComputePass();for(let[e,t,n,i]of x)r.setPipeline(g[e]),r.setBindGroup(0,E,[i]),r.dispatchWorkgroups(t,n,c);r.end(),n.copyBufferToBuffer(w[7],0,T,0,C*4),a.queue.submit([n.finish()]),await T.mapAsync(GPUMapMode.READ);try{let n=new Float32Array(T.getMappedRange()),r=e.w,i=r.scratch(p*2);return t.map((e,t)=>{new Float64Array(r.memory.buffer,i,2*p).set(n.subarray(t*2*p,(t+1)*2*p));let a=r.ritz(p),[o,s,c]=new Float64Array(r.memory.buffer,a,3);return{lambda:o,residual:s,iters:c,probePath:`WebGPU`}})}finally{T.unmap()}}}}var j=`// One z slice per independent model. Offsets are in words except for the
// dynamic uniform offset. One slot describes one step in the submitted chunk.
struct Command {
  batch: u32, lanes: u32, params: u32, features: u32,
  inputs: u32, outputs: u32, x: u32, y: u32,
  param: u32, layer: u32, depth: u32, activation: u32,
  slot: u32, bf16: u32, adam: u32, loss: u32,
}

struct Settings {
  rate: f32, beta: f32, decay: f32, correction1: f32, correction2: f32, noise: u32,
}

@group(0) @binding(0) var<uniform> c: Command;
@group(0) @binding(1) var<storage, read_write> state: array<f32>;
@group(0) @binding(2) var<storage, read_write> signal: array<f32>;
@group(0) @binding(3) var<storage, read_write> delta: array<f32>;
@group(0) @binding(4) var<storage, read> samples: array<f32>;
@group(0) @binding(5) var<storage, read> config: array<Settings>;
@group(0) @binding(6) var<storage, read_write> scratch: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> metrics: array<vec4f>;

fn stateOffset(lane:u32) -> u32 {
  return lane * c.params * select(3u,4u,c.bf16 == 2u);
}

fn roundWeight(x: f32, noise:u32, index:u32) -> f32 {
  if c.bf16 == 0u { return x; }
  // Bias by half a BF16 unit minus one plus the retained low bit for ties to even.
  let v = bitcast<u32>(x);
  if c.bf16 == 3u {
    var r = noise ^ (index * 0x85ebca6bu);
    r = (r ^ (r >> 16u)) * 0x7feb352du;
    r = (r ^ (r >> 15u)) * 0x846ca68bu;
    r ^= r >> 16u;
    return bitcast<f32>((v + (r & 65535u)) & 0xffff0000u);
  }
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

  let offset = stateOffset(lane) + c.param;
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
  let w = stateOffset(lane) + c.param + i * c.outputs;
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

  storeUpdate(lane, k, grad);
}

fn storeUpdate(lane:u32, k:u32, grad:f32) {
  let idx = stateOffset(lane) + c.param + k;
  let opt = config[c.slot * c.lanes + lane];
  let visible = state[idx];
  var w = visible;
  if c.bf16 == 2u { w = state[idx + c.params * 3u]; }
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
  if c.bf16 == 2u { state[idx + c.params * 3u] = w - change; }
  let newW = roundWeight(w - change, opt.noise, c.param + k);
  state[idx] = newW;
  scratch[lane * c.params + c.param + k] = vec4f(
    grad * grad, visible * visible,
    select(0., 1., change != 0. && newW == visible),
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

// Hidden matrices share tiles in workgroup memory. The three orientations
// compute XW, D W^T, and X^T D. The latter fuses the optimizer into the store.
var<workgroup> left: array<f32, 256>;
var<workgroup> right: array<f32, 256>;

fn tiled(id:vec3u, local:vec3u, mode:u32) {
  let row = id.y;
  let col = id.x;
  let lane = id.z;
  let u = local.x;
  let v = local.y;
  let i = v * 16u + u;
  let offset = stateOffset(lane) + c.param;
  let inner = select(select(c.inputs, c.outputs, mode == 1u), c.batch, mode == 2u);
  let width = select(c.outputs, c.inputs, mode == 1u);
  let height = select(c.batch, c.inputs + 1u, mode == 2u);
  var sum = 0.;
  if mode == 0u && col < width { sum = state[offset + c.inputs*c.outputs + col]; }
  for(var start = 0u; start < inner; start += 16u) {
    let k = start + u;
    let j = start + v;
    var a = 0.;
    var b = 0.;
    if row < height && k < inner {
      if mode == 0u { a = signal[feature(lane,row) + c.x + k]; }
      else if mode == 1u { a = delta[feature(lane,row) + c.y + k]; }
      else if row == c.inputs { a = 1.; }
      else { a = signal[feature(lane,k) + c.x + row]; }
    }
    if col < width && j < inner {
      if mode == 0u { b = state[offset + j * c.outputs + col]; }
      else if mode == 1u { b = state[offset + col * c.outputs + j]; }
      else { b = delta[feature(lane,j) + c.y + col]; }
    }
    left[i] = a;
    right[i] = b;
    workgroupBarrier();
    for(var z = 0u; z < 16u; z++) { sum += left[v*16u+z] * right[z*16u+u]; }
    workgroupBarrier();
  }
  if row >= height || col >= width { return; }
  let f = feature(lane,row);
  if mode == 0u { signal[f + c.y + col] = activation(sum); }
  else if mode == 1u { delta[f+c.x+col] = sum * derivative(signal[f+c.x+col]); }
  else { storeUpdate(lane, row*c.outputs+col, sum); }
}
@compute @workgroup_size(16,16)
fn tileForward(@builtin(global_invocation_id) id:vec3u, @builtin(local_invocation_id) local:vec3u) {
  tiled(id, local, 0u);
}
@compute @workgroup_size(16,16)
fn tileBackward(@builtin(global_invocation_id) id:vec3u, @builtin(local_invocation_id) local:vec3u) {
  tiled(id, local, 1u);
}
@compute @workgroup_size(16,16)
fn tileUpdate(@builtin(global_invocation_id) id:vec3u, @builtin(local_invocation_id) local:vec3u) {
  tiled(id, local, 2u);
}
`;function M(e){return[`MLP`,`Linear`,`Deep linear`].includes(e.model)&&[`FP32`,`BF16`,`BF16 + master`,`BF16 stochastic`].includes(e.precision)&&e.actFormat===`FP32`&&e.gradFormat===`FP32`&&[`SGD`,`AdamW`].includes(e.optimizer)&&e.loss!==`Custom`&&(e.model!==`MLP`||[0,1,3,5].includes(n.indexOf(e.activation)))}function N(e,t){let n=t.count*48+e.batch*(16+8*e.width*e.depth+192);return Math.min(32,Math.floor(12e7/n))}async function P(){let e=await navigator.gpu?.requestAdapter();if(!e)throw Error(`WebGPU is unavailable on this browser or device.`);let t=await e.requestDevice(),n=t.createShaderModule({code:j}),r=(await n.getCompilationInfo()).messages.filter(e=>e.type===`error`);if(r.length)throw Error(r.map(e=>e.lineNum+` `+e.message).join(`; `));let i=t.createBindGroupLayout({entries:Array.from({length:8},(e,t)=>({binding:t,visibility:GPUShaderStage.COMPUTE,buffer:t===0?{hasDynamicOffset:!0,type:`uniform`}:{type:t===4||t===5?`read-only-storage`:`storage`}}))}),a=t.createPipelineLayout({bindGroupLayouts:[i]});return{dev:t,pipes:await Promise.all([`forward`,`backward`,`update`,`reduce`,`tileForward`,`tileBackward`,`tileUpdate`].map(e=>t.createComputePipelineAsync({layout:a,compute:{module:n,entryPoint:e}}))),group:i}}var F=class{ctx;configs;graph;resources=[];buffers;bindings;sets=[];plan=[];samples;blocks;stateSize;metricSize;read;stateRead;constructor(e,t,r,i){this.ctx=e,this.configs=t,this.graph=r;let{dev:a,group:s}=e,c=t[0],l=t.length,{layers:u,count:d}=r,p=c.batch,m=3+(u-1)*c.width;this.blocks=o(c.precision)?4:3,this.stateSize=d*l*this.blocks,this.metricSize=l*(u+1)*4,this.samples=t.map(e=>f(e));let h=Math.max(256,a.limits.minUniformBufferOffsetAlignment),g=GPUBufferUsage,_=(e,t=g.STORAGE|g.COPY_SRC|g.COPY_DST)=>{let n=a.createBuffer({size:e*4,usage:t});return this.resources.push(n),n},v=new Uint32Array(16*(u+1)*h/4);for(let e=0;e<16;e++)for(let t=0;t<=u;t++){let i=Math.min(u-1,t),a=r.params[2*i],o=i===0?0:2+(i-1)*c.width,s=(e*(u+1)+t)*h;v.set([p,l,d,m,a.rows,a.cols,o,o+a.rows,a.offset,t,u,c.model===`MLP`?n.indexOf(c.activation):5,e,[`FP32`,`BF16`,`BF16 + master`,`BF16 stochastic`].indexOf(c.precision),+(c.optimizer===`AdamW`),+(c.loss===`MSE`)],s/4),e===0&&this.sets.push(s)}let y=e=>e>0&&e<u-1&&c.width>=32&&p>=16,b=(e,t,n,r)=>{let i=y(r)?16:8;this.plan.push({pipe:y(r)?e+4:e,x:Math.ceil(t/i),y:Math.ceil(n/i),offset:this.sets[r]})};for(let e=0;e<u;e++)b(0,r.params[2*e].cols,p,e);for(let e=u-1;e>=0;e--){let t=r.params[2*e];e>0&&b(1,t.rows,p,e),y(e)?b(2,t.cols,t.rows+1,e):this.plan.push({pipe:2,x:Math.ceil((t.rows+1)*t.cols/128),y:1,offset:this.sets[e]}),this.plan.push({pipe:3,x:1,y:1,offset:this.sets[e]})}this.plan.push({pipe:3,x:1,y:1,offset:this.sets[u]}),this.buffers=[_(v.length,g.UNIFORM|g.COPY_DST),_(this.stateSize),_(p*l*m),_(p*l*m),_(p*3*l*16),_(6*l*16),_(d*4*l),_(this.metricSize*16)],this.read=_(this.metricSize*16,g.MAP_READ|g.COPY_DST),this.stateRead=_(this.stateSize,g.MAP_READ|g.COPY_DST),this.bindings=a.createBindGroup({layout:s,entries:this.buffers.map((e,t)=>({binding:t,resource:{buffer:e,size:t===0?64:void 0}}))}),a.queue.writeBuffer(this.buffers[0],0,v),i.forEach(({buf:e},t)=>a.queue.writeBuffer(this.buffers[1],t*d*4*this.blocks,e))}get state(){return this.buffers[1]}async advance(e,t,n){let{dev:r,pipes:i}=this.ctx,a=this.configs,o=a.length,s=a[0].batch,c=new Float32Array(s*3*t*o),l=new Float32Array(6*t*o),d=new Uint32Array(l.buffer),f=r.createCommandEncoder(),p=f.beginComputePass();for(let n=0;n<t;n++){a.forEach((t,r)=>{let i=n*o+r,a=m(t,e+n);for(let e=0;e<s;e++)c.set(this.samples[r][a[e]],(i*s+e)*3);l.set([u(t,e+n),t.momentum,t.decay,1-t.momentum**(e+n+1),1-.999**(e+n+1)],i*6),d[i*6+5]=t.seed^Math.imul(e+n+1,0x9e3779b9)});for(let e of this.plan)p.setPipeline(i[e.pipe]),p.setBindGroup(0,this.bindings,[n*(this.sets.at(-1)+this.sets[1])+e.offset]),p.dispatchWorkgroups(e.x,e.y,o)}p.end();let h=this.metricSize*t*4;f.copyBufferToBuffer(this.buffers[7],0,this.read,0,h),n&&f.copyBufferToBuffer(this.buffers[1],0,this.stateRead,0,this.stateSize*4),r.queue.writeBuffer(this.buffers[4],0,c),r.queue.writeBuffer(this.buffers[5],0,l),r.queue.submit([f.finish()]),await Promise.all([this.read.mapAsync(GPUMapMode.READ,0,h),n?this.stateRead.mapAsync(GPUMapMode.READ):void 0]);let g=new Float32Array(this.read.getMappedRange(0,h)),_=n?new Float32Array(this.stateRead.getMappedRange()):null,v=a.map((n,r)=>{let i=[];for(let n=0;n<t;n++){let t=0,a=0,s=0,c=0,l=[],u=(n*o+r)*(this.graph.layers+1)*4;for(let e=0;e<this.graph.layers;e++,u+=4)l.push(Math.sqrt(g[u])),t+=g[u],a+=g[u+1],s+=g[u+2],c+=g[u+3];i.push({t:e+n,loss:g[u],grad:Math.sqrt(t),layers:l,weight:Math.sqrt(a),stalled:s/Math.max(1,c)})}let a=this.graph.count*this.blocks;return{rows:i,state:_?{t:e+t,buf:_.slice(r*a,(r+1)*a)}:null}});return this.read.unmap(),_&&this.stateRead.unmap(),v}async snapshot(e){let{dev:t}=this.ctx;if(this.configs.length!==1)throw Error(`Expected a single trajectory`);let n=t.createCommandEncoder();n.copyBufferToBuffer(this.buffers[1],0,this.stateRead,0,this.stateSize*4),t.queue.submit([n.finish()]),await this.stateRead.mapAsync(GPUMapMode.READ);let r=new Float32Array(this.stateRead.getMappedRange()).slice();return this.stateRead.unmap(),{t:e,buf:r}}destroy(){for(let e of this.resources)e.destroy()}};const I=(e,t=[])=>self.postMessage(e,{transfer:t}),L=(e=0)=>new Promise(t=>setTimeout(t,e));let R=!1,z=!1,B,V=!1,H=0;async function U(){for(await L();R;)await L(35)}const W=/* @__PURE__ */ new Set;async function G(e,t,n,r){let i=/* @__PURE__ */ new Set;await Promise.all(Array.from({length:t},async function(){let a;try{a=new Worker(new URL(
/* @vite-ignore */
`/webrun/assets/lane-BmxWM0Rn.js`,``+import.meta.url),{type:`module`})}catch{return}W.add(a);try{for(;e.length;){R&&await U();let o=e.shift();if(!o)return;i.add(o.id),I({type:`active`,ids:[...i]});let s=await new Promise(e=>{a.onmessage=({data:t})=>{t.type===`ready`?e(!0):I(t)},a.onerror=t=>{t.preventDefault(),e(!1)},a.postMessage({task:o,threads:t,reason:n,calibration:r})});if(i.delete(o.id),!s){e.unshift(o);return}}}finally{a.terminate(),W.delete(a)}}))}async function K(e,t,n,r,i){let a=e[0].c,o=performance.now(),s=await Promise.all(e.map(e=>v(e.c))),c=x(s[0].graph,e.length,1,n,i),l=s.map(e=>r?{t:r.t,buf:r.buf.slice()}:e.state(0)),u=new F(B,e.map(e=>e.c),s[0].graph,l),d=l[0].t,f=a.record===`Full`?1:Math.max(8,y(a,s[0].graph)),p=l.slice(),m=e.map(()=>[]),h=/* @__PURE__ */ new Set,g=e.map(()=>0),_=e.map(()=>({})),b;try{for(D(a,s[0].graph)>0&&D(a,s[0].graph)*e.length<=11e7&&(b=await A(B,e.map(e=>e.c),s[0].graph,u.state)),c.setup=performance.now()-o;d<=a.steps;){let n=z&&!t&&d<a.steps,i=n||d===a.steps;n&&l[0].t!==d&&(l[0]=await u.snapshot(d));let v=i||d%f===0||d===(r?.t??0),y=a.probe&&(i||d%a.probe===0),x=performance.now(),C=b&&y?await b.run(s[0]):void 0;C&&(c.probePath=`WebGPU`,c.probe+=performance.now()-x);for(let[e,t]of s.entries())if(!h.has(e)&&(i||d%a.valid===0||a.probe&&d%a.probe===0)){x=performance.now(),(i||d%a.valid===0||!b)&&t.load(l[e]),c.record+=performance.now()-x,x=performance.now();let n=i?t.row(d,g[e]):{t:d};c.train+=performance.now()-x,await t.extra(n,!!b,c,i),C&&Object.assign(n,C[e]),_[e]=n}let w=Math.min(a.steps,d+16),T=e=>e===a.steps||e%a.valid===0||a.probe&&e%a.probe===0||!t&&e%f===0;for(let e=d+1;e<w;e++)if(T(e)){w=e;break}x=performance.now();let E=i?null:await u.advance(d,w-d,w===a.steps||w%a.valid===0||!b&&!!a.probe&&w%a.probe===0||!t&&w%f===0);c.train+=performance.now()-x,c.wall=performance.now()-o;for(let[r,a]of e.entries()){if(h.has(r))continue;let s=E?E[r].rows:[_[r]];if(E&&Object.assign(s[0],_[r]),_[r]={},E)for(let e of s){let t=e.stalled;e.stalled=g[r],g[r]=t}let u=s.findIndex(e=>!S(e));u!==-1&&(s.splice(u+1),h.add(r));let d=i||u!==-1,f=t?a.keep&&d&&u===-1?[p[r],l[r]]:[]:v?[l[r]]:[];m[r].push(...s),(d||!t)&&(I({type:`progress`,profile:c,id:a.id,rows:m[r],states:f,path:`WebGPU`,done:d,cancelled:n,divergent:u!==-1,ms:performance.now()-o,lanes:e.length},f.map(e=>e.buf.buffer)),m[r]=[]),E?.[r].state&&(l[r]=E[r].state)}if(i||h.size===e.length)break;d=w,await U()}}finally{b?.destroy(),u.destroy()}}async function q(e,t,n,r=!0){let i=/* @__PURE__ */ new Map;for(let n of e){let e=l(n.c);n.c=t?{...e,record:`Replay`}:e;let r=JSON.stringify([e.backend,e.model,e.depth,e.width,e.activation,e.batch,e.steps,e.precision,e.loss,e.optimizer,e.probe,e.probeSize,e.valid,e.size,e.iters,e.probeFormat,e.gradFormat,e.actFormat]);i.has(r)||i.set(r,[]),i.get(r).push(n)}for(let e of i.values()){let r=e[0].c;try{let i=g(r),a=Math.min(N(r,i),Math.max(1,Math.floor(11e7/Math.max(1,D(r,i)))),Math.max(1,Math.floor(C()/(i.bytes+i.probeBytes+1e6)))),o=M(r)&&a>0;if(r.backend===`WebGPU`&&!o)throw Error(`WebGPU supports dense FP32/BF16 models with SGD or AdamW, standard loss and Tanh, ReLU, Sigmoid or Identity. Choose Auto for WASM fallback.`);let s=o&&(r.backend===`WebGPU`||r.backend===`Auto`&&(e.length>=4||i.count>=8192));if(s&&!B&&!V)try{B=await P(),B.dev.lost.then(()=>{B=void 0,V=!0})}catch(e){if(V=!0,I({type:`fallback`,message:String(e)}),r.backend===`WebGPU`)throw e}if(r.backend===`WebGPU`&&!B)throw Error(`WebGPU unavailable. Select Auto or WASM.`);let c=t?Math.min(w(i),e.length):1,l,u=r.backend===`Auto`?o?s?`WebGPU unavailable`:`Small job`:`WASM required for this configuration`:`Manual selection`;if(s&&B&&r.backend===`Auto`)try{if(i.count*r.batch<4e7){let t=Math.min(a,e.length,4),n=await v(r),o=new F(B,Array.from({length:t},()=>r),i,Array.from({length:t},()=>n.state(0)));try{n.grad(0),n.update(0),await o.advance(0,1,!1);let e=Math.min(r.steps,i.count*r.batch>1e6?2:6),a=performance.now();for(let t=0;t<e;t++)n.grad(t),n.update(t);let d=(performance.now()-a)/e;a=performance.now(),await o.advance(0,e,!1);let f=(performance.now()-a)/(e*t);l={cpu:d,gpu:f},s=f<d/c||!!r.probe&&r.probeFormat!==`FP64`&&i.count>=8192,u=s?`Measured throughput and probe support`:`Measured CPU throughput`}finally{o.destroy()}}else u=`Large dense model`}catch(e){s=!1,u=`Calibration failed`,I({type:`fallback`,message:String(e)})}if((!s||!B)&&c>1&&typeof Worker<`u`){if(await G(e,c,u,l),!e.length)continue;u=`Nested workers unavailable`}for(;e.length;){if(r.backend===`WebGPU`&&!B)throw Error(`WebGPU device was lost.`);let i=e.splice(0,s&&B?a:1);await U(),I({type:`active`,ids:i.map(e=>e.id)});try{s&&B?await K(i,t,u,n,l):await T(i[0],t,I,U,u,1,n,l,()=>z)}catch(e){if(s&&r.backend===`Auto`){V=!0,B=void 0,I({type:`fallback`,message:String(e)});for(let e of i){I({type:`restart`,id:e.id});try{await T(e,t,I,U,`WebGPU fallback`,1,n,void 0,()=>z)}catch(t){I({type:`error`,ids:[e.id],message:String(t)})}}}else I({type:`error`,ids:i.map(e=>e.id),message:String(e)})}}}catch(t){I({type:`error`,ids:e.map(e=>e.id),message:String(t)})}}r&&I({type:`end`})}let J;self.onmessage=async({data:e})=>{if(e.type===`stop`)R=!1,z=!0;else if(e.type===`pause`){if(z)return;R=e.value,W.forEach(t=>t.postMessage(e))}else if(e.type===`view`||e.type===`fork`){let t=++H;try{let n=JSON.stringify(e.c);if(J&&J.key===n||(J={key:n,m:await v(l(e.c))}),t!==H)return;let r=J.m,i=e.start??r.state(0),a=r.inspect(i,e.t,e.id,e.path,e.surface,e.edges);if(e.type===`fork`)I({type:`fork`,state:r.state(e.t),key:e.key});else{let t=[a.v,a.g,a.master,a.m,a.s,a.surface,...a.operands??[],...a.edges.map(e=>e.value)];I({type:`view`,result:a,key:e.key},t.flatMap(e=>e?[e.buffer]:[]))}}catch(t){I({type:`inspectError`,message:String(t),key:e.key})}}else try{R=!1,z=!1,e.prioritize&&await q(e.list.slice(0,48),e.sweep,e.start,!1),await q(e.prioritize?e.list.slice(48):e.list,e.sweep,e.start)}catch(t){I({type:`error`,ids:e.list.map(e=>e.id),message:String(t)}),I({type:`end`})}};