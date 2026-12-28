const m={0:`Input`,1:`Parameter`,2:`MatMul`,3:`Add`,4:`Multiply`,5:`Tanh`,6:`ReLU`,7:`Sigmoid`,8:`SiLU`,9:`Sin`,10:`Identity`,11:`Layer norm`,12:`Softmax`,13:`Scaled QKᵀ`,14:`Attention × V`,15:`Mean pool`,16:`1D patches`,17:`Logit BCE`,18:`Square`,19:`Mean`,20:`Negate`,21:`Exp`,22:`Log`},h={Tanh:5,ReLU:6,SiLU:8,Sigmoid:7,Sin:9,Identity:10},g={SGD:0,AdamW:1,RMSProp:2,AdaGrad:3,Custom:4},_={FP32:0,BF16:1,FP16:2,"FP8 E4M3":3,"FP8 E5M2":4,INT8:5},i=[0,2,3],a=[...i,4],o=e=>e?a:i,s=e=>e!==1&&e!==19;function c(e){let t=e|0;return()=>{t=t+0x6d2b79f5|0;let e=Math.imul(t^t>>>15,1|t);return(((e^=e+Math.imul(e^e>>>7,61|e))^e>>>14)>>>0)/4294967296}}const l=/* @__PURE__ */ new Map;function u(e,t=!1){let n=[e.dataset,e.size,e.dataSeed,e.noise,t].join(`|`),r=l.get(n);if(r)return r;let i=c(e.dataSeed+(t?79219:0)),a=()=>Math.sqrt(-2*Math.log(1-i()))*Math.cos(2*Math.PI*i()),o=[];for(let t=0;t<e.size;t++){let n=t%2,r=n?1:-1,s=0,c=0,l=i(),u=l*Math.PI;if(e.dataset===`Moons`&&(s=(Math.cos(u)-.5)*r,c=(Math.sin(u)-.25)*r*1.35),e.dataset===`Circles`){let e=n?1.36:.65;s=Math.cos(u*2)*e,c=Math.sin(u*2)*e}if(e.dataset===`Spirals`&&(u=l*1.45*Math.PI+n*Math.PI,s=Math.cos(u)*(.12+1.5*l),c=Math.sin(u)*(.12+1.5*l)),e.dataset===`XOR`||e.dataset===`Teacher`){s=3.2*l-1.6,c=3.2*i()-1.6;let t=e.dataset===`XOR`?s*c:Math.tanh(3*s-2*c)+Math.tanh(-4*s-c+1.1)+Math.tanh(4*c-.7);n=Number(t>0)}o.push([s+a()*e.noise,c+a()*e.noise,n])}return l.size>=8&&l.delete(l.keys().next().value),l.set(n,o),o}const d=/* @__PURE__ */ new WeakMap;function f(e,t){let n=e.batch*t,r=[],i=Math.floor(n/e.size),a=n%e.size;for(;r.length<e.batch;){let t=d.get(e);if(!t||e.batch!==e.size&&t.epoch!==i){let n=Array.from({length:e.size},(e,t)=>t),r=c(e.seed+1337+Math.imul(i,0x9e3779b9));if(e.batch!==e.size)for(let t=e.size-1;t>0;t--){let e=Math.floor(r()*(t+1));[n[t],n[e]]=[n[e],n[t]]}t={epoch:i,order:n},d.set(e,t)}if(e.batch===e.size)return t.order;let n=Math.min(e.size,a+e.batch-r.length);if(!r.length&&n-a===e.batch)return t.order.slice(a,n);for(let e=a;e<n;e++)r.push(t.order[e]);a=0,i++}return r}const p={graph:125e7,fullHistory:256e6,autoHistory:32e6,checkpoints:64e6,sweepCheckpoints:64e6,recentHistory:45e7,recentRuns:40,gpuProbe:11e7,sweepValues:25e6},e=[`Moons`,`Circles`,`Spirals`,`XOR`,`Teacher`],t=[`MLP`,`Residual`,`Linear`,`Deep linear`,`CNN`,`Transformer`,`Custom`],n=Object.keys(h),r=Object.keys(g),v=Object.keys(_),y=[...v,`FP64`,`BF16 + master`,`BF16 stochastic`,`FP16 + master`,`FP8 E4M3 + master`,`FP8 E5M2 + master`],b=e=>e.endsWith(` + master`);function x(e){let t=e.replace(/( \+ master| stochastic)$/,``);if(t===`FP64`)return _.FP32;if(!Object.hasOwn(_,t))throw Error(`Unknown storage format `+t);return _[t]}const S={dataset:{title:`Dataset`,options:e},model:{title:`Architecture`,options:t},width:{title:`Width`,min:1,max:4096,int:!0},depth:{title:`Hidden layers`,min:1,max:16,int:!0},activation:{title:`Activation`,options:n},optimizer:{title:`Optimizer`,options:r},lr:{title:`Learning rate`,min:1e-8,max:100},momentum:{title:`Momentum`,min:0,max:.99999},steps:{title:`Steps`,min:1,max:1e4,int:!0},batch:{title:`Batch size`,min:1,max:4096,int:!0},seed:{title:`Seed`,min:0,max:99999999,int:!0},precision:{title:`Precision`,options:y},decay:{title:`Weight decay`,min:0,max:1},noise:{title:`Noise`,min:0,max:1},size:{title:`Training samples`,min:16,max:4096,int:!0},dataSeed:{title:`Data seed`,min:0,max:99999999,int:!0},init:{title:`Initialization`,options:[`Xavier`,`He`,`Normal`]},scale:{title:`Init scale`,min:.001,max:10},loss:{title:`Objective`,options:[`Cross-entropy`,`MSE`,`Custom`]},schedule:{title:`Schedule`,options:[`Constant`,`Cosine`,`Linear`]},backend:{title:`Device`,options:[`Auto`,`WASM`,`WebGPU`]},record:{title:`Recording`,options:[`Auto`,`Full`,`Checkpoints`,`Replay`]},probe:{title:`Hessian every`,min:0,max:1e4,int:!0},iters:{title:`Lanczos iterations`,min:2,max:24,int:!0},probeSize:{title:`Probe samples`,min:0,max:4096,int:!0},valid:{title:`Validate every`,min:1,max:1e4,int:!0},actFormat:{title:`Activation storage`,options:v},gradFormat:{title:`Adjoint storage`,options:v},probeFormat:{title:`Probe arithmetic`,options:[`Same`,`FP32`,`FP64`]}},C={dataset:`Moons`,model:`MLP`,width:32,depth:2,activation:`Tanh`,optimizer:`AdamW`,lr:.012,momentum:.9,steps:300,batch:64,seed:7,precision:`FP32`,decay:0,noise:.14,size:512,dataSeed:17,init:`Xavier`,scale:1,loss:`Cross-entropy`,schedule:`Constant`,backend:`Auto`,record:`Auto`,probe:25,iters:8,probeSize:128,valid:10,actFormat:`FP32`,gradFormat:`FP32`,probeFormat:`Same`,graph:`h1 = tanh(dense(x, 32))
h2 = tanh(dense(h1, 32))
out = dense(h2, 1)`,objective:`square(add(sigmoid(out), neg(y)))`,update:`lr * (g + decay * w)`};function w(e){if(!e||typeof e!=`object`||Array.isArray(e))throw Error(`Expected an experiment object`);let t={...C,...e};for(let e of Object.keys(t)){if(!Object.hasOwn(C,e))throw Error(`Unknown field `+e);let n=t[e],r=S[e];if(!r){if(typeof n!=`string`||n.length>8e3)throw Error(`Invalid `+e)}else if(`options`in r){if(!r.options.includes(n))throw Error(`Invalid `+r.title)}else if(typeof n!=`number`||!Number.isFinite(n)||n<r.min||n>r.max||`int`in r&&!Number.isInteger(n))throw Error(`${r.title} must be ${r.min}–${r.max}${`int`in r?` (integer)`:``}`)}if(t.precision===`FP64`&&(t.actFormat!==`FP32`||t.gradFormat!==`FP32`))throw Error(`FP64 uses full precision throughout. Reset the activation and adjoint overrides.`);if(t.batch>t.size)throw Error(`Batch size exceeds training set`);if(t.probe&&t.probeSize>t.size)throw Error(`Probe samples exceed training set. Set 0 for full data.`);return t}function T(e,t){let n=t/e.steps;return e.lr*(e.schedule===`Cosine`?(1+Math.cos(Math.PI*n))/2:e.schedule===`Linear`?1-n:1)}e.slice(0,3),Array.from({length:6},(e,t)=>.001*1e3**(t/5)),{...C};const E=Object.entries(h).map(([e,t])=>[e.toLowerCase(),t]),D=[[`norm`,11],[`softmax`,12],[`square`,18],[`neg`,20],[`exp`,21],[`log`,22]],O=new Map([...E,...D]);[...E.map(([e])=>e),...D.map(([e])=>e)];const k=e=>e.size;function A(e){let t=[],n=[],r=0,i=0;function a(e,a,o,s,...c){if(!Number.isInteger(s)||s<1||s>16384||t.length>300)throw Error(`Invalid tensor shape or graph too large`);let l={id:t.length,name:e,op:a,rows:o,cols:s,from:c.map(e=>e.id),layer:i,offset:r};return a===1&&(n.push(l),r+=o*s),t.push(l),l}let s=(e,t,n=m[e])=>a(n,e,t.rows,t.cols,t);function c(e,t,n){if(t.rows!==n.rows||t.cols!==n.cols)throw Error(m[e]+` expects matching shapes`);return a(m[e],e,t.rows,t.cols,t,n)}function l(e,t,n=`Dense `+(i+1)){i++;let r=a(`W`+i,1,e.cols,t),o=a(n,2,e.rows,t,e,r),s=a(`b`+i,1,1,t);return a(`Bias `+i,3,e.rows,t,o,s)}function u(t){return s(h[e.activation],t)}let d=a(`Features`,0,1,2),f=a(`Labels`,0,1,1),g=/* @__PURE__ */ new Map([[`x`,d]]);function _(e){let t=e.match(/[a-zA-Z_]\w*|\d+|[^\s]/g)??[],n=0;function r(r){if(t[n++]!==r)throw Error(`Expected `+r+` in `+e)}function i(e){if(e>40)throw Error(`Expression nesting exceeds 40`);let a=t[n++],o=g.get(a);if(o)return o;r(`(`);let u=i(e+1),d;if(a===`dense`){r(`,`);let e=Number(t[n++]);if(e>S.width.max)throw Error(`Maximum layer width is `+S.width.max);d=l(u,e)}else if(a===`add`||a===`mul`)r(`,`),d=c(a===`add`?3:4,u,i(e+1));else{let e=O.get(a);if(e===void 0)throw Error(`Unknown function `+a);d=s(e,u)}return r(`)`),d}let a=i(0);if(n!==t.length)throw Error(`Unexpected token `+t[n]);return a}let v=d;if(e.model===`Custom`){for(let t of e.graph.split(`
`).map(e=>e.trim()).filter(Boolean)){let e=t.match(/^([A-Za-z_]\w*)\s*=\s*(.+)$/);if(!e||g.has(e[1])||e[1]===`y`)throw Error(`Invalid or repeated name in `+t);let n=_(e[2]);g.set(e[1],n),n!==d&&(n.name=e[1])}if(!g.has(`out`))throw Error(`End the model with out = dense(…, 1)`);v=g.get(`out`)}else{(e.model===`CNN`||e.model===`Transformer`)&&(v=a(`2 tokens`,10,2,1,d)),e.model===`Transformer`&&(v=l(v,e.width,`Embedding`),v=a(`Position`,3,2,e.width,v,a(`Position table`,1,2,e.width)));for(let t=0;t<e.depth&&e.model!==`Linear`;t++){let n=v;if(e.model===`Transformer`){let t=s(11,v),r=l(t,e.width,`Query`),i=l(t,e.width,`Key`),o=l(t,e.width,`Value`),d=s(12,a(`Scaled QKᵀ`,13,2,2,r,i)),f=c(3,n,l(a(`Attention`,14,2,e.width,d,o),e.width,`Projection`));v=c(3,f,l(u(l(s(11,f),2*e.width,`Expand`)),e.width,`Contract`))}else e.model===`CNN`&&(v=a(`1D patches`,16,2,v.cols*3,v)),v=l(v,e.width),e.model!==`Deep linear`&&(v=u(v)),e.model===`Residual`&&t>0&&(v=c(3,v,n))}v.rows>1&&(v=a(`Token mean`,15,1,v.cols,v)),v=l(v,1,`Readout`)}if(v.rows!==1||v.cols!==1||!r)throw Error(`Expected a scalar output with at least one trainable layer`);let y=v.id;v.name=`Logits`,g.set(`out`,v),g.set(`y`,f);let x=t.length,C=e.loss===`Custom`?_(e.objective):e.loss===`MSE`?s(18,c(3,s(7,v),s(20,f))):c(17,v,f);if(C.cols!==1||C.rows!==1)throw Error(`Objective must return one value per example`);a(`Mean loss`,19,1,1,C);let w=k(e),T=e.precision===`FP64`?8:4,E=t.reduce((e,t)=>e+t.rows*t.cols*(t.op===1?4:t.op===19?2:2*w),0),D=(E+(b(e.precision)?r:0))*T,A=e.probeFormat===`Same`?T:e.probeFormat===`FP64`?8:4,j=e.probe?E*A*(A===T?2:3)+r*8*(e.iters+3):0,M=r*T*o(b(e.precision)).length,N=M*(e.steps+1);if(D+j>p.graph)throw Error(`Graph and probes exceed 1.25 GB. Lower width, depth, samples or Lanczos iterations.`);if(e.record===`Full`&&N>p.fullHistory)throw Error(`Full history exceeds 256 MB. Choose checkpoints or replay.`);return{nodes:t,params:n,count:r,output:y,objectiveStart:x,layers:i,bytes:D,stateBytes:M,traceBytes:N,probeBytes:j}}let j;async function M(e,t){return j??=fetch(self.location.origin+`/webrun/engine.wasm`).then(async e=>{if(!e.ok)throw Error(`Missing engine.wasm. Run npm run wasm.`);return WebAssembly.compile(await e.arrayBuffer())}),new ee(e,(await WebAssembly.instantiate(await j)).exports,t)}function N(e,t){if(e.record===`Full`)return 1;if(e.record===`Replay`)return e.steps;let n=t.stateBytes;return e.record===`Auto`&&t.traceBytes<p.autoHistory?1:Math.max(10,Math.ceil(e.steps/Math.max(1,Math.floor(p.checkpoints/n)-1)))}var ee=class{c;w;graph;train;test;Array;format;kinds;custom;probeEngine;constructor(e,t,n){this.c=e,this.w=t,this.graph=A(e),this.Array=e.precision===`FP64`?Float64Array:Float32Array,this.format=x(e.precision),this.kinds=o(b(e.precision)),this.train=u(e),this.test=u(e,!0),e.optimizer===`Custom`&&(this.custom=function(e){let t=e.match(/\d*\.?\d+(?:e[+-]?\d+)?|[a-z]+|[^\s]/gi)??[];if(t.length>100)throw Error(`Update expression too long`);let n=0;function r(e=0){let i=t[n++],a;if(i===`(`){if(a=r(),t[n++]!==`)`)throw Error(`Missing )`)}else if(i===`-`){let e=r(3);a=t=>-e(t)}else if([`lr`,`g`,`w`,`m`,`decay`,`t`,`beta`].includes(i))a=e=>e[i];else if(Number.isFinite(Number(i)))a=()=>Number(i);else throw Error(`Expected lr, g, w, m, decay, beta, t or number`);for(;n<t.length;){let i=t[n],o=[`+`,`-`].includes(i)?1:[`*`,`/`].includes(i)?2:0;if(o<=e)break;n++;let s=a,c=r(o);a=e=>i===`+`?s(e)+c(e):i===`-`?s(e)-c(e):i===`*`?s(e)*c(e):s(e)/c(e)}return a}let i=r();if(n!==t.length)throw Error(`Unexpected token in update`);return i}(e.update)),t.reset(+(this.Array===Float64Array),x(e.actFormat),x(e.gradFormat)),t.precision(b(e.precision)?1:e.precision===`BF16 stochastic`?2:0,e.seed);for(let n of this.graph.nodes)t.node(n.op,n.from[0]??0,n.from[1]??0,n.rows,n.cols,k(e));n?this.load(n):this.initializeWeights()}initializeWeights(){let{c:e,graph:t}=this,n=c(e.seed);for(let r of t.params){let t=this.view(r);if(r.name.startsWith(`b`)){t.fill(0);continue}let i=e.scale*Math.sqrt(6/(r.rows+(e.init===`Xavier`?r.cols:0)));for(let a=0;a<r.rows*r.cols;a++)t[a]=e.init===`Normal`?e.scale*Math.sqrt(-2*Math.log(1-n())/r.rows)*Math.cos(2*Math.PI*n()):(n()*2-1)*i}this.w.round_weights(this.format)}selectLane(e){this.c!==e&&(this.c=e,this.train=u(e),this.test=u(e,!0),this.w.precision(b(e.precision)?1:e.precision===`BF16 stochastic`?2:0,e.seed))}loadWeights({buf:e}){for(let t of this.graph.params)this.view(t).set(e.subarray(t.offset,t.offset+t.rows*t.cols))}view(e,t=0,n=1){return new this.Array(this.w.memory.buffer,this.w.ptr(e.id,t),e.rows*e.cols*(s(e.op)?n:1))}state(e){let t=this.graph.count,n=new this.Array(t*this.kinds.length);for(let e of this.graph.params)for(let[r,i]of this.kinds.entries())n.set(this.view(e,i),e.offset+r*t);return{t:e,buf:n}}load({buf:e}){let t=this.graph.count;if(e.length!==this.kinds.length*t&&(this.kinds.length!==3||e.length!==4*t))throw Error(`Incompatible checkpoint`);for(let n of this.graph.params)for(let[r,i]of this.kinds.entries()){let a=n.offset+r*t;this.view(n,i).set(e.subarray(a,a+n.rows*n.cols))}}feed(e,t,n=e.length){let r=t?.length??n,i=this.view(this.graph.nodes[0],0,r),a=this.view(this.graph.nodes[1],0,r);for(let n=0;n<r;n++){let[r,o,s]=e[t?t[n]:n];i[n*2]=r,i[n*2+1]=o,a[n]=s}}grad(e){let t=f(this.c,e);return this.feed(this.train,t),this.w.run(t.length,this.graph.nodes.length-1,1)}update(e){let t=this.c,n=T(t,e);if(!this.custom)return this.w.step(g[t.optimizer],n,t.momentum,t.decay,e+1,this.format);let r={w:0,m:0,g:0,beta:t.momentum,t:e,decay:t.decay,lr:n};for(let e of this.graph.params){let n=this.view(e,b(t.precision)?4:0),i=this.view(e,1),a=this.view(e,2),o=this.view(e,3);for(let e=0;e<n.length;e++)r.w=n[e],r.g=i[e],r.m=a[e],o[e]=this.custom(r)}return this.w.step(g.Custom,n,t.momentum,t.decay,e+1,this.format)}row(e,t){let n=this.grad(e),r=Array(this.graph.layers).fill(0),i=0;for(let e of this.graph.params)r[e.layer-1]+=this.w.sumsq(e.id,1,1),i+=this.w.sumsq(e.id,0,1);let a=Math.sqrt(r.reduce((e,t)=>e+t,0));for(let e=0;e<r.length;e++)r[e]=Math.sqrt(r[e]);return{t:e,loss:n,grad:a,layers:r,weight:Math.sqrt(i),stalled:t}}async extra(e,t=!1,n,r=!1){let{c:i,graph:a}=this;if(r||e.t%i.valid===0||e.t===i.steps){let t=performance.now();this.feed(this.test),e.val=this.w.run(i.size,a.nodes.length-1,0);let r=0,o=this.view(a.nodes[a.output],0,i.size);for(let e=0;e<i.size;e++)r+=Number(+(o[e]>0)===this.test[e][2]);e.acc=r/i.size,n&&(n.validate+=performance.now()-t)}if(!t&&i.probe&&(r||e.t%i.probe===0||e.t===i.steps)){let t=performance.now(),r=i.probeSize||i.size,o=i.probeFormat===`FP64`||i.probeFormat===`Same`&&i.precision===`FP64`,s=this;if(o!==(this.Array===Float64Array)){s=this.probeEngine??=await M({...i,precision:o?`FP64`:`FP32`,actFormat:`FP32`,gradFormat:`FP32`,record:`Replay`});for(let e of a.params)s.view(e).set(this.view(e))}s.feed(this.train,void 0,r);let c=s.w.curvature(r,i.iters),[l,u,d]=new Float64Array(s.w.memory.buffer,c,3);n&&(n.probe+=performance.now()-t,n.probePath=`WASM`),Object.assign(e,{lambda:l,residual:u,iters:d,probePath:`WASM`})}}advance(e,t){for(let n=e;n<t;n++)this.grad(n),this.update(n)}decisionSurface(e){let{c:t,graph:n}=this,r=n.count>1e6?18:n.count>15e4?38:n.count>2e4?64:104,i=new Float32Array(r*r),a=Math.min(512,k(t));for(let e=0;e<i.length;e+=a){let t=Math.min(i.length-e,a),o=this.view(n.nodes[0],0,t);for(let n=0;n<t;n++)o[2*n]=4.4*((e+n)%r/(r-1)-.5),o[2*n+1]=4.4*(.5-Math.floor((e+n)/r)/(r-1));this.w.run(t,n.output,0);let s=this.view(n.nodes[n.output],0,t);for(let n=0;n<t;n++)i[e+n]=1/(1+Math.exp(-s[n]))}return{t:e,side:r,surface:i}}graphSummary(e){let t=this.c.batch;return{t:e,loss:this.grad(e),ids:f(this.c,e),stats:this.graph.nodes.map(e=>{let n=e.rows*e.cols*(s(e.op)?t:1);return{v:Math.sqrt(this.w.sumsq(e.id,0,t)/n),g:Math.sqrt(this.w.sumsq(e.id,1,t)/n)}})}}inspect(e,t,n,r){let{c:i,graph:a}=this,o=i.batch,s=a.nodes[t]??a.nodes[0],c={...e,node:s.id,v:this.view(s,0,o).slice(),g:this.view(s,1,o).slice(),edges:[],from:r,source:n};if(s.op===2){let e=s.from.map(e=>this.view(a.nodes[e],0,o));e.reduce((e,t)=>e+t.length,0)<=1e6&&(c.operands=e.map(e=>e.slice()))}s.op===1&&(b(i.precision)&&(c.master=this.view(s,4).slice()),c.m=this.view(s,2).slice(),c.s=this.view(s,3).slice());for(let e of a.nodes)e.from.forEach((t,n)=>{if(t!==s.id)return;let r=this.w.edge(e.id,n,o);c.edges.push({id:e.id,side:n,value:new this.Array(this.w.memory.buffer,r,c.g.length).slice()})});return c}};function P(e,t,n,r,i){return{setup:0,train:0,validate:0,probe:0,record:0,wall:0,lanes:t,threads:n,reason:r,probePath:`Off`,memory:e.bytes+e.probeBytes,calibration:i}}function F(e){return[e.loss,e.grad,e.val??0,e.weight??0].every(Number.isFinite)}function I(){let e=navigator.deviceMemory??4;return Math.min(384,Math.max(64,e*48))*1e6}function te(e){return Math.max(1,Math.min(4,(navigator.hardwareConcurrency||2)-1,Math.floor(I()/(e.bytes+e.probeBytes+e.count*16+4e6))))}function ne(e,t){let n=/* @__PURE__ */ new Map;for(let r of e){let e=w(r.c),i=JSON.stringify([e.backend,e.model,e.depth,e.width,e.activation,e.batch,e.steps,e.precision,e.loss,e.optimizer,e.probe,e.probeSize,e.valid,e.size,e.iters,e.probeFormat,e.gradFormat,e.actFormat,e.model===`Custom`?e.graph:null,e.loss===`Custom`?e.objective:null,e.optimizer===`Custom`?e.update:null]),a=n.get(i)??[];a.push({...r,c:t?{...e,record:`Replay`}:e}),n.set(i,a)}return n.values()}async function L({id:e,c:t,keep:n},{sweep:r,reason:i,threads:a,start:o,calibration:s},{send:c,yieldUI:l,stopping:u}){let d=performance.now(),f=await M(t,o),p=N(t,f.graph),m=o?.t??0,h=P(f.graph,1,a,i,s);h.setup=performance.now()-d;let g=d,_=[],v=[],y=0,b=t.precision===`FP64`?`WASM · FP64`:`WASM`;for(let i=m;i<=t.steps;i++){let a=u()&&i<t.steps,o=performance.now();(r?n&&(i===m||i===t.steps):a||i===m||i===t.steps||i%p===0)&&v.push(f.state(i)),h.record+=performance.now()-o,o=performance.now();let s=f.row(i,y);h.train+=performance.now()-o,(a||i===t.steps||i%t.valid===0||t.probe&&i%t.probe===0)&&F(s)&&await f.extra(s,!1,h,a),o=performance.now(),_.push(s);let x=!F(s),S=x||a||i===t.steps;if(S||(y=f.update(i)),h.train+=performance.now()-o,h.wall=performance.now()-d,(S||performance.now()-g>50||!r&&i===m)&&((S||!r)&&(c({type:`progress`,profile:h,id:e,rows:_,states:v,path:b,done:S,cancelled:a,divergent:x,ms:performance.now()-d},v.map(e=>e.buf.buffer)),_=[],v=[]),S||(await l(),g=performance.now())),S)break}}var re=`// Forward-over-reverse HVP. Every pair stores (primal, directional derivative).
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
`;const R=/* @__PURE__ */ new Map([[`Tanh`,0],[`ReLU`,1],[`Sigmoid`,3],[`Identity`,5]]),z=/* @__PURE__ */ new Map([[`FP32`,0],[`BF16`,1],[`BF16 + master`,2],[`BF16 stochastic`,3]]);function ie(e){return[`MLP`,`Linear`,`Deep linear`].includes(e.model)&&z.has(e.precision)&&e.actFormat===`FP32`&&e.gradFormat===`FP32`&&[`SGD`,`AdamW`].includes(e.optimizer)&&e.loss!==`Custom`&&(e.model!==`MLP`||R.has(e.activation))}function B(e,t){return 3+(t.layers-1)*e.width}function V(e,t,n,r){let i=R.get(e.model===`MLP`?e.activation:`Identity`),a=z.get(e.precision);if(i===void 0||a===void 0)throw Error(`Unsupported WebGPU configuration`);let s=B(e,t);return{features:s,blocks:o(b(e.precision)).length,storage:a,command:a=>{let o=Math.min(a,t.layers-1),c=t.params[2*o],l=o===0?0:2+(o-1)*e.width;return[r,n,t.count,s,c.rows,c.cols,l,l+c.rows,c.offset,a,t.layers,i]}}}function ae(e,t){let n=t.count*48+e.batch*(16+8*e.width*e.depth+192);return Math.min(32,Math.floor(12e7/n))}function H(e,t){if(!e.probe||e.probeFormat===`FP64`)return 0;let n=e.probeSize||e.size;return 16*n*B(e,t)+12*n+4*t.count*(1+Math.min(e.iters,t.count))}async function oe(e){let{dev:t,group:n}=e,r=t.createShaderModule({code:re}),i=(await r.getCompilationInfo()).messages.filter(e=>e.type===`error`);if(i.length)throw Error(i.map(e=>e.lineNum+` `+e.message).join(` `));let a=t.createPipelineLayout({bindGroupLayouts:[n]});return Promise.all([`forward`,`backward`,`hvp`,`project`,`subtract`,`lengthOfVector`,`normalizeVector`].map(e=>t.createComputePipelineAsync({layout:a,compute:{module:r,entryPoint:e}})))}const U=/* @__PURE__ */ new WeakMap;async function se(e,t,n,r){let{dev:i}=e,a=t[0],o=t.length,s=a.probeSize||a.size,c=n.layers,l=n.count,d=Math.min(a.iters,l),{features:f,blocks:p,command:m}=V(a,n,o,s),h=Math.max(256,i.limits.minUniformBufferOffsetAlignment);U.has(i)||U.set(i,oe(e));let g=await U.get(i),_=[],v=GPUBufferUsage;function y(e,t=v.STORAGE|v.COPY_DST){let n=i.createBuffer({size:e*4,usage:t});return _.push(n),n}let b=new Uint32Array(d*c*h/4),x=[],S=e=>Math.ceil(e/16);for(let e=0;e<d;e++){let t=t=>(e*c+t)*h;for(let r=0;r<c;r++){let i=n.params[2*r];b.set([...m(r),e,p,d,+(a.loss===`MSE`)],t(r)/4),x.push([0,S(i.cols),S(s),t(r)])}for(let e=c-1;e>=0;e--){let r=n.params[2*e];e>0&&x.push([1,S(r.rows),S(s),t(e)]),x.push([2,S(r.cols),S(r.rows+1),t(e)])}let r=Math.ceil(l/256);x.push([3,e+1,1,t(0)],[4,r,1,t(0)],[5,1,1,t(0)]),e+1<d&&x.push([6,r,1,t(0)])}let C=2*o*d,w=[y(b.length,v.UNIFORM|v.COPY_DST),r,y(s*o*f*2),y(s*o*f*2),y(s*o*3),y(1),y(l*(d+1)*o),y(C+o*d,v.STORAGE|v.COPY_SRC)],T=y(C,v.MAP_READ|v.COPY_DST),E=i.createBindGroup({layout:e.group,entries:w.map((e,t)=>({binding:t,resource:{buffer:e,size:t===0?64:void 0}}))});i.queue.writeBuffer(w[0],0,b);let D=new Float32Array(o*s*3);t.forEach((e,t)=>{let n=u(e);for(let e=0;e<s;e++)D.set(n[e],3*(t*s+e))}),i.queue.writeBuffer(w[4],0,D);let O=1729,k=0,A=new Float32Array(l);for(let e=0;e<l;e++){O=Math.imul(1664525,O)+0x3c6ef35f>>>0;let t=O/4294967296-.5;k+=t*t,A[e]=t}k=Math.sqrt(k);for(let e=0;e<l;e++)A[e]/=k;for(let e=0;e<o;e++)i.queue.writeBuffer(w[6],e*l*4,A);return{destroy(){for(let e of _)e.destroy()},async run(e){let n=i.createCommandEncoder(),r=n.beginComputePass();for(let[e,t,n,i]of x)r.setPipeline(g[e]),r.setBindGroup(0,E,[i]),r.dispatchWorkgroups(t,n,o);r.end(),n.copyBufferToBuffer(w[7],0,T,0,C*4),i.queue.submit([n.finish()]),await T.mapAsync(GPUMapMode.READ);try{let n=new Float32Array(T.getMappedRange()),r=e.w,i=r.scratch(d*2);return t.map((e,t)=>{new Float64Array(r.memory.buffer,i,2*d).set(n.subarray(t*2*d,(t+1)*2*d));let a=r.ritz(d),[o,s,c]=new Float64Array(r.memory.buffer,a,3);return{lambda:o,residual:s,iters:c,probePath:`WebGPU`}})}finally{T.unmap()}}}}var ce=`// One z slice per independent model. Offsets are in words except for the
// dynamic uniform offset. One slot describes one step in the submitted chunk.
struct Command {
  batch: u32, lanes: u32, params: u32, features: u32,
  inputs: u32, outputs: u32, x: u32, y: u32,
  param: u32, layer: u32, depth: u32, activation: u32,
  slot: u32, bf16: u32, adam: u32, loss: u32,
  boundaries: array<vec4u, 5>,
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

// One workgroup per (layer, lane), plus one for the loss. The parameter
// offsets include the end of the last layer. Reduction order stays unchanged.
fn boundary(layer: u32) -> u32 {
  return c.boundaries[layer / 4u][layer % 4u];
}
var<workgroup> tmp: array<vec4f, 128>;
@compute @workgroup_size(128)
fn reduce(@builtin(local_invocation_index) i: u32, @builtin(workgroup_id) group: vec3u) {
  let lane = group.z;
  var v = vec4f(0.);
  let layer = group.x;
  if layer == c.depth {
    for (var j = i; j < c.batch; j += 128u) {
      v.x += signal[feature(lane, j) + c.y] / f32(c.batch);
    }
  } else {
    let end = boundary(layer + 1u);
    for (var k = boundary(layer) + i; k < end; k += 128u) {
      v += scratch[lane * c.params + k];
    }
  }

  tmp[i] = v;
  workgroupBarrier();
  for (var s = 64u; s > 0u; s = s / 2u) {
    if i < s { tmp[i] += tmp[i + s]; }
    workgroupBarrier();
  }
  if i == 0u {
    metrics[(c.slot * c.lanes + lane) * (c.depth + 1u) + layer] = tmp[0];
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
`;async function le(){let e=await navigator.gpu?.requestAdapter();if(!e)throw Error(`WebGPU is unavailable on this browser or device.`);let t=await e.requestDevice(),n=t.createShaderModule({code:ce}),r=(await n.getCompilationInfo()).messages.filter(e=>e.type===`error`);if(r.length)throw Error(r.map(e=>e.lineNum+` `+e.message).join(`; `));let i=t.createBindGroupLayout({entries:Array.from({length:8},(e,t)=>({binding:t,visibility:GPUShaderStage.COMPUTE,buffer:t===0?{hasDynamicOffset:!0,type:`uniform`}:{type:t===4||t===5?`read-only-storage`:`storage`}}))}),a=t.createPipelineLayout({bindGroupLayouts:[i]});return{dev:t,pipes:await Promise.all([`forward`,`backward`,`update`,`reduce`,`tileForward`,`tileBackward`,`tileUpdate`].map(e=>t.createComputePipelineAsync({layout:a,compute:{module:n,entryPoint:e}}))),group:i}}var W=class{ctx;configs;graph;resources=[];buffers;bindings;stepStride;plan=[];samples;input;settings;noise;blocks;stateSize;metricSize;read;stateRead;constructor(e,t,n,r){this.ctx=e,this.configs=t,this.graph=n;let{dev:i,group:a}=e,o=t[0],s=t.length,{layers:c,count:l}=n,d=o.batch,{features:f,blocks:p,storage:m,command:h}=V(o,n,s,d);this.blocks=p,this.stateSize=l*s*this.blocks,this.metricSize=s*(c+1)*4,this.samples=t.map(e=>u(e)),this.input=new Float32Array(d*3*s*16),this.settings=new Float32Array(6*s*16),this.noise=new Uint32Array(this.settings.buffer);let g=Math.max(256,i.limits.minUniformBufferOffsetAlignment);this.stepStride=(c+1)*g;let _=GPUBufferUsage,v=(e,t=_.STORAGE|_.COPY_SRC|_.COPY_DST)=>{let n=i.createBuffer({size:e*4,usage:t});return this.resources.push(n),n},y=n.params.filter((e,t)=>t%2==0).map(e=>e.offset);if(y.push(l),y.length>20)throw Error(`Too many layers for the GPU reduction layout`);let b=new Uint32Array(16*this.stepStride/4);for(let e=0;e<16;e++)for(let t=0;t<=c;t++){let n=e*this.stepStride+t*g;t===c&&b.set(y,n/4+16),b.set([...h(t),e,m,+(o.optimizer===`AdamW`),+(o.loss===`MSE`)],n/4)}let x=e=>e>0&&e<c-1&&o.width>=32&&d>=16,S=(e,t,n,r)=>{let i=x(r)?16:8;this.plan.push({pipe:x(r)?e+4:e,x:Math.ceil(t/i),y:Math.ceil(n/i),offset:r*g})};for(let e=0;e<c;e++)S(0,n.params[2*e].cols,d,e);for(let e=c-1;e>=0;e--){let t=n.params[2*e];e>0&&S(1,t.rows,d,e),x(e)?S(2,t.cols,t.rows+1,e):this.plan.push({pipe:2,x:Math.ceil((t.rows+1)*t.cols/128),y:1,offset:e*g})}this.plan.push({pipe:3,x:c+1,y:1,offset:c*g}),this.buffers=[v(b.length,_.UNIFORM|_.COPY_DST),v(this.stateSize),v(d*s*f),v(d*s*f),v(d*3*s*16),v(6*s*16),v(l*4*s),v(this.metricSize*16)],this.read=v(this.metricSize*16,_.MAP_READ|_.COPY_DST),this.stateRead=v(this.stateSize,_.MAP_READ|_.COPY_DST),this.bindings=i.createBindGroup({layout:a,entries:this.buffers.map((e,t)=>({binding:t,resource:{buffer:e,size:t===0?144:void 0}}))}),i.queue.writeBuffer(this.buffers[0],0,b),r.forEach(({buf:e},t)=>i.queue.writeBuffer(this.buffers[1],t*l*4*this.blocks,e))}get state(){return this.buffers[1]}async advance(e,t,n){let{dev:r,pipes:i}=this.ctx,a=this.configs,o=a.length,s=a[0].batch,{input:c,settings:l,noise:u}=this,d=r.createCommandEncoder(),p=d.beginComputePass();for(let n=0;n<t;n++){let t=e+n,r=1-.999**(t+1),d=Math.imul(t+1,0x9e3779b9);a.forEach((e,i)=>{let a=n*o+i,p=f(e,t),m=this.samples[i];for(let e=0,t=a*s*3;e<s;e++,t+=3){let n=m[p[e]];c[t]=n[0],c[t+1]=n[1],c[t+2]=n[2]}let h=a*6;l[h]=T(e,t),l[h+1]=e.momentum,l[h+2]=e.decay,l[h+3]=1-e.momentum**(t+1),l[h+4]=r,u[h+5]=e.seed^d});for(let e of this.plan)p.setPipeline(i[e.pipe]),p.setBindGroup(0,this.bindings,[n*this.stepStride+e.offset]),p.dispatchWorkgroups(e.x,e.y,o)}p.end();let m=this.metricSize*t*4;d.copyBufferToBuffer(this.buffers[7],0,this.read,0,m),n&&d.copyBufferToBuffer(this.buffers[1],0,this.stateRead,0,this.stateSize*4),r.queue.writeBuffer(this.buffers[4],0,c,0,t*o*s*3),r.queue.writeBuffer(this.buffers[5],0,l,0,t*o*6),r.queue.submit([d.finish()]),await Promise.all([this.read.mapAsync(GPUMapMode.READ,0,m),n?this.stateRead.mapAsync(GPUMapMode.READ):void 0]);let h=new Float32Array(this.read.getMappedRange(0,m)),g=n?new Float32Array(this.stateRead.getMappedRange()):null,_=a.map((n,r)=>{let i=[];for(let n=0;n<t;n++){let t=0,a=0,s=0,c=0,l=[],u=(n*o+r)*(this.graph.layers+1)*4;for(let e=0;e<this.graph.layers;e++,u+=4)l.push(Math.sqrt(h[u])),t+=h[u],a+=h[u+1],s+=h[u+2],c+=h[u+3];i.push({t:e+n,loss:h[u],grad:Math.sqrt(t),layers:l,weight:Math.sqrt(a),stalled:s/Math.max(1,c)})}let a=this.graph.count*this.blocks;return{rows:i,state:g?{t:e+t,buf:g.slice(r*a,(r+1)*a)}:null}});return this.read.unmap(),g&&this.stateRead.unmap(),_}async snapshot(e){let{dev:t}=this.ctx;if(this.configs.length!==1)throw Error(`Expected a single trajectory`);let n=t.createCommandEncoder();n.copyBufferToBuffer(this.buffers[1],0,this.stateRead,0,this.stateSize*4),t.queue.submit([n.finish()]),await this.stateRead.mapAsync(GPUMapMode.READ);let r=new Float32Array(this.stateRead.getMappedRange()).slice();return this.stateRead.unmap(),{t:e,buf:r}}destroy(){for(let e of this.resources)e.destroy()}};async function ue(e,t,n,r){let i=await M(t),a=new W(e,Array.from({length:r},()=>t),n,Array.from({length:r},()=>i.state(0)));try{i.grad(0),i.update(0),await a.advance(0,1,!1);let e=Math.min(t.steps,n.count*t.batch>1e6?2:6),o=performance.now();for(let t=0;t<e;t++)i.grad(t),i.update(t);let s=(performance.now()-o)/e;return o=performance.now(),await a.advance(0,e,!1),{cpu:s,gpu:(performance.now()-o)/(e*r)}}finally{a.destroy()}}async function de(e,t,{sweep:n,start:r,reason:i,calibration:a},{send:o,yieldUI:s,stopping:c}){let l=t[0].c,u=performance.now(),d=await M(l,r),f=d.graph,m=t.map(e=>e.c),h=P(f,t.length,1,i,a),g=m.map((e,t)=>r?{t:r.t,buf:r.buf.slice()}:(t&&(d.selectLane(e),d.initializeWeights()),d.state(0))),_=new W(e,m,f,g),v=g[0].t,y=l.record===`Full`?1:Math.max(8,N(l,f)),b=g.map((e,r)=>n&&t[r].keep?e:void 0),x=t.map(()=>[]),S=/* @__PURE__ */ new Set,C=t.map(()=>0),w;try{let i=H(l,f);for(i>0&&i*t.length<=p.gpuProbe&&(w=await se(e,m,f,_.state)),h.setup=performance.now()-u;v<=l.steps;){let e=c()&&!n&&v<l.steps,i=e||v===l.steps;e&&g[0].t!==v&&(g[0]=await _.snapshot(v));let a=i||v%y===0||v===(r?.t??0),f=l.probe&&(i||v%l.probe===0),p=performance.now(),T=w&&f?await w.run(d):void 0;T&&(h.probePath=`WebGPU`,h.probe+=performance.now()-p);let E=[],D=[];for(let[e,t]of m.entries())if(!S.has(e)&&(i||v%l.valid===0||l.probe&&v%l.probe===0)){p=performance.now(),(i||v%l.valid===0||!w)&&(d.selectLane(t),d.loadWeights(g[e])),h.record+=performance.now()-p,p=performance.now();let n=i?D[e]=d.row(v,C[e]):{t:v};h.train+=performance.now()-p,await d.extra(n,!!w,h,i),T&&Object.assign(n,T[e]),E[e]=n}let O=Math.min(l.steps,v+16),k=e=>e===l.steps||e%l.valid===0||l.probe&&e%l.probe===0||!n&&e%y===0;for(let e=v+1;e<O;e++)if(k(e)){O=e;break}p=performance.now();let A=i?null:await _.advance(v,O-v,O===l.steps||O%l.valid===0||!w&&!!l.probe&&O%l.probe===0||!n&&O%y===0);h.train+=performance.now()-p,h.wall=performance.now()-u;for(let[r,s]of t.entries()){if(S.has(r))continue;let c=A?A[r].rows:[D[r]];if(A&&E[r]&&Object.assign(c[0],E[r]),A)for(let e of c){let t=e.stalled;e.stalled=C[r],C[r]=t}let l=c.findIndex(e=>!F(e));l!==-1&&(c.splice(l+1),S.add(r));let d=i||l!==-1,f=n?s.keep&&d&&l===-1?[b[r],g[r]]:[]:a?[g[r]]:[];x[r].push(...c),(d||!n)&&(o({type:`progress`,profile:h,id:s.id,rows:x[r],states:f,path:`WebGPU`,done:d,cancelled:e,divergent:l!==-1,ms:performance.now()-u,lanes:t.length},f.map(e=>e.buf.buffer)),x[r]=[]),A?.[r].state&&(g[r]=A[r].state)}if(i||S.size===t.length)break;v=O,await s()}}finally{w?.destroy(),_.destroy()}}const G=function(e,t=[]){self.postMessage(e,{transfer:t})},K=(e=0)=>new Promise(t=>setTimeout(t,e));let q=!1,J=!1,Y,X=!1;async function Z(){for(await K();q;)await K(35)}const Q={send:G,yieldUI:Z,stopping:()=>J},et={...Q,yieldUI:async()=>{for(;q;)await K(35)}},$=/* @__PURE__ */ new Set;async function tt(e,t,n,r){let i=/* @__PURE__ */ new Set,a=[...$];await Promise.all(Array.from({length:t},async function(){let o=a.pop();if(!o){try{o=new Worker(new URL(
/* @vite-ignore */
`/webrun/assets/lane-7b5mQkzz.js`,``+import.meta.url),{type:`module`})}catch{return}$.add(o)}let s=o;for(;e.length;){q&&await Z();let a=e.shift();if(!a)return;i.add(a.id),G({type:`active`,ids:[...i]});let o=await new Promise(e=>{s.onmessage=({data:t})=>{t.type===`ready`?e(!0):t.type===`progress`?G(t,t.states.map(e=>e.buf.buffer)):G(t)},s.onerror=t=>{t.preventDefault(),e(!1)},s.postMessage({type:`run`,task:a,threads:t,reason:n,calibration:r})});if(i.delete(a.id),!o){s.terminate(),$.delete(s),e.unshift(a);return}}}))}async function nt(e,t,n){for(let r of ne(e,t)){let e=r[0].c;try{let i=A(e),a=Math.min(ae(e,i),Math.max(1,Math.floor(p.gpuProbe/Math.max(1,H(e,i)))),Math.max(1,Math.floor(I()/(i.bytes+i.probeBytes+1e6)))),o=ie(e)&&a>0;if(e.backend===`WebGPU`&&!o)throw Error(`WebGPU supports dense FP32/BF16 models with SGD or AdamW, standard loss and Tanh, ReLU, Sigmoid or Identity. Choose Auto for WASM fallback.`);let s=o&&(e.backend===`WebGPU`||e.backend===`Auto`&&(r.length>=4||i.count>=8192));if(s&&!Y&&!X)try{Y=await le(),Y.dev.lost.then(()=>{Y=void 0,X=!0})}catch(t){if(X=!0,G({type:`fallback`,message:String(t)}),e.backend===`WebGPU`)throw t}if(e.backend===`WebGPU`&&!Y)throw Error(`WebGPU unavailable. Select Auto or WASM.`);let c=t?Math.min(te(i),r.length):1,l,u=e.backend===`Auto`?o?s?`WebGPU unavailable`:`Small job`:`WASM required for this configuration`:`Manual selection`;if(s&&Y&&e.backend===`Auto`)try{if(i.count*e.batch<4e7){let t=Math.min(a,r.length,4);l=await ue(Y,e,i,t),s=l.gpu<l.cpu/c||!!e.probe&&e.probeFormat!==`FP64`&&i.count>=8192,u=s?`Measured throughput and probe support`:`Measured CPU throughput`}else u=`Large dense model`}catch(e){s=!1,u=`Calibration failed`,G({type:`fallback`,message:String(e)})}if((!s||!Y)&&c>1&&typeof Worker<`u`){if(await tt(r,c,u,l),!r.length)continue;u=`Nested workers unavailable`}for(;r.length;){if(!q&&s&&Y||await Z(),e.backend===`WebGPU`&&!Y)throw Error(`WebGPU device was lost.`);let i=s?Y:void 0,o=r.splice(0,i?a:1);G({type:`active`,ids:o.map(e=>e.id)});try{let e={sweep:t,reason:u,start:n,calibration:l,threads:1};i?await de(i,o,e,et):await L(o[0],e,Q)}catch(r){if(i&&e.backend===`Auto`){X=!0,Y=void 0,G({type:`fallback`,message:String(r)});for(let e of o){G({type:`restart`,id:e.id});try{await L(e,{sweep:t,start:n,reason:`WebGPU fallback`,threads:1},Q)}catch(t){G({type:`error`,ids:[e.id],message:String(t)})}}}else G({type:`error`,ids:o.map(e=>e.id),message:String(r)})}}}catch(e){G({type:`error`,ids:r.map(e=>e.id),message:String(e)})}}}self.onmessage=async({data:e})=>{if(e.type===`stop`)q=!1,J=!0;else if(e.type===`pause`){if(J)return;q=e.value,$.forEach(t=>t.postMessage(e))}else try{q=!1,J=!1;let{list:t,priorityCount:n=0,sweep:r,start:i}=e;n&&await nt(t.slice(0,n),r,i),await nt(t.slice(n),r,i)}catch(t){G({type:`error`,ids:e.list.map(e=>e.id),message:String(t)})}finally{for(let e of $)e.terminate();$.clear(),G({type:`end`})}};