const f={0:`Input`,1:`Parameter`,2:`MatMul`,3:`Add`,4:`Multiply`,5:`Tanh`,6:`ReLU`,7:`Sigmoid`,8:`SiLU`,9:`Sin`,10:`Identity`,11:`Layer norm`,12:`Softmax`,13:`Scaled QKᵀ`,14:`Attention × V`,15:`Mean pool`,16:`1D patches`,17:`Logit BCE`,18:`Square`,19:`Mean`,20:`Negate`,21:`Exp`,22:`Log`},p={Tanh:5,ReLU:6,SiLU:8,Sigmoid:7,Sin:9,Identity:10},m={SGD:0,AdamW:1,RMSProp:2,AdaGrad:3,Custom:4},h={FP32:0,BF16:1,FP16:2,"FP8 E4M3":3,"FP8 E5M2":4,INT8:5},i=[0,2,3],a=[...i,4],o=e=>e?a:i;function s(e){let t=e|0;return()=>{t=t+0x6d2b79f5|0;let e=Math.imul(t^t>>>15,1|t);return(((e^=e+Math.imul(e^e>>>7,61|e))^e>>>14)>>>0)/4294967296}}function c(e,t=!1){let n=s(e.dataSeed+(t?79219:0)),r=()=>Math.sqrt(-2*Math.log(1-n()))*Math.cos(2*Math.PI*n()),i=[];for(let t=0;t<e.size;t++){let a=t%2,o=a?1:-1,s=0,c=0,l=n(),u=l*Math.PI;if(e.dataset===`Moons`&&(s=(Math.cos(u)-.5)*o,c=(Math.sin(u)-.25)*o*1.35),e.dataset===`Circles`){let e=a?1.36:.65;s=Math.cos(u*2)*e,c=Math.sin(u*2)*e}if(e.dataset===`Spirals`&&(u=l*1.45*Math.PI+a*Math.PI,s=Math.cos(u)*(.12+1.5*l),c=Math.sin(u)*(.12+1.5*l)),e.dataset===`XOR`||e.dataset===`Teacher`){s=3.2*l-1.6,c=3.2*n()-1.6;let t=e.dataset===`XOR`?s*c:Math.tanh(3*s-2*c)+Math.tanh(-4*s-c+1.1)+Math.tanh(4*c-.7);a=Number(t>0)}i.push([s+r()*e.noise,c+r()*e.noise,a])}return i}const l=/* @__PURE__ */ new WeakMap;function u(e,t){let n=e.batch*t,r=[],i=Math.floor(n/e.size),a=n%e.size;for(;r.length<e.batch;){let t=l.get(e);if(!t||t.epoch!==i){let n=Array.from({length:e.size},(e,t)=>t),r=s(e.seed+1337+Math.imul(i,0x9e3779b9));if(e.batch!==e.size)for(let t=e.size-1;t>0;t--){let e=Math.floor(r()*(t+1));[n[t],n[e]]=[n[e],n[t]]}t={epoch:i,order:n},l.set(e,t)}r.push(...t.order.slice(a,a+e.batch-r.length)),a=0,i++}return r}const d={graph:125e7,fullHistory:256e6,autoHistory:32e6,checkpoints:64e6,sweepCheckpoints:64e6,recentHistory:45e7,recentRuns:40,gpuProbe:11e7,sweepValues:25e6},e=[`Moons`,`Circles`,`Spirals`,`XOR`,`Teacher`],t=[`MLP`,`Residual`,`Linear`,`Deep linear`,`CNN`,`Transformer`,`Custom`],n=Object.keys(p),r=Object.keys(m),g=Object.keys(h),_=[...g,`FP64`,`BF16 + master`,`BF16 stochastic`,`FP16 + master`,`FP8 E4M3 + master`,`FP8 E5M2 + master`],v=e=>e.endsWith(` + master`);function y(e){let t=e.replace(/( \+ master| stochastic)$/,``);if(t===`FP64`)return h.FP32;if(!Object.hasOwn(h,t))throw Error(`Unknown storage format `+t);return h[t]}const b={dataset:{title:`Dataset`,options:e},model:{title:`Architecture`,options:t},width:{title:`Width`,min:1,max:4096,int:!0},depth:{title:`Hidden layers`,min:1,max:16,int:!0},activation:{title:`Activation`,options:n},optimizer:{title:`Optimizer`,options:r},lr:{title:`Learning rate`,min:1e-8,max:100},momentum:{title:`Momentum`,min:0,max:.99999},steps:{title:`Steps`,min:1,max:1e4,int:!0},batch:{title:`Batch size`,min:1,max:4096,int:!0},seed:{title:`Seed`,min:0,max:99999999,int:!0},precision:{title:`Precision`,options:_},decay:{title:`Weight decay`,min:0,max:1},noise:{title:`Noise`,min:0,max:1},size:{title:`Training samples`,min:16,max:4096,int:!0},dataSeed:{title:`Data seed`,min:0,max:99999999,int:!0},init:{title:`Initialization`,options:[`Xavier`,`He`,`Normal`]},scale:{title:`Init scale`,min:.001,max:10},loss:{title:`Objective`,options:[`Cross-entropy`,`MSE`,`Custom`]},schedule:{title:`Schedule`,options:[`Constant`,`Cosine`,`Linear`]},backend:{title:`Device`,options:[`Auto`,`WASM`,`WebGPU`]},record:{title:`Recording`,options:[`Auto`,`Full`,`Checkpoints`,`Replay`]},probe:{title:`Hessian every`,min:0,max:1e4,int:!0},iters:{title:`Lanczos iterations`,min:2,max:24,int:!0},probeSize:{title:`Probe samples`,min:0,max:4096,int:!0},valid:{title:`Validate every`,min:1,max:1e4,int:!0},actFormat:{title:`Activation storage`,options:g},gradFormat:{title:`Adjoint storage`,options:g},probeFormat:{title:`Probe arithmetic`,options:[`Same`,`FP32`,`FP64`]}},x={dataset:`Moons`,model:`MLP`,width:32,depth:2,activation:`Tanh`,optimizer:`AdamW`,lr:.012,momentum:.9,steps:300,batch:64,seed:7,precision:`FP32`,decay:0,noise:.14,size:512,dataSeed:17,init:`Xavier`,scale:1,loss:`Cross-entropy`,schedule:`Constant`,backend:`Auto`,record:`Auto`,probe:25,iters:8,probeSize:128,valid:10,actFormat:`FP32`,gradFormat:`FP32`,probeFormat:`Same`,graph:`h1 = tanh(dense(x, 32))
h2 = tanh(dense(h1, 32))
out = dense(h2, 1)`,objective:`square(add(sigmoid(out), neg(y)))`,update:`lr * (g + decay * w)`};function S(e){if(!e||typeof e!=`object`||Array.isArray(e))throw Error(`Expected an experiment object`);let t={...x,...e};for(let e of Object.keys(t)){if(!Object.hasOwn(x,e))throw Error(`Unknown field `+e);let n=t[e],r=b[e];if(!r){if(typeof n!=`string`||n.length>8e3)throw Error(`Invalid `+e)}else if(`options`in r){if(!r.options.includes(n))throw Error(`Invalid `+r.title)}else if(typeof n!=`number`||!Number.isFinite(n)||n<r.min||n>r.max||`int`in r&&!Number.isInteger(n))throw Error(`${r.title} must be ${r.min}–${r.max}${`int`in r?` (integer)`:``}`)}if(t.precision===`FP64`&&(t.actFormat!==`FP32`||t.gradFormat!==`FP32`))throw Error(`FP64 uses full precision throughout. Reset the activation and adjoint overrides.`);if(t.batch>t.size)throw Error(`Batch size exceeds training set`);if(t.probe&&t.probeSize>t.size)throw Error(`Probe samples exceed training set. Set 0 for full data.`);return t}function C(e,t){let n=t/e.steps;return e.lr*(e.schedule===`Cosine`?(1+Math.cos(Math.PI*n))/2:e.schedule===`Linear`?1-n:1)}e.slice(0,3),Array.from({length:6},(e,t)=>.001*1e3**(t/5)),{...x};const w=Object.entries(p).map(([e,t])=>[e.toLowerCase(),t]),T=[[`norm`,11],[`softmax`,12],[`square`,18],[`neg`,20],[`exp`,21],[`log`,22]],E=new Map([...w,...T]);[...w.map(([e])=>e),...T.map(([e])=>e)];const D=e=>Math.max(512,e.size);function O(e){let t=[],n=[],r=0,i=0;function a(e,a,o,s,...c){if(!Number.isInteger(s)||s<1||s>16384||t.length>300)throw Error(`Invalid tensor shape or graph too large`);let l={id:t.length,name:e,op:a,rows:o,cols:s,from:c.map(e=>e.id),layer:i,offset:r};return a===1&&(n.push(l),r+=o*s),t.push(l),l}let s=(e,t,n=f[e])=>a(n,e,t.rows,t.cols,t);function c(e,t,n){if(t.rows!==n.rows||t.cols!==n.cols)throw Error(f[e]+` expects matching shapes`);return a(f[e],e,t.rows,t.cols,t,n)}function l(e,t,n=`Dense `+(i+1)){i++;let r=a(`W`+i,1,e.cols,t),o=a(n,2,e.rows,t,e,r),s=a(`b`+i,1,1,t);return a(`Bias `+i,3,e.rows,t,o,s)}function u(t){return s(p[e.activation],t)}let m=a(`Features`,0,1,2),h=a(`Labels`,0,1,1),g=/* @__PURE__ */ new Map([[`x`,m]]);function _(e){let t=e.match(/[a-zA-Z_]\w*|\d+|[^\s]/g)??[],n=0;function r(r){if(t[n++]!==r)throw Error(`Expected `+r+` in `+e)}function i(e){if(e>40)throw Error(`Expression nesting exceeds 40`);let a=t[n++],o=g.get(a);if(o)return o;r(`(`);let u=i(e+1),d;if(a===`dense`){r(`,`);let e=Number(t[n++]);if(e>b.width.max)throw Error(`Maximum layer width is `+b.width.max);d=l(u,e)}else if(a===`add`||a===`mul`)r(`,`),d=c(a===`add`?3:4,u,i(e+1));else{let e=E.get(a);if(e===void 0)throw Error(`Unknown function `+a);d=s(e,u)}return r(`)`),d}let a=i(0);if(n!==t.length)throw Error(`Unexpected token `+t[n]);return a}let y=m;if(e.model===`Custom`){for(let t of e.graph.split(`
`).map(e=>e.trim()).filter(Boolean)){let e=t.match(/^([A-Za-z_]\w*)\s*=\s*(.+)$/);if(!e||g.has(e[1])||e[1]===`y`)throw Error(`Invalid or repeated name in `+t);let n=_(e[2]);g.set(e[1],n),n!==m&&(n.name=e[1])}if(!g.has(`out`))throw Error(`End the model with out = dense(…, 1)`);y=g.get(`out`)}else{(e.model===`CNN`||e.model===`Transformer`)&&(y=a(`2 tokens`,10,2,1,m)),e.model===`Transformer`&&(y=l(y,e.width,`Embedding`),y=a(`Position`,3,2,e.width,y,a(`Position table`,1,2,e.width)));for(let t=0;t<e.depth&&e.model!==`Linear`;t++){let n=y;if(e.model===`Transformer`){let t=s(11,y),r=l(t,e.width,`Query`),i=l(t,e.width,`Key`),o=l(t,e.width,`Value`),d=s(12,a(`Scaled QKᵀ`,13,2,2,r,i)),f=c(3,n,l(a(`Attention`,14,2,e.width,d,o),e.width,`Projection`));y=c(3,f,l(u(l(s(11,f),2*e.width,`Expand`)),e.width,`Contract`))}else e.model===`CNN`&&(y=a(`1D patches`,16,2,y.cols*3,y)),y=l(y,e.width),e.model!==`Deep linear`&&(y=u(y)),e.model===`Residual`&&t>0&&(y=c(3,y,n))}y.rows>1&&(y=a(`Token mean`,15,1,y.cols,y)),y=l(y,1,`Readout`)}if(y.rows!==1||y.cols!==1||!r)throw Error(`Expected a scalar output with at least one trainable layer`);let x=y.id;y.name=`Logits`,g.set(`out`,y),g.set(`y`,h);let S=e.loss===`Custom`?_(e.objective):e.loss===`MSE`?s(18,c(3,s(7,y),s(20,h))):c(17,y,h);if(S.cols!==1||S.rows!==1)throw Error(`Objective must return one value per example`);a(`Mean loss`,19,1,1,S);let C=D(e),w=e.precision===`FP64`?8:4,T=t.reduce((e,t)=>e+t.rows*t.cols*(t.op===1?4:t.op===19?2:2*C),0),O=(T+(v(e.precision)?r:0))*w,k=e.probeFormat===`Same`?w:e.probeFormat===`FP64`?8:4,A=e.probe?T*k*(k===w?2:3)+r*8*(e.iters+3):0,j=r*w*o(v(e.precision)).length,M=j*(e.steps+1);if(O+A>d.graph)throw Error(`Graph and probes exceed 1.25 GB. Lower width, depth, samples or Lanczos iterations.`);if(e.record===`Full`&&M>d.fullHistory)throw Error(`Full history exceeds 256 MB. Choose checkpoints or replay.`);return{nodes:t,params:n,count:r,output:x,layers:i,bytes:O,stateBytes:j,traceBytes:M,probeBytes:A}}let k;async function A(e){return k??=fetch(self.location.origin+`/webrun/engine.wasm`).then(async e=>{if(!e.ok)throw Error(`Missing engine.wasm. Run npm run wasm.`);return WebAssembly.compile(await e.arrayBuffer())}),new M(e,(await WebAssembly.instantiate(await k)).exports)}function j(e,t){if(e.record===`Full`)return 1;if(e.record===`Replay`)return e.steps;let n=t.stateBytes;return e.record===`Auto`&&t.traceBytes<d.autoHistory?1:Math.max(10,Math.ceil(e.steps/Math.max(1,Math.floor(d.checkpoints/n)-1)))}var M=class{c;w;graph;train;test;Array;format;kinds;custom;probeEngine;constructor(e,t){this.c=e,this.w=t,this.graph=O(e),this.Array=e.precision===`FP64`?Float64Array:Float32Array,this.format=y(e.precision),this.kinds=o(v(e.precision)),this.train=c(e),this.test=c(e,!0),e.optimizer===`Custom`&&(this.custom=function(e){let t=e.match(/\d*\.?\d+(?:e[+-]?\d+)?|[a-z]+|[^\s]/gi)??[];if(t.length>100)throw Error(`Update expression too long`);let n=0;function r(e=0){let i=t[n++],a;if(i===`(`){if(a=r(),t[n++]!==`)`)throw Error(`Missing )`)}else if(i===`-`){let e=r(3);a=t=>-e(t)}else if([`lr`,`g`,`w`,`m`,`decay`,`t`,`beta`].includes(i))a=e=>e[i];else if(Number.isFinite(Number(i)))a=()=>Number(i);else throw Error(`Expected lr, g, w, m, decay, beta, t or number`);for(;n<t.length;){let i=t[n],o=[`+`,`-`].includes(i)?1:[`*`,`/`].includes(i)?2:0;if(o<=e)break;n++;let s=a,c=r(o);a=e=>i===`+`?s(e)+c(e):i===`-`?s(e)-c(e):i===`*`?s(e)*c(e):s(e)/c(e)}return a}let i=r();if(n!==t.length)throw Error(`Unexpected token in update`);return i}(e.update)),t.reset(+(this.Array===Float64Array),y(e.actFormat),y(e.gradFormat)),t.precision(v(e.precision)?1:e.precision===`BF16 stochastic`?2:0,e.seed);for(let n of this.graph.nodes)t.node(n.op,n.from[0]??0,n.from[1]??0,n.rows,n.cols,D(e));this.load(function(e,t){let n=new(e.precision===`FP64`?Float64Array:Float32Array)(t.count*o(v(e.precision)).length),r=s(e.seed);for(let i of t.params){if(i.name.startsWith(`b`))continue;let t=e.scale*Math.sqrt(6/(i.rows+(e.init===`Xavier`?i.cols:0)));for(let a=0;a<i.rows*i.cols;a++)n[i.offset+a]=e.init===`Normal`?e.scale*Math.sqrt(-2*Math.log(1-r())/i.rows)*Math.cos(2*Math.PI*r()):(r()*2-1)*t}return{t:0,buf:n}}(e,this.graph)),t.round_weights(this.format)}view(e,t=0,n=1){return new this.Array(this.w.memory.buffer,this.w.ptr(e.id,t),e.rows*e.cols*((e=>e!==1&&e!==19)(e.op)?n:1))}state(e){let t=this.graph.count,n=new this.Array(t*this.kinds.length);for(let e of this.graph.params)for(let[r,i]of this.kinds.entries())n.set(this.view(e,i),e.offset+r*t);return{t:e,buf:n}}load({buf:e}){let t=this.graph.count;if(e.length!==this.kinds.length*t&&(this.kinds.length!==3||e.length!==4*t))throw Error(`Incompatible checkpoint`);for(let n of this.graph.params)for(let[r,i]of this.kinds.entries()){let a=n.offset+r*t;this.view(n,i).set(e.subarray(a,a+n.rows*n.cols))}}feed(e,t){let n=t?.length??e.length,r=this.view(this.graph.nodes[0],0,n),i=this.view(this.graph.nodes[1],0,n);for(let a=0;a<n;a++){let[n,o,s]=e[t?t[a]:a];r[a*2]=n,r[a*2+1]=o,i[a]=s}}grad(e){let t=u(this.c,e);return this.feed(this.train,t),this.w.run(t.length,this.graph.nodes.length-1,1)}update(e){let t=this.c,n=C(t,e);if(!this.custom)return this.w.step(m[t.optimizer],n,t.momentum,t.decay,e+1,this.format);let r={w:0,m:0,g:0,beta:t.momentum,t:e,decay:t.decay,lr:n};for(let e of this.graph.params){let n=this.view(e,v(t.precision)?4:0),i=this.view(e,1),a=this.view(e,2),o=this.view(e,3);for(let e=0;e<n.length;e++)r.w=n[e],r.g=i[e],r.m=a[e],o[e]=this.custom(r)}return this.w.step(m.Custom,n,t.momentum,t.decay,e+1,this.format)}row(e,t){let n=this.grad(e),r=Array(this.graph.layers).fill(0),i=0;for(let e of this.graph.params)r[e.layer-1]+=this.w.sumsq(e.id,1,1),i+=this.w.sumsq(e.id,0,1);return{t:e,loss:n,grad:Math.sqrt(r.reduce((e,t)=>e+t,0)),layers:r.map(Math.sqrt),weight:Math.sqrt(i),stalled:t}}async extra(e,t=!1,n,r=!1){let{c:i,graph:a}=this;if(r||e.t%i.valid===0||e.t===i.steps){let t=performance.now();this.feed(this.test),e.val=this.w.run(i.size,a.nodes.length-1,0);let r=0,o=this.view(a.nodes[a.output],0,i.size);for(let e=0;e<i.size;e++)r+=Number(+(o[e]>0)===this.test[e][2]);e.acc=r/i.size,n&&(n.validate+=performance.now()-t)}if(!t&&i.probe&&(r||e.t%i.probe===0||e.t===i.steps)){let t=performance.now(),r=i.probeSize||i.size,a=i.probeFormat===`FP64`||i.probeFormat===`Same`&&i.precision===`FP64`,o=this;a!==(this.Array===Float64Array)&&(o=this.probeEngine??=await A({...i,precision:a?`FP64`:`FP32`,actFormat:`FP32`,gradFormat:`FP32`,record:`Replay`}),o.load(this.state(e.t))),o.feed(o.train);let s=o.w.curvature(r,i.iters),[c,l,u]=new Float64Array(o.w.memory.buffer,s,3);n&&(n.probe+=performance.now()-t,n.probePath=`WASM`),Object.assign(e,{lambda:c,residual:l,iters:u,probePath:`WASM`})}}inspect(e,t,n,r,i,a){this.load(e);for(let n=e.t;n<t;n++)this.grad(n),this.update(n);let{c:o,graph:s}=this,c=s.count>1e6?18:s.count>15e4?38:s.count>2e4?64:104,l;if(i){l=new Float32Array(c*c);for(let e=0;e<l.length;e+=512){let t=Math.min(l.length-e,512),n=this.view(s.nodes[0],0,t);for(let r=0;r<t;r++)n[2*r]=4.4*((e+r)%c/(c-1)-.5),n[2*r+1]=4.4*(.5-Math.floor((e+r)/c)/(c-1));this.w.run(t,s.output,0);let r=this.view(s.nodes[s.output],0,t);for(let n=0;n<t;n++)l[e+n]=1/(1+Math.exp(-r[n]))}}let d=this.grad(t),f=s.nodes[n]??s.nodes[0],p=o.batch,m={t,surface:l,side:c,loss:d,ids:u(o,t),node:f.id,v:this.view(f,0,p).slice(),g:this.view(f,1,p).slice(),stats:s.nodes.map(e=>{let t=this.view(e,0,p).length;return{v:Math.sqrt(this.w.sumsq(e.id,0,p)/t),g:Math.sqrt(this.w.sumsq(e.id,1,p)/t)}}),edges:[],from:e.t,source:r};if(a&&f.op===2){let e=f.from.map(e=>this.view(s.nodes[e],0,p));e.reduce((e,t)=>e+t.length,0)<=1e6&&(m.operands=e.map(e=>e.slice()))}if(f.op===1&&(v(o.precision)&&(m.master=this.view(f,4).slice()),m.m=this.view(f,2).slice(),m.s=this.view(f,3).slice()),a)for(let e of s.nodes)e.from.forEach((t,n)=>{if(t!==f.id)return;let r=this.w.edge(e.id,n,p);m.edges.push({id:e.id,side:n,value:new this.Array(this.w.memory.buffer,r,m.g.length).slice()})});return m}};function N(e,t,n,r,i){return{setup:0,train:0,validate:0,probe:0,record:0,wall:0,lanes:t,threads:n,reason:r,probePath:`Off`,memory:(e.bytes+e.probeBytes)*t,calibration:i}}function P(e){return[e.loss,e.grad,e.val??0,e.weight??0].every(Number.isFinite)}function F(){let e=navigator.deviceMemory??4;return Math.min(384,Math.max(64,e*48))*1e6}function ee(e){return Math.max(1,Math.min(4,(navigator.hardwareConcurrency||2)-1,Math.floor(F()/(e.bytes+e.probeBytes+e.count*16+4e6))))}function te(e,t){let n=/* @__PURE__ */ new Map;for(let r of e){let e=S(r.c),i=JSON.stringify([e.backend,e.model,e.depth,e.width,e.activation,e.batch,e.steps,e.precision,e.loss,e.optimizer,e.probe,e.probeSize,e.valid,e.size,e.iters,e.probeFormat,e.gradFormat,e.actFormat,e.model===`Custom`?e.graph:null,e.loss===`Custom`?e.objective:null,e.optimizer===`Custom`?e.update:null]),a=n.get(i)??[];a.push({...r,c:t?{...e,record:`Replay`}:e}),n.set(i,a)}return n.values()}async function I({id:e,c:t,keep:n},{sweep:r,reason:i,threads:a,start:o,calibration:s},{send:c,yieldUI:l,stopping:u}){let d=performance.now(),f=await A(t);o&&f.load(o);let p=j(t,f.graph),m=o?.t??0,h=N(f.graph,1,a,i,s);h.setup=performance.now()-d;let g=d,_=[],v=[],y=0,b=t.precision===`FP64`?`WASM · FP64`:`WASM`;for(let i=m;i<=t.steps;i++){let a=u()&&i<t.steps,o=performance.now();(r?n&&(i===m||i===t.steps):a||i===m||i===t.steps||i%p===0)&&v.push(f.state(i)),h.record+=performance.now()-o,o=performance.now();let s=f.row(i,y);h.train+=performance.now()-o,P(s)&&await f.extra(s,!1,h,a),o=performance.now(),_.push(s);let x=!P(s),S=x||a||i===t.steps;if(S||(y=f.update(i)),h.train+=performance.now()-o,h.wall=performance.now()-d,(S||performance.now()-g>50||!r&&i===m)&&((S||!r)&&(c({type:`progress`,profile:h,id:e,rows:_,states:v,path:b,done:S,cancelled:a,divergent:x,ms:performance.now()-d},v.map(e=>e.buf.buffer)),_=[],v=[]),await l(),g=performance.now()),S)break}}var ne=`// Forward-over-reverse HVP. Every pair stores (primal, directional derivative).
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
`;const L=/* @__PURE__ */ new Map([[`Tanh`,0],[`ReLU`,1],[`Sigmoid`,3],[`Identity`,5]]),R=/* @__PURE__ */ new Map([[`FP32`,0],[`BF16`,1],[`BF16 + master`,2],[`BF16 stochastic`,3]]);function re(e){return[`MLP`,`Linear`,`Deep linear`].includes(e.model)&&R.has(e.precision)&&e.actFormat===`FP32`&&e.gradFormat===`FP32`&&[`SGD`,`AdamW`].includes(e.optimizer)&&e.loss!==`Custom`&&(e.model!==`MLP`||L.has(e.activation))}function z(e,t){return 3+(t.layers-1)*e.width}function B(e,t,n,r){let i=L.get(e.model===`MLP`?e.activation:`Identity`),a=R.get(e.precision);if(i===void 0||a===void 0)throw Error(`Unsupported WebGPU configuration`);let s=z(e,t);return{features:s,blocks:o(v(e.precision)).length,storage:a,command:a=>{let o=Math.min(a,t.layers-1),c=t.params[2*o],l=o===0?0:2+(o-1)*e.width;return[r,n,t.count,s,c.rows,c.cols,l,l+c.rows,c.offset,a,t.layers,i]}}}function ie(e,t){let n=t.count*48+e.batch*(16+8*e.width*e.depth+192);return Math.min(32,Math.floor(12e7/n))}function V(e,t){if(!e.probe||e.probeFormat===`FP64`)return 0;let n=e.probeSize||e.size;return 16*n*z(e,t)+12*n+4*t.count*(1+Math.min(e.iters,t.count))}async function ae(e){let{dev:t,group:n}=e,r=t.createShaderModule({code:ne}),i=(await r.getCompilationInfo()).messages.filter(e=>e.type===`error`);if(i.length)throw Error(i.map(e=>e.lineNum+` `+e.message).join(` `));let a=t.createPipelineLayout({bindGroupLayouts:[n]});return Promise.all([`forward`,`backward`,`hvp`,`project`,`subtract`,`lengthOfVector`,`normalizeVector`].map(e=>t.createComputePipelineAsync({layout:a,compute:{module:r,entryPoint:e}})))}const H=/* @__PURE__ */ new WeakMap;async function oe(e,t,n,r){let{dev:i}=e,a=t[0],o=t.length,s=a.probeSize||a.size,l=n.layers,u=n.count,d=Math.min(a.iters,u),{features:f,blocks:p,command:m}=B(a,n,o,s),h=Math.max(256,i.limits.minUniformBufferOffsetAlignment);H.has(i)||H.set(i,ae(e));let g=await H.get(i),_=[],v=GPUBufferUsage;function y(e,t=v.STORAGE|v.COPY_DST){let n=i.createBuffer({size:e*4,usage:t});return _.push(n),n}let b=new Uint32Array(d*l*h/4),x=[],S=e=>Math.ceil(e/16);for(let e=0;e<d;e++){let t=t=>(e*l+t)*h;for(let r=0;r<l;r++){let i=n.params[2*r];b.set([...m(r),e,p,d,+(a.loss===`MSE`)],t(r)/4),x.push([0,S(i.cols),S(s),t(r)])}for(let e=l-1;e>=0;e--){let r=n.params[2*e];e>0&&x.push([1,S(r.rows),S(s),t(e)]),x.push([2,S(r.cols),S(r.rows+1),t(e)])}let r=Math.ceil(u/256);x.push([3,e+1,1,t(0)],[4,r,1,t(0)],[5,1,1,t(0)]),e+1<d&&x.push([6,r,1,t(0)])}let C=2*o*d,w=[y(b.length,v.UNIFORM|v.COPY_DST),r,y(s*o*f*2),y(s*o*f*2),y(s*o*3),y(1),y(u*(d+1)*o),y(C+o*d,v.STORAGE|v.COPY_SRC)],T=y(C,v.MAP_READ|v.COPY_DST),E=i.createBindGroup({layout:e.group,entries:w.map((e,t)=>({binding:t,resource:{buffer:e,size:t===0?64:void 0}}))});i.queue.writeBuffer(w[0],0,b);let D=new Float32Array(o*s*3);t.forEach((e,t)=>c(e).slice(0,s).forEach((e,n)=>D.set(e,3*(t*s+n)))),i.queue.writeBuffer(w[4],0,D);let O=1729,k=0,A=new Float32Array(u);for(let e=0;e<u;e++){O=Math.imul(1664525,O)+0x3c6ef35f>>>0;let t=O/4294967296-.5;k+=t*t,A[e]=t}k=Math.sqrt(k);for(let e=0;e<u;e++)A[e]/=k;for(let e=0;e<o;e++)i.queue.writeBuffer(w[6],e*u*4,A);return{destroy(){for(let e of _)e.destroy()},async run(e){let n=i.createCommandEncoder(),r=n.beginComputePass();for(let[e,t,n,i]of x)r.setPipeline(g[e]),r.setBindGroup(0,E,[i]),r.dispatchWorkgroups(t,n,o);r.end(),n.copyBufferToBuffer(w[7],0,T,0,C*4),i.queue.submit([n.finish()]),await T.mapAsync(GPUMapMode.READ);try{let n=new Float32Array(T.getMappedRange()),r=e.w,i=r.scratch(d*2);return t.map((e,t)=>{new Float64Array(r.memory.buffer,i,2*d).set(n.subarray(t*2*d,(t+1)*2*d));let a=r.ritz(d),[o,s,c]=new Float64Array(r.memory.buffer,a,3);return{lambda:o,residual:s,iters:c,probePath:`WebGPU`}})}finally{T.unmap()}}}}var se=`// One z slice per independent model. Offsets are in words except for the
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
`;async function ce(){let e=await navigator.gpu?.requestAdapter();if(!e)throw Error(`WebGPU is unavailable on this browser or device.`);let t=await e.requestDevice(),n=t.createShaderModule({code:se}),r=(await n.getCompilationInfo()).messages.filter(e=>e.type===`error`);if(r.length)throw Error(r.map(e=>e.lineNum+` `+e.message).join(`; `));let i=t.createBindGroupLayout({entries:Array.from({length:8},(e,t)=>({binding:t,visibility:GPUShaderStage.COMPUTE,buffer:t===0?{hasDynamicOffset:!0,type:`uniform`}:{type:t===4||t===5?`read-only-storage`:`storage`}}))}),a=t.createPipelineLayout({bindGroupLayouts:[i]});return{dev:t,pipes:await Promise.all([`forward`,`backward`,`update`,`reduce`,`tileForward`,`tileBackward`,`tileUpdate`].map(e=>t.createComputePipelineAsync({layout:a,compute:{module:n,entryPoint:e}}))),group:i}}var U=class{ctx;configs;graph;resources=[];buffers;bindings;stepStride;plan=[];samples;blocks;stateSize;metricSize;read;stateRead;constructor(e,t,n,r){this.ctx=e,this.configs=t,this.graph=n;let{dev:i,group:a}=e,o=t[0],s=t.length,{layers:l,count:u}=n,d=o.batch,{features:f,blocks:p,storage:m,command:h}=B(o,n,s,d);this.blocks=p,this.stateSize=u*s*this.blocks,this.metricSize=s*(l+1)*4,this.samples=t.map(e=>c(e));let g=Math.max(256,i.limits.minUniformBufferOffsetAlignment);this.stepStride=(l+1)*g;let _=GPUBufferUsage,v=(e,t=_.STORAGE|_.COPY_SRC|_.COPY_DST)=>{let n=i.createBuffer({size:e*4,usage:t});return this.resources.push(n),n},y=new Uint32Array(16*(l+1)*g/4);for(let e=0;e<16;e++)for(let t=0;t<=l;t++){let n=(e*(l+1)+t)*g;y.set([...h(t),e,m,+(o.optimizer===`AdamW`),+(o.loss===`MSE`)],n/4)}let b=e=>e>0&&e<l-1&&o.width>=32&&d>=16,x=(e,t,n,r)=>{let i=b(r)?16:8;this.plan.push({pipe:b(r)?e+4:e,x:Math.ceil(t/i),y:Math.ceil(n/i),offset:r*g})};for(let e=0;e<l;e++)x(0,n.params[2*e].cols,d,e);for(let e=l-1;e>=0;e--){let t=n.params[2*e];e>0&&x(1,t.rows,d,e),b(e)?x(2,t.cols,t.rows+1,e):this.plan.push({pipe:2,x:Math.ceil((t.rows+1)*t.cols/128),y:1,offset:e*g}),this.plan.push({pipe:3,x:1,y:1,offset:e*g})}this.plan.push({pipe:3,x:1,y:1,offset:l*g}),this.buffers=[v(y.length,_.UNIFORM|_.COPY_DST),v(this.stateSize),v(d*s*f),v(d*s*f),v(d*3*s*16),v(6*s*16),v(u*4*s),v(this.metricSize*16)],this.read=v(this.metricSize*16,_.MAP_READ|_.COPY_DST),this.stateRead=v(this.stateSize,_.MAP_READ|_.COPY_DST),this.bindings=i.createBindGroup({layout:a,entries:this.buffers.map((e,t)=>({binding:t,resource:{buffer:e,size:t===0?64:void 0}}))}),i.queue.writeBuffer(this.buffers[0],0,y),r.forEach(({buf:e},t)=>i.queue.writeBuffer(this.buffers[1],t*u*4*this.blocks,e))}get state(){return this.buffers[1]}async advance(e,t,n){let{dev:r,pipes:i}=this.ctx,a=this.configs,o=a.length,s=a[0].batch,c=new Float32Array(s*3*t*o),l=new Float32Array(6*t*o),d=new Uint32Array(l.buffer),f=r.createCommandEncoder(),p=f.beginComputePass();for(let n=0;n<t;n++){a.forEach((t,r)=>{let i=n*o+r,a=u(t,e+n);for(let e=0;e<s;e++)c.set(this.samples[r][a[e]],(i*s+e)*3);l.set([C(t,e+n),t.momentum,t.decay,1-t.momentum**(e+n+1),1-.999**(e+n+1)],i*6),d[i*6+5]=t.seed^Math.imul(e+n+1,0x9e3779b9)});for(let e of this.plan)p.setPipeline(i[e.pipe]),p.setBindGroup(0,this.bindings,[n*this.stepStride+e.offset]),p.dispatchWorkgroups(e.x,e.y,o)}p.end();let m=this.metricSize*t*4;f.copyBufferToBuffer(this.buffers[7],0,this.read,0,m),n&&f.copyBufferToBuffer(this.buffers[1],0,this.stateRead,0,this.stateSize*4),r.queue.writeBuffer(this.buffers[4],0,c),r.queue.writeBuffer(this.buffers[5],0,l),r.queue.submit([f.finish()]),await Promise.all([this.read.mapAsync(GPUMapMode.READ,0,m),n?this.stateRead.mapAsync(GPUMapMode.READ):void 0]);let h=new Float32Array(this.read.getMappedRange(0,m)),g=n?new Float32Array(this.stateRead.getMappedRange()):null,_=a.map((n,r)=>{let i=[];for(let n=0;n<t;n++){let t=0,a=0,s=0,c=0,l=[],u=(n*o+r)*(this.graph.layers+1)*4;for(let e=0;e<this.graph.layers;e++,u+=4)l.push(Math.sqrt(h[u])),t+=h[u],a+=h[u+1],s+=h[u+2],c+=h[u+3];i.push({t:e+n,loss:h[u],grad:Math.sqrt(t),layers:l,weight:Math.sqrt(a),stalled:s/Math.max(1,c)})}let a=this.graph.count*this.blocks;return{rows:i,state:g?{t:e+t,buf:g.slice(r*a,(r+1)*a)}:null}});return this.read.unmap(),g&&this.stateRead.unmap(),_}async snapshot(e){let{dev:t}=this.ctx;if(this.configs.length!==1)throw Error(`Expected a single trajectory`);let n=t.createCommandEncoder();n.copyBufferToBuffer(this.buffers[1],0,this.stateRead,0,this.stateSize*4),t.queue.submit([n.finish()]),await this.stateRead.mapAsync(GPUMapMode.READ);let r=new Float32Array(this.stateRead.getMappedRange()).slice();return this.stateRead.unmap(),{t:e,buf:r}}destroy(){for(let e of this.resources)e.destroy()}};async function le(e,t,n,r){let i=await A(t),a=new U(e,Array.from({length:r},()=>t),n,Array.from({length:r},()=>i.state(0)));try{i.grad(0),i.update(0),await a.advance(0,1,!1);let e=Math.min(t.steps,n.count*t.batch>1e6?2:6),o=performance.now();for(let t=0;t<e;t++)i.grad(t),i.update(t);let s=(performance.now()-o)/e;return o=performance.now(),await a.advance(0,e,!1),{cpu:s,gpu:(performance.now()-o)/(e*r)}}finally{a.destroy()}}async function ue(e,t,{sweep:n,start:r,reason:i,calibration:a},{send:o,yieldUI:s,stopping:c}){let l=t[0].c,u=performance.now(),f=await Promise.all(t.map(e=>A(e.c))),p=N(f[0].graph,t.length,1,i,a),m=f.map(e=>r?{t:r.t,buf:r.buf.slice()}:e.state(0)),h=new U(e,t.map(e=>e.c),f[0].graph,m),g=m[0].t,_=l.record===`Full`?1:Math.max(8,j(l,f[0].graph)),v=m.slice(),y=t.map(()=>[]),b=/* @__PURE__ */ new Set,x=t.map(()=>0),S;try{let i=V(l,f[0].graph);for(i>0&&i*t.length<=d.gpuProbe&&(S=await oe(e,t.map(e=>e.c),f[0].graph,h.state)),p.setup=performance.now()-u;g<=l.steps;){let e=c()&&!n&&g<l.steps,i=e||g===l.steps;e&&m[0].t!==g&&(m[0]=await h.snapshot(g));let a=i||g%_===0||g===(r?.t??0),d=l.probe&&(i||g%l.probe===0),C=performance.now(),w=S&&d?await S.run(f[0]):void 0;w&&(p.probePath=`WebGPU`,p.probe+=performance.now()-C);let T=[],E=[];for(let[e,t]of f.entries())if(!b.has(e)&&(i||g%l.valid===0||l.probe&&g%l.probe===0)){C=performance.now(),(i||g%l.valid===0||!S)&&t.load(m[e]),p.record+=performance.now()-C,C=performance.now();let n=i?E[e]=t.row(g,x[e]):{t:g};p.train+=performance.now()-C,await t.extra(n,!!S,p,i),w&&Object.assign(n,w[e]),T[e]=n}let D=Math.min(l.steps,g+16),O=e=>e===l.steps||e%l.valid===0||l.probe&&e%l.probe===0||!n&&e%_===0;for(let e=g+1;e<D;e++)if(O(e)){D=e;break}C=performance.now();let k=i?null:await h.advance(g,D-g,D===l.steps||D%l.valid===0||!S&&!!l.probe&&D%l.probe===0||!n&&D%_===0);p.train+=performance.now()-C,p.wall=performance.now()-u;for(let[r,s]of t.entries()){if(b.has(r))continue;let c=k?k[r].rows:[E[r]];if(k&&T[r]&&Object.assign(c[0],T[r]),k)for(let e of c){let t=e.stalled;e.stalled=x[r],x[r]=t}let l=c.findIndex(e=>!P(e));l!==-1&&(c.splice(l+1),b.add(r));let d=i||l!==-1,f=n?s.keep&&d&&l===-1?[v[r],m[r]]:[]:a?[m[r]]:[];y[r].push(...c),(d||!n)&&(o({type:`progress`,profile:p,id:s.id,rows:y[r],states:f,path:`WebGPU`,done:d,cancelled:e,divergent:l!==-1,ms:performance.now()-u,lanes:t.length},f.map(e=>e.buf.buffer)),y[r]=[]),k?.[r].state&&(m[r]=k[r].state)}if(i||b.size===t.length)break;g=D,await s()}}finally{S?.destroy(),h.destroy()}}const W=function(e,t=[]){self.postMessage(e,{transfer:t})},G=(e=0)=>new Promise(t=>setTimeout(t,e));let K=!1,q=!1,J,Y=!1;async function X(){for(await G();K;)await G(35)}const Z={send:W,yieldUI:X,stopping:()=>q},Q=/* @__PURE__ */ new Set;async function de(e,t,n,r){let i=/* @__PURE__ */ new Set;await Promise.all(Array.from({length:t},async function(){let a;try{a=new Worker(new URL(
/* @vite-ignore */
`/webrun/assets/lane-ZR1Q44ZQ.js`,``+import.meta.url),{type:`module`})}catch{return}Q.add(a);try{for(;e.length;){K&&await X();let o=e.shift();if(!o)return;i.add(o.id),W({type:`active`,ids:[...i]});let s=await new Promise(e=>{a.onmessage=({data:t})=>{t.type===`ready`?e(!0):W(t)},a.onerror=t=>{t.preventDefault(),e(!1)},a.postMessage({type:`run`,task:o,threads:t,reason:n,calibration:r})});if(i.delete(o.id),!s){e.unshift(o);return}}}finally{a.terminate(),Q.delete(a)}}))}async function $(e,t,n){for(let r of te(e,t)){let e=r[0].c;try{let i=O(e),a=Math.min(ie(e,i),Math.max(1,Math.floor(d.gpuProbe/Math.max(1,V(e,i)))),Math.max(1,Math.floor(F()/(i.bytes+i.probeBytes+1e6)))),o=re(e)&&a>0;if(e.backend===`WebGPU`&&!o)throw Error(`WebGPU supports dense FP32/BF16 models with SGD or AdamW, standard loss and Tanh, ReLU, Sigmoid or Identity. Choose Auto for WASM fallback.`);let s=o&&(e.backend===`WebGPU`||e.backend===`Auto`&&(r.length>=4||i.count>=8192));if(s&&!J&&!Y)try{J=await ce(),J.dev.lost.then(()=>{J=void 0,Y=!0})}catch(t){if(Y=!0,W({type:`fallback`,message:String(t)}),e.backend===`WebGPU`)throw t}if(e.backend===`WebGPU`&&!J)throw Error(`WebGPU unavailable. Select Auto or WASM.`);let c=t?Math.min(ee(i),r.length):1,l,u=e.backend===`Auto`?o?s?`WebGPU unavailable`:`Small job`:`WASM required for this configuration`:`Manual selection`;if(s&&J&&e.backend===`Auto`)try{if(i.count*e.batch<4e7){let t=Math.min(a,r.length,4);l=await le(J,e,i,t),s=l.gpu<l.cpu/c||!!e.probe&&e.probeFormat!==`FP64`&&i.count>=8192,u=s?`Measured throughput and probe support`:`Measured CPU throughput`}else u=`Large dense model`}catch(e){s=!1,u=`Calibration failed`,W({type:`fallback`,message:String(e)})}if((!s||!J)&&c>1&&typeof Worker<`u`){if(await de(r,c,u,l),!r.length)continue;u=`Nested workers unavailable`}for(;r.length;){if(await X(),e.backend===`WebGPU`&&!J)throw Error(`WebGPU device was lost.`);let i=s?J:void 0,o=r.splice(0,i?a:1);W({type:`active`,ids:o.map(e=>e.id)});try{let e={sweep:t,reason:u,start:n,calibration:l,threads:1};i?await ue(i,o,e,Z):await I(o[0],e,Z)}catch(r){if(i&&e.backend===`Auto`){Y=!0,J=void 0,W({type:`fallback`,message:String(r)});for(let e of o){W({type:`restart`,id:e.id});try{await I(e,{sweep:t,start:n,reason:`WebGPU fallback`,threads:1},Z)}catch(t){W({type:`error`,ids:[e.id],message:String(t)})}}}else W({type:`error`,ids:o.map(e=>e.id),message:String(r)})}}}catch(e){W({type:`error`,ids:r.map(e=>e.id),message:String(e)})}}}self.onmessage=async({data:e})=>{if(e.type===`stop`)K=!1,q=!0;else if(e.type===`pause`){if(q)return;K=e.value,Q.forEach(t=>t.postMessage(e))}else try{K=!1,q=!1;let{list:t,priorityCount:n=0,sweep:r,start:i}=e;n&&await $(t.slice(0,n),r,i),await $(t.slice(n),r,i)}catch(t){W({type:`error`,ids:e.list.map(e=>e.id),message:String(t)})}finally{W({type:`end`})}};