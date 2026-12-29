function b(e){let t=e|0;return()=>{t=t+0x6d2b79f5|0;let e=Math.imul(t^t>>>15,1|t);return(((e^=e+Math.imul(e^e>>>7,61|e))^e>>>14)>>>0)/4294967296}}const O=/* @__PURE__ */ new Map;function k(e,t=!1){let n=[e.dataset,e.size,e.dataSeed,e.noise,t].join(`|`),r=O.get(n);if(r)return r;let i=b(e.dataSeed+(t?79219:0)),a=()=>Math.sqrt(-2*Math.log(1-i()))*Math.cos(2*Math.PI*i()),o=[];for(let t=0;t<e.size;t++){let n=t%2,r=n?1:-1,s=0,c=0,l=i(),u=l*Math.PI;if(e.dataset===`Moons`&&(s=(Math.cos(u)-.5)*r,c=(Math.sin(u)-.25)*r*1.35),e.dataset===`Circles`){let e=n?1.36:.65;s=Math.cos(u*2)*e,c=Math.sin(u*2)*e}if(e.dataset===`Spirals`&&(u=l*1.45*Math.PI+n*Math.PI,s=Math.cos(u)*(.12+1.5*l),c=Math.sin(u)*(.12+1.5*l)),e.dataset===`XOR`||e.dataset===`Teacher`){s=3.2*l-1.6,c=3.2*i()-1.6;let t=e.dataset===`XOR`?s*c:Math.tanh(3*s-2*c)+Math.tanh(-4*s-c+1.1)+Math.tanh(4*c-.7);n=Number(t>0)}o.push([s+a()*e.noise,c+a()*e.noise,n])}return O.size>=8&&O.delete(O.keys().next().value),O.set(n,o),o}const A=/* @__PURE__ */ new WeakMap;function i(e,t){let n=e.batch*t,r=[],i=Math.floor(n/e.size),a=n%e.size;for(;r.length<e.batch;){let t=A.get(e);if(!t||e.batch!==e.size&&t.epoch!==i){let n=Array.from({length:e.size},(e,t)=>t),r=b(e.seed+1337+Math.imul(i,0x9e3779b9));if(e.batch!==e.size)for(let t=e.size-1;t>0;t--){let e=Math.floor(r()*(t+1));[n[t],n[e]]=[n[e],n[t]]}t={epoch:i,order:n},A.set(e,t)}if(e.batch===e.size)return t.order;let n=Math.min(e.size,a+e.batch-r.length);if(!r.length&&n-a===e.batch)return t.order.slice(a,n);for(let e=a;e<n;e++)r.push(t.order[e]);a=0,i++}return r}const a={INPUT:0,PARAM:1,MM:2,ADD:3,MUL:4,TANH:5,RELU:6,SIGMOID:7,SILU:8,SIN:9,ID:10,NORM:11,SOFTMAX:12,SCORES:13,MIX:14,POOL:15,PATCH:16,BCE:17,SQUARE:18,MEAN:19,NEG:20,EXP:21,LOG:22,CE:23,HALF_SQUARED:24,GELU:25,GAUSSIAN_DIP:26,FIXED_DIP:27,BAND:28,ROW:29,CENTERED_HUBER:30,CENTERED_DIP:31,MOMENT_BALANCE:32,RATIONAL_BEND:33,DAMPED_BEND:34},o={[a.INPUT]:`Input`,[a.PARAM]:`Parameter`,[a.MM]:`MatMul`,[a.ADD]:`Add`,[a.MUL]:`Multiply`,[a.TANH]:`Tanh`,[a.RELU]:`ReLU`,[a.SIGMOID]:`Sigmoid`,[a.SILU]:`SiLU`,[a.SIN]:`Sin`,[a.ID]:`Identity`,[a.NORM]:`Layer norm`,[a.SOFTMAX]:`Softmax`,[a.SCORES]:`Scaled QKᵀ`,[a.MIX]:`Attention × V`,[a.POOL]:`Mean pool`,[a.PATCH]:`1D patches`,[a.BCE]:`Logit BCE`,[a.SQUARE]:`Square`,[a.MEAN]:`Mean`,[a.NEG]:`Negate`,[a.EXP]:`Exp`,[a.LOG]:`Log`,[a.CE]:`Softmax cross-entropy`,[a.HALF_SQUARED]:`Half-squared error`,[a.GELU]:`GELU`,[a.GAUSSIAN_DIP]:`Gaussian Dip`,[a.FIXED_DIP]:`Fixed Dip`,[a.BAND]:`Band 0.75`,[a.ROW]:`Sequence row`,[a.CENTERED_HUBER]:`Centered Huber`,[a.CENTERED_DIP]:`Centered Dip`,[a.MOMENT_BALANCE]:`Moment Balance`,[a.RATIONAL_BEND]:`Rational Bend`,[a.DAMPED_BEND]:`Damped Bend`},s={Tanh:a.TANH,ReLU:a.RELU,SiLU:a.SILU,Sigmoid:a.SIGMOID,Sin:a.SIN,GELU:a.GELU,"Gaussian Dip":a.GAUSSIAN_DIP,"Fixed Dip":a.FIXED_DIP,"Band 0.75":a.BAND,"Centered Huber":a.CENTERED_HUBER,"Centered Dip":a.CENTERED_DIP,"Moment Balance":a.MOMENT_BALANCE,"Rational Bend":a.RATIONAL_BEND,"Damped Bend":a.DAMPED_BEND,Identity:a.ID},c=/* @__PURE__ */ new Set([...Object.values(s),a.SOFTMAX]);c.delete(a.ID);const l={SGD:0,AdamW:1,RMSProp:2,AdaGrad:3,Custom:4},u={FP32:0,BF16:1,FP16:2,"FP8 E4M3":3,"FP8 E5M2":4,INT8:5},d={Value:0,Gradient:1,Momentum:2,SecondMoment:3,Master:4},f=[d.Value,d.Momentum,d.SecondMoment],p=[...f,d.Master],m=e=>e?p:f,h=e=>e!==a.PARAM&&e!==a.MEAN;function g(e,t=1/0,n=10){for(let r=0;r<e.length;r++){let i=e[r];if(t=Math.min(t,i),i>=(1+n/100)*t)return r}}function _(e,t,n){return n*e+t*n*(n+1)/2}var v=class{updates;q;norm=0;previous;losses=[];minimum=1/0;stopped=!1;constructor(e,t,n=1/0){this.updates=t?.updates??Array.from({length:4},()=>new Float64Array(e)),this.q=t?.q??new Float64Array(e),this.norm=t?.norm??0,this.previous=t?.previous,this.losses=t?.losses??[],this.minimum=t?.minimum??n}checkpoint(){if(this.stopped)return;let{updates:e,q:t,norm:n,previous:r,losses:i,minimum:a}=this;return{updates:e,q:t,norm:n,previous:r,losses:i,minimum:a}}observe(e,t){if(this.stopped)return;let{t:n,loss:r}=t;if(this.minimum=Math.min(this.minimum,r),!(r>0)||r>=1.1*this.minimum||!Number.isFinite(r)){this.stopped=!0;return}let i=e.c.lr;if(this.losses.length===4){let[a,o,s,c]=this.updates,l=0,u=0,d=0;for(let e=0;e<this.q.length;e++){let t=(c[e]-3*s[e]+3*o[e]-a[e])/16;l+=t*t,u+=t*this.q[e],this.q[e]=t,Math.abs(t)>Math.abs(this.q[d])&&(d=e)}let f=Math.sqrt(l),p=this.previous;if(f>0&&this.norm>0){let a=f/this.norm,o=u/(f*this.norm),s=f*(2*a/(1+a))**4,c=(1+a)*s**2/(2*i*r),l={r:a,cos:o,fraction:c};if(t.signal=this.previous=l,n>=12&&a>1.08&&o<-.85&&p&&p.cos<-.5&&c>=1e-7&&c<=.01){let t=e.graph.params.findLast(e=>e.offset<=d);l.alarm={...function(e,t,n,r,i,a,o,s){let c=a*(2*o/(1+o))**4,l=Math.max(0,Math.min(.03,Math.log(o/s))),u=Math.log(o)+4*l/(1+o),d=c*Math.exp(10*l/(1+o)**2),f=Math.max(-.15,Math.min(0,Math.log(n/r)/4));function p(e,r,a){let o=n-(1+Math.exp(r))*e**2/(2*t),s=[n];for(let n=1;n<=32;n++){let i=e**2*Math.exp(2*_(r,a,n));s.push(o*Math.exp(f*n)+(1+Math.exp(r+(n+1)*a))*i/(2*t))}return{values:s,offset:g(s,i)}}return{k:e,r:o,a:d,b:l,g:u,slope:f,minimum:i,changing:p(d,u,l),constant:p(c,Math.log(o),0)}}(n,i,r,this.losses[0],this.minimum,f,a,p.r),index:d,tensor:t.name,local:d-t.offset,loading:this.q[d]/f},this.stopped=!0;for(let e=0;e<this.q.length;e++)this.q[e]/=f;return this.q}}else this.previous=void 0;this.norm=f}this.losses.length===4&&this.losses.shift(),this.losses.push(r);let a=this.updates.shift();for(let t of e.graph.params){let n=e.view(t,d.Gradient);for(let e=0;e<n.length;e++)a[t.offset+e]=-i*n[e]}this.updates.push(a)}};const y={MNIST:{file:`mnist`,side:28,channels:1,labels:Array.from({length:10},(e,t)=>String(t))},"Fashion-MNIST":{file:`fashion`,side:28,channels:1,labels:[`T-shirt`,`Trouser`,`Pullover`,`Dress`,`Coat`,`Sandal`,`Shirt`,`Sneaker`,`Bag`,`Boot`]},"CIFAR-10":{file:`cifar10`,side:32,channels:3,labels:[`Airplane`,`Car`,`Bird`,`Cat`,`Deer`,`Dog`,`Frog`,`Horse`,`Ship`,`Truck`]}},e=Object.keys(y);function x(e){let t=y[e.dataset];if(!t)return;let n=e.resolution===`Native`?1:e.resolution===`Half`?2:4,r=t.side/n;return{...t,pool:n,original:t.side,side:r,features:r*r*t.channels}}const S=e=>y[e.dataset]?Math.min(1e3,e.size):e.size,C=/* @__PURE__ */ new Map;async function w(e){if(!y[e.dataset]||C.has(e.dataset))return;let t=await fetch(self.location.origin+`/webrun/`+(e=>`datasets/`+y[e].file+`-v1.bin`)(e.dataset),{cache:`force-cache`});if(!t.ok)throw Error(`Could not load `+e.dataset+` training data`);{let n=e.dataset,r=new Uint8Array(await t.arrayBuffer()),i=y[n];if(r.length!==5100*i.side*i.side*i.channels)throw Error(`Invalid `+n+` data file`);C.set(n,r)}}const T=/* @__PURE__ */ new Map;function E(e){let t=x(e);if(!t)return;let n=[e.dataset,e.resolution,e.timing,e.size,e.dataSeed,e.precision===`FP64`].join(`|`),r=T.get(n);if(r)return r;let i=C.get(e.dataset);if(!i)throw Error(`Load the image data before constructing a machine`);let{channels:a,features:o,original:s,pool:c}=t,l=e.precision===`FP64`?Float64Array:Float32Array,u=new Float64Array(a),d=new Float64Array(a);function f(n,r,f,p){let m=b(p),h=Array.from({length:10},(e,t)=>{let n=Array.from({length:f},(e,n)=>r+10*n+t);for(let e=n.length-1;e>0;e--){let t=Math.floor(m()*(e+1));[n[e],n[t]]=[n[t],n[e]]}return n}),g=Array.from({length:n},(e,t)=>h[t%10][Math.floor(t/10)]);return{ids:g,rows:g.map((t,n)=>{let f=new l(o),p=t*s*s*a,m=0;for(let t=0;t<s;t+=c)for(let o=0;o<s;o+=c)for(let l=0;l<a;l++){let h=0;for(let e=0;e<c;e++)for(let n=0;n<c;n++)h+=i[p+((t+e)*s+o+n)*a+l];h/=c*c,f[m++]=h,!r&&n<e.size&&(u[l]+=h,d[l]+=h*h)}return f}),length:n,shape:t}}let p=f(e.size+(e.timing===`Monitor`?Math.min(4100-e.size,40):0),0,410,e.dataSeed);p.length=e.size;let m=f(S(e),4100,100,e.dataSeed+79219),h=e.size*o/a,g=u.map(e=>e/h),_=d.map((e,t)=>1/Math.sqrt(Math.max(1e-12,e/h-g[t]**2)));for(let e of[p,m])for(let t of e.rows)for(let e=0;e<o;e++)t[e]=(t[e]-g[e%a])*_[e%a];let v={train:p,test:m};return T.size>=2&&T.delete(T.keys().next().value),T.set(n,v),v}const D={graph:125e7,fullHistory:256e6,autoHistory:32e6,checkpoints:64e6,sweepCheckpoints:64e6,recentHistory:45e7,recentRuns:40,gpuProbe:11e7,sweepValues:25e6},t=[`Moons`,`Circles`,`Spirals`,`XOR`,`Teacher`,...e],n=[`MLP`,`Residual`,`Linear`,`Deep linear`,`CNN`,`RNN`,`Transformer`,`Custom`],r=Object.keys(s),j=Object.keys(l),M=Object.keys(u),N=[...M,`FP64`,`BF16 + master`,`BF16 stochastic`,`FP16 + master`,`FP8 E4M3 + master`,`FP8 E5M2 + master`],P=e=>e.endsWith(` + master`);function F(e){let t=e.replace(/( \+ master| stochastic)$/,``);if(t===`FP64`)return u.FP32;if(!Object.hasOwn(u,t))throw Error(`Unknown storage format `+t);return u[t]}const ee={timing:{title:`Spike detector`,options:[`Off`,`Monitor`]},resolution:{title:`Image size`,options:[`Quarter`,`Half`,`Native`]},dataset:{title:`Dataset`,options:t},model:{title:`Architecture`,options:n},width:{title:`Width`,min:1,max:4096,int:!0},depth:{title:`Hidden layers`,min:1,max:32,int:!0},activation:{title:`Activation`,options:r},optimizer:{title:`Optimizer`,options:j},lr:{title:`Learning rate`,min:1e-8,max:100},momentum:{title:`Momentum`,min:0,max:.99999},steps:{title:`Steps`,min:1,max:1e4,int:!0},batch:{title:`Batch size`,min:1,max:4096,int:!0},seed:{title:`Seed`,min:0,max:99999999,int:!0},precision:{title:`Precision`,options:N},decay:{title:`Weight decay`,min:0,max:1},noise:{title:`Noise`,min:0,max:1},size:{title:`Training samples`,min:16,max:4096,int:!0},dataSeed:{title:`Data seed`,min:0,max:99999999,int:!0},init:{title:`Initialization`,options:[`Xavier`,`He`,`Normal`]},scale:{title:`Init scale`,min:.001,max:10},loss:{title:`Objective`,options:[`Cross-entropy`,`MSE`,`Half-squared`,`Custom`]},schedule:{title:`Schedule`,options:[`Constant`,`Cosine`,`Linear`]},backend:{title:`Device`,options:[`Auto`,`WASM`,`WebGPU`]},record:{title:`Recording`,options:[`Auto`,`Full`,`Checkpoints`,`Replay`]},probe:{title:`Hessian every`,min:0,max:1e4,int:!0},iters:{title:`Lanczos iterations`,min:2,max:24,int:!0},probeSize:{title:`Probe samples`,min:0,max:4096,int:!0},valid:{title:`Validate every`,min:1,max:1e4,int:!0},actFormat:{title:`Activation storage`,options:M},gradFormat:{title:`Adjoint storage`,options:M},probeFormat:{title:`Probe arithmetic`,options:[`Same`,`FP32`,`FP64`]}},I={dataset:`Moons`,resolution:`Half`,timing:`Off`,model:`MLP`,width:32,depth:2,activation:`Tanh`,optimizer:`AdamW`,lr:.012,momentum:.9,steps:300,batch:64,seed:7,precision:`FP32`,decay:0,noise:.14,size:512,dataSeed:17,init:`Xavier`,scale:1,loss:`Cross-entropy`,schedule:`Constant`,backend:`Auto`,record:`Auto`,probe:25,iters:8,probeSize:128,valid:10,actFormat:`FP32`,gradFormat:`FP32`,probeFormat:`Same`,graph:`h1 = tanh(dense(x, 32))
h2 = tanh(dense(h1, 32))
out = dense(h2, 1)`,objective:`square(add(sigmoid(out), neg(y)))`,update:`lr * (g + decay * w)`};function L(e){if(!e||typeof e!=`object`||Array.isArray(e))throw Error(`Expected an experiment object`);let t={...I,...e};for(let e of Object.keys(t)){if(!Object.hasOwn(I,e))throw Error(`Unknown field `+e);let n=t[e],r=ee[e];if(!r){if(typeof n!=`string`||n.length>8e3)throw Error(`Invalid `+e)}else if(`options`in r){if(!r.options.includes(n))throw Error(`Invalid `+r.title)}else if(typeof n!=`number`||!Number.isFinite(n)||n<r.min||n>r.max||`int`in r&&!Number.isInteger(n))throw Error(`${r.title} must be ${r.min}–${r.max}${`int`in r?` (integer)`:``}`)}if(t.precision===`FP64`&&(t.actFormat!==`FP32`||t.gradFormat!==`FP32`))throw Error(`FP64 uses full precision throughout. Reset the activation and adjoint overrides.`);if(t.batch>t.size)throw Error(`Batch size exceeds training set`);if(t.probe&&t.probeSize>t.size)throw Error(`Probe samples exceed training set. Set 0 for full data.`);return t}function R(e,t){let n=t/e.steps;return e.lr*(e.schedule===`Cosine`?(1+Math.cos(Math.PI*n))/2:e.schedule===`Linear`?1-n:1)}t.slice(0,3),Array.from({length:6},(e,t)=>.001*1e3**(t/5)),{...I};const z=3**.75,te=3*Math.sqrt(3)/2-2,ne=z/Math.SQRT2-Math.sqrt(te);function re(e,t){let n=0,r=1,i=0,a=1;for(let o=0;o<e;o++){let e=1/Math.sqrt(4-n*n),o=(1-t)*n+t*(te+z*z*(e-.5)),s=1-t+t*z*z*n*e**3,c=t*z*z*(4+2*n*n)*e**5;n=o,a=s*(r+a)+c*r*i,i=n+s*i,r*=s}return Math.min(r,1-n-r,a/(e+1),1-(i+a)/(e+1))}const ie=/* @__PURE__ */ new Map;function ae(e){let t=ie.get(e);if(t)return t;let n=function(e){if(e<=6)return .25;let t=0,n=.25;for(;n-t>1e-12;){let r=(n-t)/3;re(e,t+r)<re(e,n-r)?t+=r:n-=r}return(t+n)/2}(e),r={alpha:n,a:Math.sqrt(1-n),b:z*Math.sqrt(n),c:ne*Math.sqrt(n)};return ie.set(e,r),r}const oe=ae(1);function se(e){let t=Math.min(.1,.5/e),n=Math.sqrt(t/.9775599834528067);return{alpha:t,a:Math.sqrt(1-n*n*.4881157540245058),b:n,c:-n*.49880067762204433}}function ce(e){let t=Math.min(.1,.5/e),n=3**.75*Math.sqrt(t);return{alpha:t,a:Math.sqrt(1-n*n*(1/Math.sqrt(3)-.5)),b:n,c:n/Math.SQRT2}}const le=Array.from({length:705},(e,t)=>{let n=(t-352)/32;return{z:n,weight:Math.exp(-.5*n*n)/(32*Math.sqrt(2*Math.PI))}}),ue=/* @__PURE__ */ new Map;function de(e){let t=ue.get(e);if(t)return t;let n=Math.min(.02,-Math.expm1(-.125/e)),r=2*n,i={alpha:n,a:1/le.reduce((e,{z:t,weight:n})=>e+n*t*t/(1+r*t*t),0),b:Math.sqrt(n),c:r};return ue.set(e,i),i}function et(e,t,n){let r=t=>le.reduce((n,{z:r,weight:i})=>n+i*t(r,1/(1+e*r*r)),0),i=r((e,t)=>e*e*t),a=i/r((e,t)=>t),o=Math.sqrt(r((t,n)=>(2*t*(1+e*a)*n*n)**2)),s=Math.sqrt(r((t,n)=>((1-e*t*t)*n*n-i)**2)),c=r((e,t)=>((e*e-a)*t)**2),l=r((e,t)=>(e*(t-i))**2),u=/* @__PURE__ */ new Map;return r=>{let d=u.get(r);if(d)return d;let f=n/(s*Math.sqrt(r)),p=t/o,m=f*f*l+p*p*c,h=p*(1+e*a)/Math.sqrt(e),g=Math.atan2(h,f),_=f*i+Math.hypot(f,h)*Math.cos((Math.PI-g)/3)**3,v=Math.min(1/Math.sqrt(r),.84/Math.sqrt(m+_*_)),y={a:Math.sqrt(1-v*v*m)-v*f*i,b:v*f,c:v*p,mu:a,d:e,alpha:v*v*(t*t+n*n/r)};return u.set(r,y),y}}const tt=et(1/64,1,.75),nt=et(1/16,.75,1.5);function rt(e,t){switch(e){case a.GAUSSIAN_DIP:return ae(t);case a.FIXED_DIP:return oe;case a.CENTERED_HUBER:return se(t);case a.CENTERED_DIP:return ce(t);case a.RATIONAL_BEND:return tt(t);case a.DAMPED_BEND:return nt(t);case a.MOMENT_BALANCE:return de(t)}}const it=[`Rational Bend`,`Damped Bend`],at=[`Moment Balance`,`Centered Huber`,`Centered Dip`];[...it,...at];const ot=Object.entries(s).map(([e,t])=>[t===a.BAND?`band`:e.toLowerCase().replaceAll(` `,`_`),t]),st=[[`norm`,a.NORM],[`softmax`,a.SOFTMAX],[`square`,a.SQUARE],[`neg`,a.NEG],[`exp`,a.EXP],[`log`,a.LOG]],ct=new Map([...ot,...st]);[...ot.map(([e])=>e),...st.map(([e])=>e)];const B=e=>e.size;function lt(e){if(e.timing===`Monitor`&&(e.optimizer!==`SGD`||e.batch!==e.size||e.momentum||e.decay||e.schedule!==`Constant`||![`FP32`,`FP64`].includes(e.precision)||e.actFormat!==`FP32`||e.gradFormat!==`FP32`||e.backend===`WebGPU`))throw Error(`Spike timing needs fixed full-batch SGD, constant rate, no momentum or decay, FP32 or FP64, and Auto or WASM. Turn it off in Recording for other settings.`);let t=[],n=[],r=0,i=0,l=300;function u(e,o,s,c,...u){if(!Number.isInteger(c)||c<1||c>16384||t.length>l)throw Error(`Invalid tensor shape or graph too large`);let d={id:t.length,name:e,op:o,rows:s,cols:c,from:u.map(e=>e.id),layer:i,offset:r};return o===a.PARAM&&(n.push(d),r+=s*c),t.push(d),d}let d=(e,t,n=o[e])=>u(n,e,t.rows,t.cols,t);function f(e,t,n){if(t.rows!==n.rows||t.cols!==n.cols)throw Error(o[e]+` expects matching shapes`);return u(o[e],e,t.rows,t.cols,t,n)}function p(e,t,n=`Dense `+(i+1)){i++;let r=u(`W`+i,a.PARAM,e.cols,t),o=u(n,a.MM,e.rows,t,e,r),s=u(`b`+i,a.PARAM,1,t);return u(`Bias `+i,a.ADD,e.rows,t,o,s)}function h(t){return d(s[e.activation],t)}let g=x(e),_=g?10:1,v=u(`Features`,a.INPUT,1,g?.features??2),y=u(`Labels`,a.INPUT,1,_),b=/* @__PURE__ */ new Map([[`x`,v]]);function C(e){let t=e.match(/[a-zA-Z_]\w*|\d+|[^\s]/g)??[],n=0;function r(r){if(t[n++]!==r)throw Error(`Expected `+r+` in `+e)}function i(e){if(e>40)throw Error(`Expression nesting exceeds 40`);let o=t[n++],s=b.get(o);if(s)return s;r(`(`);let c=i(e+1),l;if(o===`dense`){r(`,`);let e=Number(t[n++]);if(e>ee.width.max)throw Error(`Maximum layer width is `+ee.width.max);l=p(c,e)}else if(o===`add`||o===`mul`)r(`,`),l=f(o===`add`?a.ADD:a.MUL,c,i(e+1));else{let e=ct.get(o);if(e===void 0)throw Error(`Unknown function `+o);l=d(e,c)}return r(`)`),l}let o=i(0);if(n!==t.length)throw Error(`Unexpected token `+t[n]);return o}let w=v;if(e.model===`Custom`){for(let t of e.graph.split(`
`).map(e=>e.trim()).filter(Boolean)){let e=t.match(/^([A-Za-z_]\w*)\s*=\s*(.+)$/);if(!e||b.has(e[1])||e[1]===`y`)throw Error(`Invalid or repeated name in `+t);let n=C(e[2]);b.set(e[1],n),n!==v&&(n.name=e[1])}if(!b.has(`out`))throw Error(`End the model with out = dense(…, `+_+`)`);w=b.get(`out`)}else if(e.model===`RNN`){let t=g?.side??2;l+=t+e.depth*(3+5*t);let n=Array.from({length:t},(e,n)=>{let r=u(`Input `+(n+1),a.ROW,1,v.cols/t,v);return r.rowIndex=n,r});for(let t=0;t<e.depth;t++){i++;let t=u(`W`+i,a.PARAM,n[0].cols,e.width),r=u(`b`+i,a.PARAM,1,e.width),o=u(`R`+i,a.PARAM,e.width,e.width),s;n=n.map((n,c)=>{let l=u(`Project input`,a.MM,1,e.width,n,t),d=u(`Bias `+i,a.ADD,1,e.width,l,r);s&&(d=f(a.ADD,d,u(`Recurrence`,a.MM,1,e.width,s,o)));let p=h(d);return p.name=`h`+i+`[`+(c+1)+`]`,s=p,p})}w=p(n.at(-1),_,`Readout`)}else{(e.model===`CNN`||e.model===`Transformer`)&&(w=u(g?`Image rows`:`2 tokens`,a.ID,g?.side??2,g?g.side*g.channels:1,v)),e.model===`Transformer`&&(w=p(w,e.width,`Embedding`),w=u(`Position`,a.ADD,w.rows,e.width,w,u(`Position table`,a.PARAM,w.rows,e.width)));for(let t=0;t<e.depth&&e.model!==`Linear`;t++){let n=w;if(e.model===`Transformer`){let t=d(a.NORM,w),r=p(t,e.width,`Query`),i=p(t,e.width,`Key`),o=p(t,e.width,`Value`),s=d(a.SOFTMAX,u(`Scaled QKᵀ`,a.SCORES,w.rows,w.rows,r,i)),c=u(`Attention`,a.MIX,w.rows,e.width,s,o),l=f(a.ADD,n,p(c,e.width,`Projection`));w=f(a.ADD,l,p(h(p(d(a.NORM,l),2*e.width,`Expand`)),e.width,`Contract`))}else e.model===`CNN`&&(w=u(`1D patches`,a.PATCH,w.rows,w.cols*3,w)),w=p(w,e.width),e.model!==`Deep linear`&&(w=h(w)),e.model===`Residual`&&t>0&&(w=f(a.ADD,w,n))}w.rows>1&&(w=u(`Token mean`,a.POOL,1,w.cols,w)),w=p(w,_,`Readout`)}if(w.rows!==1||w.cols!==_||!r)throw Error(`Expected `+_+` output logit(s) and at least one trainable layer`);let T=w.id;w.name=`Logits`,b.set(`out`,w),b.set(`y`,y);let E=t.length,O;if(e.loss===`Half-squared`){if(!g)throw Error(`Half-squared loss requires an image dataset.`);O=u(`Half-squared error`,a.HALF_SQUARED,1,1,w,y)}else O=e.loss===`Custom`?C(e.objective):e.loss===`MSE`?d(a.SQUARE,f(a.ADD,d(g?a.SOFTMAX:a.SIGMOID,w),d(a.NEG,y))):g?u(`Cross-entropy`,a.CE,1,1,w,y):f(a.BCE,w,y);if(g&&O.cols===_&&O.rows===1&&(O=u(`Class mean`,a.POOL,1,1,u(`Per class`,a.ID,_,1,O))),O.cols!==1||O.rows!==1)throw Error(`Objective must return one value per example`);u(`Mean loss`,a.MEAN,1,1,O);let k=e.depth;if(e.model===`Custom`){let e=[];for(let n of t.slice(0,T))e[n.id]=Math.max(0,...n.from.map(t=>e[t]))+Number(c.has(n.op));k=Math.max(1,...t[T].from.map(t=>e[t]))}for(let e of t){let t=rt(e.op,k);t&&(e.coefficients=t)}let A=B(e),j=e.precision===`FP64`?8:4,M=t.reduce((e,t)=>e+t.rows*t.cols*(t.op===a.PARAM?4:t.op===a.MEAN?2:2*A),0),N=(g?5100*g.original**2*g.channels+(e.size+S(e)+(e.timing===`Monitor`?40:0))*g.features*j:0)+(M+(P(e.precision)?r:0))*j+(e.timing===`Monitor`?r*(40+3*j):0),F=e.probeFormat===`Same`?j:e.probeFormat===`FP64`?8:4,I=e.probe?M*F*(F===j?2:3)+r*8*(e.iters+3):0,L=r*j*m(P(e.precision)).length,R=L*(e.steps+1);if(N+I>D.graph)throw Error(`Graph and probes exceed 1.25 GB. Lower width, depth, samples or Lanczos iterations.`);if(e.record===`Full`&&R>D.fullHistory)throw Error(`Full history exceeds 256 MB. Choose checkpoints or replay.`);return{nodes:t,params:n,count:r,output:T,objectiveStart:E,layers:i,bytes:N,stateBytes:L,traceBytes:R,probeBytes:I}}let ut;async function V(e,t){return ut??=fetch(self.location.origin+`/webrun/engine.wasm?v=34`).then(async e=>{if(!e.ok)throw Error(`Missing engine.wasm. Run npm run wasm.`);return WebAssembly.compile(await e.arrayBuffer())}),await w(e),new en(e,(await WebAssembly.instantiate(await ut)).exports,t)}function dt(e,t){if(e.record===`Full`)return 1;if(e.record===`Replay`)return e.steps;let n=t.stateBytes;return e.record===`Auto`&&t.traceBytes<D.autoHistory?1:Math.max(10,Math.ceil(e.steps/Math.max(1,Math.floor(D.checkpoints/n)-1)))}var en=class{c;w;graph;train;test;Array;format;kinds;custom;probeEngine;constructor(e,t,n){this.c=e,this.w=t,this.graph=lt(e),this.Array=e.precision===`FP64`?Float64Array:Float32Array,this.format=F(e.precision),this.kinds=m(P(e.precision));let r=E(e);this.train=r?.train??k(e),this.test=r?.test??k(e,!0),e.optimizer===`Custom`&&(this.custom=function(e){let t=e.match(/\d*\.?\d+(?:e[+-]?\d+)?|[a-z]+|[^\s]/gi)??[];if(t.length>100)throw Error(`Update expression too long`);let n=0;function r(e=0){let i=t[n++],a;if(i===`(`){if(a=r(),t[n++]!==`)`)throw Error(`Missing )`)}else if(i===`-`){let e=r(3);a=t=>-e(t)}else if([`lr`,`g`,`w`,`m`,`decay`,`t`,`beta`].includes(i))a=e=>e[i];else if(Number.isFinite(Number(i)))a=()=>Number(i);else throw Error(`Expected lr, g, w, m, decay, beta, t or number`);for(;n<t.length;){let i=t[n],o=[`+`,`-`].includes(i)?1:[`*`,`/`].includes(i)?2:0;if(o<=e)break;n++;let s=a,c=r(o);a=e=>i===`+`?s(e)+c(e):i===`-`?s(e)-c(e):i===`*`?s(e)*c(e):s(e)/c(e)}return a}let i=r();if(n!==t.length)throw Error(`Unexpected token in update`);return i}(e.update)),t.reset(+(this.Array===Float64Array),F(e.actFormat),F(e.gradFormat)),t.precision(P(e.precision)?1:e.precision===`BF16 stochastic`?2:0,e.seed);for(let n of this.graph.nodes)if(t.node(n.op,n.from[0]??0,n.from[1]??0,n.rows,n.cols,B(e),n.rowIndex??0),n.coefficients){let{a:e,b:r,c:i,mu:a=0,d:o=0}=n.coefficients;t.coefficients(e,r,i,a,o)}n?this.load(n):this.initializeWeights()}initializeWeights(){let{c:e,graph:t}=this,n=b(e.seed);for(let r of t.params){let t=this.view(r);if(r.name.startsWith(`b`)){t.fill(0);continue}if(r.name===`R`+r.layer){for(let e=0;e<r.rows;e++){let i=(n()<.5?-1:1)*Math.sqrt((e===0?1:2)/r.cols);for(let n=0;n<r.cols;n++)t[e*r.cols+n]=i*Math.cos(Math.PI*e*(n+.5)/r.cols)}continue}let i=e.scale*Math.sqrt(6/(r.rows+(e.init===`Xavier`?r.cols:0)));for(let a=0;a<r.rows*r.cols;a++)t[a]=e.init===`Normal`?e.scale*Math.sqrt(-2*Math.log(1-n())/r.rows)*Math.cos(2*Math.PI*n()):(n()*2-1)*i}this.w.round_weights(this.format)}selectLane(e){if(this.c===e)return;this.c=e;let t=E(e);this.train=t?.train??k(e),this.test=t?.test??k(e,!0),this.w.precision(P(e.precision)?1:e.precision===`BF16 stochastic`?2:0,e.seed)}loadWeights({buf:e}){for(let t of this.graph.params)this.view(t).set(e.subarray(t.offset,t.offset+t.rows*t.cols))}view(e,t=d.Value,n=1){return new this.Array(this.w.memory.buffer,this.w.ptr(e.id,t),e.rows*e.cols*(h(e.op)?n:1))}state(e){let t=this.graph.count,n=new this.Array(t*this.kinds.length);for(let e of this.graph.params)for(let[r,i]of this.kinds.entries())n.set(this.view(e,i),e.offset+r*t);return{t:e,buf:n}}load({buf:e}){let t=this.graph.count;if(e.length!==this.kinds.length*t&&(this.kinds.length!==3||e.length!==4*t))throw Error(`Incompatible checkpoint`);for(let n of this.graph.params)for(let[r,i]of this.kinds.entries()){let a=n.offset+r*t;this.view(n,i).set(e.subarray(a,a+n.rows*n.cols))}}feed(e,t,n=e.length){let r=t?.length??n,i=this.view(this.graph.nodes[0],d.Value,r),a=this.view(this.graph.nodes[1],d.Value,r);if(`rows`in e){a.fill(0);for(let n=0;n<r;n++){let r=t?t[n]:n;i.set(e.rows[r],n*e.shape.features),a[n*10+e.ids[r]%10]=1}}else for(let n=0;n<r;n++){let[r,o,s]=e[t?t[n]:n];i[n*2]=r,i[n*2+1]=o,a[n]=s}}grad(e){let t=i(this.c,e);return this.feed(this.train,t),this.w.run(t.length,this.graph.nodes.length-1,1)}update(e,t=1){let n=this.c,r=R(n,e)*t;if(!this.custom)return this.w.step(l[n.optimizer],r,n.momentum,n.decay,e+1,this.format);let i={w:0,m:0,g:0,beta:n.momentum,t:e,decay:n.decay,lr:r};for(let e of this.graph.params){let t=this.view(e,P(n.precision)?d.Master:d.Value),r=this.view(e,d.Gradient),a=this.view(e,d.Momentum),o=this.view(e,d.SecondMoment);for(let e=0;e<t.length;e++)i.w=t[e],i.g=r[e],i.m=a[e],o[e]=this.custom(i)}return this.w.step(l.Custom,r,n.momentum,n.decay,e+1,this.format)}row(e,t){let n=this.grad(e),r=Array(this.graph.layers).fill(0),i=0;for(let e of this.graph.params)r[e.layer-1]+=this.w.sumsq(e.id,d.Gradient,1),i+=this.w.sumsq(e.id,d.Value,1);let a=Math.sqrt(r.reduce((e,t)=>e+t,0));for(let e=0;e<r.length;e++)r[e]=Math.sqrt(r[e]);return{t:e,loss:n,grad:a,layers:r,weight:Math.sqrt(i),stalled:t}}async extra(e,t=!1,n,r=!1){let{c:i,graph:a}=this;if(r||e.t%i.valid===0||e.t===i.steps){let t=performance.now();this.feed(this.test);let r=this.test.length;e.val=this.w.run(r,a.nodes.length-1,0);let i=0,o=this.view(a.nodes[a.output],d.Value,r);if(`rows`in this.test)for(let e=0;e<r;e++){let t=0;for(let n=1;n<10;n++)o[e*10+n]>o[e*10+t]&&(t=n);t===this.test.ids[e]%10&&i++}else for(let e=0;e<r;e++)i+=Number(+(o[e]>0)===this.test[e][2]);e.acc=i/r,n&&(n.validate+=performance.now()-t)}if(!t&&i.probe&&(r||e.t%i.probe===0||e.t===i.steps)){let t=performance.now(),r=i.probeSize||i.size,o=i.probeFormat===`FP64`||i.probeFormat===`Same`&&i.precision===`FP64`,s=this;if(o!==(this.Array===Float64Array)){s=this.probeEngine??=await V({...i,precision:o?`FP64`:`FP32`,actFormat:`FP32`,gradFormat:`FP32`,record:`Replay`});for(let e of a.params)s.view(e).set(this.view(e))}s.feed(this.train,void 0,r);let c=s.w.curvature(r,i.iters),[l,u,d]=new Float64Array(s.w.memory.buffer,c,3);n&&(n.probe+=performance.now()-t,n.probePath=`WASM`),Object.assign(e,{lambda:l,residual:u,iters:d,probePath:`WASM`})}}advance(e,t){for(let n=e;n<t;n++)this.grad(n),this.update(n)}decisionSurface(e){let{c:t,graph:n}=this;if(`rows`in this.test){this.feed(this.test,void 0,10),this.w.run(10,n.output,0);let r=Float32Array.from(this.view(n.nodes[n.output],d.Value,10));return{t:e,side:this.test.shape.original,surface:r,pixels:function(e,t){let{original:n,channels:r}=t.shape,i=n*n*r,a=new Uint8Array(10*i),o=C.get(e.dataset);for(let e=0;e<10;e++)a.set(o.subarray(t.ids[e]*i,(t.ids[e]+1)*i),e*i);return a}(t,this.test)}}let r=n.count>1e6?18:n.count>15e4?38:n.count>2e4?64:104,i=new Float32Array(r*r),a=Math.min(512,B(t));for(let e=0;e<i.length;e+=a){let t=Math.min(i.length-e,a),o=this.view(n.nodes[0],d.Value,t);for(let n=0;n<t;n++)o[2*n]=4.4*((e+n)%r/(r-1)-.5),o[2*n+1]=4.4*(.5-Math.floor((e+n)/r)/(r-1));this.w.run(t,n.output,0);let s=this.view(n.nodes[n.output],d.Value,t);for(let n=0;n<t;n++)i[e+n]=1/(1+Math.exp(-s[n]))}return{t:e,side:r,surface:i}}graphSummary(e){let t=this.c.batch;return{t:e,loss:this.grad(e),ids:i(this.c,e),stats:this.graph.nodes.map(e=>{let n=e.rows*e.cols*(h(e.op)?t:1);return{v:Math.sqrt(this.w.sumsq(e.id,d.Value,t)/n),g:Math.sqrt(this.w.sumsq(e.id,d.Gradient,t)/n)}})}}inspect(e,t,n,r){let{c:i,graph:o}=this,s=i.batch,c=o.nodes[t]??o.nodes[0],l={...e,node:c.id,v:this.view(c,d.Value,s).slice(),g:this.view(c,d.Gradient,s).slice(),edges:[],from:r,source:n};if(c.op===a.MM){let e=c.from.map(e=>this.view(o.nodes[e],d.Value,s));e.reduce((e,t)=>e+t.length,0)<=1e6&&(l.operands=e.map(e=>e.slice()))}c.op===a.PARAM&&(P(i.precision)&&(l.master=this.view(c,d.Master).slice()),l.m=this.view(c,d.Momentum).slice(),l.s=this.view(c,d.SecondMoment).slice());for(let e of o.nodes)e.from.forEach((t,n)=>{if(t!==c.id)return;let r=this.w.edge(e.id,n,s);l.edges.push({id:e.id,side:n,value:new this.Array(this.w.memory.buffer,r,l.g.length).slice()})});return l}};function tn(e,t,n,r,i){return{setup:0,train:0,validate:0,probe:0,record:0,wall:0,lanes:t,threads:n,reason:r,probePath:`Off`,memory:e.bytes+e.probeBytes,calibration:i}}function H(e){return[e.loss,e.grad,e.val??0,e.weight??0].every(Number.isFinite)}function nn(){let e=navigator.deviceMemory??4;return Math.min(384,Math.max(64,e*48))*1e6}function rn(e){return Math.max(1,Math.min(4,(navigator.hardwareConcurrency||2)-1,Math.floor(nn()/(e.bytes+e.probeBytes+e.count*16+4e6))))}function an(e,t){let n=/* @__PURE__ */ new Map;for(let r of e){let e=L(r.c),i=JSON.stringify([x(e)?[e.dataset,e.resolution,e.dataSeed]:null,e.timing,e.backend,e.model,e.depth,e.width,e.activation,e.batch,e.steps,e.precision,e.loss,e.optimizer,e.probe,e.probeSize,e.valid,e.size,e.iters,e.probeFormat,e.gradFormat,e.actFormat,e.model===`Custom`?e.graph:null,e.loss===`Custom`?e.objective:null,e.optimizer===`Custom`?e.update:null]),a=n.get(i)??[];a.push({...r,c:t?{...e,record:`Replay`}:e}),n.set(i,a)}return n.values()}async function on({id:e,c:t,keep:n,forkMinimum:r},{sweep:i,reason:a,threads:o,start:s,calibration:c},{send:l,yieldUI:u,stopping:d}){let f=performance.now(),p=await V(t,s),m=t.timing===`Monitor`&&(!s?.t||s.monitor||r!==void 0)?new v(p.graph.count,s?.monitor,r):void 0,h=dt(t,p.graph),g=s?.t??0,_=tn(p.graph,1,o,a,c);_.setup=performance.now()-f;let y=f,b=[],x=[],S=0,C=t.precision===`FP64`?`WASM · FP64`:`WASM`;for(let r=g;r<=t.steps;r++){let a=d()&&r<t.steps,o=performance.now();(i?n&&(r===g||r===t.steps):a||r===g||r===t.steps||r%h===0)&&x.push(p.state(r)),_.record+=performance.now()-o,o=performance.now();let c=p.row(r,S),v=r===g&&s?.monitor?void 0:m?.observe(p,c);m&&!i&&(a||r===t.steps)&&(x.at(-1).monitor=m.checkpoint()),v&&!i&&(x.at(-1)?.t!==r&&x.push(p.state(r)),x.at(-1).direction=v),_.train+=performance.now()-o,(a||r===t.steps||r%t.valid===0||t.probe&&r%t.probe===0)&&H(c)&&await p.extra(c,!1,_,a),o=performance.now(),b.push(c);let w=!H(c),T=w||a||r===t.steps;if(T||(S=p.update(r)),_.train+=performance.now()-o,_.wall=performance.now()-f,(T||performance.now()-y>50||!i&&r===g)&&((T||!i)&&(l({type:`progress`,profile:_,id:e,rows:b,states:x,path:C,done:T,cancelled:a,divergent:w,ms:performance.now()-f},x.map(e=>e.buf.buffer)),b=[],x=[]),T||(await u(),y=performance.now())),T)break}}var sn=`// Both training and curvature use the same value and derivatives.
// Write f = a*x + u. Differentiate (1 + d*x²)u = b*x + c*(x² - mu).
fn bend(x: f32) -> vec3f {
  let a = c.coefA;
  let b = c.coefB;
  let d = c.coefD;
  if abs(x) > 1e18 { return vec3f(a*x + c.coefC/d, a, 0.); }
  let w = 1./(1. + d*x*x);
  let u = (b*x + c.coefC*(x*x - c.mu))*w;
  let k = c.coefC - d*u;
  let du = (b + 2.*x*k)*w;
  return vec3f(a*x + u, a + du, 2.*(k - 2.*d*x*du)*w);
}
`,cn=`// Forward-over-reverse HVP. Every pair stores (primal, directional derivative).
// Parameter directions and the entire Krylov basis remain on the GPU.
// The small tridiagonal projection is solved by the same WASM routine as CPU probes.
struct Command {
  batch: u32, lanes: u32, params: u32, features: u32,
  inputs: u32, outputs: u32, x: u32, y: u32,
  param: u32, layer: u32, depth: u32, activation: u32,
  iter: u32, blocks: u32, iters: u32, loss: u32,
  coefA: f32, coefB: f32, coefC: f32, mu: f32, coefD: f32,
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
fn activation(z:vec2f, index:u32) -> vec2f {
  if c.activation==0u { let y=tanh(z.x); return vec2f(y,z.y*(1.-y*y)); }
  if c.activation==1u { return select(vec2f(0.),z,z.x>0.); }
  if c.activation==3u { let y=1./(1.+exp(-z.x)); return vec2f(y,z.y*y*(1.-y)); }
  if c.activation==6u {
    let dip=c.coefB*exp(-0.5*z.x*z.x);
    let slope=c.coefA+z.x*dip;
    // Cache the slope and its directional derivative before the reverse pass.
    adj[index]=vec2f(slope, z.y*dip*(1.-z.x*z.x));
    return vec2f(c.coefA*z.x+c.coefC-dip, z.y*slope);
  }
  if c.activation==7u {
    if abs(z.x)<=0.75 {adj[index]=vec2f(1.,0.); return z;}
    if abs(z.x)>1e18 {adj[index]=vec2f(0.); return vec2f(sign(z.x),0.);}
    let center=clamp(z.x,-0.75,0.75);
    let r=z.x-center;
    let inv=inverseSqrt(1.+16.*r*r);
    let slope=inv*inv*inv;
    adj[index]=vec2f(slope, -48.*r*slope*inv*inv*z.y);
    return vec2f(center+r*inv, z.y*slope);
  }
  if c.activation==8u {
    let q=clamp(z.x,-2.5,2.5);
    let slope=c.coefA+c.coefB*q;
    adj[index]=vec2f(slope,select(0.,c.coefB*z.y,abs(z.x)<=2.5));
    return vec2f(c.coefA*z.x+c.coefB*q*(z.x-0.5*q)+c.coefC, z.y*slope);
  }
  if c.activation==9u {
    let x=z.x;
    let k=c.coefA;
    let b=c.coefB;
    let d=c.coefC;
    let gain=1.-b*b;
    if abs(x)>1e18 {
      adj[index]=vec2f(sqrt(gain),0.);
      return vec2f(x*sqrt(gain)+b*(k/d-1.),z.y*sqrt(gain));
    }
    let w=1./(1.+d*x*x);
    let r=k*x*x*w;
    let v=b*(r-1.);
    let h=sqrt(gain+b*b*k*w*(2.-r));
    let m=2.*b*k*w*w;
    let oddSlope=(gain-v*m)/h;
    let slope=oddSlope+x*m;
    // Derivatives of the factors in f'(x). The even component has v'=x*m.
    let dm=-4.*d*x*w*m;
    let dh=-b*b*k*x*w*w*(d*(2.-r)+k*w)/h;
    let second=m+x*dm-(x*m*m+v*dm+oddSlope*dh)/h;
    adj[index]=vec2f(slope,z.y*second);
    return vec2f(x*h+v,z.y*slope);
  }
  if c.activation==10u {
    let result=bend(z.x);
    adj[index]=vec2f(result.y,z.y*result.z);
    return vec2f(result.x,z.y*result.y);
  }
  return z;
}
fn derivative(index:u32) -> vec2f {
  let y=signal[index];
  if c.activation>=6u {return adj[index];}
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
    adj[f+c.x+col]=mul(sum,derivative(f+c.x+col));
  } else if c.layer+1u==c.depth {
    let y=1./(1.+exp(-sum.x));
    let error=y-samples[(lane*c.batch+row)*3u+2u];
    let slope=y*(1.-y);
    var g=vec2f(error,slope*sum.y);
    if c.loss==1u {
      g=2.*slope*vec2f(error,(slope+error*(1.-2.*y))*sum.y);
    }
    adj[f+c.y]=g/f32(c.batch);
  } else {signal[f+c.y+col]=activation(sum,f+c.y+col);}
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
`;const ln=/* @__PURE__ */ new Map([[`Tanh`,0],[`ReLU`,1],[`Sigmoid`,3],[`Identity`,5],[`Gaussian Dip`,6],[`Fixed Dip`,6],[`Band 0.75`,7],[`Centered Dip`,6],[`Centered Huber`,8],[`Moment Balance`,9],[`Rational Bend`,10],[`Damped Bend`,10]]),un=/* @__PURE__ */ new Map([[`FP32`,0],[`BF16`,1],[`BF16 + master`,2],[`BF16 stochastic`,3]]);function dn(e){return e.timing!==`Monitor`&&[`MLP`,`Linear`,`Deep linear`].includes(e.model)&&un.has(e.precision)&&e.actFormat===`FP32`&&e.gradFormat===`FP32`&&[`SGD`,`AdamW`].includes(e.optimizer)&&e.loss!==`Custom`&&(e.model!==`MLP`||ln.has(e.activation))}function U(e,t){return t.nodes[0].cols+t.nodes[t.output].cols+(t.layers-1)*e.width}function er(e,t,n,r){let i=ln.get(e.model===`MLP`?e.activation:`Identity`),a=un.get(e.precision);if(i===void 0||a===void 0)throw Error(`Unsupported WebGPU configuration`);let o=t.nodes.find(e=>e.coefficients)?.coefficients,s=new Uint32Array(new Float32Array(o?[o.a,o.b,o.c,o.mu??0,o.d??0]:[0,0,0,0,0]).buffer),c=U(e,t);return{features:c,blocks:m(P(e.precision)).length,storage:a,command:a=>{let o=Math.min(a,t.layers-1),s=t.params[2*o],l=o===0?0:t.nodes[0].cols+(o-1)*e.width;return[r,n,t.count,c,s.rows,s.cols,l,l+s.rows,s.offset,a,t.layers,i]},coefficientWords:s}}function tr(e,t){let n=t.count*48+e.batch*(8*U(e,t)+64*(t.nodes[0].cols+1));return Math.min(32,Math.floor(12e7/n))}function W(e,t){if(t.nodes[t.output].cols!==1||!e.probe||e.probeFormat===`FP64`)return 0;let n=e.probeSize||e.size;return 16*n*U(e,t)+12*n+4*t.count*(1+Math.min(e.iters,t.count))}async function nr(e){let{dev:t,group:n}=e,r=t.createShaderModule({code:cn+`
`+sn}),i=(await r.getCompilationInfo()).messages.filter(e=>e.type===`error`);if(i.length)throw Error(i.map(e=>e.lineNum+` `+e.message).join(` `));let a=t.createPipelineLayout({bindGroupLayouts:[n]});return Promise.all([`forward`,`backward`,`hvp`,`project`,`subtract`,`lengthOfVector`,`normalizeVector`].map(e=>t.createComputePipelineAsync({layout:a,compute:{module:r,entryPoint:e}})))}const G=/* @__PURE__ */ new WeakMap;async function rr(e,t,n,r){let{dev:i}=e,a=t[0],o=t.length,s=a.probeSize||a.size,c=n.layers,l=n.count,u=Math.min(a.iters,l),{features:d,blocks:f,command:p,coefficientWords:m}=er(a,n,o,s),h=Math.max(256,i.limits.minUniformBufferOffsetAlignment);G.has(i)||G.set(i,nr(e));let g=await G.get(i),_=[],v=GPUBufferUsage;function y(e,t=v.STORAGE|v.COPY_DST){let n=i.createBuffer({size:e*4,usage:t});return _.push(n),n}let b=new Uint32Array(u*c*h/4),x=[],S=e=>Math.ceil(e/16);for(let e=0;e<u;e++){let t=t=>(e*c+t)*h;for(let r=0;r<c;r++){let i=n.params[2*r];b.set([...p(r),e,f,u,+(a.loss===`MSE`),...m],t(r)/4),x.push([0,S(i.cols),S(s),t(r)])}for(let e=c-1;e>=0;e--){let r=n.params[2*e];e>0&&x.push([1,S(r.rows),S(s),t(e)]),x.push([2,S(r.cols),S(r.rows+1),t(e)])}let r=Math.ceil(l/256);x.push([3,e+1,1,t(0)],[4,r,1,t(0)],[5,1,1,t(0)]),e+1<u&&x.push([6,r,1,t(0)])}let C=2*o*u,w=[y(b.length,v.UNIFORM|v.COPY_DST),r,y(s*o*d*2),y(s*o*d*2),y(s*o*3),y(1),y(l*(u+1)*o),y(C+o*u,v.STORAGE|v.COPY_SRC)],T=y(C,v.MAP_READ|v.COPY_DST),E=i.createBindGroup({layout:e.group,entries:w.map((e,t)=>({binding:t,resource:{buffer:e,size:t===0?96:void 0}}))});i.queue.writeBuffer(w[0],0,b);let D=new Float32Array(o*s*3);t.forEach((e,t)=>{let n=k(e);for(let e=0;e<s;e++)D.set(n[e],3*(t*s+e))}),i.queue.writeBuffer(w[4],0,D);let O=1729,A=0,j=new Float32Array(l);for(let e=0;e<l;e++){O=Math.imul(1664525,O)+0x3c6ef35f>>>0;let t=O/4294967296-.5;A+=t*t,j[e]=t}A=Math.sqrt(A);for(let e=0;e<l;e++)j[e]/=A;for(let e=0;e<o;e++)i.queue.writeBuffer(w[6],e*l*4,j);return{destroy(){for(let e of _)e.destroy()},async run(e){let n=i.createCommandEncoder(),r=n.beginComputePass();for(let[e,t,n,i]of x)r.setPipeline(g[e]),r.setBindGroup(0,E,[i]),r.dispatchWorkgroups(t,n,o);r.end(),n.copyBufferToBuffer(w[7],0,T,0,C*4),i.queue.submit([n.finish()]),await T.mapAsync(GPUMapMode.READ);try{let n=new Float32Array(T.getMappedRange()),r=e.w,i=r.scratch(u*2);return t.map((e,t)=>{new Float64Array(r.memory.buffer,i,2*u).set(n.subarray(t*2*u,(t+1)*2*u));let a=r.ritz(u),[o,s,c]=new Float64Array(r.memory.buffer,a,3);return{lambda:o,residual:s,iters:c,probePath:`WebGPU`}})}finally{T.unmap()}}}}var ir=`// One z slice per independent model. Offsets are in words except for the
// dynamic uniform offset. One slot describes one step in the submitted chunk.
struct Command {
  batch: u32, lanes: u32, params: u32, features: u32,
  inputs: u32, outputs: u32, x: u32, y: u32,
  param: u32, layer: u32, depth: u32, activation: u32,
  slot: u32, bf16: u32, adam: u32, loss: u32,
  coefA: f32, coefB: f32, coefC: f32, mu: f32,
  coefD: f32, sampleWidth: u32,
  // vec4 alignment puts the first boundary at word 24.
  boundaries: array<vec4u, 9>,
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

fn activation(x: f32, index: u32) -> f32 {
  switch c.activation {
    case 0u: { return tanh(x); }
    case 1u: { return max(0., x); }
    case 3u: { return sigmoid(x); }
    case 6u: {
      // Save the slope in the unused adjoint slot until backprop reaches it.
      let dip = c.coefB * exp(-0.5 * x * x);
      delta[index] = c.coefA + x * dip;
      return c.coefA * x + c.coefC - dip;
    }
    case 7u: {
      if abs(x) <= 0.75 { delta[index] = 1.; return x; }
      // Beyond this point both the tail correction and slope round away
      // in FP32. Avoid overflow when squaring a large preactivation.
      if abs(x) > 1e18 { delta[index] = 0.; return sign(x); }
      let center = clamp(x, -0.75, 0.75);
      let r = x - center;
      let inv = inverseSqrt(1. + 16. * r * r);
      delta[index] = inv * inv * inv;
      return center + r * inv;
    }
    case 8u: {
      let q = clamp(x, -2.5, 2.5);
      delta[index] = c.coefA + c.coefB * q;
      return c.coefA * x + c.coefB * q * (x - 0.5 * q) + c.coefC;
    }
    case 9u: {
      let k = c.coefA;
      let b = c.coefB;
      let gain = 1. - b*b;
      if abs(x) > 1e18 {
        delta[index] = sqrt(gain);
        return x*sqrt(gain) + b*(k/c.coefC - 1.);
      }
      let w = 1./(1. + c.coefC*x*x);
      let r = k*x*x*w;
      let v = b*(r - 1.);
      let h = sqrt(gain + b*b*k*w*(2.-r));
      let m = 2.*b*k*w*w;
      delta[index] = (gain-v*m)/h + x*m;
      return x*h + v;
    }
    case 10u: {
      let result = bend(x);
      delta[index] = result.y;
      return result.x;
    }
    default: { return x; }
  }
}

fn derivative(index: u32) -> f32 {
  let y = signal[index];
  switch c.activation {
    case 0u: { return 1. - y * y; }
    case 1u: { return select(0., 1., y > 0.); }
    case 3u: { return y * (1. - y); }
    case 6u, 7u, 8u, 9u, 10u: { return delta[index]; }
    default: { return 1.; }
  }
}

fn feature(lane: u32, b: u32) -> u32 {
  return (lane * c.batch + b) * c.features;
}

fn inputSlot(lane: u32, b: u32) -> u32 {
  return ((c.slot * c.lanes + lane) * c.batch + b) * c.sampleWidth;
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
    if c.outputs > 1u {
      signal[f + c.y + j] = z;
      return;
    }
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
    signal[f + c.y + j] = activation(z, f + c.y + j);
  }
}

// All logits must be available before normalizing. Each invocation owns a
// complete example, so no inter-workgroup synchronization is necessary.
@compute @workgroup_size(64)
fn classify(@builtin(global_invocation_id) id: vec3u) {
  let b = id.x;
  if b >= c.batch { return; }
  let f = feature(id.z,b) + c.y;
  let label = u32(samples[inputSlot(id.z,b) + c.sampleWidth - 1u]);
  var peak = signal[f];
  for (var j=1u; j<c.outputs; j++) { peak = max(peak, signal[f+j]); }
  var sum = 0.;
  for (var j=0u; j<c.outputs; j++) { sum += exp(signal[f+j] - peak); }
  var cost = 0.;
  var dot = 0.;
  let n = f32(c.outputs);
  for (var j=0u; j<c.outputs; j++) {
    let y = select(0.,1.,j==label);
    let z = signal[f+j];
    let p = exp(z-peak)/sum;
    let err = p-y;
    var grad = err;
    if c.loss == 2u {
      grad = z-(y-1./n);
      cost += 0.5*grad*grad;
    } else if c.loss == 1u {
      cost += err*err/n;
      dot += p*err;
      grad = p;
    } else if j==label { cost = log(sum)-(z-peak); }
    delta[f+j]=grad;
  }
  for (var j=0u; j<c.outputs; j++) {
    var g = delta[f+j];
    if c.loss == 1u { g *= 2.*(g-select(0.,1.,j==label)-dot)/n; }
    delta[f+j]=g/f32(c.batch);
  }
  signal[f] = cost;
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
  delta[f + c.x + i] = g * derivative(f + c.x + i);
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
  if mode == 0u { signal[f + c.y + col] = activation(sum, f + c.y + col); }
  else if mode == 1u { delta[f+c.x+col] = sum * derivative(f+c.x+col); }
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
`;async function ar(){let e=await navigator.gpu?.requestAdapter();if(!e)throw Error(`WebGPU is unavailable on this browser or device.`);let t=await e.requestDevice(),n=t.createShaderModule({code:ir+`
`+sn}),r=(await n.getCompilationInfo()).messages.filter(e=>e.type===`error`);if(r.length)throw Error(r.map(e=>e.lineNum+` `+e.message).join(`; `));let i=t.createBindGroupLayout({entries:Array.from({length:8},(e,t)=>({binding:t,visibility:GPUShaderStage.COMPUTE,buffer:t===0?{hasDynamicOffset:!0,type:`uniform`}:{type:t===4||t===5?`read-only-storage`:`storage`}}))}),a=t.createPipelineLayout({bindGroupLayouts:[i]});return{dev:t,pipes:await Promise.all([`forward`,`backward`,`update`,`reduce`,`tileForward`,`tileBackward`,`tileUpdate`,`classify`].map(e=>t.createComputePipelineAsync({layout:a,compute:{module:n,entryPoint:e}}))),group:i}}var or=class{ctx;configs;graph;resources=[];buffers;bindings;stepStride;plan=[];samples;sampleWidth;input;settings;noise;blocks;stateSize;metricSize;read;stateRead;constructor(e,t,n,r){this.ctx=e,this.configs=t,this.graph=n;let{dev:i,group:a}=e,o=t[0],s=t.length,{layers:c,count:l}=n,u=o.batch,{features:d,blocks:f,storage:p,command:m,coefficientWords:h}=er(o,n,s,u);this.blocks=f,this.stateSize=l*s*this.blocks,this.metricSize=s*(c+1)*4,this.sampleWidth=n.nodes[0].cols+1,this.samples=t.map(e=>E(e)?.train??k(e)),this.input=new Float32Array(u*this.sampleWidth*s*16),this.settings=new Float32Array(6*s*16),this.noise=new Uint32Array(this.settings.buffer);let g=Math.max(256,i.limits.minUniformBufferOffsetAlignment);this.stepStride=(c+1)*g;let _=GPUBufferUsage,v=(e,t=_.STORAGE|_.COPY_SRC|_.COPY_DST)=>{let n=i.createBuffer({size:e*4,usage:t});return this.resources.push(n),n},y=n.params.filter((e,t)=>t%2==0).map(e=>e.offset);if(y.push(l),y.length>36)throw Error(`Too many layers for the GPU reduction layout`);let b=new Uint32Array(16*this.stepStride/4);for(let e=0;e<16;e++)for(let t=0;t<=c;t++){let n=e*this.stepStride+t*g;t===c&&b.set(y,n/4+24),b.set([...m(t),e,p,+(o.optimizer===`AdamW`),o.loss===`Half-squared`?2:+(o.loss===`MSE`),...h,this.sampleWidth],n/4)}let x=e=>e>0&&e<c-1&&o.width>=32&&u>=16,S=(e,t,n,r)=>{let i=x(r)?16:8;this.plan.push({pipe:x(r)?e+4:e,x:Math.ceil(t/i),y:Math.ceil(n/i),offset:r*g})};for(let e=0;e<c;e++)S(0,n.params[2*e].cols,u,e);n.nodes[n.output].cols>1&&this.plan.push({pipe:7,x:Math.ceil(u/64),y:1,offset:(c-1)*g});for(let e=c-1;e>=0;e--){let t=n.params[2*e];e>0&&S(1,t.rows,u,e),x(e)?S(2,t.cols,t.rows+1,e):this.plan.push({pipe:2,x:Math.ceil((t.rows+1)*t.cols/128),y:1,offset:e*g})}this.plan.push({pipe:3,x:c+1,y:1,offset:c*g}),this.buffers=[v(b.length,_.UNIFORM|_.COPY_DST),v(this.stateSize),v(u*s*d),v(u*s*d),v(u*this.sampleWidth*s*16),v(6*s*16),v(l*4*s),v(this.metricSize*16)],this.read=v(this.metricSize*16,_.MAP_READ|_.COPY_DST),this.stateRead=v(this.stateSize,_.MAP_READ|_.COPY_DST),this.bindings=i.createBindGroup({layout:a,entries:this.buffers.map((e,t)=>({binding:t,resource:{buffer:e,size:t===0?240:void 0}}))}),i.queue.writeBuffer(this.buffers[0],0,b),r.forEach(({buf:e},t)=>i.queue.writeBuffer(this.buffers[1],t*l*4*this.blocks,e))}get state(){return this.buffers[1]}async advance(e,t,n){let{dev:r,pipes:a}=this.ctx,o=this.configs,s=o.length,c=o[0].batch,{input:l,settings:u,noise:d}=this,f=r.createCommandEncoder(),p=f.beginComputePass();for(let n=0;n<t;n++){let t=e+n,r=1-.999**(t+1),f=Math.imul(t+1,0x9e3779b9);o.forEach((e,a)=>{let o=n*s+a,p=i(e,t),m=this.samples[a];if(`rows`in m)for(let e=0,t=o*c*this.sampleWidth;e<c;e++,t+=this.sampleWidth)l.set(m.rows[p[e]],t),l[t+this.sampleWidth-1]=m.ids[p[e]]%10;else for(let e=0,t=o*c*3;e<c;e++,t+=3){let n=m[p[e]];l[t]=n[0],l[t+1]=n[1],l[t+2]=n[2]}let h=o*6;u[h]=R(e,t),u[h+1]=e.momentum,u[h+2]=e.decay,u[h+3]=1-e.momentum**(t+1),u[h+4]=r,d[h+5]=e.seed^f});for(let e of this.plan)p.setPipeline(a[e.pipe]),p.setBindGroup(0,this.bindings,[n*this.stepStride+e.offset]),p.dispatchWorkgroups(e.x,e.y,s)}p.end();let m=this.metricSize*t*4;f.copyBufferToBuffer(this.buffers[7],0,this.read,0,m),n&&f.copyBufferToBuffer(this.buffers[1],0,this.stateRead,0,this.stateSize*4),r.queue.writeBuffer(this.buffers[4],0,l,0,t*s*c*this.sampleWidth),r.queue.writeBuffer(this.buffers[5],0,u,0,t*s*6),r.queue.submit([f.finish()]),await Promise.all([this.read.mapAsync(GPUMapMode.READ,0,m),n?this.stateRead.mapAsync(GPUMapMode.READ):void 0]);let h=new Float32Array(this.read.getMappedRange(0,m)),g=n?new Float32Array(this.stateRead.getMappedRange()):null,_=o.map((n,r)=>{let i=[];for(let n=0;n<t;n++){let t=0,a=0,o=0,c=0,l=[],u=(n*s+r)*(this.graph.layers+1)*4;for(let e=0;e<this.graph.layers;e++,u+=4)l.push(Math.sqrt(h[u])),t+=h[u],a+=h[u+1],o+=h[u+2],c+=h[u+3];i.push({t:e+n,loss:h[u],grad:Math.sqrt(t),layers:l,weight:Math.sqrt(a),stalled:o/Math.max(1,c)})}let a=this.graph.count*this.blocks;return{rows:i,state:g?{t:e+t,buf:g.slice(r*a,(r+1)*a)}:null}});return this.read.unmap(),g&&this.stateRead.unmap(),_}async snapshot(e){let{dev:t}=this.ctx;if(this.configs.length!==1)throw Error(`Expected a single trajectory`);let n=t.createCommandEncoder();n.copyBufferToBuffer(this.buffers[1],0,this.stateRead,0,this.stateSize*4),t.queue.submit([n.finish()]),await this.stateRead.mapAsync(GPUMapMode.READ);let r=new Float32Array(this.stateRead.getMappedRange()).slice();return this.stateRead.unmap(),{t:e,buf:r}}destroy(){for(let e of this.resources)e.destroy()}};async function sr(e,t,n,r){let i=await V(t),a=new or(e,Array.from({length:r},()=>t),n,Array.from({length:r},()=>i.state(0)));try{i.grad(0),i.update(0),await a.advance(0,1,!1);let e=Math.min(t.steps,n.count*t.batch>1e6?2:6),o=performance.now();for(let t=0;t<e;t++)i.grad(t),i.update(t);let s=(performance.now()-o)/e;return o=performance.now(),await a.advance(0,e,!1),{cpu:s,gpu:(performance.now()-o)/(e*r)}}finally{a.destroy()}}async function cr(e,t,{sweep:n,start:r,reason:i,calibration:a},{send:o,yieldUI:s,stopping:c}){let l=t[0].c,u=performance.now(),d=await V(l,r),f=d.graph,p=t.map(e=>e.c),m=tn(f,t.length,1,i,a),h=p.map((e,t)=>r?{t:r.t,buf:r.buf.slice()}:(t&&(d.selectLane(e),d.initializeWeights()),d.state(0))),g=new or(e,p,f,h),_=h[0].t,v=l.record===`Full`?1:Math.max(8,dt(l,f)),y=h.map((e,r)=>n&&t[r].keep?e:void 0),b=t.map(()=>[]),x=/* @__PURE__ */ new Set,S=t.map(()=>0),C;try{let i=W(l,f);for(i>0&&i*t.length<=D.gpuProbe&&(C=await rr(e,p,f,g.state)),m.setup=performance.now()-u;_<=l.steps;){let e=c()&&!n&&_<l.steps,i=e||_===l.steps;e&&h[0].t!==_&&(h[0]=await g.snapshot(_));let a=i||_%v===0||_===(r?.t??0),f=l.probe&&(i||_%l.probe===0),w=performance.now(),T=C&&f?await C.run(d):void 0;T&&(m.probePath=`WebGPU`,m.probe+=performance.now()-w);let E=[],D=[];for(let[e,t]of p.entries())if(!x.has(e)&&(i||_%l.valid===0||l.probe&&_%l.probe===0)){w=performance.now(),(i||_%l.valid===0||!C)&&(d.selectLane(t),d.loadWeights(h[e])),m.record+=performance.now()-w,w=performance.now();let n=i?D[e]=d.row(_,S[e]):{t:_};m.train+=performance.now()-w,await d.extra(n,!!C,m,i),T&&Object.assign(n,T[e]),E[e]=n}let O=Math.min(l.steps,_+16),k=e=>e===l.steps||e%l.valid===0||l.probe&&e%l.probe===0||!n&&e%v===0;for(let e=_+1;e<O;e++)if(k(e)){O=e;break}w=performance.now();let A=i?null:await g.advance(_,O-_,O===l.steps||O%l.valid===0||!C&&!!l.probe&&O%l.probe===0||!n&&O%v===0);m.train+=performance.now()-w,m.wall=performance.now()-u;for(let[r,s]of t.entries()){if(x.has(r))continue;let c=A?A[r].rows:[D[r]];if(A&&E[r]&&Object.assign(c[0],E[r]),A)for(let e of c){let t=e.stalled;e.stalled=S[r],S[r]=t}let l=c.findIndex(e=>!H(e));l!==-1&&(c.splice(l+1),x.add(r));let d=i||l!==-1,f=n?s.keep&&d&&l===-1?[y[r],h[r]]:[]:a?[h[r]]:[];b[r].push(...c),(d||!n)&&(o({type:`progress`,profile:m,id:s.id,rows:b[r],states:f,path:`WebGPU`,done:d,cancelled:e,divergent:l!==-1,ms:performance.now()-u,lanes:t.length},f.map(e=>e.buf.buffer)),b[r]=[]),A?.[r].state&&(h[r]=A[r].state)}if(i||x.size===t.length)break;_=O,await s()}}finally{C?.destroy(),g.destroy()}}const K=function(e,t=[]){self.postMessage(e,{transfer:t})},q=(e=0)=>new Promise(t=>setTimeout(t,e));let J=!1,Y=!1,X,Z=!1;async function lr(){for(await q();J;)await q(35)}const Q={send:K,yieldUI:lr,stopping:()=>Y},ur={...Q,yieldUI:async()=>{for(;J;)await q(35)}},$=/* @__PURE__ */ new Set;async function dr(e,t,n,r){let i=/* @__PURE__ */ new Set,a=[...$];await Promise.all(Array.from({length:t},async function(){let o=a.pop();if(!o){try{o=new Worker(new URL(
/* @vite-ignore */
`/webrun/assets/lane-BHlnwemG.js`,``+import.meta.url),{type:`module`})}catch{return}$.add(o)}let s=o;for(;e.length;){J&&await lr();let a=e.shift();if(!a)return;i.add(a.id),K({type:`active`,ids:[...i]});let o=await new Promise(e=>{s.onmessage=({data:t})=>{t.type===`ready`?e(!0):t.type===`progress`?K(t,t.states.map(e=>e.buf.buffer)):K(t)},s.onerror=t=>{t.preventDefault(),e(!1)},s.postMessage({type:`run`,task:a,threads:t,reason:n,calibration:r})});if(i.delete(a.id),!o){s.terminate(),$.delete(s),e.unshift(a);return}}}))}async function ei(e,t,n){for(let r of an(e,t)){let e=r[0].c;try{let i=lt(e),a=Math.min(tr(e,i),Math.max(1,Math.floor(D.gpuProbe/Math.max(1,W(e,i)))),Math.max(1,Math.floor(nn()/(i.bytes+i.probeBytes+1e6)))),o=dn(e)&&a>0;if(e.backend===`WebGPU`&&!o)throw Error(`WebGPU supports dense FP32/BF16 models with SGD or AdamW, standard loss and Tanh, ReLU, Sigmoid, Gaussian Dip, Fixed Dip, Band 0.75, Centered Dip, Centered Huber, Moment Balance, Rational Bend, Damped Bend or Identity. Choose Auto for WASM fallback.`);let s=o&&(e.backend===`WebGPU`||e.backend===`Auto`&&(r.length>=4||i.count>=8192));if(s&&!X&&!Z)try{X=await ar(),X.dev.lost.then(()=>{X=void 0,Z=!0})}catch(t){if(Z=!0,K({type:`fallback`,message:String(t)}),e.backend===`WebGPU`)throw t}if(e.backend===`WebGPU`&&!X)throw Error(`WebGPU unavailable. Select Auto or WASM.`);let c=t?Math.min(rn(i),r.length):1,l,u=e.backend===`Auto`?o?s?`WebGPU unavailable`:`Small job`:`WASM required for this configuration`:`Manual selection`;if(s&&X&&e.backend===`Auto`)try{if(i.count*e.batch<4e7){let t=Math.min(a,r.length,4);l=await sr(X,e,i,t),s=l.gpu<l.cpu/c||W(e,i)>0&&i.count>=8192,u=s?`Measured throughput and probe support`:`Measured CPU throughput`}else u=`Large dense model`}catch(e){s=!1,u=`Calibration failed`,K({type:`fallback`,message:String(e)})}if((!s||!X)&&c>1&&typeof Worker<`u`){if(await dr(r,c,u,l),!r.length)continue;u=`Nested workers unavailable`}for(;r.length;){if(!J&&s&&X||await lr(),e.backend===`WebGPU`&&!X)throw Error(`WebGPU device was lost.`);let i=s?X:void 0,o=r.splice(0,i?a:1);K({type:`active`,ids:o.map(e=>e.id)});try{let e={sweep:t,reason:u,start:n,calibration:l,threads:1};i?await cr(i,o,e,ur):await on(o[0],e,Q)}catch(r){if(i&&e.backend===`Auto`){Z=!0,X=void 0,K({type:`fallback`,message:String(r)});for(let e of o){K({type:`restart`,id:e.id});try{await on(e,{sweep:t,start:n,reason:`WebGPU fallback`,threads:1},Q)}catch(t){K({type:`error`,ids:[e.id],message:String(t)})}}}else K({type:`error`,ids:o.map(e=>e.id),message:String(r)})}}}catch(e){K({type:`error`,ids:r.map(e=>e.id),message:String(e)})}}}self.onmessage=async({data:e})=>{if(e.type===`stop`)J=!1,Y=!0;else if(e.type===`pause`){if(Y)return;J=e.value,$.forEach(t=>t.postMessage(e))}else try{J=!1,Y=!1;let{list:t,priorityCount:n=0,sweep:r,start:i}=e;n&&await ei(t.slice(0,n),r,i),await ei(t.slice(n),r,i)}catch(t){K({type:`error`,ids:e.list.map(e=>e.id),message:String(t)})}finally{for(let e of $)e.terminate();$.clear(),K({type:`end`})}};