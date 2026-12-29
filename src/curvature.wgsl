// Forward-over-reverse HVP. Every pair stores (primal, directional derivative).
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
