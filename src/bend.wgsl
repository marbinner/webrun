// Both training and curvature use the same value and derivatives.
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
