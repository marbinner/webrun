# Three ways to control signal size

[Moment Balance](https://marbinner.github.io/webrun/#moment-balance),
[Centered Huber](https://marbinner.github.io/webrun/#centered-huber) and
[Centered Dip](https://marbinner.github.io/webrun/#centered-dip) all give
zero mean and unit mean square for a standard normal input. What happens
if the input distribution changes?

## Moment Balance

Suppose we want unit output mean square for **every symmetric input with unit
mean square**. Fix $f(0)=-\sqrt{\beta}$ and define
$P(t)=(f(\sqrt t)^2+f(-\sqrt t)^2)/2$. An input with equal masses at
$-1$ and $1$ forces $P(1)=1$. For $t>1$, put probability $1/t$ on the
pair $\pm\sqrt t$ and the rest at zero. This still has unit mean square,
so $P(t)=\beta+(1-\beta)t$. For $0<t<1$, mix the pair with
$\pm\sqrt{2}$ to get unit mean square. The same line follows. Hence the
requirement forces

$$
\frac{f(x)^2+f(-x)^2}{2}=(1-\beta)x^2+\beta.
$$

This identity controls signal size away from one as well. For any symmetric
input with finite second moment $q$, the output mean square is
$1+(1-\beta)(q-1)$. Its mean can be nonzero, so its variance can differ.

### Choosing a curve

Write $f$ as the sum of an even term $v$ and an odd term $xh$.
The sign identity fixes the odd term once we pick $v$ and require $f$ to
increase. Choose a smooth, bounded approximation to a centered quadratic.
For $L$ hidden layers and $Z$ standard normal, set

$$
\beta=\min(0.02,1-e^{-1/(8L)}),\quad w(x)=(1+2\beta x^2)^{-1},
\quad k=1/\mathbb E[Z^2w(Z)].
$$

$$
r=kx^2w(x),\quad v=\sqrt\beta(r-1),\quad
h=\sqrt{1-\beta+\beta k w(x)(2-r)},\quad f(x)=xh+v.
$$

Expanding $x^2h^2+v^2$ gives the required line. This expression for $h$
works at zero. With $m=2\sqrt{\beta}k w(x)^2$, the derivative is
$f'(x)=(1-\beta-vm)/h+xm$. Both tails approach slope $\sqrt{1-\beta}$.
The denominator and depth schedule are design choices. For large $L$
the leading nonlinear term at fixed $x$ is $\sqrt\beta(x^2-1)$.
Its derivative has variance $4\beta\approx 1/(2L)$ under the standard normal,
close to the budget used by the centered curves below.

### What follows for a network

Let $Q$ be the average squared coordinate of the current layer. With fresh
independent symmetric weights of variance $1/\text{fan-in}$ and zero biases,
each next preactivation is conditionally symmetric with mean square $Q$.
Thus $\mathbb E[Q_{\text{next}}\mid Q]=1+(1-\beta)(Q-1)$ even at finite
width. For fixed input and $L\ge7$ the expected final deviation from one is
$e^{-1/8}(Q_0-1)$. Starting at 2 gives 1.8825. Individual networks can vary
substantially. Training, weight sharing in an RNN and residual connections
can all invalidate the layer assumptions.

The **Signal** preview approximates each layer by Gaussian inputs at the
displayed mean square. It also multiplies the expected squared derivatives.
That gradient estimate relies on idealized mixing. The measured training
gradient norm is a separate plot.

## Centered Huber and Centered Dip

For either curve take a scalar response $g$ and use

$$
f(x)=ax+b(g(x)-\mathbb E g(Z)),\quad
b=\sqrt{\alpha/\mathbb E[g'(Z)^2]},\quad
a=\sqrt{1-b^2\operatorname{Var}(g(Z))},\quad
\alpha=\min(0.1,0.5/L).
$$

- **Centered Huber** uses $g(x)=u(x-u/2)$ with $u$ equal to $x$ clipped
  to $[-2.5,2.5]$. Its slope is $a+bu$. At a join the curvature probe
  uses the second derivative from the quadratic side.
- **Centered Dip** uses $g(x)=-\exp(-x^2/2)$. Centering and setting the
  same slope variance as Centered Huber isolates the effect of the curve's
  shape. The [original Gaussian Dip](../README.md#explore-gaussian-dip)
  has its own offset and depth rule.

The even response and odd linear term are uncorrelated for a symmetric
input. The choices of $a$ and $b$ give unit output variance and slope
variance $\alpha$ at standard normal input. Neither condition determines
a best activation for every learning problem.
