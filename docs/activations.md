# Controlling signal size through depth

[Moment Balance](https://marbinner.github.io/webrun/#moment-balance),
[Centered Huber](https://marbinner.github.io/webrun/#centered-huber) and
[Centered Dip](https://marbinner.github.io/webrun/#centered-dip) all give
zero mean and unit mean square for a standard normal input. What happens
if the input distribution changes?

## Rational Bend and Damped Bend

[Try Rational Bend](https://marbinner.github.io/webrun/#rational-bend)
for the general comparison or [Damped Bend](https://marbinner.github.io/webrun/#damped-bend)
for the finite-width experiment. Moment Balance fixes the **expected**
mean square at initialization. The spread across individual networks
can still grow. Both bends relax the distribution-free identity and
introduce a separately adjustable correction for large inputs.

With $Z$ standard normal and $w(x)=1/(1+dx^2)$ set
$t=\mathbb E[Z^2w(Z)]$ and $\mu=t/\mathbb E[w(Z)]$. Define

$$
E(x)=(x^2-\mu)w(x),\qquad O(x)=x(w(x)-t).
$$

Both have zero Gaussian mean. The odd term is orthogonal to the input by
construction. Parity makes the even term orthogonal to both. The even term
introduces a quadratic feature near zero. The odd term boosts small signals
and damps the tails. Its derivative has zero Gaussian mean by integration
by parts. The derivatives of the two terms are also orthogonal.

| Curve | $d$ | Even strength $s$ | Odd strength $g$ |
| --- | ---: | ---: | ---: |
| Rational Bend | 1/64 | 1 | 0.75 |
| Damped Bend | 1/16 | 0.75 | 1.5 |

For hidden depth $L$ let $C=s/\sqrt{\mathbb E[E'(Z)^2]}$ and
$B=g/\sqrt{L\mathbb E[O'(Z)^2]}$. Set $H=CE+BO$ and
$V=\mathbb E[H(Z)^2]$. Use

$$
f(x)=\sqrt{1-\lambda^2V}\,x+\lambda H(x)
    = ax + \frac{bx+c(x^2-\mu)}{1+dx^2}.
$$

Here $b=\lambda B$, $c=\lambda C$ and $a=\sqrt{1-\lambda^2V}-bt$.
Orthogonality gives zero mean and unit output variance at standard normal
input. Before the cap below, the even coefficient is proportional to
$1/\sqrt L$ and the odd coefficient to $1/L$. An odd term can change the
mean square at first order through its cross term with the input. Under
symmetry the even feature acts on the mean square only at second order.
These schedules give both effects the same order per layer.

### A global lower bound on slope

Write $y=C(1+d\mu)/\sqrt d$, $R=\sqrt{B^2+y^2}$ and
$\phi=\arctan(y/B)$. Substituting $\theta=\arctan(\sqrt d\,x)$ gives

$$
H'(x)=R\cos^2(\theta)\cos(2\theta-\phi)-Bt.
$$

Differentiating the trigonometric factor gives
$-2\cos(\theta)\sin(3\theta-\phi)$. Its minimum occurs at
$\theta=(\phi-\pi)/3$. Thus the maximum drop is
$M=Bt+R\cos^3((\pi-\phi)/3)$. Set

$$
\lambda=\min\left(L^{-1/2},\,0.84/\sqrt{V+M^2}\right).
$$

This guarantees $f'(x)\ge\sqrt{1-\lambda^2 V}-\lambda M\ge0.16$.
To see the last step, rationalize the difference. Its numerator is at
least $1-0.84^2$ and the denominator is at most $1+0.84$.
The strengths and safety margin are design choices. This slope bound
does not guarantee well-conditioned update matrices.

### Reading Spread

For one fixed input, new Gaussian weights of variance $1/n$ and no biases,
each next preactivation conditional on the previous mean square $Q$ is
distributed as $\sqrt Q Z$. **Spread** samples these conditional draws
directly. The same 512 paths of 48 units per layer are reused for each
curve. The plots show the median mean square and the width of the middle
80% at each layer. The full training run uses the configured optimizer,
data and model. The initialization assumptions do not generally hold after
training or when reusing weights in an RNN.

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
