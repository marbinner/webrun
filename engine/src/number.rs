// Forward tangents are propagated through the reverse pass as well as the primal.
// This lets one set of reverse rules produce gradients and exact Hessian products.
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub};
pub trait Real:
    Copy
    + Default
    + Add<Output = Self>
    + AddAssign
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + std::fmt::Debug
{
    fn n(x: f64) -> Self;
    fn val(self) -> f64;
    fn sqrt(self) -> Self;
    fn exp(self) -> Self;
    fn log(self) -> Self;
    fn log1p(self) -> Self;
    fn tanh(self) -> Self;
    fn sin(self) -> Self;
    fn cos(self) -> Self;
    fn sigmoid(self) -> Self {
        let one = Self::n(1.);
        if self.val() >= 0. {
            one / (one + (-self).exp())
        } else {
            let e = self.exp();
            e / (one + e)
        }
    }
}
macro_rules! impl_real {
    ($t:ty) => {
        impl Real for $t {
            #[inline]
            fn n(x: f64) -> Self {
                x as $t
            }
            #[inline]
            fn val(self) -> f64 {
                self as f64
            }
            fn sqrt(self) -> Self {
                self.sqrt()
            }
            fn exp(self) -> Self {
                self.exp()
            }
            fn log(self) -> Self {
                self.ln()
            }
            fn log1p(self) -> Self {
                self.ln_1p()
            }
            fn tanh(self) -> Self {
                self.tanh()
            }
            fn sin(self) -> Self {
                self.sin()
            }
            fn cos(self) -> Self {
                self.cos()
            }
        }
    };
}
impl_real!(f32);
impl_real!(f64);

#[derive(Clone, Copy, Default, Debug)]
pub struct Dual<T>(pub T, pub T);
impl<T: Real> Add for Dual<T> {
    type Output = Self;
    #[inline]
    fn add(self, y: Self) -> Self {
        Self(self.0 + y.0, self.1 + y.1)
    }
}
impl<T: Real> AddAssign for Dual<T> {
    #[inline]
    fn add_assign(&mut self, y: Self) {
        *self = *self + y;
    }
}
impl<T: Real> Sub for Dual<T> {
    type Output = Self;
    #[inline]
    fn sub(self, y: Self) -> Self {
        Self(self.0 - y.0, self.1 - y.1)
    }
}
impl<T: Real> Neg for Dual<T> {
    type Output = Self;
    fn neg(self) -> Self {
        Self(-self.0, -self.1)
    }
}
impl<T: Real> Mul for Dual<T> {
    type Output = Self;
    #[inline]
    fn mul(self, y: Self) -> Self {
        Self(self.0 * y.0, self.1 * y.0 + self.0 * y.1)
    }
}
impl<T: Real> Div for Dual<T> {
    type Output = Self;
    fn div(self, y: Self) -> Self {
        let q = self.0 / y.0;
        Self(q, (self.1 - q * y.1) / y.0)
    }
}
impl<T: Real> Real for Dual<T> {
    fn n(x: f64) -> Self {
        Self(T::n(x), T::default())
    }
    fn val(self) -> f64 {
        self.0.val()
    }
    fn sqrt(self) -> Self {
        let s = self.0.sqrt();
        Self(s, self.1 / (s + s))
    }
    fn exp(self) -> Self {
        let e = self.0.exp();
        Self(e, e * self.1)
    }
    fn log(self) -> Self {
        Self(self.0.log(), self.1 / self.0)
    }
    fn log1p(self) -> Self {
        Self(self.0.log1p(), self.1 / (T::n(1.) + self.0))
    }
    fn tanh(self) -> Self {
        let s = self.0.tanh();
        Self(s, self.1 * (T::n(1.) - s * s))
    }
    fn sin(self) -> Self {
        Self(self.0.sin(), self.1 * self.0.cos())
    }
    fn cos(self) -> Self {
        Self(self.0.cos(), -self.1 * self.0.sin())
    }
}

pub fn quantize(x: f32, format: u32) -> f32 {
    if !x.is_finite() {
        return x;
    }
    match format {
        1 => half::bf16::from_f32(x).to_f32(),
        2 => half::f16::from_f32(x).to_f32(),
        // FP8 with round-to-nearest-even and saturation, unit scale.
        3 | 4 => {
            let (emin, bits, max) = if format == 3 {
                (-6, 3, 448.)
            } else {
                (-14, 2, 57344.)
            };
            let abs = x.abs().min(max);
            let e = ((abs.to_bits() >> 23) as i32 - 127).max(emin);
            let step = f32::from_bits(((e - bits + 127) as u32) << 23);
            ((abs / step).round_ties_even() * step).copysign(x)
        }
        5 => (x * 127.).round_ties_even().clamp(-127., 127.) / 127.,
        _ => x,
    }
}

// Counter-based rounding noise keeps minibatch sampling, replay, and lane order independent.
// Each discarded 16-bit fraction is the probability of rounding away from zero.
pub fn stochastic_bf16(value: f32, seed: u32, step: u32, index: u32) -> f32 {
    if !value.is_finite() {
        return value;
    }
    let mut x = seed ^ step.wrapping_mul(0x9e3779b9) ^ index.wrapping_mul(0x85ebca6b);
    x = (x ^ (x >> 16)).wrapping_mul(0x7feb352d);
    x = (x ^ (x >> 15)).wrapping_mul(0x846ca68b);
    x ^= x >> 16;
    f32::from_bits(value.to_bits().wrapping_add(x & 0xffff) & 0xffff0000)
}
