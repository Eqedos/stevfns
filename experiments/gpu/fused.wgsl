// One workgroup solves one (plan, scenario). Each invocation owns an hour
// across the ring. Only prices and extrapolated stock cross hour boundaries.
const hours: u32 = HOURS_PLACEHOLDER;
const iterations: u32 = ITERATIONS_PLACEHOLDER;
const eta: f32 = 0.992;
const sigma: f32 = 0.99 / (2.0 + 1.98 * 1.98 + (1.0 + eta) * (1.0 + eta));

struct State {
    base: f32,
    peak: f32,
    stock: f32,
    price: f32,
    flow: f32,
}
@group(0) @binding(0) var<storage, read> profiles: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> result: array<State>;
var<workgroup> prices: array<vec4f, 2 * hours>;
var<workgroup> carry: array<vec4f, 2 * hours>;

// Pack zones 0..3 and 4..7 separately. Swizzles move each half around
// the ring and one component crosses between halves at each boundary.
struct Half {
    a: vec4f, b: vec4f, h: vec4f, y: vec4f, f: vec4f,
}
@compute @workgroup_size(hours)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let k = vec4f(f32(group.y));
    let start = group.x * 8u * hours + t;
    var d: array<vec4f, 2>;
    var p: array<vec4f, 2>;
    var state: array<Half, 2>;
    var residual: array<vec4f, 2>;
    var transfer: array<vec4f, 2>;
    for (var z = 0u; z < 8u; z++) {
        let data = profiles[start + z * hours];
        d[z / 4u][z % 4u] = data.x;
        p[z / 4u][z % 4u] = data.y;
    }

    // Both neighbouring reads can wrap without a divergent branch:
    // zero terminal capacity makes the last carry (and first input) zero.
    let cap = vec4f(select(0.0, 15.0, t + 1u < hours));
    let prev = (t + hours - 1u) % hours;
    for (var step = 0u; step < iterations; step++) {
        prices[t] = state[0].y;
        prices[t + hours] = state[1].y;
        workgroupBarrier();
        for (var j = 0u; j < 2u; j++) {
            let i = j * hours + t;
            let x = state[j];
            let a = clamp(x.a + (x.y - p[j]), vec4f(0.0), k);
            let b = clamp(x.b + (x.y - vec4f(5.0)), vec4f(0.0), vec4f(10.0));
            let future = prices[j * hours + (t + 1u) % hours];
            let h = clamp(x.h + (eta * future - x.y), vec4f(0.0), cap);
            let dest = vec4f(x.y.yzw, state[1u - j].y.x);
            let f = clamp(x.f + (0.98 * dest - x.y - vec4f(0.02)), vec4f(0.0), vec4f(1.5));
            transfer[j] = 2.0 * f - x.f;
            carry[i] = 2.0 * h - x.h;
            residual[j] = d[j] - 2.0 * (a + b) + x.a + x.b + (2.0 * h - x.h);
            state[j] = Half(a, b, h, x.y, f);
        }
        workgroupBarrier();
        for (var j = 0u; j < 2u; j++) {
            var r = residual[j] - eta * carry[j * hours + prev];
            let src = vec4f(transfer[1u - j].w, transfer[j].xyz);
            r += transfer[j] - 0.98 * src;
            state[j].y += sigma * r;
        }
    }
    let offset = group.y * arrayLength(&profiles) + start;
    for (var z = 0u; z < 8u; z++) {
        let x = state[z / 4u];
        let j = z % 4u;
        result[offset + z * hours] = State(x.a[j], x.b[j], x.h[j], x.y[j], x.f[j]);
    }
}
