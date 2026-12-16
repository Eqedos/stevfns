// One workgroup solves one (plan, scenario). Each invocation owns an hour
// across the ring. Only prices and extrapolated stock cross hour boundaries.
const zones: u32 = ZONES_PLACEHOLDER;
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
var<workgroup> prices: array<f32, zones * hours>;
var<workgroup> carry: array<f32, zones * hours>;

@compute @workgroup_size(hours)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let k = f32(group.y);
    let start = group.x * zones * hours + t;
    var data: array<vec2<f32>, zones>;
    var state: array<State, zones>;
    var residual: array<f32, zones>;
    var transfer: array<f32, zones>;
    for (var z = 0u; z < zones; z++) {
        data[z] = profiles[start + z * hours];
    }

    for (var step = 0u; step < iterations; step++) {
        for (var z = 0u; z < zones; z++) {
            prices[z * hours + t] = state[z].price;
        }
        workgroupBarrier();
        for (var z = 0u; z < zones; z++) {
            let i = z * hours + t;
            let x = state[z];
            let a = clamp(x.base + (x.price - data[z].y), 0.0, k);
            let b = clamp(x.peak + (x.price - 5.0), 0.0, 10.0);
            var h = 0.0;
            if (t + 1u < hours) {
                h = clamp(x.stock + (eta * prices[i + 1u] - x.price), 0.0, 15.0);
            }
            let dest = (z + 1u) % zones;
            let f = clamp(x.flow + (0.98 * state[dest].price - x.price - 0.02), 0.0, 1.5);
            transfer[z] = 2.0 * f - x.flow;
            carry[i] = 2.0 * h - x.stock;
            residual[z] = data[z].x - 2.0 * (a + b) + x.base + x.peak + (2.0 * h - x.stock);
            state[z] = State(a, b, h, x.price, f);
        }
        workgroupBarrier();
        for (var z = 0u; z < zones; z++) {
            var r = residual[z];
            if (t > 0u) {
                r -= eta * carry[z * hours + t - 1u];
            }
            let src = (z + zones - 1u) % zones;
            r += transfer[z] - 0.98 * transfer[src];
            state[z].price += sigma * r;
        }
    }
    let offset = group.y * arrayLength(&profiles) + start;
    for (var z = 0u; z < zones; z++) {
        result[offset + z * hours] = state[z];
    }
}
