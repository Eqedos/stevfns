// One invocation updates one (candidate, scenario, hour).
// Each buffer element packs (base, peak, outgoing inventory, price).
@group(0) @binding(0) var<storage, read> profiles: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> old: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> next_state: array<vec4<f32>>;

const hours: u32 = HOURS_PLACEHOLDER;
const eta: f32 = 0.992;
const sigma: f32 = 0.99 / (2.0 + (1.0 + eta) * (1.0 + eta));

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= arrayLength(&old)) { return; }
    let width = arrayLength(&profiles);
    let k = f32(i / width);
    let t = i % hours;
    let data = profiles[i % width];
    let x = old[i];
    let a = clamp(x.x + (x.w - data.y), 0.0, k);
    let b = clamp(x.y + (x.w - 5.0), 0.0, 10.0);
    var h = 0.0;
    if (t + 1u < hours) {
        h = clamp(x.z + (eta * old[i + 1u].w - x.w), 0.0, 15.0);
    }
    var r = data.x - 2.0 * (a + b) + x.x + x.y + (2.0 * h - x.z);
    if (t > 0u) {
        // Recompute the previous hour's carry instead of launching a second pass.
        let prev = old[i - 1u];
        let incoming = clamp(prev.z + (eta * x.w - prev.w), 0.0, 15.0);
        r -= eta * (2.0 * incoming - prev.z);
    }
    next_state[i] = vec4<f32>(a, b, h, x.w + sigma * r);
}
