// One invocation updates one (candidate, scenario, hour).
// Each buffer element packs (base, peak, outgoing inventory, price).
// The prefix maps compact workgroup indices to original capacities.
struct Profiles {
    plans: array<u32, 6>,
    data: array<vec2f>,
}
@group(0) @binding(0) var<storage, read> profiles: Profiles;
@group(0) @binding(1) var<storage, read> old: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> next_state: array<vec4<f32>>;

// A lossy ring. Each lane also owns its transfer to the next zone.
@group(0) @binding(3) var<storage, read> link: array<f32>;
@group(0) @binding(4) var<storage, read_write> new_link: array<f32>;
const zones: u32 = ZONES_PLACEHOLDER;
const hours: u32 = HOURS_PLACEHOLDER;
const eta: f32 = 0.992;
const sigma: f32 = 0.99 / (2.0 + 1.98 * 1.98 + (1.0 + eta) * (1.0 + eta));

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= arrayLength(&old)) { return; }
    let width = arrayLength(&profiles.data);
    let k = f32(profiles.plans[i / width]);
    let t = i % hours;
    let data = profiles.data[i % width];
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
    let offset = i % (zones * hours);
    let dest = i - offset + (offset + hours) % (zones * hours);
    let src = i - offset + (offset + (zones - 1u) * hours) % (zones * hours);
    let send = clamp(link[i] + (0.98 * old[dest].w - x.w - 0.02), 0.0, 1.5);
    let recv = clamp(link[src] + (0.98 * x.w - old[src].w - 0.02), 0.0, 1.5);
    new_link[i] = send;
    r += (2.0 * send - link[i]) - 0.98 * (2.0 * recv - link[src]);
    next_state[i] = vec4<f32>(a, b, h, x.w + sigma * r);
}
