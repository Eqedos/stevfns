// Each workgroup owns a full horizon or a tile. One lane handles an hour
// across the ring. Only prices and extrapolated stock cross hour boundaries.
const zones: u32 = ZONES_PLACEHOLDER;
const packs: u32 = (zones + 3u) / 4u;
const last: u32 = (zones - 1u) % 4u;
const hours: u32 = HOURS_PLACEHOLDER;
const iterations: u32 = ITERATIONS_PLACEHOLDER;
const width: u32 = WIDTH_PLACEHOLDER;
const halo: u32 = HALO_PLACEHOLDER;
const eta: f32 = 0.992;
const sigma: f32 = 0.99 / (2.0 + 1.98 * 1.98 + (1.0 + eta) * (1.0 + eta));

struct State {
    base: f32,
    peak: f32,
    stock: f32,
    price: f32,
    flow: f32,
}
// The prefix maps compact workgroup indices to original capacities.
struct Profiles {
    plans: array<u32, 6>,
    data: array<vec2f>,
}
@group(0) @binding(0) var<storage, read> profiles: Profiles;
@group(0) @binding(1) var<storage, read_write> result: array<State>;
@group(0) @binding(2) var<storage, read> previous: array<State>;
var<workgroup> prices: array<vec4f, packs * width>;
var<workgroup> carry: array<vec4f, packs * width>;

// Each vector holds up to four consecutive zones. The last pack may
// have unused components. Only real zones take part in the ring.
struct Pack {
    a: vec4f, b: vec4f, h: vec4f, y: vec4f, f: vec4f,
}
fn advance(t: u32, start: u32, plan: u32, can_store: bool, initial: array<Pack, packs>) -> array<Pack, packs> {
    let k = vec4f(f32(plan));
    var state = initial;
    var d: array<vec4f, packs>;
    var p: array<vec4f, packs>;
    var residual: array<vec4f, packs>;
    var transfer: array<vec4f, packs>;
    for (var z = 0u; z < zones; z++) {
        let data = profiles.data[start + z * hours];
        d[z / 4u][z % 4u] = data.x;
        p[z / 4u][z % 4u] = data.y;
    }

    // Zero terminal capacity blocks wraparound on a complete horizon.
    // In a tile the outer lanes never write their final state.
    let cap = vec4f(select(0.0, 15.0, can_store));
    let prev = (t + width - 1u) % width;
    for (var step = 0u; step < iterations; step++) {
        for (var j = 0u; j < packs; j++) {
            prices[j * width + t] = state[j].y;
        }
        workgroupBarrier();
        for (var j = 0u; j < packs; j++) {
            let i = j * width + t;
            let x = state[j];
            let a = clamp(x.a + (x.y - p[j]), vec4f(0.0), k);
            let b = clamp(x.b + (x.y - vec4f(5.0)), vec4f(0.0), vec4f(10.0));
            let future = prices[j * width + (t + 1u) % width];
            let h = clamp(x.h + (eta * future - x.y), vec4f(0.0), cap);
            var dest = vec4f(x.y.yzw, state[(j + 1u) % packs].y.x);
            if (j + 1u == packs) {
                dest[last] = state[0].y.x;
            }
            let f = clamp(x.f + (0.98 * dest - x.y - vec4f(0.02)), vec4f(0.0), vec4f(1.5));
            transfer[j] = 2.0 * f - x.f;
            carry[i] = 2.0 * h - x.h;
            residual[j] = d[j] - 2.0 * (a + b) + x.a + x.b + (2.0 * h - x.h);
            state[j] = Pack(a, b, h, x.y, f);
        }
        workgroupBarrier();
        for (var j = 0u; j < packs; j++) {
            var r = residual[j] - eta * carry[j * width + prev];
            let from_prev = transfer[(j + packs - 1u) % packs].w;
            let incoming = select(from_prev, transfer[packs - 1u][last], j == 0u);
            let src = vec4f(incoming, transfer[j].xyz);
            r += transfer[j] - 0.98 * src;
            state[j].y += sigma * r;
        }
    }
    return state;
}

fn write_state(offset: u32, state: array<Pack, packs>) {
    for (var z = 0u; z < zones; z++) {
        let x = state[z / 4u];
        let j = z % 4u;
        result[offset + z * hours] = State(x.a[j], x.b[j], x.h[j], x.y[j], x.f[j]);
    }
}

@compute @workgroup_size(width)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let start = group.x * zones * hours + t;
    let state = advance(t, start, profiles.plans[group.y], t + 1u < hours, array<Pack, packs>());
    write_state(group.y * arrayLength(&profiles.data) + start, state);
}

// A PDHG update reads at most one hour in either direction. Loading
// 'iterations' extra hours on both sides makes every written lane exact
// with respect to the input iterate. Only the real horizon has endpoints.
@compute @workgroup_size(width)
fn tiled(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let position = group.x * (width - 2u * halo) + t;
    let hour = max(position, halo) - halo;
    let valid = position >= halo && hour < hours;
    let start = group.z * zones * hours + min(hour, hours - 1u);
    let offset = group.y * arrayLength(&profiles.data) + start;
    var initial: array<Pack, packs>;
    if (valid) {
        for (var z = 0u; z < zones; z++) {
            let x = previous[offset + z * hours];
            let i = z / 4u;
            let j = z % 4u;
            initial[i].a[j] = x.base;
            initial[i].b[j] = x.peak;
            initial[i].h[j] = x.stock;
            initial[i].y[j] = x.price;
            initial[i].f[j] = x.flow;
        }
    }
    let state = advance(t, start, profiles.plans[group.y], valid && hour + 1u < hours, initial);
    if (t >= halo && t < width - halo && valid) {
        write_state(offset, state);
    }
}
