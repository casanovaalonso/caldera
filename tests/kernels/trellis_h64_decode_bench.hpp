// Test-only resident decode. The same token fans out to eight experts. Timings
// include all grouped stages, excluding routing, transport and host verification.
constexpr int routes = 8, padded = routes + 2;
constexpr const char* variant_names[] = {"original", "direct", "rotate", "wmma", "fused"};
constexpr int variants = sizeof(variant_names) / sizeof(*variant_names);

struct DecodeResult {
    std::vector<float> mid, out;
    explicit DecodeResult(int rows)
        : mid(rows * ff, std::numeric_limits<float>::quiet_NaN()),
          out(rows * hidden, std::numeric_limits<float>::quiet_NaN()) {}
};

struct Diagnostics {
    bool finite = true, exact = true, within = true;

    void compare_to(int variant, const char* reference, const char* stage,
                    const std::vector<float>& ref, const std::vector<float>& actual) {
        Errors stats;
        size_t nonfinite = 0, flips = 0, misses = 0, differing = 0;
        double energy = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double a = ref[i], b = actual[i];
            differing += std::memcmp(&ref[i], &actual[i], sizeof(float)) != 0;
            require(std::isfinite(a), "nonfinite decode reference");
            if (!std::isfinite(b)) {
                ++nonfinite;
                continue;
            }
            const double err = std::abs(a - b);
            stats.add(a, err);
            misses += !within_tolerance(a, err);
            flips += a * b < 0;
            energy += b * b;
        }
        finite &= !nonfinite;
        exact &= !differing;
        within &= !nonfinite && !misses;
        std::printf("variant=%d vs=%s stage=%s nonfinite=%zu bit_diffs=%zu tol_misses=%zu "
                    "sign_flips=%zu norm_ratio=%.9g ", variant, reference, stage, nonfinite,
                    differing, misses, flips, stats.energy ? std::sqrt(energy / stats.energy) : NAN);
        stats.report("finite");
    }

    void inspect(int variant, const char* reference, const DecodeResult& ref, const DecodeResult& actual) {
        compare_to(variant, reference, "SwiGLU", ref.mid, actual.mid);
        compare_to(variant, reference, "down", ref.out, actual.out);
    }
};

// Check a shifted token and entry range, reversed destinations, grid stride,
// null inactive group addresses, and untouched padding on both sides.
bool invariant(const DecodeResult& dense, const DecodeResult& moved) {
    for (int i = 0; i < routes; ++i) {
        if (std::memcmp(&dense.mid[i * ff], &moved.mid[(i + 1) * ff], ff * sizeof(float)) ||
            std::memcmp(&dense.out[i * hidden], &moved.out[(routes - i) * hidden], hidden * sizeof(float)))
            return false;
    }
    auto untouched = [](const std::vector<float>& data, int width) {
        for (int j = 0; j < width; ++j)
            if (data[j] != sentinel || data[data.size() - width + j] != sentinel) return false;
        return true;
    };
    return untouched(moved.mid, ff) && untouched(moved.out, hidden);
}

template<class Launch> void decode_abba(int candidate, Launch launch) {
    constexpr int warmup = 10, reps = 100, rounds = 3;
    hipEvent_t start, stop;
    check(hipEventCreate(&start));
    check(hipEventCreate(&stop));
    for (int i = 0; i < warmup; ++i) {
        check(launch(0));
        check(launch(candidate));
    }
    auto measure = [&](int v) {
        check(hipEventRecord(start));
        for (int i = 0; i < reps; ++i) check(launch(v));
        check(hipEventRecord(stop));
        check(hipEventSynchronize(stop));
        float ms = 0;
        check(hipEventElapsedTime(&ms, start, stop));
        require(std::isfinite(ms) && ms > 0, "decode event timing");
        return 1000. * ms / reps;
    };
    double original = 0, trial = 0;
    for (int round = 0; round < rounds; ++round) {
        const double a1 = measure(0);
        const double b1 = measure(candidate);
        const double b2 = measure(candidate);
        const double a2 = measure(0);
        original += (a1 + a2) / (2 * rounds);
        trial += (b1 + b2) / (2 * rounds);
        std::printf("variant=%d round=%d ABBA_us=%.3f,%.3f,%.3f,%.3f\n", candidate, round + 1, a1, b1, b2, a2);
    }
    // Logical payload, counting each packed block once. Cache hits are possible.
    constexpr double payload = routes * 3 * packed / 1000.;
    std::printf("variant=%d name=%s warmup_each=%d reps=%d rounds=%d old_us=%.3f mean_us=%.3f "
                "speedup=%.4f old_payload_GB_s=%.3f packed_payload_GB_s=%.3f\n",
                candidate, variant_names[candidate], warmup, reps, rounds, original, trial,
                original / trial, payload / original, payload / trial);
    check(hipEventDestroy(stop));
    check(hipEventDestroy(start));
}

int run_decode_bench(const cpu::NativeFmt& f, bool timed, const char* path, const char* capture, const char* ids_path) {
    const auto L = gpu::native_expert_layout(f.gu_type, f.d_type, hidden, ff, 0.f, f.up_type);
    require(L.bytes == f.bytes && L.up_off == f.up_off && L.down_off == f.down_off, "decode layout");
    std::vector<uint8_t> blobs(routes * f.bytes);
    std::vector<float> x(hidden);
    uint16_t selected[routes];
    for (int i = 0; i < routes; ++i) selected[i] = uint16_t(i);
    if (capture) {
        std::string err;
        uint16_t row[hidden];
        basalt::core::FileRange acts(capture), ids_file(ids_path);
        acts.bytes = acts.size();
        ids_file.bytes = ids_file.size();
        require(acts.bytes && acts.bytes % sizeof(row) == 0 &&
                acts.bytes / sizeof(row) * sizeof(selected) == ids_file.bytes, "invalid BF16 capture shape");
        if (!basalt::core::read_range_at(acts, 0, reinterpret_cast<uint8_t*>(row), sizeof(row), err) ||
            !basalt::core::read_range_at(ids_file, 0, reinterpret_cast<uint8_t*>(selected), sizeof(selected), err))
            require(false, err.c_str());
        for (int i = 0; i < hidden; ++i) {
            const uint32_t bits = uint32_t(row[i]) << 16;
            std::memcpy(&x[i], &bits, sizeof(bits));
            require(std::isfinite(x[i]), "nonfinite BF16 token");
        }
        for (int i = 0; i < routes; ++i) {
            require(selected[i] < 256, "invalid expert id");
            for (int j = 0; j < i; ++j) require(selected[i] != selected[j], "duplicate route");
        }
    } else {
        std::mt19937 rng(31);
        for (float& v : x) v = (int(rng() >> 8) - 8388608) / 8388608.f;
    }
    if (path) {
        basalt::core::FileRange layer(path);
        layer.bytes = layer.size();
        std::string err;
        // A raw bank is exactly one uniform layer. Validate the same geometry
        // and scales as the production reader before loading the sampled routes.
        cpu::ExpertLayout bank;
        bank.native = true;
        bank.version = 7;
        bank.n_layers = 1;
        bank.n_expert = 256;
        bank.fmt = {f};
        bank.offset = {0};
        bank.bytes = {f.bytes};
        bank.max_blob = f.bytes;
        bank.total = 256 * f.bytes;
        if (!basalt::core::validate_h64_experts(layer, bank, err)) require(false, err.c_str());
        for (int i = 0; i < routes; ++i)
            if (!basalt::core::read_range_at(layer, selected[i]*f.bytes,
                    blobs.data() + i*f.bytes, f.bytes, err)) require(false, err.c_str());
    } else {
        std::mt19937 weights_rng(17);
        random_experts(blobs, weights_rng);
    }
    DecodeResult reference(routes), original(routes);
    for (int i = 0; i < routes; ++i) {
        const uint8_t* blob = blobs.data() + i * f.bytes;
        const void* token = x.data();
        float* h = &reference.mid[i * ff];
        float* y = &reference.out[i * hidden];
        cpu::native_gu_rows(f, blob, &token, 1, &h, 0, ff);
        const void* activation = h;
        cpu::native_down_rows(f, blob, &activation, 1, &y, 0, hidden);
    }

    int device, runtime;
    hipDeviceProp_t props{};
    check(hipGetDevice(&device));
    check(hipGetDeviceProperties(&props, device));
    check(hipRuntimeGetVersion(&runtime));
    std::printf("decode_bench device=%s arch=%s hip_runtime=%d weights=%s "
                "T=1 input=%s packed_bytes=%zu experts=", props.name, props.gcnArchName,
                runtime, path ? path : "synthetic_seed_17", capture ? capture : "seed_31", blobs.size());
    for (int i = 0; i < routes; ++i) std::printf("%s%u", i ? "," : "", unsigned(selected[i]));
    std::puts("");
    Device<uint8_t> weights(blobs.size());
    weights.upload(blobs.data());
    Device<unsigned long long> addresses(padded);
    Device<int32_t> starts(padded + 1), count(1), destinations(padded), ids(padded);
    Device<float> input(2 * hidden), scratch(scratch_floats(L, padded)), output(padded * hidden);
    const int32_t active = routes;
    count.upload(&active);
    unsigned long long ptr[padded] = {};
    for (int i = 0; i < routes; ++i) ptr[i] = reinterpret_cast<uintptr_t>(weights.p + i * f.bytes);
    addresses.upload(ptr);
    auto configure = [&](bool moved) {
        const int offset = moved ? 1 : 0;
        int32_t start[padded + 1] = {}, dst[padded] = {}, tok[padded] = {};
        for (int i = 0; i < routes; ++i) {
            start[i] = i + offset;
            tok[i + offset] = offset;
            dst[i + offset] = moved ? routes - i : i;
        }
        start[routes] = routes + offset;
        starts.upload(start);
        destinations.upload(dst);
        ids.upload(tok);
        check(hipMemset(input.p, 0xff, input.n * sizeof(float)));
        check(hipMemcpy(input.p + offset * hidden, x.data(), hidden * sizeof(float), hipMemcpyHostToDevice));
    };
    auto launch = [&](int v, bool moved = false) {
        const int capacity = moved ? padded : routes;
        return trellis_h64::expert_grouped_variant(v, L, addresses.p, starts.p, count.p, destinations.p,
               ids.p, capacity, capacity, input.p, scratch.p, output.p, nullptr, moved ? 3 : routes);
    };
    bool supported[variants] = {};
    bool sound = true;
    for (int v = 0; v < variants; ++v) {
        configure(false);
        check(hipMemset(scratch.p, 0xff, scratch.n * sizeof(float)));
        check(hipMemset(output.p, 0xff, output.n * sizeof(float)));
        const auto status = launch(v);
        if (v == 3 && status == hipErrorNotSupported &&
            std::strncmp(props.gcnArchName, "gfx1200", 7) && std::strncmp(props.gcnArchName, "gfx1201", 7)) {
            std::puts("variant=3 SKIP unsupported WMMA");
            continue;
        }
        check(status);
        supported[v] = true;
        DecodeResult actual(routes);
        scratch.read(actual.mid.data(), actual.mid.size());
        output.read(actual.out.data(), actual.out.size());
        Diagnostics cpu_stats, gpu_stats;
        cpu_stats.inspect(v, "cpu", reference, actual);
        if (!v) original = actual;
        else gpu_stats.inspect(v, "old_gpu", original, actual);
        if (v <= 1) require(cpu_stats.within, "decode CPU parity");
        if (v == 1) require(gpu_stats.exact, "direct extraction changed FP32 bits");

        configure(true);
        DecodeResult moved(padded);
        std::fill(moved.mid.begin(), moved.mid.end(), sentinel);
        std::fill(moved.out.begin(), moved.out.end(), sentinel);
        check(hipMemset(scratch.p, 0xff, scratch.n * sizeof(float)));
        scratch.upload(moved.mid.data(), moved.mid.size());
        output.upload(moved.out.data());
        check(launch(v, true));
        scratch.read(moved.mid.data(), moved.mid.size());
        output.read(moved.out.data());
        const bool stable = invariant(actual, moved);
        std::printf("variant=%d name=%s route_padding_bitwise=%d strict_cpu=%d strict_old=%s\n",
                    v, variant_names[v], int(stable), int(cpu_stats.within),
                    !v ? "n/a" : (gpu_stats.within ? "1" : "0"));
        sound &= stable && cpu_stats.within && (!v || gpu_stats.within);
    }
    configure(false);
    for (int v = 1; v < variants; ++v)
        if (timed && supported[v]) decode_abba(v, launch);
    require(sound, "nonfinite, route-dependent or out-of-tolerance decode result");
    std::puts("decode check passed (experimental variants still require paired quality evaluation)");
    return 0;
}
