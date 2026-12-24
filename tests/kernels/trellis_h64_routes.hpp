// Replay 256-token windows with frozen top-eight expert IDs. Output is
// unweighted FP32 in [window, token, rank, hidden] order for external scoring.
int run_routes(const char* pack, const char* capture, const char* routes, const char* dump) {
    constexpr int experts = 256, window = 256, top = 8, entries = window * top;
    const auto region = load_pack(pack, 1, experts);
    const auto& layout = cpu::expert_layout();
    const auto& f = layout.fmt.at(0);
    const auto L = gpu::native_expert_layout(f.gu_type, f.d_type, hidden, ff, 0.f, f.up_type);
    std::string err;
    Device<uint8_t> weights(region.bytes);
    std::vector<unsigned long long> ptr(experts);
    std::vector<uint8_t> blob(f.bytes);
    for (int i = 0; i < experts; ++i) {
        const auto offset = layout.blob_offset(0, i);
        if (!basalt::core::read_range_at(region, offset, blob.data(), f.bytes, err)) require(false, err.c_str());
        check(hipMemcpy(weights.p + offset, blob.data(), f.bytes, hipMemcpyHostToDevice));
        ptr[i] = reinterpret_cast<uintptr_t>(weights.p + offset);
    }
    Device<unsigned long long> addresses(experts);
    addresses.upload(ptr.data());
    Device<float> input(window * hidden), scratch(scratch_floats(L, entries)), output(entries * hidden);
    Device<int32_t> starts(experts + 1), count(1), destinations(entries), ids(entries);
    count.upload(&experts);
    std::vector<float> x(input.n), y(output.n);
    std::vector<int32_t> index(entries), dst(entries), tok(entries);
    auto* a = std::fopen(capture, "rb");
    auto* b = std::fopen(routes, "rb");
    require(a && b, "missing capture or router IDs");
    auto* out = std::fopen(dump, "wbx");
    require(out, "expected new output path");
    int n = 0;
    for (;;) {
        const size_t size = std::fread(x.data(), 1, x.size()*sizeof(float), a);
        if (!size) break;
        require(size == x.size()*sizeof(float), "partial input window");
        for (float v : x) require(std::isfinite(v), "nonfinite capture");
        require(std::fread(index.data(), sizeof(int32_t), entries, b) == entries, "missing routes");
        std::vector<int32_t> offsets(experts+1);
        for (int e = 0; e < entries; ++e) {
            require(index[e] >= 0 && index[e] < experts, "out-of-range expert");
            for (int t = e-e%top; t < e; ++t) require(index[t] != index[e], "duplicate expert");
            ++offsets[index[e]+1];
        }
        for (int i = 0; i < experts; ++i) offsets[i+1] += offsets[i];
        starts.upload(offsets.data());
        for (int e = 0; e < entries; ++e) {
            int j = offsets[index[e]]++;
            tok[j] = e/top;
            dst[j] = e;
        }
        ids.upload(tok.data());
        destinations.upload(dst.data());
        input.upload(x.data());
        check(hipMemset(output.p, 0xff, y.size()*sizeof(float)));
        check(hipMemset(scratch.p, 0xff, scratch.n*sizeof(float)));
        gpu::native_expert_grouped(L, addresses.p, starts.p, count.p, destinations.p, ids.p,
                                   experts, entries, input.p, scratch.p, output.p, nullptr, experts);
        check(hipGetLastError());
        output.read(y.data());
        for (float v : y) require(std::isfinite(v), "nonfinite or missing route output");
        require(std::fwrite(y.data(), sizeof(float), y.size(), out) == y.size(), "incomplete output");
        ++n;
    }
    require(n && !std::ferror(a) && std::fgetc(b) == EOF && !std::ferror(b), "invalid capture length");
    require(!std::fclose(a) && !std::fclose(b) && !std::fclose(out), "file close failed");
    std::printf("windows=%d tokens=%d routed_outputs=%d\n", n, n*window, n*entries);
    return 0;
}
