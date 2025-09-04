const std = @import("std");
const print = std.debug.print;

pub const ConfigManager = struct {
    allocator: std.mem.Allocator,
    config_cache: std.HashMap([]const u8, []const u8, std.hash_map.StringContext, 80),
    config_watchers: std.ArrayList(ConfigWatcher),
    mutex: std.Thread.Mutex,

    const ConfigWatcher = struct {
        file_path: []const u8,
        last_modified: i64,
        callback: *const fn ([]const u8) void,
    };

    const Self = @This();

    pub fn init(allocator: std.mem.Allocator) !Self {
        return Self{
            .allocator = allocator,
            .config_cache = std.HashMap([]const u8, []const u8, std.hash_map.StringContext, 80).init(allocator),
            .config_watchers = std.ArrayList(ConfigWatcher).init(allocator),
            .mutex = std.Thread.Mutex{},
        };
    }

    pub fn deinit(self: *Self) void {
        self.mutex.lock();
        defer self.mutex.unlock();

        var cache_iter = self.config_cache.iterator();
        while (cache_iter.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
            self.allocator.free(entry.value_ptr.*);
        }
        self.config_cache.deinit();

        for (self.config_watchers.items) |watcher| {
            self.allocator.free(watcher.file_path);
        }
        self.config_watchers.deinit();
    }

    pub fn loadConfig(self: *Self, file_path: []const u8) !@import("../../app_V24.zig").V24SystemConfig {
        const config_content = try self.loadConfigFile(file_path);
        defer self.allocator.free(config_content);

        var parser = std.json.Parser.init(self.allocator, false);
        defer parser.deinit();

        var tree = try parser.parse(config_content);
        defer tree.deinit();

        const root = tree.root;

        // Parse system configuration
        const system = root.Object.get("system") orelse return error.MissingSystemConfig;
        const features = system.Object.get("features") orelse return error.MissingFeatures;

        var config = @import("../../app_V24.zig").V24SystemConfig{};

        // Parse system-level settings
        if (system.Object.get("max_memory_gb")) |value| {
            config.max_memory_gb = @as(u32, @intCast(value.Integer));
        }
        if (system.Object.get("context_length")) |value| {
            config.context_length = @as(u32, @intCast(value.Integer));
        }
        if (system.Object.get("num_experts")) |value| {
            config.num_experts = @as(u32, @intCast(value.Integer));
        }
        if (system.Object.get("quantization_bits")) |value| {
            config.quantization_bits = @as(f32, @floatCast(value.Float));
        }
        if (system.Object.get("gpu_memory_gb")) |value| {
            config.gpu_memory_gb = @as(u32, @intCast(value.Integer));
        }
        if (system.Object.get("chapel_nodes")) |value| {
            config.chapel_nodes = @as(u32, @intCast(value.Integer));
        }
        if (system.Object.get("rosette_timeout_ms")) |value| {
            config.rosette_timeout_ms = @as(u32, @intCast(value.Integer));
        }
        if (system.Object.get("pony_actor_count")) |value| {
            config.pony_actor_count = @as(u32, @intCast(value.Integer));
        }
        if (system.Object.get("apl_precision_digits")) |value| {
            config.apl_precision_digits = @as(u32, @intCast(value.Integer));
        }
        if (system.Object.get("verification_depth")) |value| {
            config.verification_depth = @as(u32, @intCast(value.Integer));
        }

        // Parse feature flags
        if (features.Object.get("enable_gpu_adapter")) |value| {
            config.enable_gpu_adapter = value.Bool;
        }
        if (features.Object.get("enable_sycl")) |value| {
            config.enable_sycl = value.Bool;
        }
        if (features.Object.get("enable_rosette")) |value| {
            config.enable_rosette = value.Bool;
        }
        if (features.Object.get("enable_kcell")) |value| {
            config.enable_kcell = value.Bool;
        }
        if (features.Object.get("enable_chapel_runner")) |value| {
            config.enable_chapel_runner = value.Bool;
        }
        if (features.Object.get("enable_pony_telemetry")) |value| {
            config.enable_pony_telemetry = value.Bool;
        }
        if (features.Object.get("enable_futhark")) |value| {
            config.enable_futhark = value.Bool;
        }
        if (features.Object.get("enable_bqn_apl")) |value| {
            config.enable_bqn_apl = value.Bool;
        }
        if (features.Object.get("enable_verification")) |value| {
            config.enable_verification = value.Bool;
        }
        if (features.Object.get("enable_dataplane")) |value| {
            config.enable_dataplane = value.Bool;
        }
        if (features.Object.get("profiling_enabled")) |value| {
            config.profiling_enabled = value.Bool;
        }
        if (features.Object.get("debug_mode")) |value| {
            config.debug_mode = value.Bool;
        }
        if (features.Object.get("production_mode")) |value| {
            config.production_mode = value.Bool;
        }

        print("📋 Loaded V24 configuration from {s}\n", .{file_path});
        print("   Memory: {}GB, Context: {}M, Experts: {}\n", .{ 
            config.max_memory_gb, 
            config.context_length / 1000000, 
            config.num_experts 
        });

        return config;
    }

    fn loadConfigFile(self: *Self, file_path: []const u8) ![]const u8 {
        self.mutex.lock();
        defer self.mutex.unlock();

        // Check cache first
        if (self.config_cache.get(file_path)) |cached_content| {
            // Check if file has been modified
            const file = std.fs.cwd().openFile(file_path, .{}) catch |err| {
                print("❌ Failed to open config file {s}: {}\n", .{ file_path, err });
                return err;
            };
            defer file.close();

            const stat = file.stat() catch return error.StatFailed;
            const cache_key = try std.fmt.allocPrint(self.allocator, "{s}:{}", .{ file_path, stat.mtime });
            defer self.allocator.free(cache_key);

            if (self.config_cache.get(cache_key)) |_| {
                return try self.allocator.dupe(u8, cached_content);
            }
        }

        // Load from file
        const file = std.fs.cwd().openFile(file_path, .{}) catch |err| {
            print("❌ Failed to open config file {s}: {}\n", .{ file_path, err });
            return err;
        };
        defer file.close();

        const file_size = try file.getEndPos();
        if (file_size > 10 * 1024 * 1024) { // 10MB limit
            return error.ConfigFileTooLarge;
        }

        const content = try file.readToEndAlloc(self.allocator, file_size);
        errdefer self.allocator.free(content);

        // Cache the content
        const owned_path = try self.allocator.dupe(u8, file_path);
        const owned_content = try self.allocator.dupe(u8, content);
        
        try self.config_cache.put(owned_path, owned_content);

        return content;
    }

    pub fn watchConfig(self: *Self, file_path: []const u8, callback: *const fn ([]const u8) void) !void {
        self.mutex.lock();
        defer self.mutex.unlock();

        const owned_path = try self.allocator.dupe(u8, file_path);
        const watcher = ConfigWatcher{
            .file_path = owned_path,
            .last_modified = std.time.timestamp(),
            .callback = callback,
        };

        try self.config_watchers.append(watcher);
        print("👁️ Watching config file: {s}\n", .{file_path});
    }

    pub fn checkConfigChanges(self: *Self) !void {
        self.mutex.lock();
        defer self.mutex.unlock();

        for (self.config_watchers.items) |*watcher| {
            const file = std.fs.cwd().openFile(watcher.file_path, .{}) catch continue;
            defer file.close();

            const stat = file.stat() catch continue;
            if (stat.mtime > watcher.last_modified) {
                watcher.last_modified = stat.mtime;
                print("🔄 Config file changed: {s}\n", .{watcher.file_path});
                
                // Remove from cache to force reload
                if (self.config_cache.getPtr(watcher.file_path)) |cached| {
                    self.allocator.free(cached.*);
                    _ = self.config_cache.remove(watcher.file_path);
                }

                // Notify callback
                watcher.callback(watcher.file_path);
            }
        }
    }

    pub fn validateConfig(self: *Self, config: *const @import("../../app_V24.zig").V24SystemConfig) !void {
        _ = self;
        
        // Memory validation
        if (config.max_memory_gb == 0 or config.max_memory_gb > 2048) {
            return error.InvalidMemoryConfiguration;
        }

        // Context length validation
        if (config.context_length == 0 or config.context_length > 100000000) {
            return error.InvalidContextLength;
        }

        // Expert count validation
        if (config.num_experts == 0 or config.num_experts > 1024) {
            return error.InvalidExpertCount;
        }

        // Quantization validation
        if (config.quantization_bits < 1.0 or config.quantization_bits > 32.0) {
            return error.InvalidQuantizationBits;
        }

        // GPU memory validation
        if (config.gpu_memory_gb > 512) {
            return error.InvalidGPUMemory;
        }

        // Chapel nodes validation
        if (config.enable_chapel_runner and (config.chapel_nodes == 0 or config.chapel_nodes > 1000)) {
            return error.InvalidChapelNodes;
        }

        // Timeout validation
        if (config.rosette_timeout_ms > 300000) { // 5 minutes max
            return error.InvalidTimeout;
        }

        // Actor count validation
        if (config.enable_pony_telemetry and (config.pony_actor_count == 0 or config.pony_actor_count > 10000)) {
            return error.InvalidActorCount;
        }

        // Feature consistency validation
        if (config.enable_gpu_adapter and !config.enable_futhark and !config.enable_sycl) {
            print("⚠️ GPU adapter enabled but no GPU backend selected\n");
        }

        if (config.production_mode and config.debug_mode) {
            return error.ConflictingModes;
        }

        print("✅ Configuration validation passed\n");
    }

    pub fn getConfigSummary(self: *Self, config: *const @import("../../app_V24.zig").V24SystemConfig) ![]const u8 {
        const summary = try std.fmt.allocPrint(self.allocator,
            \\JAIDE V24 Configuration Summary:
            \\  System Memory: {}GB
            \\  Context Length: {}M tokens
            \\  Expert Count: {}
            \\  Quantization: {d:.1f} bits
            \\  GPU Memory: {}GB
            \\  Chapel Nodes: {}
            \\  Pony Actors: {}
            \\  
            \\  Features Enabled:
            \\    GPU Adapter: {}
            \\    SYCL Backend: {}
            \\    Futhark Kernels: {}
            \\    Chapel Distributed: {}
            \\    Rosette Symbolic: {}
            \\    Pony Telemetry: {}
            \\    APL/BQN Arrays: {}
            \\    Formal Verification: {}
            \\    
            \\  Runtime Mode: {}
            \\  Profiling: {}
            \\  Debug Mode: {}
            , .{
                config.max_memory_gb,
                config.context_length / 1000000,
                config.num_experts,
                config.quantization_bits,
                config.gpu_memory_gb,
                config.chapel_nodes,
                config.pony_actor_count,
                config.enable_gpu_adapter,
                config.enable_sycl,
                config.enable_futhark,
                config.enable_chapel_runner,
                config.enable_rosette,
                config.enable_pony_telemetry,
                config.enable_bqn_apl,
                config.enable_verification,
                if (config.production_mode) "Production" else "Development",
                config.profiling_enabled,
                config.debug_mode,
            });

        return summary;
    }

    pub fn saveConfig(self: *Self, config: *const @import("../../app_V24.zig").V24SystemConfig, file_path: []const u8) !void {
        _ = self;
        
        const file = try std.fs.cwd().createFile(file_path, .{});
        defer file.close();

        var json_buffer = std.ArrayList(u8).init(self.allocator);
        defer json_buffer.deinit();

        try std.json.stringify(.{
            .system = .{
                .version = "V24",
                .max_memory_gb = config.max_memory_gb,
                .context_length = config.context_length,
                .num_experts = config.num_experts,
                .quantization_bits = config.quantization_bits,
                .gpu_memory_gb = config.gpu_memory_gb,
                .chapel_nodes = config.chapel_nodes,
                .rosette_timeout_ms = config.rosette_timeout_ms,
                .pony_actor_count = config.pony_actor_count,
                .apl_precision_digits = config.apl_precision_digits,
                .verification_depth = config.verification_depth,
                .features = .{
                    .enable_gpu_adapter = config.enable_gpu_adapter,
                    .enable_sycl = config.enable_sycl,
                    .enable_rosette = config.enable_rosette,
                    .enable_kcell = config.enable_kcell,
                    .enable_chapel_runner = config.enable_chapel_runner,
                    .enable_pony_telemetry = config.enable_pony_telemetry,
                    .enable_futhark = config.enable_futhark,
                    .enable_bqn_apl = config.enable_bqn_apl,
                    .enable_verification = config.enable_verification,
                    .enable_dataplane = config.enable_dataplane,
                    .profiling_enabled = config.profiling_enabled,
                    .debug_mode = config.debug_mode,
                    .production_mode = config.production_mode,
                },
            },
        }, .{ .whitespace = .indent_2 }, json_buffer.writer());

        try file.writeAll(json_buffer.items);
        print("💾 Saved configuration to {s}\n", .{file_path});
    }

    pub fn mergeConfigs(self: *Self, base_config: @import("../../app_V24.zig").V24SystemConfig, override_config: @import("../../app_V24.zig").V24SystemConfig) @import("../../app_V24.zig").V24SystemConfig {
        _ = self;
        
        var merged = base_config;

        // Override system settings if they're non-default
        if (override_config.max_memory_gb != 512) merged.max_memory_gb = override_config.max_memory_gb;
        if (override_config.context_length != 10000000) merged.context_length = override_config.context_length;
        if (override_config.num_experts != 256) merged.num_experts = override_config.num_experts;
        if (override_config.quantization_bits != 1.0) merged.quantization_bits = override_config.quantization_bits;
        if (override_config.gpu_memory_gb != 80) merged.gpu_memory_gb = override_config.gpu_memory_gb;
        if (override_config.chapel_nodes != 16) merged.chapel_nodes = override_config.chapel_nodes;
        if (override_config.rosette_timeout_ms != 5000) merged.rosette_timeout_ms = override_config.rosette_timeout_ms;
        if (override_config.pony_actor_count != 64) merged.pony_actor_count = override_config.pony_actor_count;
        if (override_config.apl_precision_digits != 15) merged.apl_precision_digits = override_config.apl_precision_digits;
        if (override_config.verification_depth != 10) merged.verification_depth = override_config.verification_depth;

        // Override feature flags (these have explicit boolean values)
        merged.enable_gpu_adapter = override_config.enable_gpu_adapter;
        merged.enable_sycl = override_config.enable_sycl;
        merged.enable_rosette = override_config.enable_rosette;
        merged.enable_kcell = override_config.enable_kcell;
        merged.enable_chapel_runner = override_config.enable_chapel_runner;
        merged.enable_pony_telemetry = override_config.enable_pony_telemetry;
        merged.enable_futhark = override_config.enable_futhark;
        merged.enable_bqn_apl = override_config.enable_bqn_apl;
        merged.enable_verification = override_config.enable_verification;
        merged.enable_dataplane = override_config.enable_dataplane;
        merged.profiling_enabled = override_config.profiling_enabled;
        merged.debug_mode = override_config.debug_mode;
        merged.production_mode = override_config.production_mode;

        print("🔀 Merged configuration overrides\n");
        return merged;
    }
};