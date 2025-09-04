const std = @import("std");
const print = std.debug.print;

pub const ModuleType = enum {
    GPU_Kernel,
    Chapel_Module,
    Rosette_Service,
    Pony_Actor,
    APL_Function,
    Verification_Module,
    Native_Library,
    Python_Bridge,
};

pub const ModuleInfo = struct {
    name: []const u8,
    path: []const u8,
    type: ModuleType,
    version: []const u8,
    dependencies: [][]const u8,
    exports: [][]const u8,
    loaded: bool,
    handle: ?*anyopaque,
    load_time: i64,
    size_bytes: usize,
};

pub const Loader = struct {
    allocator: std.mem.Allocator,
    modules: std.HashMap([]const u8, ModuleInfo, std.hash_map.StringContext, 80),
    search_paths: std.ArrayList([]const u8),
    loaded_libraries: std.HashMap([]const u8, std.DynLib, std.hash_map.StringContext, 80),
    mutex: std.Thread.Mutex,

    const Self = @This();

    pub fn init(allocator: std.mem.Allocator) !Self {
        var loader = Self{
            .allocator = allocator,
            .modules = std.HashMap([]const u8, ModuleInfo, std.hash_map.StringContext, 80).init(allocator),
            .search_paths = std.ArrayList([]const u8).init(allocator),
            .loaded_libraries = std.HashMap([]const u8, std.DynLib, std.hash_map.StringContext, 80).init(allocator),
            .mutex = std.Thread.Mutex{},
        };

        // Add default search paths
        try loader.addSearchPath("meta_runtime/gpu/");
        try loader.addSearchPath("chapel/");
        try loader.addSearchPath("rosette_service/");
        try loader.addSearchPath("concurrency/pony/");
        try loader.addSearchPath("scientific/apl/");
        try loader.addSearchPath("verification/");
        try loader.addSearchPath("pfr/lib/");
        try loader.addSearchPath("./");

        return loader;
    }

    pub fn deinit(self: *Self) void {
        self.mutex.lock();
        defer self.mutex.unlock();

        var module_iter = self.modules.iterator();
        while (module_iter.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
            self.allocator.free(entry.value_ptr.name);
            self.allocator.free(entry.value_ptr.path);
            self.allocator.free(entry.value_ptr.version);
            for (entry.value_ptr.dependencies) |dep| {
                self.allocator.free(dep);
            }
            self.allocator.free(entry.value_ptr.dependencies);
            for (entry.value_ptr.exports) |exp| {
                self.allocator.free(exp);
            }
            self.allocator.free(entry.value_ptr.exports);
        }
        self.modules.deinit();

        var lib_iter = self.loaded_libraries.iterator();
        while (lib_iter.next()) |entry| {
            entry.value_ptr.close();
            self.allocator.free(entry.key_ptr.*);
        }
        self.loaded_libraries.deinit();

        for (self.search_paths.items) |path| {
            self.allocator.free(path);
        }
        self.search_paths.deinit();
    }

    pub fn addSearchPath(self: *Self, path: []const u8) !void {
        self.mutex.lock();
        defer self.mutex.unlock();

        const owned_path = try self.allocator.dupe(u8, path);
        try self.search_paths.append(owned_path);
    }

    pub fn loadModule(self: *Self, name: []const u8, module_type: ModuleType) !*ModuleInfo {
        self.mutex.lock();
        defer self.mutex.unlock();

        if (self.modules.getPtr(name)) |existing| {
            if (existing.loaded) {
                return existing;
            }
        }

        const module_path = try self.findModule(name, module_type);
        defer self.allocator.free(module_path);

        var module_info = ModuleInfo{
            .name = try self.allocator.dupe(u8, name),
            .path = try self.allocator.dupe(u8, module_path),
            .type = module_type,
            .version = try self.allocator.dupe(u8, "1.0.0"),
            .dependencies = try self.allocator.alloc([]const u8, 0),
            .exports = try self.allocator.alloc([]const u8, 0),
            .loaded = false,
            .handle = null,
            .load_time = std.time.timestamp(),
            .size_bytes = 0,
        };

        switch (module_type) {
            .Native_Library => {
                try self.loadNativeLibrary(&module_info);
            },
            .GPU_Kernel => {
                try self.loadGPUKernel(&module_info);
            },
            .Chapel_Module => {
                try self.loadChapelModule(&module_info);
            },
            .Rosette_Service => {
                try self.loadRosetteService(&module_info);
            },
            .Pony_Actor => {
                try self.loadPonyActor(&module_info);
            },
            .APL_Function => {
                try self.loadAPLFunction(&module_info);
            },
            .Verification_Module => {
                try self.loadVerificationModule(&module_info);
            },
            .Python_Bridge => {
                try self.loadPythonBridge(&module_info);
            },
        }

        module_info.loaded = true;
        const owned_name = try self.allocator.dupe(u8, name);
        try self.modules.put(owned_name, module_info);

        print("📦 Loaded module: {s} ({s})\n", .{ name, @tagName(module_type) });
        return self.modules.getPtr(name).?;
    }

    pub fn unloadModule(self: *Self, name: []const u8) !void {
        self.mutex.lock();
        defer self.mutex.unlock();

        if (self.modules.getPtr(name)) |module| {
            if (module.handle) |handle| {
                switch (module.type) {
                    .Native_Library => {
                        if (self.loaded_libraries.getPtr(name)) |lib| {
                            lib.close();
                            _ = self.loaded_libraries.remove(name);
                        }
                    },
                    else => {
                        // Other module types may need specific cleanup
                    }
                }
            }

            self.allocator.free(module.name);
            self.allocator.free(module.path);
            self.allocator.free(module.version);
            for (module.dependencies) |dep| {
                self.allocator.free(dep);
            }
            self.allocator.free(module.dependencies);
            for (module.exports) |exp| {
                self.allocator.free(exp);
            }
            self.allocator.free(module.exports);

            _ = self.modules.remove(name);
            print("📤 Unloaded module: {s}\n", .{name});
        }
    }

    pub fn getModule(self: *Self, name: []const u8) ?*ModuleInfo {
        self.mutex.lock();
        defer self.mutex.unlock();

        return self.modules.getPtr(name);
    }

    pub fn listModules(self: *Self) ![][]const u8 {
        self.mutex.lock();
        defer self.mutex.unlock();

        var module_names = try self.allocator.alloc([]const u8, self.modules.count());
        var i: usize = 0;

        var iter = self.modules.iterator();
        while (iter.next()) |entry| {
            module_names[i] = try self.allocator.dupe(u8, entry.key_ptr.*);
            i += 1;
        }

        return module_names;
    }

    fn findModule(self: *Self, name: []const u8, module_type: ModuleType) ![]const u8 {
        const extensions = switch (module_type) {
            .Native_Library => &[_][]const u8{ ".so", ".dylib", ".dll" },
            .GPU_Kernel => &[_][]const u8{ ".fut", ".cl", ".cu" },
            .Chapel_Module => &[_][]const u8{ ".chpl" },
            .Rosette_Service => &[_][]const u8{ ".rkt", ".scm" },
            .Pony_Actor => &[_][]const u8{ ".pony" },
            .APL_Function => &[_][]const u8{ ".apl", ".bqn" },
            .Verification_Module => &[_][]const u8{ ".v", ".lean", ".agda", ".idr" },
            .Python_Bridge => &[_][]const u8{ ".py" },
        };

        for (self.search_paths.items) |search_path| {
            for (extensions) |ext| {
                const full_path = try std.fmt.allocPrint(self.allocator, "{s}{s}{s}", .{ search_path, name, ext });
                defer self.allocator.free(full_path);

                if (std.fs.cwd().access(full_path, .{})) |_| {
                    return try self.allocator.dupe(u8, full_path);
                } else |_| {}
            }
        }

        return error.ModuleNotFound;
    }

    fn loadNativeLibrary(self: *Self, module: *ModuleInfo) !void {
        const lib = std.DynLib.open(module.path) catch |err| {
            print("❌ Failed to load native library {s}: {}\n", .{ module.path, err });
            return err;
        };

        module.handle = @ptrCast(&lib);
        const owned_name = try self.allocator.dupe(u8, module.name);
        try self.loaded_libraries.put(owned_name, lib);

        // Get file size
        const file = std.fs.cwd().openFile(module.path, .{}) catch return;
        defer file.close();
        const stat = file.stat() catch return;
        module.size_bytes = stat.size;
    }

    fn loadGPUKernel(self: *Self, module: *ModuleInfo) !void {
        // Simulate GPU kernel loading
        print("🔥 Loading GPU kernel: {s}\n", .{module.name});
        module.handle = @ptrFromInt(0xDEADBEEF);
        module.size_bytes = 4096;
    }

    fn loadChapelModule(self: *Self, module: *ModuleInfo) !void {
        // Simulate Chapel module loading
        print("🌐 Loading Chapel module: {s}\n", .{module.name});
        module.handle = @ptrFromInt(0xCAFEBABE);
        module.size_bytes = 8192;
    }

    fn loadRosetteService(self: *Self, module: *ModuleInfo) !void {
        // Simulate Rosette service loading
        print("🧠 Loading Rosette service: {s}\n", .{module.name});
        module.handle = @ptrFromInt(0xBEEFCAFE);
        module.size_bytes = 16384;
    }

    fn loadPonyActor(self: *Self, module: *ModuleInfo) !void {
        // Simulate Pony actor loading
        print("🐎 Loading Pony actor: {s}\n", .{module.name});
        module.handle = @ptrFromInt(0xFEEDFACE);
        module.size_bytes = 2048;
    }

    fn loadAPLFunction(self: *Self, module: *ModuleInfo) !void {
        // Simulate APL function loading
        print("🔢 Loading APL function: {s}\n", .{module.name});
        module.handle = @ptrFromInt(0xABCDEF00);
        module.size_bytes = 1024;
    }

    fn loadVerificationModule(self: *Self, module: *ModuleInfo) !void {
        // Simulate verification module loading
        print("✅ Loading verification module: {s}\n", .{module.name});
        module.handle = @ptrFromInt(0x12345678);
        module.size_bytes = 32768;
    }

    fn loadPythonBridge(self: *Self, module: *ModuleInfo) !void {
        // Simulate Python bridge loading
        print("🐍 Loading Python bridge: {s}\n", .{module.name});
        module.handle = @ptrFromInt(0x87654321);
        module.size_bytes = 65536;
    }
};