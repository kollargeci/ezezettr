const std = @import("std");
const print = std.debug.print;
const FutharkRunner = @import("futhark_runner.zig");
const SYCLBackend = @import("sycl_backend.zig");
const LLVMJIT = @import("llvm_jit.zig");

pub const GPUBackend = enum {
    Futhark,
    SYCL,
    CUDA,
    OpenCL,
    LLVM_JIT,
};

pub const KernelType = enum {
    MatrixMultiply,
    Convolution,
    ElementWise,
    Reduction,
    Scan,
    Sort,
    FFT,
    Custom,
};

pub const Tensor = struct {
    data: []f32,
    shape: []usize,
    strides: []usize,
    dtype: enum { f32, f64, i32, i64, u8, u16 },
    device: enum { CPU, GPU },
    allocator: std.mem.Allocator,

    const Self = @This();

    pub fn init(allocator: std.mem.Allocator, shape: []const usize, dtype: @TypeOf(@as(Self, undefined).dtype)) !Self {
        const total_elements = blk: {
            var total: usize = 1;
            for (shape) |dim| total *= dim;
            break :blk total;
        };

        const data = try allocator.alloc(f32, total_elements);
        @memset(data, 0.0);

        const owned_shape = try allocator.dupe(usize, shape);
        const strides = try allocator.alloc(usize, shape.len);
        
        var stride: usize = 1;
        var i = shape.len;
        while (i > 0) {
            i -= 1;
            strides[i] = stride;
            stride *= shape[i];
        }

        return Self{
            .data = data,
            .shape = owned_shape,
            .strides = strides,
            .dtype = dtype,
            .device = .CPU,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *Self) void {
        self.allocator.free(self.data);
        self.allocator.free(self.shape);
        self.allocator.free(self.strides);
    }

    pub fn toGPU(self: *Self) !void {
        // Simulate GPU transfer
        self.device = .GPU;
        print("📤 Transferred tensor to GPU: {}x{} elements\n", .{ self.shape[0], if (self.shape.len > 1) self.shape[1] else 1 });
    }

    pub fn toCPU(self: *Self) !void {
        // Simulate CPU transfer
        self.device = .CPU;
        print("📥 Transferred tensor to CPU: {}x{} elements\n", .{ self.shape[0], if (self.shape.len > 1) self.shape[1] else 1 });
    }
};

pub const Adapter = struct {
    allocator: std.mem.Allocator,
    config: anytype,
    futhark_runner: FutharkRunner.Runner,
    sycl_backend: SYCLBackend.Backend,
    llvm_jit: LLVMJIT.Engine,
    active_backend: GPUBackend,
    kernel_cache: std.HashMap([]const u8, []const u8, std.hash_map.StringContext, 80),
    kernel_queue: std.ArrayList(KernelTask),
    performance_stats: PerformanceStats,
    mutex: std.Thread.Mutex,

    const KernelTask = struct {
        id: u64,
        kernel_type: KernelType,
        input_tensors: []Tensor,
        output_tensors: []Tensor,
        kernel_code: []const u8,
        backend: GPUBackend,
        priority: u8,
        submitted_time: i64,
    };

    const PerformanceStats = struct {
        kernels_executed: u64,
        total_compute_time_ms: f64,
        memory_transfers_mb: f64,
        cache_hits: u64,
        cache_misses: u64,
        backend_switches: u64,
    };

    const Self = @This();

    pub fn init(allocator: std.mem.Allocator, config: anytype) !Self {
        return Self{
            .allocator = allocator,
            .config = config,
            .futhark_runner = try FutharkRunner.Runner.init(allocator),
            .sycl_backend = try SYCLBackend.Backend.init(allocator),
            .llvm_jit = try LLVMJIT.Engine.init(allocator),
            .active_backend = if (config.enable_futhark) .Futhark else .SYCL,
            .kernel_cache = std.HashMap([]const u8, []const u8, std.hash_map.StringContext, 80).init(allocator),
            .kernel_queue = std.ArrayList(KernelTask).init(allocator),
            .performance_stats = PerformanceStats{
                .kernels_executed = 0,
                .total_compute_time_ms = 0.0,
                .memory_transfers_mb = 0.0,
                .cache_hits = 0,
                .cache_misses = 0,
                .backend_switches = 0,
            },
            .mutex = std.Thread.Mutex{},
        };
    }

    pub fn deinit(self: *Self) void {
        self.mutex.lock();
        defer self.mutex.unlock();

        self.futhark_runner.deinit();
        self.sycl_backend.deinit();
        self.llvm_jit.deinit();

        var cache_iter = self.kernel_cache.iterator();
        while (cache_iter.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
            self.allocator.free(entry.value_ptr.*);
        }
        self.kernel_cache.deinit();

        for (self.kernel_queue.items) |task| {
            self.allocator.free(task.kernel_code);
            for (task.input_tensors) |*tensor| {
                tensor.deinit();
            }
            for (task.output_tensors) |*tensor| {
                tensor.deinit();
            }
            self.allocator.free(task.input_tensors);
            self.allocator.free(task.output_tensors);
        }
        self.kernel_queue.deinit();

        print("✅ GPU Adapter deinitialized\n");
    }

    pub fn preprocessInput(self: *Self, context: anytype, input: []const u8) !void {
        _ = context;
        
        self.mutex.lock();
        defer self.mutex.unlock();

        // Create input tensor from text
        const input_shape = [_]usize{ 1, input.len };
        var input_tensor = try Tensor.init(self.allocator, &input_shape, .f32);
        defer input_tensor.deinit();

        // Convert text to numerical representation
        for (input, 0..) |char, i| {
            input_tensor.data[i] = @as(f32, @floatFromInt(char)) / 255.0;
        }

        try input_tensor.toGPU();
        
        print("🔥 GPU preprocessing: {} characters -> tensor[{}x{}]\n", .{ input.len, input_shape[0], input_shape[1] });
    }

    pub fn executeKernel(self: *Self, kernel_type: KernelType, inputs: []Tensor, outputs: []Tensor) !void {
        self.mutex.lock();
        defer self.mutex.unlock();

        const start_time = std.time.milliTimestamp();
        
        switch (self.active_backend) {
            .Futhark => {
                try self.futhark_runner.execute(kernel_type, inputs, outputs);
            },
            .SYCL => {
                try self.sycl_backend.execute(kernel_type, inputs, outputs);
            },
            .LLVM_JIT => {
                try self.llvm_jit.execute(kernel_type, inputs, outputs);
            },
            else => {
                print("⚠️ Backend not implemented: {}\n", .{self.active_backend});
                return error.BackendNotImplemented;
            },
        }

        const compute_time = @as(f64, @floatFromInt(std.time.milliTimestamp() - start_time));
        self.performance_stats.kernels_executed += 1;
        self.performance_stats.total_compute_time_ms += compute_time;

        print("⚡ Executed {} kernel in {d:.2}ms\n", .{ @tagName(kernel_type), compute_time });
    }

    pub fn processKernelQueue(self: *Self) !void {
        self.mutex.lock();
        defer self.mutex.unlock();

        if (self.kernel_queue.items.len == 0) return;

        // Sort by priority
        std.mem.sort(KernelTask, self.kernel_queue.items, {}, struct {
            fn lessThan(_: void, a: KernelTask, b: KernelTask) bool {
                return a.priority > b.priority; // Higher priority first
            }
        }.lessThan);

        const batch_size = @min(self.kernel_queue.items.len, 8);
        for (self.kernel_queue.items[0..batch_size]) |task| {
            try self.executeKernel(task.kernel_type, task.input_tensors, task.output_tensors);
        }

        // Remove processed tasks
        for (0..batch_size) |_| {
            const task = self.kernel_queue.orderedRemove(0);
            self.allocator.free(task.kernel_code);
            for (task.input_tensors) |*tensor| {
                tensor.deinit();
            }
            for (task.output_tensors) |*tensor| {
                tensor.deinit();
            }
            self.allocator.free(task.input_tensors);
            self.allocator.free(task.output_tensors);
        }
    }

    pub fn submitKernel(self: *Self, kernel_type: KernelType, inputs: []Tensor, outputs: []Tensor, priority: u8) !u64 {
        self.mutex.lock();
        defer self.mutex.unlock();

        const task_id = self.performance_stats.kernels_executed + self.kernel_queue.items.len + 1;

        const task = KernelTask{
            .id = task_id,
            .kernel_type = kernel_type,
            .input_tensors = try self.allocator.dupe(Tensor, inputs),
            .output_tensors = try self.allocator.dupe(Tensor, outputs),
            .kernel_code = try self.allocator.dupe(u8, "generated_kernel_code"),
            .backend = self.active_backend,
            .priority = priority,
            .submitted_time = std.time.timestamp(),
        };

        try self.kernel_queue.append(task);
        print("📋 Queued {} kernel (ID: {}, Priority: {})\n", .{ @tagName(kernel_type), task_id, priority });
        
        return task_id;
    }

    pub fn switchBackend(self: *Self, backend: GPUBackend) !void {
        self.mutex.lock();
        defer self.mutex.unlock();

        if (self.active_backend != backend) {
            self.active_backend = backend;
            self.performance_stats.backend_switches += 1;
            print("🔄 Switched to {} backend\n", .{@tagName(backend)});
        }
    }

    pub fn optimizeKernel(self: *Self, kernel_type: KernelType) ![]const u8 {
        const kernel_key = @tagName(kernel_type);
        
        if (self.kernel_cache.get(kernel_key)) |cached| {
            self.performance_stats.cache_hits += 1;
            return cached;
        }

        self.performance_stats.cache_misses += 1;

        const optimized_code = switch (kernel_type) {
            .MatrixMultiply => "optimized_matmul_kernel",
            .Convolution => "optimized_conv_kernel", 
            .ElementWise => "optimized_elementwise_kernel",
            .Reduction => "optimized_reduction_kernel",
            .Scan => "optimized_scan_kernel",
            .Sort => "optimized_sort_kernel",
            .FFT => "optimized_fft_kernel",
            .Custom => "optimized_custom_kernel",
        };

        const owned_key = try self.allocator.dupe(u8, kernel_key);
        const owned_code = try self.allocator.dupe(u8, optimized_code);
        try self.kernel_cache.put(owned_key, owned_code);

        return owned_code;
    }

    pub fn getStats(self: *Self) PerformanceStats {
        self.mutex.lock();
        defer self.mutex.unlock();
        
        return self.performance_stats;
    }

    pub fn benchmark(self: *Self, kernel_type: KernelType, iterations: u32) !f64 {
        const shape = [_]usize{ 1024, 1024 };
        var input_tensor = try Tensor.init(self.allocator, &shape, .f32);
        defer input_tensor.deinit();
        
        var output_tensor = try Tensor.init(self.allocator, &shape, .f32);  
        defer output_tensor.deinit();

        const inputs = [_]Tensor{input_tensor};
        const outputs = [_]Tensor{output_tensor};

        const start_time = std.time.milliTimestamp();
        
        for (0..iterations) |_| {
            try self.executeKernel(kernel_type, @constCast(&inputs), @constCast(&outputs));
        }
        
        const total_time = @as(f64, @floatFromInt(std.time.milliTimestamp() - start_time));
        const avg_time = total_time / @as(f64, @floatFromInt(iterations));
        
        print("🏃 Benchmark {} x{}: {d:.2}ms average\n", .{ @tagName(kernel_type), iterations, avg_time });
        return avg_time;
    }
};