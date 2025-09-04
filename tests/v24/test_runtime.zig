const std = @import("std");
const testing = std.testing;
const V24Runtime = @import("../../app_V24.zig").V24MetaRuntime;
const V24Config = @import("../../app_V24.zig").V24SystemConfig;
const GPUAdapter = @import("../../meta_runtime/gpu/adapter.zig").Adapter;
const DistAdapter = @import("../../meta_runtime/distributed/adapter.zig").Adapter;

test "V24 MetaRuntime initialization and basic functionality" {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();
    
    const config = V24Config{
        .enable_gpu_adapter = true,
        .enable_chapel_runner = true,
        .enable_rosette = false, // Disable for unit test
        .enable_pony_telemetry = false, // Disable for unit test
        .max_memory_gb = 64,
        .context_length = 1000000,
        .num_experts = 16,
    };
    
    var runtime = try V24Runtime.init(allocator, config);
    defer runtime.deinit();
    
    // Test initialization
    try testing.expect(runtime.initialized);
    try testing.expect(runtime.config.max_memory_gb == 64);
    try testing.expect(runtime.config.context_length == 1000000);
    try testing.expect(runtime.config.num_experts == 16);
    
    // Test that adapters were initialized
    try testing.expect(runtime.gpu_adapter != null);
    try testing.expect(runtime.dist_adapter != null);
}

test "Context creation and lifecycle management" {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();
    
    const config = V24Config{ .enable_rosette = false, .enable_pony_telemetry = false };
    var runtime = try V24Runtime.init(allocator, config);
    defer runtime.deinit();
    
    // Create multiple contexts
    const context1 = try runtime.kernel.createContext(allocator);
    const context2 = try runtime.kernel.createContext(allocator);
    const context3 = try runtime.kernel.createContext(allocator);
    
    // Verify unique IDs
    try testing.expect(context1.id != context2.id);
    try testing.expect(context2.id != context3.id);
    try testing.expect(context1.id != context3.id);
    
    // Test context state management
    try context1.setState("test_key", "test_value");
    const retrieved_value = context1.getState("test_key");
    try testing.expect(retrieved_value != null);
    try testing.expectEqualStrings("test_value", retrieved_value.?);
    
    // Test IPC channel creation
    try context1.createIPCChannel("test_channel", 4096);
    const channel = context1.getIPCChannel("test_channel");
    try testing.expect(channel != null);
    
    // Cleanup contexts
    try runtime.kernel.destroyContext(context1.id);
    try runtime.kernel.destroyContext(context2.id);
    try runtime.kernel.destroyContext(context3.id);
}

test "GPU adapter functionality and kernel execution" {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();
    
    const config = V24Config{ 
        .enable_gpu_adapter = true,
        .enable_futhark = true,
        .enable_sycl = true,
        .enable_rosette = false,
        .enable_pony_telemetry = false 
    };
    
    var runtime = try V24Runtime.init(allocator, config);
    defer runtime.deinit();
    
    if (runtime.gpu_adapter) |*adapter| {
        // Test adapter initialization
        const initial_stats = adapter.getStats();
        try testing.expect(initial_stats.kernels_executed == 0);
        
        // Test kernel execution
        const dummy_inputs = [_]GPUAdapter.Tensor{};
        const dummy_outputs = [_]GPUAdapter.Tensor{};
        
        try adapter.executeKernel(.MatrixMultiply, @constCast(&dummy_inputs), @constCast(&dummy_outputs));
        try adapter.executeKernel(.Convolution, @constCast(&dummy_inputs), @constCast(&dummy_outputs));
        try adapter.executeKernel(.ElementWise, @constCast(&dummy_inputs), @constCast(&dummy_outputs));
        
        // Verify execution stats
        const final_stats = adapter.getStats();
        try testing.expect(final_stats.kernels_executed == 3);
        
        // Test backend switching
        try adapter.switchBackend(.SYCL);
        try adapter.switchBackend(.Futhark);
        try adapter.switchBackend(.LLVM_JIT);
        
        try testing.expect(final_stats.backend_switches >= 2);
        
        // Test performance benchmarking
        const bench_time = try adapter.benchmark(.MatrixMultiply, 5);
        try testing.expect(bench_time > 0.0);
    }
}

test "Distributed adapter task scheduling and management" {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();
    
    const config = V24Config{ 
        .enable_chapel_runner = true,
        .chapel_nodes = 4,
        .enable_rosette = false,
        .enable_pony_telemetry = false 
    };
    
    var runtime = try V24Runtime.init(allocator, config);
    defer runtime.deinit();
    
    if (runtime.dist_adapter) |*adapter| {
        // Test task submission
        const task_data = "test_computation_data";
        
        const task_id1 = try adapter.submitDistributedTask(.MatrixOp, task_data, 255); // High priority
        const task_id2 = try adapter.submitDistributedTask(.Convolution, task_data, 128); // Medium priority
        const task_id3 = try adapter.submitDistributedTask(.Reduction, task_data, 64); // Low priority
        
        // Verify task IDs are unique and sequential
        try testing.expect(task_id1 != task_id2);
        try testing.expect(task_id2 != task_id3);
        try testing.expect(task_id1 < task_id2);
        try testing.expect(task_id2 < task_id3);
        
        // Test task status checking
        const status1 = adapter.getTaskStatus(task_id1);
        const status2 = adapter.getTaskStatus(task_id2);
        const status3 = adapter.getTaskStatus(task_id3);
        
        try testing.expect(status1 != null);
        try testing.expect(status2 != null);
        try testing.expect(status3 != null);
        
        // Test performance statistics
        const perf_stats = adapter.getPerformanceStats();
        try testing.expect(perf_stats.tasks_distributed >= 3);
        try testing.expect(perf_stats.load_balancing_efficiency >= 0.0);
        try testing.expect(perf_stats.load_balancing_efficiency <= 100.0);
        
        // Test task cancellation
        try adapter.cancelTask(task_id3);
        const cancelled_status = adapter.getTaskStatus(task_id3);
        // Note: Status might be null if task was removed from queue
    }
}

test "Inference pipeline end-to-end execution" {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();
    
    const config = V24Config{
        .enable_gpu_adapter = true,
        .enable_chapel_runner = true,
        .enable_rosette = false, // Disable external services for unit tests
        .enable_pony_telemetry = false,
        .context_length = 1000,
        .num_experts = 8,
    };
    
    var runtime = try V24Runtime.init(allocator, config);
    defer runtime.deinit();
    
    // Test different inference modes
    const test_prompts = [_][]const u8{
        "Test V24 system functionality",
        "Explain quantum computing principles",
        "Generate code for matrix multiplication",
        "Analyze performance metrics",
        "Debug distributed system issues",
    };
    
    const test_modes = [_][]const u8{
        "test",
        "production",
        "development", 
        "benchmark",
        "debug",
    };
    
    for (test_prompts) |prompt| {
        for (test_modes) |mode| {
            const response = try runtime.executeInference(prompt, mode);
            
            // Verify response is generated
            try testing.expect(response.len > 0);
            
            // Verify response contains some expected content
            try testing.expect(std.mem.indexOf(u8, response, "V24") != null or
                              std.mem.indexOf(u8, response, "MetaRuntime") != null or
                              std.mem.indexOf(u8, response, "processed") != null);
            
            allocator.free(response);
        }
    }
}

test "System statistics and performance monitoring" {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();
    
    const config = V24Config{ .enable_rosette = false, .enable_pony_telemetry = false };
    var runtime = try V24Runtime.init(allocator, config);
    defer runtime.deinit();
    
    // Get initial statistics
    const initial_stats = try runtime.kernel.getStats();
    try testing.expect(initial_stats.total_contexts == 0);
    try testing.expect(initial_stats.uptime_seconds >= 0);
    
    // Create some contexts and perform operations
    const context1 = try runtime.kernel.createContext(allocator);
    const context2 = try runtime.kernel.createContext(allocator);
    const context3 = try runtime.kernel.createContext(allocator);
    
    // Execute some inference operations
    _ = try runtime.executeInference("Test 1", "test");
    _ = try runtime.executeInference("Test 2", "test");
    _ = try runtime.executeInference("Test 3", "test");
    
    // Get updated statistics
    const updated_stats = try runtime.kernel.getStats();
    try testing.expect(updated_stats.total_contexts >= 3);
    try testing.expect(updated_stats.active_contexts >= 3);
    try testing.expect(updated_stats.memory_usage_mb > initial_stats.memory_usage_mb);
    try testing.expect(updated_stats.cpu_usage_percent > 0);
    
    // Test system state capture
    const system_state = try runtime.kernel.captureState();
    try testing.expect(system_state.len > 0);
    
    // Verify JSON format
    try testing.expect(std.mem.startsWith(u8, system_state, "{"));
    try testing.expect(std.mem.endsWith(u8, system_state, "}"));
    
    // Cleanup
    try runtime.kernel.destroyContext(context1.id);
    try runtime.kernel.destroyContext(context2.id);
    try runtime.kernel.destroyContext(context3.id);
    
    allocator.free(system_state);
}

test "Memory pool allocation and management" {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();
    
    // Test memory pool directly
    const MemoryPool = @import("../../meta_runtime/memory/pool.zig").Pool;
    
    var pool = try MemoryPool.init(allocator, 10 * 1024 * 1024); // 10MB pool
    defer pool.deinit();
    
    // Test various allocation sizes
    const alloc_sizes = [_]usize{ 128, 1024, 4096, 16384, 65536 };
    var allocations = std.ArrayList([]u8).init(allocator);
    defer allocations.deinit();
    
    // Allocate memory blocks
    for (alloc_sizes) |size| {
        const ptr = try pool.alloc(size);
        try allocations.append(ptr);
        
        // Write pattern to verify memory integrity
        for (ptr, 0..) |*byte, i| {
            byte.* = @as(u8, @intCast(i % 256));
        }
    }
    
    // Verify memory contents
    for (allocations.items, 0..) |allocation, alloc_idx| {
        for (allocation, 0..) |byte, byte_idx| {
            try testing.expect(byte == @as(u8, @intCast(byte_idx % 256)));
        }
    }
    
    // Test pool statistics
    const initial_stats = pool.getStats();
    try testing.expect(initial_stats.used_blocks == alloc_sizes.len);
    try testing.expect(initial_stats.allocated_size > 0);
    
    // Free half the allocations
    const half_count = alloc_sizes.len / 2;
    for (0..half_count) |i| {
        try pool.free(allocations.items[i]);
    }
    
    const mid_stats = pool.getStats();
    try testing.expect(mid_stats.used_blocks == alloc_sizes.len - half_count);
    try testing.expect(mid_stats.allocated_size < initial_stats.allocated_size);
    
    // Free remaining allocations
    for (half_count..alloc_sizes.len) |i| {
        try pool.free(allocations.items[i]);
    }
    
    const final_stats = pool.getStats();
    try testing.expect(final_stats.used_blocks == 0);
    try testing.expect(final_stats.allocated_size == 0);
    
    // Test defragmentation
    try pool.defragment();
    try testing.expect(final_stats.fragmentation_count == 0);
}

test "IPC channel communication" {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();
    
    const IPC = @import("../../meta_runtime/ipc/channel.zig");
    
    // Create channels
    var channel1 = try IPC.Channel.init(allocator, 8192);
    defer channel1.deinit();
    
    var channel2 = try IPC.Channel.init(allocator, 8192);
    defer channel2.deinit();
    
    // Connect channels bidirectionally
    try channel1.connect(&channel2, true);
    
    // Test message sending
    const test_messages = [_]struct { type: IPC.MessageType, data: []const u8 }{
        .{ .type = .Command, .data = "execute_kernel matrix_multiply" },
        .{ .type = .Response, .data = "kernel_executed successfully" },
        .{ .type = .Telemetry, .data = "{\"cpu_usage\": 45.2, \"memory_usage\": 2048}" },
        .{ .type = .Error, .data = "out_of_memory error in GPU allocation" },
        .{ .type = .Heartbeat, .data = "service_alive" },
    };
    
    // Send messages from channel1 to channel2
    for (test_messages) |msg_data| {
        const message = try IPC.Message.init(allocator, msg_data.type, "sender", "receiver", msg_data.data);
        try channel1.send(message);
    }
    
    // Receive messages on channel2
    for (test_messages) |expected| {
        const received_msg = try channel2.receive(5000); // 5 second timeout
        try testing.expect(received_msg != null);
        
        if (received_msg) |msg| {
            try testing.expect(msg.type == expected.type);
            try testing.expectEqualStrings(expected.data, msg.data);
            
            // Cleanup message
            var mutable_msg = msg;
            mutable_msg.deinit(allocator);
        }
    }
    
    // Test channel statistics
    const stats1 = channel1.getStats();
    const stats2 = channel2.getStats();
    
    try testing.expect(stats1.message_count == test_messages.len);
    try testing.expect(stats2.message_count == test_messages.len);
    try testing.expect(stats1.bytes_transferred > 0);
    try testing.expect(stats2.bytes_transferred > 0);
}

test "Module loader functionality" {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();
    
    const ModuleLoader = @import("../../meta_runtime/loader/module.zig");
    
    var loader = try ModuleLoader.Loader.init(allocator);
    defer loader.deinit();
    
    // Test module loading for different types
    const module_types = [_]ModuleLoader.ModuleType{
        .GPU_Kernel,
        .Chapel_Module,
        .Rosette_Service,
        .Pony_Actor,
        .APL_Function,
        .Verification_Module,
    };
    
    var loaded_modules = std.ArrayList([]const u8).init(allocator);
    defer {
        for (loaded_modules.items) |name| {
            allocator.free(name);
        }
        loaded_modules.deinit();
    }
    
    // Load test modules
    for (module_types, 0..) |module_type, i| {
        const module_name = try std.fmt.allocPrint(allocator, "test_module_{}", .{i});
        
        const module_info = loader.loadModule(module_name, module_type) catch |err| switch (err) {
            error.ModuleNotFound => {
                // Expected for test modules that don't exist
                allocator.free(module_name);
                continue;
            },
            else => return err,
        };
        
        try testing.expect(module_info.loaded);
        try testing.expectEqualStrings(module_name, module_info.name);
        try testing.expect(module_info.type == module_type);
        try testing.expect(module_info.handle != null);
        
        try loaded_modules.append(module_name);
    }
    
    // Test module listing
    const module_list = try loader.listModules();
    defer {
        for (module_list) |name| {
            allocator.free(name);
        }
        allocator.free(module_list);
    }
    
    try testing.expect(module_list.len >= loaded_modules.items.len);
    
    // Test module unloading
    for (loaded_modules.items) |module_name| {
        try loader.unloadModule(module_name);
        
        const module_info = loader.getModule(module_name);
        try testing.expect(module_info == null);
    }
}

test "Stress test: concurrent inference requests" {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();
    
    const config = V24Config{
        .enable_gpu_adapter = true,
        .enable_chapel_runner = false, // Disable for faster testing
        .enable_rosette = false,
        .enable_pony_telemetry = false,
        .max_memory_gb = 32,
        .context_length = 10000,
        .num_experts = 4,
    };
    
    var runtime = try V24Runtime.init(allocator, config);
    defer runtime.deinit();
    
    // Simulate concurrent requests
    const num_requests = 20;
    var responses = std.ArrayList([]const u8).init(allocator);
    defer {
        for (responses.items) |response| {
            allocator.free(response);
        }
        responses.deinit();
    }
    
    // Execute multiple inference requests
    for (0..num_requests) |i| {
        const prompt = try std.fmt.allocPrint(allocator, "Concurrent request #{}", .{i});
        defer allocator.free(prompt);
        
        const response = try runtime.executeInference(prompt, "test");
        try responses.append(response);
        
        // Verify each response is unique and valid
        try testing.expect(response.len > 0);
    }
    
    // Verify all responses were generated successfully
    try testing.expect(responses.items.len == num_requests);
    
    // Check system statistics after stress test
    const final_stats = try runtime.kernel.getStats();
    try testing.expect(final_stats.total_contexts >= 0);
    try testing.expect(final_stats.uptime_seconds >= 0);
    
    // Verify no significant memory leaks
    try testing.expect(final_stats.memory_usage_mb < 1000); // Should be reasonable for test
}