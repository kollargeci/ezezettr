const std = @import("std");
const print = std.debug.print;
const ChapelRunner = @import("chapel_runner.zig");
const LoadBalancer = @import("load_balancer.zig");
const MessageRouter = @import("message_router.zig");

pub const DistributionStrategy = enum {
    RoundRobin,
    LoadBased,
    LocalityAware,
    WorkStealing,
    Adaptive,
};

pub const ComputeNode = struct {
    id: u32,
    hostname: []const u8,
    port: u16,
    cpu_cores: u32,
    memory_gb: u32,
    gpu_count: u32,
    current_load: f64,
    last_heartbeat: i64,
    status: enum { Active, Idle, Busy, Offline, Error },
    task_queue_size: usize,
    completed_tasks: u64,
    total_compute_time_ms: u64,
};

pub const DistributedTask = struct {
    id: u64,
    type: enum { MatrixOp, Convolution, Reduction, Custom },
    priority: u8,
    data_size_mb: f64,
    estimated_runtime_ms: u64,
    dependencies: []u64,
    assigned_node: ?u32,
    status: enum { Pending, Running, Completed, Failed },
    created_time: i64,
    started_time: i64,
    completed_time: i64,
    result_data: ?[]const u8,
};

pub const Adapter = struct {
    allocator: std.mem.Allocator,
    config: anytype,
    chapel_runner: ChapelRunner.Runner,
    load_balancer: LoadBalancer.Balancer,
    message_router: MessageRouter.Router,
    compute_nodes: std.HashMap(u32, ComputeNode, std.hash_map.AutoContext, 80),
    active_tasks: std.HashMap(u64, DistributedTask, std.hash_map.AutoContext, 80),
    task_queue: std.ArrayList(DistributedTask),
    distribution_strategy: DistributionStrategy,
    next_task_id: u64,
    total_nodes: u32,
    performance_stats: PerformanceStats,
    mutex: std.Thread.Mutex,

    const PerformanceStats = struct {
        tasks_distributed: u64,
        tasks_completed: u64,
        tasks_failed: u64,
        total_compute_time_ms: u64,
        total_communication_time_ms: u64,
        data_transferred_gb: f64,
        load_balancing_efficiency: f64,
        network_utilization: f64,
        fault_recovery_count: u64,
    };

    const Self = @This();

    pub fn init(allocator: std.mem.Allocator, config: anytype) !Self {
        var adapter = Self{
            .allocator = allocator,
            .config = config,
            .chapel_runner = try ChapelRunner.Runner.init(allocator, config),
            .load_balancer = try LoadBalancer.Balancer.init(allocator),
            .message_router = try MessageRouter.Router.init(allocator),
            .compute_nodes = std.HashMap(u32, ComputeNode, std.hash_map.AutoContext, 80).init(allocator),
            .active_tasks = std.HashMap(u64, DistributedTask, std.hash_map.AutoContext, 80).init(allocator),
            .task_queue = std.ArrayList(DistributedTask).init(allocator),
            .distribution_strategy = .Adaptive,
            .next_task_id = 1,
            .total_nodes = 0,
            .performance_stats = PerformanceStats{
                .tasks_distributed = 0,
                .tasks_completed = 0,
                .tasks_failed = 0,
                .total_compute_time_ms = 0,
                .total_communication_time_ms = 0,
                .data_transferred_gb = 0.0,
                .load_balancing_efficiency = 100.0,
                .network_utilization = 0.0,
                .fault_recovery_count = 0,
            },
            .mutex = std.Thread.Mutex{},
        };

        try adapter.discoverComputeNodes();
        try adapter.initializeDistributedSystem();

        print("🌐 Distributed Adapter initialized with {} nodes\n", .{adapter.total_nodes});
        return adapter;
    }

    pub fn deinit(self: *Self) void {
        self.mutex.lock();
        defer self.mutex.unlock();

        // Cleanup compute nodes
        var node_iter = self.compute_nodes.iterator();
        while (node_iter.next()) |entry| {
            self.allocator.free(entry.value_ptr.hostname);
        }
        self.compute_nodes.deinit();

        // Cleanup active tasks
        var task_iter = self.active_tasks.iterator();
        while (task_iter.next()) |entry| {
            if (entry.value_ptr.result_data) |data| {
                self.allocator.free(data);
            }
        }
        self.active_tasks.deinit();

        // Cleanup task queue
        for (self.task_queue.items) |task| {
            if (task.result_data) |data| {
                self.allocator.free(data);
            }
        }
        self.task_queue.deinit();

        self.chapel_runner.deinit();
        self.load_balancer.deinit();
        self.message_router.deinit();

        print("✅ Distributed Adapter deinitialized\n");
    }

    pub fn distributeComputation(self: *Self, context: anytype, input: []const u8, mode: []const u8) !void {
        _ = context;
        
        self.mutex.lock();
        defer self.mutex.unlock();

        const task = DistributedTask{
            .id = self.next_task_id,
            .type = .Custom,
            .priority = 128,
            .data_size_mb = @as(f64, @floatFromInt(input.len)) / (1024.0 * 1024.0),
            .estimated_runtime_ms = @as(u64, @intCast(input.len)) / 1000, // Rough estimate
            .dependencies = &[_]u64{},
            .assigned_node = null,
            .status = .Pending,
            .created_time = std.time.timestamp(),
            .started_time = 0,
            .completed_time = 0,
            .result_data = null,
        };

        self.next_task_id += 1;

        // Add to task queue
        try self.task_queue.append(task);

        // Schedule task distribution
        try self.scheduleTask(task.id, mode);

        print("📋 Distributed computation task {} ({}MB) in {} mode\n", .{ task.id, task.data_size_mb, mode });
    }

    pub fn processChapelMessages(self: *Self) !void {
        try self.chapel_runner.processMessages();
        try self.updateNodeStatuses();
        try self.rebalanceLoad();
    }

    pub fn scheduleTask(self: *Self, task_id: u64, mode: []const u8) !void {
        const task_index = blk: {
            for (self.task_queue.items, 0..) |task, i| {
                if (task.id == task_id) {
                    break :blk i;
                }
            }
            return error.TaskNotFound;
        };

        var task = &self.task_queue.items[task_index];

        // Select compute node based on strategy
        const selected_node = try self.selectComputeNode(task, mode);
        task.assigned_node = selected_node;

        // Start execution on Chapel
        try self.chapel_runner.executeTask(task.*);

        // Move to active tasks
        try self.active_tasks.put(task_id, task.*);
        _ = self.task_queue.orderedRemove(task_index);

        task.status = .Running;
        task.started_time = std.time.timestamp();

        self.performance_stats.tasks_distributed += 1;

        print("🎯 Scheduled task {} on node {}\n", .{ task_id, selected_node });
    }

    pub fn submitDistributedTask(self: *Self, task_type: DistributedTask.type, data: []const u8, priority: u8) !u64 {
        self.mutex.lock();
        defer self.mutex.unlock();

        const task = DistributedTask{
            .id = self.next_task_id,
            .type = task_type,
            .priority = priority,
            .data_size_mb = @as(f64, @floatFromInt(data.len)) / (1024.0 * 1024.0),
            .estimated_runtime_ms = self.estimateRuntime(task_type, data.len),
            .dependencies = &[_]u64{},
            .assigned_node = null,
            .status = .Pending,
            .created_time = std.time.timestamp(),
            .started_time = 0,
            .completed_time = 0,
            .result_data = try self.allocator.dupe(u8, data),
        };

        const task_id = self.next_task_id;
        self.next_task_id += 1;

        try self.task_queue.append(task);

        print("📝 Submitted {} task {} (Priority: {}, Size: {d:.2}MB)\n", .{ 
            @tagName(task_type), task_id, priority, task.data_size_mb 
        });

        return task_id;
    }

    pub fn getTaskStatus(self: *Self, task_id: u64) ?DistributedTask.status {
        self.mutex.lock();
        defer self.mutex.unlock();

        if (self.active_tasks.get(task_id)) |task| {
            return task.status;
        }

        for (self.task_queue.items) |task| {
            if (task.id == task_id) {
                return task.status;
            }
        }

        return null;
    }

    pub fn getTaskResult(self: *Self, task_id: u64) ?[]const u8 {
        self.mutex.lock();
        defer self.mutex.unlock();

        if (self.active_tasks.get(task_id)) |task| {
            if (task.status == .Completed and task.result_data != null) {
                return task.result_data.?;
            }
        }

        return null;
    }

    pub fn cancelTask(self: *Self, task_id: u64) !void {
        self.mutex.lock();
        defer self.mutex.unlock();

        // Try to find and remove from queue
        for (self.task_queue.items, 0..) |task, i| {
            if (task.id == task_id) {
                if (task.result_data) |data| {
                    self.allocator.free(data);
                }
                _ = self.task_queue.orderedRemove(i);
                print("❌ Cancelled queued task {}\n", .{task_id});
                return;
            }
        }

        // Try to cancel active task
        if (self.active_tasks.getPtr(task_id)) |task| {
            try self.chapel_runner.cancelTask(task_id);
            task.status = .Failed;
            print("❌ Cancelled active task {}\n", .{task_id});
        }
    }

    pub fn getPerformanceStats(self: *Self) PerformanceStats {
        self.mutex.lock();
        defer self.mutex.unlock();

        // Update efficiency metrics
        if (self.performance_stats.tasks_distributed > 0) {
            const success_rate = @as(f64, @floatFromInt(self.performance_stats.tasks_completed)) / 
                                 @as(f64, @floatFromInt(self.performance_stats.tasks_distributed));
            self.performance_stats.load_balancing_efficiency = success_rate * 100.0;
        }

        // Calculate network utilization
        const total_data = self.performance_stats.data_transferred_gb;
        const network_capacity_gb = @as(f64, @floatFromInt(self.total_nodes)) * 10.0; // 10GB/s per node
        self.performance_stats.network_utilization = (total_data / network_capacity_gb) * 100.0;

        return self.performance_stats;
    }

    fn discoverComputeNodes(self: *Self) !void {
        // Simulate node discovery
        const node_configs = [_]struct { hostname: []const u8, cores: u32, memory: u32, gpus: u32 }{
            .{ .hostname = "compute-node-01", .cores = 64, .memory = 256, .gpus = 4 },
            .{ .hostname = "compute-node-02", .cores = 64, .memory = 256, .gpus = 4 },
            .{ .hostname = "compute-node-03", .cores = 48, .memory = 128, .gpus = 2 },
            .{ .hostname = "compute-node-04", .cores = 48, .memory = 128, .gpus = 2 },
            .{ .hostname = "compute-node-05", .cores = 32, .memory = 64, .gpus = 1 },
            .{ .hostname = "compute-node-06", .cores = 32, .memory = 64, .gpus = 1 },
            .{ .hostname = "compute-node-07", .cores = 96, .memory = 512, .gpus = 8 },
            .{ .hostname = "compute-node-08", .cores = 96, .memory = 512, .gpus = 8 },
        };

        for (node_configs, 0..) |node_config, i| {
            const node = ComputeNode{
                .id = @as(u32, @intCast(i)),
                .hostname = try self.allocator.dupe(u8, node_config.hostname),
                .port = 9000 + @as(u16, @intCast(i)),
                .cpu_cores = node_config.cores,
                .memory_gb = node_config.memory,
                .gpu_count = node_config.gpus,
                .current_load = 0.0,
                .last_heartbeat = std.time.timestamp(),
                .status = .Active,
                .task_queue_size = 0,
                .completed_tasks = 0,
                .total_compute_time_ms = 0,
            };

            try self.compute_nodes.put(node.id, node);
        }

        self.total_nodes = @as(u32, @intCast(node_configs.len));
        print("🔍 Discovered {} compute nodes\n", .{self.total_nodes});
    }

    fn initializeDistributedSystem(self: *Self) !void {
        // Initialize Chapel runtime
        try self.chapel_runner.initialize(self.total_nodes);

        // Setup load balancer
        try self.load_balancer.configure(self.compute_nodes);

        // Initialize message routing
        try self.message_router.setupRoutes(self.compute_nodes);

        print("🚀 Distributed system initialized\n");
    }

    fn selectComputeNode(self: *Self, task: *const DistributedTask, mode: []const u8) !u32 {
        _ = mode;
        
        switch (self.distribution_strategy) {
            .RoundRobin => {
                return self.performance_stats.tasks_distributed % self.total_nodes;
            },
            .LoadBased => {
                return try self.load_balancer.selectLeastLoadedNode();
            },
            .LocalityAware => {
                return try self.selectLocalNode(task);
            },
            .WorkStealing => {
                return try self.selectNodeForWorkStealing();
            },
            .Adaptive => {
                return try self.adaptiveNodeSelection(task);
            },
        }
    }

    fn selectLocalNode(self: *Self, task: *const DistributedTask) !u32 {
        _ = task;
        // Simplified locality-aware selection
        return 0; // Return first node for now
    }

    fn selectNodeForWorkStealing(self: *Self) !u32 {
        // Find node with smallest queue
        var min_queue_size: usize = std.math.maxInt(usize);
        var selected_node: u32 = 0;

        var iter = self.compute_nodes.iterator();
        while (iter.next()) |entry| {
            const node = entry.value_ptr;
            if (node.status == .Active and node.task_queue_size < min_queue_size) {
                min_queue_size = node.task_queue_size;
                selected_node = node.id;
            }
        }

        return selected_node;
    }

    fn adaptiveNodeSelection(self: *Self, task: *const DistributedTask) !u32 {
        // Score-based selection considering multiple factors
        var best_score: f64 = -1.0;
        var selected_node: u32 = 0;

        var iter = self.compute_nodes.iterator();
        while (iter.next()) |entry| {
            const node = entry.value_ptr;
            if (node.status != .Active) continue;

            var score: f64 = 0.0;

            // Load factor (lower is better)
            score += (100.0 - node.current_load) * 0.4;

            // Memory availability
            const memory_utilization = @as(f64, @floatFromInt(node.task_queue_size)) / 100.0;
            score += (100.0 - memory_utilization) * 0.3;

            // GPU availability for GPU tasks
            if (task.type == .MatrixOp or task.type == .Convolution) {
                score += @as(f64, @floatFromInt(node.gpu_count)) * 10.0;
            }

            // Recent performance
            if (node.completed_tasks > 0) {
                const avg_time = @as(f64, @floatFromInt(node.total_compute_time_ms)) / 
                               @as(f64, @floatFromInt(node.completed_tasks));
                score += (10000.0 - avg_time) / 100.0; // Reward faster nodes
            }

            if (score > best_score) {
                best_score = score;
                selected_node = node.id;
            }
        }

        return selected_node;
    }

    fn updateNodeStatuses(self: *Self) !void {
        const current_time = std.time.timestamp();

        var iter = self.compute_nodes.iterator();
        while (iter.next()) |entry| {
            const node = entry.value_ptr;

            // Check for heartbeat timeout
            if (current_time - node.last_heartbeat > 30) { // 30 seconds
                if (node.status == .Active) {
                    node.status = .Offline;
                    print("⚠️ Node {} went offline\n", .{node.id});
                }
            }

            // Update load based on queue size
            node.current_load = @min(100.0, @as(f64, @floatFromInt(node.task_queue_size)) * 10.0);
        }
    }

    fn rebalanceLoad(self: *Self) !void {
        // Simple load rebalancing
        const total_tasks = self.task_queue.items.len;
        if (total_tasks == 0) return;

        const avg_load = @as(f64, @floatFromInt(total_tasks)) / @as(f64, @floatFromInt(self.total_nodes));

        var iter = self.compute_nodes.iterator();
        while (iter.next()) |entry| {
            const node = entry.value_ptr;
            const load_diff = @as(f64, @floatFromInt(node.task_queue_size)) - avg_load;

            if (load_diff > 2.0) { // Node is overloaded
                // Try to migrate some tasks
                try self.migrateTasks(node.id, @as(usize, @intFromFloat(load_diff / 2.0)));
            }
        }
    }

    fn migrateTasks(self: *Self, from_node: u32, task_count: usize) !void {
        _ = from_node;
        _ = task_count;
        // Simplified task migration - would need more complex implementation
        print("🔄 Task migration initiated\n");
    }

    fn estimateRuntime(self: *Self, task_type: DistributedTask.type, data_size: usize) u64 {
        _ = self;
        
        const base_time: u64 = switch (task_type) {
            .MatrixOp => 1000,      // 1 second base
            .Convolution => 2000,   // 2 seconds base  
            .Reduction => 500,      // 0.5 seconds base
            .Custom => 1500,        // 1.5 seconds base
        };

        // Scale by data size (rough estimate)
        const size_factor = @as(u64, @intCast(data_size)) / (1024 * 1024); // MB
        return base_time + (size_factor * 100); // +100ms per MB
    }
};