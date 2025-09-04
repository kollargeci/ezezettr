const std = @import("std");
const print = std.debug.print;

pub const MessageType = enum {
    Command,
    Response,
    Error,
    Telemetry,
    Heartbeat,
    Shutdown,
};

pub const Message = struct {
    type: MessageType,
    source: []const u8,
    destination: []const u8,
    data: []const u8,
    timestamp: i64,
    priority: u8,
    flags: u32,

    pub fn init(allocator: std.mem.Allocator, msg_type: MessageType, source: []const u8, dest: []const u8, data: []const u8) !Message {
        return Message{
            .type = msg_type,
            .source = try allocator.dupe(u8, source),
            .destination = try allocator.dupe(u8, dest),
            .data = try allocator.dupe(u8, data),
            .timestamp = std.time.timestamp(),
            .priority = 128,
            .flags = 0,
        };
    }

    pub fn deinit(self: *Message, allocator: std.mem.Allocator) void {
        allocator.free(self.source);
        allocator.free(self.destination);
        allocator.free(self.data);
    }
};

pub const Channel = struct {
    allocator: std.mem.Allocator,
    buffer: std.ArrayList(u8),
    messages: std.ArrayList(Message),
    readers: std.ArrayList(*Channel),
    writers: std.ArrayList(*Channel),
    mutex: std.Thread.Mutex,
    condition: std.Thread.Condition,
    closed: bool,
    max_buffer_size: usize,
    message_count: u64,
    bytes_transferred: u64,

    const Self = @This();

    pub fn init(allocator: std.mem.Allocator, buffer_size: usize) !Self {
        return Self{
            .allocator = allocator,
            .buffer = try std.ArrayList(u8).initCapacity(allocator, buffer_size),
            .messages = std.ArrayList(Message).init(allocator),
            .readers = std.ArrayList(*Channel).init(allocator),
            .writers = std.ArrayList(*Channel).init(allocator),
            .mutex = std.Thread.Mutex{},
            .condition = std.Thread.Condition{},
            .closed = false,
            .max_buffer_size = buffer_size,
            .message_count = 0,
            .bytes_transferred = 0,
        };
    }

    pub fn deinit(self: *Self) void {
        self.mutex.lock();
        defer self.mutex.unlock();

        self.closed = true;
        self.condition.broadcast();

        for (self.messages.items) |*message| {
            message.deinit(self.allocator);
        }
        self.messages.deinit();
        self.buffer.deinit();
        self.readers.deinit();
        self.writers.deinit();
    }

    pub fn send(self: *Self, message: Message) !void {
        self.mutex.lock();
        defer self.mutex.unlock();

        if (self.closed) return error.ChannelClosed;
        if (self.messages.items.len >= 10000) return error.ChannelFull;

        try self.messages.append(message);
        self.message_count += 1;
        self.bytes_transferred += message.data.len;
        self.condition.signal();
    }

    pub fn receive(self: *Self, timeout_ms: u64) !?Message {
        self.mutex.lock();
        defer self.mutex.unlock();

        const start_time = std.time.milliTimestamp();
        
        while (self.messages.items.len == 0 and !self.closed) {
            if (timeout_ms > 0) {
                const elapsed = @as(u64, @intCast(std.time.milliTimestamp() - start_time));
                if (elapsed >= timeout_ms) return null;
            }
            
            self.condition.wait(&self.mutex);
        }

        if (self.closed and self.messages.items.len == 0) return null;
        
        return self.messages.orderedRemove(0);
    }

    pub fn broadcast(self: *Self, message: Message) !void {
        self.mutex.lock();
        defer self.mutex.unlock();

        for (self.readers.items) |reader| {
            const msg_copy = try Message.init(
                self.allocator,
                message.type,
                message.source,
                message.destination,
                message.data
            );
            try reader.messages.append(msg_copy);
            reader.condition.signal();
        }
    }

    pub fn connect(self: *Self, other: *Channel, bidirectional: bool) !void {
        self.mutex.lock();
        defer self.mutex.unlock();

        try self.writers.append(other);
        try other.readers.append(self);

        if (bidirectional) {
            try other.writers.append(self);
            try self.readers.append(other);
        }
    }

    pub fn getStats(self: *Self) struct { message_count: u64, bytes_transferred: u64, queue_length: usize } {
        self.mutex.lock();
        defer self.mutex.unlock();

        return .{
            .message_count = self.message_count,
            .bytes_transferred = self.bytes_transferred,
            .queue_length = self.messages.items.len,
        };
    }

    pub fn flush(self: *Self) !void {
        self.mutex.lock();
        defer self.mutex.unlock();

        while (self.messages.items.len > 0) {
            std.time.sleep(1000000); // 1ms
        }
    }

    pub fn close(self: *Self) void {
        self.mutex.lock();
        defer self.mutex.unlock();

        self.closed = true;
        self.condition.broadcast();
    }
};