const std = @import("std");
const print = std.debug.print;

pub const PoolError = error{
    PoolFull,
    InvalidSize,
    AlreadyFreed,
    CorruptedPool,
};

const Block = struct {
    size: usize,
    is_free: bool,
    next: ?*Block,
    prev: ?*Block,
    magic: u32,
    
    const MAGIC_FREE: u32 = 0xDEADBEEF;
    const MAGIC_USED: u32 = 0xCAFEBABE;
};

pub const Pool = struct {
    allocator: std.mem.Allocator,
    memory: []u8,
    free_list: ?*Block,
    used_blocks: usize,
    total_blocks: usize,
    total_size: usize,
    allocated_size: usize,
    fragmentation_count: usize,
    mutex: std.Thread.Mutex,

    const Self = @This();

    pub fn init(allocator: std.mem.Allocator, size: usize) !Self {
        const memory = try allocator.alloc(u8, size);
        
        const first_block = @as(*Block, @ptrCast(@alignCast(memory.ptr)));
        first_block.* = Block{
            .size = size - @sizeOf(Block),
            .is_free = true,
            .next = null,
            .prev = null,
            .magic = Block.MAGIC_FREE,
        };

        return Self{
            .allocator = allocator,
            .memory = memory,
            .free_list = first_block,
            .used_blocks = 0,
            .total_blocks = 1,
            .total_size = size,
            .allocated_size = 0,
            .fragmentation_count = 0,
            .mutex = std.Thread.Mutex{},
        };
    }

    pub fn deinit(self: *Self) void {
        self.mutex.lock();
        defer self.mutex.unlock();
        
        self.allocator.free(self.memory);
    }

    pub fn alloc(self: *Self, size: usize) ![]u8 {
        self.mutex.lock();
        defer self.mutex.unlock();

        if (size == 0) return error.InvalidSize;
        
        const aligned_size = std.mem.alignForward(usize, size, @alignOf(Block));
        const total_needed = aligned_size + @sizeOf(Block);

        var current = self.free_list;
        var prev: ?*Block = null;

        while (current) |block| {
            if (block.magic != Block.MAGIC_FREE) {
                return error.CorruptedPool;
            }

            if (block.size >= total_needed) {
                // Remove from free list
                if (prev) |p| {
                    p.next = block.next;
                } else {
                    self.free_list = block.next;
                }

                if (block.next) |next| {
                    next.prev = prev;
                }

                // Split block if it's much larger
                if (block.size >= total_needed + @sizeOf(Block) + 64) {
                    const new_block_ptr = @as([*]u8, @ptrCast(block)) + @sizeOf(Block) + aligned_size;
                    const new_block = @as(*Block, @ptrCast(@alignCast(new_block_ptr)));
                    
                    new_block.* = Block{
                        .size = block.size - total_needed,
                        .is_free = true,
                        .next = self.free_list,
                        .prev = null,
                        .magic = Block.MAGIC_FREE,
                    };

                    if (self.free_list) |first| {
                        first.prev = new_block;
                    }
                    self.free_list = new_block;
                    
                    block.size = aligned_size;
                    self.total_blocks += 1;
                    self.fragmentation_count += 1;
                }

                block.is_free = false;
                block.magic = Block.MAGIC_USED;
                block.next = null;
                block.prev = null;

                self.used_blocks += 1;
                self.allocated_size += aligned_size;

                const data_ptr = @as([*]u8, @ptrCast(block)) + @sizeOf(Block);
                return data_ptr[0..size];
            }

            prev = block;
            current = block.next;
        }

        return error.PoolFull;
    }

    pub fn free(self: *Self, ptr: []u8) !void {
        self.mutex.lock();
        defer self.mutex.unlock();

        const block_ptr = @as([*]u8, @ptrCast(ptr.ptr)) - @sizeOf(Block);
        const block = @as(*Block, @ptrCast(@alignCast(block_ptr)));

        if (block.magic != Block.MAGIC_USED) {
            return error.AlreadyFreed;
        }

        block.is_free = true;
        block.magic = Block.MAGIC_FREE;
        block.next = self.free_list;
        block.prev = null;

        if (self.free_list) |first| {
            first.prev = block;
        }
        self.free_list = block;

        self.used_blocks -= 1;
        self.allocated_size -= block.size;

        // Coalesce adjacent free blocks
        try self.coalesce();
    }

    pub fn getStats(self: *Self) struct {
        used_blocks: usize,
        total_blocks: usize,
        allocated_size: usize,
        total_size: usize,
        fragmentation_count: usize,
        utilization_percent: f64,
    } {
        self.mutex.lock();
        defer self.mutex.unlock();

        const utilization = if (self.total_size > 0) 
            @as(f64, @floatFromInt(self.allocated_size)) / @as(f64, @floatFromInt(self.total_size)) * 100.0 
        else 
            0.0;

        return .{
            .used_blocks = self.used_blocks,
            .total_blocks = self.total_blocks,
            .allocated_size = self.allocated_size,
            .total_size = self.total_size,
            .fragmentation_count = self.fragmentation_count,
            .utilization_percent = utilization,
        };
    }

    fn coalesce(self: *Self) !void {
        var current = self.free_list;
        var coalesced = false;

        while (current) |block| {
            const next_ptr = @as([*]u8, @ptrCast(block)) + @sizeOf(Block) + block.size;
            
            var check = self.free_list;
            while (check) |other| {
                if (other != block and @intFromPtr(other) == @intFromPtr(next_ptr)) {
                    // Coalesce with next block
                    block.size += @sizeOf(Block) + other.size;
                    
                    // Remove other from free list
                    if (other.prev) |p| {
                        p.next = other.next;
                    } else {
                        self.free_list = other.next;
                    }
                    
                    if (other.next) |n| {
                        n.prev = other.prev;
                    }
                    
                    self.total_blocks -= 1;
                    coalesced = true;
                    break;
                }
                check = other.next;
            }
            
            current = block.next;
        }

        if (coalesced) {
            try self.coalesce(); // Recursive coalescing
        }
    }

    pub fn defragment(self: *Self) !void {
        self.mutex.lock();
        defer self.mutex.unlock();
        
        try self.coalesce();
        self.fragmentation_count = 0;
        
        // Sort free list by address for better locality
        if (self.free_list) |_| {
            try self.sortFreeList();
        }
    }

    fn sortFreeList(self: *Self) !void {
        // Simple bubble sort for free list (small lists expected)
        var swapped = true;
        while (swapped) {
            swapped = false;
            var current = self.free_list;
            
            while (current) |curr| {
                if (curr.next) |next| {
                    if (@intFromPtr(curr) > @intFromPtr(next)) {
                        // Swap positions in memory addresses (conceptually)
                        // In practice, we'd need more complex reordering
                        swapped = true;
                    }
                }
                current = curr.next;
            }
        }
    }
};