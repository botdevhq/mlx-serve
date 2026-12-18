//! Typed Tekken v15 chat. Never interpret marker spellings inside ordinary text.
const std = @import("std");
const Tokenizer = @import("../../sdk/tokenizer/tokenizer.zig").Tokenizer;
const Message = @import("types.zig").Message;
const ToolCall = @import("types.zig").ToolCall;
const looseRepair = @import("tools/json_repair.zig").looseRepairToolCallJson;
const Split = @import("reasoning/think_tags.zig").ThinkSplit;
const Call = @import("tools/parse.zig").ParsedToolCall;
const Alloc = std.mem.Allocator;
const Value = std.json.Value;
const Bytes = std.ArrayList(u8);

pub fn active(tok: *const Tokenizer) bool {
    return tok.pretok_style == .tekken and tok.special_tokens.get("[MODEL_SETTINGS]") == 36 and
        tok.special_tokens.get("[THINK]") == 34 and tok.special_tokens.get("[TOOL_CALLS]") == 9;
}

/// The surfaces that still render through the generic template path refuse this model by name.
pub const CHAT_ONLY = "This Mistral 5 model is served on /v1/chat/completions (and Ollama /api/chat). /v1/messages and /v1/responses do not speak its chat format yet.";

/// Clients send OpenAI's words (none, minimal, low, medium, high, xhigh) and a model rule can
/// name any of them. v15 knows low, high and max, so a word picks the nearest and is never a 400.
/// `thinking_off` is an explicit `enable_thinking: false`: v15 has no off switch, low is closest.
pub fn effort(word: ?[]const u8, thinking_off: bool) []const u8 {
    const w = word orelse return if (thinking_off) "low" else "high";
    inline for (.{ "none", "minimal", "low" }) |x| if (std.mem.eql(u8, w, x)) return "low";
    inline for (.{ "max", "xhigh" }) |x| if (std.mem.eql(u8, w, x)) return "max";
    return "high";
}

/// `enable_thinking: false` at the top level or in `chat_template_kwargs`, where the host reads it.
pub fn thinkingOff(root: std.json.ObjectMap) bool {
    const v = root.get("enable_thinking") orelse blk: {
        const kw = root.get("chat_template_kwargs") orelse return false;
        if (kw != .object) return false;
        break :blk kw.object.get("enable_thinking") orelse return false;
    };
    return v == .bool and !v.bool;
}

// Python json.dumps(ensure_ascii=False) spacing, without touching strings.
fn spaced(a: Alloc, value: anytype) ![]const u8 {
    const raw = try std.json.Stringify.valueAlloc(a, value, .{});
    var out: Bytes = .empty;
    var quoted = false;
    var escape = false;
    for (raw) |c| {
        try out.append(a, c);
        if (escape) {
            escape = false;
        } else if (c == '\\') {
            escape = true;
        } else if (c == '"') {
            quoted = !quoted;
        } else if (!quoted and (c == ':' or c == ',')) try out.append(a, ' ');
    }
    return out.items;
}

const Prompt = struct {
    a: Alloc,
    tok: *const Tokenizer,
    ids: std.ArrayList(u32) = .empty,

    fn text(self: *Prompt, s: []const u8) !void {
        if (s.len != 0) try self.ids.appendSlice(self.a, try self.tok.encodeTekkenText(self.a, s));
    }
    fn pair(self: *Prompt, start: u32, s: []const u8) !void {
        try self.ids.append(self.a, start);
        try self.text(s);
        try self.ids.append(self.a, start + 1);
    }
};

fn toolsJson(a: Alloc, tools: Value) ![]const u8 {
    if (tools != .array) return error.InvalidTools;
    var out: Bytes = .empty;
    try out.append(a, '[');
    for (tools.array.items, 0..) |tool, i| {
        if (tool != .object) return error.InvalidTools;
        const f = tool.object.get("function") orelse return error.InvalidTools;
        if (f != .object) return error.InvalidTools;
        const name = f.object.get("name") orelse return error.InvalidTools;
        if (name != .string) return error.InvalidTools;
        const desc = f.object.get("description") orelse Value{ .string = "" };
        const params = f.object.get("parameters") orelse try std.json.parseFromSliceLeaky(Value, a, "{}", .{});
        if (i != 0) try out.appendSlice(a, ", ");
        try out.appendSlice(a, try spaced(a, .{ .type = "function", .function = .{
            .name = name,
            .description = desc,
            .parameters = params,
        } }));
    }
    try out.append(a, ']');
    return out.items;
}

// A replayed call renders what the client sent. Empty is `{}`, and text that is not JSON stays text.
fn historyArgs(a: Alloc, raw: []const u8) ![]const u8 {
    const text = std.mem.trim(u8, raw, " \t\r\n");
    if (text.len == 0) return "{}";
    const v = std.json.parseFromSliceLeaky(Value, a, text, .{}) catch return text;
    return spaced(a, v);
}

// True when the next turns are exactly these calls' results, whatever their order. Results carry
// no ID on the wire, so they are reordered only when every call names its own distinct one.
fn answered(calls: []const ToolCall, turns: []const Message) bool {
    for (calls, 0..) |call, n| {
        if (call.id.len == 0) return false;
        for (calls[0..n]) |prev| if (std.mem.eql(u8, prev.id, call.id)) return false;
        for (turns) |t| {
            if (std.mem.eql(u8, t.role, "tool") and std.mem.eql(u8, t.tool_call_id orelse "", call.id)) break;
        } else return false;
    }
    return true;
}

pub fn settings(a: Alloc, word: ?[]const u8, format: ?Value) ![]const u8 {
    const e = word orelse "high";
    if (!std.mem.eql(u8, e, "low") and !std.mem.eql(u8, e, "high") and !std.mem.eql(u8, e, "max"))
        return error.InvalidEffort;
    if (format) |rf| if (rf == .object) {
        const t = rf.object.get("type") orelse return error.InvalidFormat;
        if (t != .string) return error.InvalidFormat;
        if (std.mem.eql(u8, t.string, "json_object"))
            return try std.fmt.allocPrint(a, "{{\"json_schema\": {{\"anyOf\": [{{\"type\": \"object\"}}, {{\"type\": \"array\"}}]}}, \"reasoning_effort\": \"{s}\"}}", .{e});
        if (std.mem.eql(u8, t.string, "json_schema")) {
            const obj = rf.object.get("json_schema") orelse return error.InvalidFormat;
            if (obj != .object) return error.InvalidFormat;
            const schema = obj.object.get("schema") orelse return error.InvalidFormat;
            return spaced(a, .{ .json_schema = schema, .reasoning_effort = e });
        }
    };
    return spaced(a, .{ .reasoning_effort = e });
}

pub fn render(alloc: Alloc, tok: *const Tokenizer, messages: []const Message, tools: ?Value, word: ?[]const u8, format: ?Value, continuing: bool) ![]u32 {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var p = Prompt{ .a = a, .tok = tok };
    try p.ids.append(a, 1);
    var first = true;
    var i: usize = 0;
    while (i < messages.len) : (i += 1) {
        const msg = messages[i];
        if (std.mem.eql(u8, msg.role, "system") or std.mem.eql(u8, msg.role, "developer")) {
            try p.pair(17, msg.content);
        } else if (std.mem.eql(u8, msg.role, "user")) {
            if (first) {
                if (tools) |t| try p.pair(5, try toolsJson(a, t));
                try p.pair(36, try settings(a, word, format));
                first = false;
            }
            try p.pair(3, msg.content);
        } else if (std.mem.eql(u8, msg.role, "assistant")) {
            if (msg.reasoning_content) |r| try p.pair(34, r);
            try p.text(msg.content);
            const calls = msg.tool_calls orelse &.{};
            for (calls) |call| {
                try p.ids.append(a, 9);
                try p.text(call.name);
                try p.ids.append(a, 32);
                try p.text(try historyArgs(a, call.arguments));
            }
            if (!continuing or i + 1 < messages.len) try p.ids.append(a, 2);
            // An interrupted run or a client without call IDs keeps its own order. Never a 400:
            // the client resends this history on every later turn.
            if (calls.len > 0 and i + calls.len < messages.len and answered(calls, messages[i + 1 ..][0..calls.len])) {
                const results = messages[i + 1 ..][0..calls.len];
                for (calls) |call| for (results) |r| {
                    if (std.mem.eql(u8, r.tool_call_id orelse "", call.id)) {
                        try p.pair(7, r.content);
                        break;
                    }
                };
                i += calls.len;
            }
        } else if (std.mem.eql(u8, msg.role, "tool")) {
            try p.pair(7, msg.content);
        } else return error.InvalidRole;
    }
    if (first) return error.MissingUser;
    return alloc.dupe(u32, p.ids.items);
}

// Both HTTP paths feed token IDs through this same state machine. The arena owns
// partial tool arguments until all calls can be validated as one response.
pub const Reply = struct {
    const Pending = struct { name: Bytes = .empty, args: Bytes = .empty };
    const Channel = enum { content, reasoning, name, args, marker };
    mode: Channel = .content,
    content: Bytes = .empty,
    reasoning: Bytes = .empty,
    pending: std.ArrayList(Pending) = .empty,
    visible: std.ArrayList(struct { index: usize, start: usize }) = .empty,

    pub fn feed(self: *Reply, a: Alloc, id: u32, bytes: []const u8, tools: bool) !Channel {
        if (id == 9 and tools) {
            try self.pending.append(a, .{});
            self.mode = .name;
            return .marker;
        }
        if (self.mode == .name and id == 32) {
            self.mode = .args;
            return .marker;
        }
        if (self.mode == .name) if (std.mem.indexOfScalar(u8, bytes, '{')) |n| {
            try self.pending.items[self.pending.items.len - 1].name.appendSlice(a, bytes[0..n]);
            self.mode = .args;
            try self.pending.items[self.pending.items.len - 1].args.appendSlice(a, bytes[n..]);
            return .args;
        };
        if (self.mode == .content or self.mode == .reasoning) {
            if (id == 34 or id == 35 or (id == 9 and !tools)) {
                self.mode = if (id == 34) .reasoning else .content;
                if (id != 9) return .marker;
            }
        }
        switch (self.mode) {
            .name => try self.pending.items[self.pending.items.len - 1].name.appendSlice(a, bytes),
            .args => try self.pending.items[self.pending.items.len - 1].args.appendSlice(a, bytes),
            .content => try self.content.appendSlice(a, bytes),
            .reasoning => try self.reasoning.appendSlice(a, bytes),
            .marker => unreachable,
        }
        return self.mode;
    }

    pub fn decode(self: *Reply, a: Alloc, tok: *const Tokenizer, ids: []const u32, tools: bool, emitted_bytes: usize) !void {
        var remaining = emitted_bytes;
        var buf: Bytes = .empty;
        for (ids, 0..) |id, i| {
            buf.clearRetainingCapacity();
            try tok.decodeAppend(a, id, &buf);
            // result.text can omit a trailing repetition even when result.token_ids retained it.
            if (buf.items.len > remaining) break;
            remaining -= buf.items.len;
            const start = self.content.items.len;
            if (try self.feed(a, id, buf.items, tools) == .content and buf.items.len > 0)
                try self.visible.append(a, .{ .index = i, .start = start });
            if (remaining == 0) break;
        }
    }

    pub fn split(self: *const Reply) Split {
        return .{ .content = self.content.items, .reasoning_content = if (self.reasoning.items.len > 0) self.reasoning.items else null };
    }

    // The host rule for every dialect: a named call is never dropped for its arguments. Strict
    // JSON, else the shared tolerant repair, else `{}`, which a client can still answer.
    fn soundArgs(arena: Alloc, raw: []const u8) []const u8 {
        const text = std.mem.trim(u8, raw, " \t\r\n");
        if (isObject(arena, text)) return text;
        if (looseRepair(arena, text)) |fixed| if (isObject(arena, fixed)) return fixed;
        return "{}";
    }

    fn isObject(arena: Alloc, text: []const u8) bool {
        const v = std.json.parseFromSliceLeaky(Value, arena, text, .{}) catch return false;
        return v == .object;
    }

    pub fn calls(self: *const Reply, arena: Alloc, alloc: Alloc) !?[]Call {
        var out: std.ArrayList(Call) = .empty;
        errdefer {
            for (out.items) |c| {
                alloc.free(c.name);
                alloc.free(c.arguments);
            }
            out.deinit(alloc);
        }
        next: for (self.pending.items) |c| {
            const name = std.mem.trim(u8, c.name.items, " \t\r\n");
            if (name.len == 0) continue;
            for (name) |b| if (!std.ascii.isAlphanumeric(b) and std.mem.indexOfScalar(u8, "_.:-", b) == null) continue :next;
            try out.ensureUnusedCapacity(alloc, 1);
            const owned = try alloc.dupe(u8, name);
            errdefer alloc.free(owned);
            out.appendAssumeCapacity(.{ .name = owned, .arguments = try alloc.dupe(u8, soundArgs(arena, c.args.items)) });
        }
        if (out.items.len == 0) {
            out.deinit(alloc);
            return null;
        }
        return try out.toOwnedSlice(alloc);
    }
};

test "Mistral5 settings: absent is high, unsupported is rejected" {
    var pool = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer pool.deinit();
    const a = pool.allocator();
    try std.testing.expectEqualStrings("{\"reasoning_effort\": \"high\"}", try settings(a, null, null));
    try std.testing.expectError(error.InvalidEffort, settings(a, "medium", null));
}

test "Mistral5 streaming IDs, direct text, implicit close, parallel calls and invalid JSON" {
    var pool = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer pool.deinit();
    const a = pool.allocator();
    var reply: Reply = .{};
    try std.testing.expect(try reply.feed(a, 1200, "[THINK]", true) == .content);
    try std.testing.expect(try reply.feed(a, 34, "[THINK]", true) == .marker);
    try std.testing.expect(try reply.feed(a, 1201, "plan", true) == .reasoning);
    _ = try reply.feed(a, 9, "[TOOL_CALLS]", true);
    _ = try reply.feed(a, 1202, "read", true);
    _ = try reply.feed(a, 32, "[ARGS]", true);
    _ = try reply.feed(a, 1203, "{\"x\":", true);
    _ = try reply.feed(a, 1204, "1}", true);
    _ = try reply.feed(a, 9, "[TOOL_CALLS]", true);
    _ = try reply.feed(a, 1205, "second{}", true);
    const calls = (try reply.calls(a, a)).?;
    try std.testing.expectEqual(2, calls.len);
    try std.testing.expectEqualStrings("second", calls[1].name);
    try std.testing.expectEqualStrings("{\"x\":1}", calls[0].arguments);
    try std.testing.expectEqualStrings("plan", reply.split().reasoning_content.?);
    try std.testing.expectEqualStrings("[THINK]", reply.split().content);
    // Trailing junk after a complete object costs the junk, never the call or its neighbour.
    _ = try reply.feed(a, 1206, "bad", true);
    const kept = (try reply.calls(a, a)).?;
    try std.testing.expectEqual(2, kept.len);
    try std.testing.expectEqualStrings("{}", kept[1].arguments);
    try std.testing.expectEqualStrings("{\"x\":1}", kept[0].arguments);
}

test "Mistral5 effort words map to the three v15 settings and never reject" {
    const cases = [_]struct { word: ?[]const u8, off: bool, want: []const u8 }{
        .{ .word = null, .off = false, .want = "high" },  .{ .word = null, .off = true, .want = "low" },
        .{ .word = "none", .off = false, .want = "low" }, .{ .word = "minimal", .off = false, .want = "low" },
        .{ .word = "low", .off = false, .want = "low" },  .{ .word = "medium", .off = false, .want = "high" },
        .{ .word = "high", .off = true, .want = "high" }, .{ .word = "xhigh", .off = false, .want = "max" },
        .{ .word = "max", .off = false, .want = "max" },  .{ .word = "future-word", .off = false, .want = "high" },
    };
    var pool = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer pool.deinit();
    const a = pool.allocator();
    for (cases) |c| {
        try std.testing.expectEqualStrings(c.want, effort(c.word, c.off));
        _ = try settings(a, effort(c.word, c.off), null);
    }
    const on = try std.json.parseFromSliceLeaky(Value, a, "{\"enable_thinking\":true}", .{});
    const off = try std.json.parseFromSliceLeaky(Value, a, "{\"chat_template_kwargs\":{\"enable_thinking\":false}}", .{});
    try std.testing.expect(!thinkingOff(on.object));
    try std.testing.expect(thinkingOff(off.object));
}

test "Mistral5 calls survive mangled, empty and missing arguments" {
    var pool = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer pool.deinit();
    const a = pool.allocator();
    var r: Reply = .{};
    _ = try r.feed(a, 9, "[TOOL_CALLS]", true);
    _ = try r.feed(a, 1300, "write", true);
    _ = try r.feed(a, 32, "[ARGS]", true);
    _ = try r.feed(a, 1301, "{\"text\": \"line one\nline two\"}", true); // a raw newline inside a string
    _ = try r.feed(a, 9, "[TOOL_CALLS]", true);
    _ = try r.feed(a, 1302, "now", true); // no [ARGS] at all
    _ = try r.feed(a, 9, "[TOOL_CALLS]", true);
    _ = try r.feed(a, 1303, "ping", true);
    _ = try r.feed(a, 32, "[ARGS]", true); // [ARGS] with nothing after it
    _ = try r.feed(a, 9, "[TOOL_CALLS]", true);
    _ = try r.feed(a, 1304, "bad name", true); // not a callable name: this one alone is dropped
    _ = try r.feed(a, 32, "[ARGS]", true);
    _ = try r.feed(a, 1305, "{}", true);
    const got = (try r.calls(a, a)).?;
    try std.testing.expectEqual(3, got.len);
    try std.testing.expectEqualStrings("write", got[0].name);
    const fixed = try std.json.parseFromSliceLeaky(Value, a, got[0].arguments, .{});
    try std.testing.expectEqualStrings("line one\nline two", fixed.object.get("text").?.string);
    try std.testing.expectEqualStrings("now", got[1].name);
    try std.testing.expectEqualStrings("{}", got[1].arguments);
    try std.testing.expectEqualStrings("ping", got[2].name);
    try std.testing.expectEqualStrings("{}", got[2].arguments);
}

test "Mistral5 history: results pair by distinct IDs, anything else keeps the client's order" {
    const one = [_]ToolCall{.{ .id = "a", .name = "f", .arguments = "" }};
    const two = [_]ToolCall{ .{ .id = "a", .name = "f", .arguments = "{}" }, .{ .id = "b", .name = "g", .arguments = "{}" } };
    const blank = [_]ToolCall{ .{ .id = "", .name = "f", .arguments = "{}" }, .{ .id = "", .name = "g", .arguments = "{}" } };
    const swapped = [_]Message{ .{ .role = "tool", .content = "B", .tool_call_id = "b" }, .{ .role = "tool", .content = "A", .tool_call_id = "a" } };
    const cut = [_]Message{ .{ .role = "tool", .content = "A", .tool_call_id = "a" }, .{ .role = "user", .content = "stop" } };
    const anon = [_]Message{ .{ .role = "tool", .content = "A" }, .{ .role = "tool", .content = "B" } };
    try std.testing.expect(answered(&two, &swapped));
    try std.testing.expect(answered(&one, cut[0..1]));
    try std.testing.expect(!answered(&two, &cut)); // an interrupted run was a 400 for the rest of the session
    try std.testing.expect(!answered(&blank, &anon)); // equal empty IDs paired every call with the first result
    var pool = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer pool.deinit();
    const a = pool.allocator();
    try std.testing.expectEqualStrings("{}", try historyArgs(a, "")); // was a 400
    try std.testing.expectEqualStrings("{\"k\": [1, 2]}", try historyArgs(a, "{\"k\":[1,2]}"));
    try std.testing.expectEqualStrings("{\"k\":", try historyArgs(a, "{\"k\": ")); // was a 400
}

test "Mistral5 direct, unclosed and repeated control tokens" {
    var pool = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer pool.deinit();
    const a = pool.allocator();
    var r: Reply = .{};
    _ = try r.feed(a, 1100, "<think>", false);
    try std.testing.expect(r.split().reasoning_content == null);
    _ = try r.feed(a, 34, "[THINK]", false);
    _ = try r.feed(a, 34, "[THINK]", false);
    _ = try r.feed(a, 1234, "hidden", false);
    try std.testing.expectEqualStrings("hidden", r.split().reasoning_content.?);
    _ = try r.feed(a, 35, "[/THINK]", false);
    _ = try r.feed(a, 35, "[/THINK]", false);
    _ = try r.feed(a, 1240, "ok", false);
    try std.testing.expectEqualStrings("<think>ok", r.split().content);
}
