//! Typed Tekken v15 chat. Never interpret marker spellings inside ordinary text.
const std = @import("std");
const Tokenizer = @import("../../sdk/tokenizer/tokenizer.zig").Tokenizer;
const Message = @import("types.zig").Message;
const ContentPart = @import("types.zig").ContentPart;
const ToolCall = @import("types.zig").ToolCall;
const isImageItemStart = @import("serialize.zig").isImageItemStart;
const placeholders = @import("../media/placeholders.zig");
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

pub const NO_RESPONSES = "Mistral 5 does not support /v1/responses. Use /v1/chat/completions, /v1/messages or Ollama /api/chat.";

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
    fn pairMsg(self: *Prompt, start: u32, msg: Message) !void {
        try self.ids.append(self.a, start);
        try self.body(msg);
        try self.ids.append(self.a, start + 1);
    }
    fn body(self: *Prompt, msg: Message) !void {
        const n_imgs = imageItemCount(msg);
        const img_id: u32 = self.tok.special_tokens.get("[IMG]") orelse 10;
        if (msg.parts) |parts| {
            var part_imgs: usize = 0;
            for (parts) |pt| if (pt == .image) {
                part_imgs += 1;
            };
            if (part_imgs == n_imgs) {
                for (parts) |pt| switch (pt) {
                    .text => |t| try self.text(t),
                    .image => try placeholders.appendSlot(self.a, &self.ids, img_id),
                };
                return;
            }
        }
        for (0..n_imgs) |_| try placeholders.appendSlot(self.a, &self.ids, img_id);
        try self.text(msg.content);
    }
};

fn imageItemCount(msg: Message) usize {
    const imgs = msg.images orelse return 0;
    var count: usize = 0;
    var i: usize = 0;
    while (i < imgs.len) {
        count += 1;
        i += 1;
        while (i < imgs.len and !isImageItemStart(imgs[i])) i += 1;
    }
    return count;
}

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
// no ID on the wire, so they are reordered only when every call names its own distinct one and
// none of the results carry media (reordering media-bearing tool turns would swap slots against
// `collectMediaItems()`).
fn answered(calls: []const ToolCall, turns: []const Message) bool {
    for (turns) |t| if (t.images != null or t.videos != null or t.audio != null) return false;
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
            try p.pairMsg(3, msg);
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
                        try p.pairMsg(7, r);
                        break;
                    }
                };
                i += calls.len;
            }
        } else if (std.mem.eql(u8, msg.role, "tool")) {
            try p.pairMsg(7, msg);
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
    strict_controls: bool = false,
    content: Bytes = .empty,
    reasoning: Bytes = .empty,
    pending: std.ArrayList(Pending) = .empty,
    visible: std.ArrayList(struct { index: usize, start: usize }) = .empty,

    pub fn feed(self: *Reply, a: Alloc, id: u32, bytes: []const u8, tools: bool) !Channel {
        // Tekken v15 reserves the first 1000 IDs. A client-visible call ID is
        // generated by the server, so skip any model-supplied ID until [ARGS].
        const raw = !tools and !self.strict_controls;
        // Chat without tools ends reasoning at [TOOL_CALLS] and passes the markup through.
        if (raw and id == 9) self.mode = .content;
        if (id < 1000 and (!raw or id == 34 or id == 35)) {
            switch (id) {
                9 => {
                    if (tools) try self.pending.append(a, .{});
                    self.mode = if (tools) .name else .marker;
                },
                32 => if (self.pending.items.len != 0) {
                    self.mode = .args;
                },
                33 => if (self.pending.items.len != 0) {
                    self.mode = .marker;
                },
                34, 35 => if (self.mode == .content or self.mode == .reasoning) {
                    self.mode = if (id == 34) .reasoning else .content;
                },
                else => {},
            }
            return .marker;
        }
        if (self.mode == .name) if (std.mem.indexOfScalar(u8, bytes, '{')) |n| {
            try self.pending.items[self.pending.items.len - 1].name.appendSlice(a, bytes[0..n]);
            self.mode = .args;
            try self.pending.items[self.pending.items.len - 1].args.appendSlice(a, bytes[n..]);
            return .args;
        };
        switch (self.mode) {
            .name => try self.pending.items[self.pending.items.len - 1].name.appendSlice(a, bytes),
            .args => try self.pending.items[self.pending.items.len - 1].args.appendSlice(a, bytes),
            .content => try self.content.appendSlice(a, bytes),
            .reasoning => try self.reasoning.appendSlice(a, bytes),
            .marker => {},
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

pub fn makeTestTekkenTokenizer(a: Alloc) !Tokenizer {
    const load_mod = @import("../../sdk/tokenizer/load.zig");
    // Minimal byte-level Tekken tokenizer with ASCII vocab + Mistral 5 control tokens.
    var buf = std.ArrayList(u8).empty;
    defer buf.deinit(a);
    try buf.appendSlice(a,
        \\{"version":"1.0","added_tokens":[
        \\ {"id":0,"content":"<unk>","special":true},
        \\ {"id":1,"content":"<s>","special":true},
        \\ {"id":2,"content":"</s>","special":true},
        \\ {"id":3,"content":"[INST]","special":true},
        \\ {"id":4,"content":"[/INST]","special":true},
        \\ {"id":5,"content":"[AVAILABLE_TOOLS]","special":true},
        \\ {"id":6,"content":"[/AVAILABLE_TOOLS]","special":true},
        \\ {"id":7,"content":"[TOOL_RESULTS]","special":true},
        \\ {"id":8,"content":"[/TOOL_RESULTS]","special":true},
        \\ {"id":9,"content":"[TOOL_CALLS]","special":true},
        \\ {"id":10,"content":"[IMG]","special":true},
        \\ {"id":12,"content":"[IMG_BREAK]","special":true},
        \\ {"id":13,"content":"[IMG_END]","special":true},
        \\ {"id":17,"content":"[SYSTEM_PROMPT]","special":true},
        \\ {"id":18,"content":"[/SYSTEM_PROMPT]","special":true},
        \\ {"id":32,"content":"[ARGS]","special":true},
        \\ {"id":33,"content":"[CALL_ID]","special":true},
        \\ {"id":34,"content":"[THINK]","special":true},
        \\ {"id":35,"content":"[/THINK]","special":true},
        \\ {"id":36,"content":"[MODEL_SETTINGS]","special":true},
        \\ {"id":37,"content":"[/MODEL_SETTINGS]","special":true}
        \\],"pre_tokenizer":{"type":"Sequence","pretokenizers":[
        \\ {"type":"Split","pattern":{"Regex":"[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},
        \\ {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}
        \\]},"decoder":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true},
        \\"model":{"type":"BPE","vocab":{
    );
    const bytes_to_unicode = @import("../../sdk/tokenizer/pretokenize.zig").buildBytesToUnicode();
    for (0..256) |b| {
        const cp = bytes_to_unicode[b];
        var utf8: [4]u8 = undefined;
        const n = std.unicode.utf8Encode(cp, &utf8) catch unreachable;
        if (b > 0) try buf.append(a, ',');
        try buf.append(a, '"');
        for (utf8[0..n]) |c| {
            switch (c) {
                '"' => try buf.appendSlice(a, "\\\""),
                '\\' => try buf.appendSlice(a, "\\\\"),
                else => try buf.append(a, c),
            }
        }
        try buf.print(a, "\":{d}", .{1000 + b});
    }
    try buf.appendSlice(a, "},\"merges\":[]}}");
    var tok = try load_mod.parseTokenizerContent(std.testing.io, a, buf.items);
    tok.pretok_style = .tekken;
    return tok;
}

fn countToken(ids: []const u32, target: u32) usize {
    var n: usize = 0;
    for (ids) |id| if (id == target) {
        n += 1;
    };
    return n;
}

test "Mistral5 multimodal: single-image user turn, literal [IMG] safety, and fallback order" {
    const a = std.testing.allocator;
    var tok = try makeTestTekkenTokenizer(a);
    defer tok.deinit();
    try std.testing.expect(active(&tok));

    const img = [_]@import("types.zig").ImageData{.{ .pixels = "rgb", .width = 1, .height = 1 }};

    // Ordered typed parts: text -> image -> text (with literal "[IMG]" text that must NOT become token 10).
    const parts = [_]ContentPart{
        .{ .text = "before " },
        .image,
        .{ .text = " literal [IMG] after" },
    };
    const msgs_parts = [_]Message{.{
        .role = "user",
        .content = "before \n literal [IMG] after",
        .images = &img,
        .parts = &parts,
    }};
    const ids_parts = try render(a, &tok, &msgs_parts, null, "high", null, false);
    defer a.free(ids_parts);
    try std.testing.expectEqual(@as(usize, 1), countToken(ids_parts, 10));
    const inst_open = std.mem.indexOfScalar(u32, ids_parts, 3).?;
    const inst_close = std.mem.indexOfScalar(u32, ids_parts, 4).?;
    const img_pos = std.mem.indexOfScalar(u32, ids_parts, 10).?;
    // Token 10 sits strictly between "before " and " literal [IMG] after" inside [INST]..[/INST].
    try std.testing.expect(img_pos > inst_open + 1);
    try std.testing.expect(img_pos + 1 < inst_close);

    // Fallback path (e.g. Ollama /api/chat with images + content, parts == null): emits [IMG] before text.
    const msgs_fallback = [_]Message{.{
        .role = "user",
        .content = "describe",
        .images = &img,
    }};
    const ids_fb = try render(a, &tok, &msgs_fallback, null, "high", null, false);
    defer a.free(ids_fb);
    try std.testing.expectEqual(@as(usize, 1), countToken(ids_fb, 10));
    const fb_inst = std.mem.indexOfScalar(u32, ids_fb, 3).?;
    try std.testing.expectEqual(@as(u32, 10), ids_fb[fb_inst + 1]);
}

test "Mistral5 multimodal: multi-image interleaved user turn and multi-turn history match collectMediaItems" {
    const a = std.testing.allocator;
    var tok = try makeTestTekkenTokenizer(a);
    defer tok.deinit();

    const imgs2 = [_]@import("types.zig").ImageData{
        .{ .pixels = "rgb1", .width = 1, .height = 1 },
        .{ .pixels = "rgb2", .width = 1, .height = 1 },
    };
    const img1 = [_]@import("types.zig").ImageData{.{ .pixels = "rgb3", .width = 1, .height = 1 }};
    const parts_t1 = [_]ContentPart{
        .{ .text = "A:" },
        .image,
        .{ .text = "B:" },
        .image,
        .{ .text = "diff?" },
    };
    const parts_t2 = [_]ContentPart{
        .image,
        .{ .text = "and C?" },
    };
    const history = [_]Message{
        .{ .role = "user", .content = "A:\nB:\ndiff?", .images = &imgs2, .parts = &parts_t1 },
        .{ .role = "assistant", .content = "They differ." },
        .{ .role = "user", .content = "and C?", .images = &img1, .parts = &parts_t2 },
    };
    const ids = try render(a, &tok, &history, null, "high", null, false);
    defer a.free(ids);
    const items = try placeholders.collectMediaItems(a, &history);
    defer a.free(items);
    try std.testing.expectEqual(@as(usize, 3), items.len);
    try std.testing.expectEqual(items.len, countToken(ids, 10));

    // Verify all 3 placeholders appear strictly in increasing order, split across the two [INST] blocks.
    var pos: [3]usize = undefined;
    var k: usize = 0;
    for (ids, 0..) |id, idx| if (id == 10) {
        pos[k] = idx;
        k += 1;
    };
    try std.testing.expectEqual(@as(usize, 3), k);
    const first_close = std.mem.indexOfScalar(u32, ids, 4).?;
    try std.testing.expect(pos[0] < pos[1] and pos[1] < first_close and first_close < pos[2]);
}

test "Mistral5 multimodal: tool results with images emit placeholders and disable out-of-order reordering" {
    const a = std.testing.allocator;
    var tok = try makeTestTekkenTokenizer(a);
    defer tok.deinit();

    const img_b = [_]@import("types.zig").ImageData{.{ .pixels = "imgB", .width = 1, .height = 1 }};
    const img_a = [_]@import("types.zig").ImageData{.{ .pixels = "imgA", .width = 1, .height = 1 }};
    const calls = [_]ToolCall{
        .{ .id = "call_a", .name = "snap", .arguments = "{\"tab\":1}" },
        .{ .id = "call_b", .name = "snap", .arguments = "{\"tab\":2}" },
    };
    const parts_b = [_]ContentPart{ .{ .text = "BB" }, .image };
    const parts_a = [_]ContentPart{ .{ .text = "AA" }, .image };
    const swapped_tool_turns = [_]Message{
        .{ .role = "tool", .content = "BB", .tool_call_id = "call_b", .images = &img_b, .parts = &parts_b },
        .{ .role = "tool", .content = "AA", .tool_call_id = "call_a", .images = &img_a, .parts = &parts_a },
    };

    // Out-of-order tool results carrying images MUST NOT reorder (images would swap vs collectMediaItems).
    try std.testing.expect(!answered(&calls, &swapped_tool_turns));

    const convo = [_]Message{
        .{ .role = "user", .content = "take two screenshots" },
        .{ .role = "assistant", .content = "", .tool_calls = &calls },
        swapped_tool_turns[0],
        swapped_tool_turns[1],
    };
    const ids = try render(a, &tok, &convo, null, "high", null, false);
    defer a.free(ids);
    const items = try placeholders.collectMediaItems(a, &convo);
    defer a.free(items);
    try std.testing.expectEqual(@as(usize, 2), items.len);
    try std.testing.expectEqual(@as(usize, 2), countToken(ids, 10));

    // Verify first [TOOL_RESULTS] block contains "BB" followed by token 10, and second contains "AA" followed by token 10.
    const tr1 = std.mem.indexOfScalar(u32, ids, 7).?;
    const tr1_end = std.mem.indexOfScalarPos(u32, ids, tr1 + 1, 8).?;
    const tr2 = std.mem.indexOfScalarPos(u32, ids, tr1_end + 1, 7).?;
    const tr2_end = std.mem.indexOfScalarPos(u32, ids, tr2 + 1, 8).?;
    const tok_b = try tok.encodeTekkenText(a, "BB");
    defer a.free(tok_b);
    const tok_a = try tok.encodeTekkenText(a, "AA");
    defer a.free(tok_a);
    try std.testing.expectEqualSlices(u32, tok_b, ids[tr1 + 1 .. tr1 + 1 + tok_b.len]);
    try std.testing.expectEqual(@as(u32, 10), ids[tr1 + 1 + tok_b.len]);
    try std.testing.expectEqual(tr1 + 1 + tok_b.len + 1, tr1_end);
    try std.testing.expectEqualSlices(u32, tok_a, ids[tr2 + 1 .. tr2 + 1 + tok_a.len]);
    try std.testing.expectEqual(@as(u32, 10), ids[tr2 + 1 + tok_a.len]);
    try std.testing.expectEqual(tr2 + 1 + tok_a.len + 1, tr2_end);
}

test "Mistral5 chat without tools passes through tool markup and subsequent text" {
    var pool = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer pool.deinit();
    const a = pool.allocator();
    var r: Reply = .{};
    _ = try r.feed(a, 34, "[THINK]", false);
    _ = try r.feed(a, 1100, "plan", false);
    _ = try r.feed(a, 9, "[TOOL_CALLS]", false);
    _ = try r.feed(a, 1101, "read", false);
    _ = try r.feed(a, 32, "[ARGS]", false);
    _ = try r.feed(a, 1102, "{} done", false);
    try std.testing.expectEqualStrings("plan", r.split().reasoning_content.?);
    try std.testing.expectEqualStrings("[TOOL_CALLS]read[ARGS]{} done", r.split().content);
    try std.testing.expect(try r.calls(a, a) == null);
}

test "Mistral5 Anthropic typed v15 controls change channels without becoming output" {
    var pool = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer pool.deinit();
    const a = pool.allocator();
    var r: Reply = .{ .strict_controls = true };
    for (0..1000) |id| try std.testing.expect(try r.feed(a, @intCast(id), "reserved", false) == .marker);
    try std.testing.expectEqualStrings("", r.split().content);
    try std.testing.expect(r.split().reasoning_content == null);
    try std.testing.expect(try r.calls(a, a) == null);
    r = .{ .strict_controls = true };
    _ = try r.feed(a, 9, "[TOOL_CALLS]", false);
    _ = try r.feed(a, 1010, "do_not_run{}", false);
    try std.testing.expectEqualStrings("", r.split().content);
    try std.testing.expect(try r.calls(a, a) == null);
    r = .{ .strict_controls = true };
    _ = try r.feed(a, 9, "[TOOL_CALLS]", true);
    _ = try r.feed(a, 1100, "read", true);
    _ = try r.feed(a, 33, "[CALL_ID]", true);
    _ = try r.feed(a, 1101, "untrusted", true);
    _ = try r.feed(a, 32, "[ARGS]", true);
    _ = try r.feed(a, 1102, "{\"n\":1}", true);
    _ = try r.feed(a, 2, "</s>", true);
    const calls = (try r.calls(a, a)).?;
    try std.testing.expectEqualStrings("read", calls[0].name);
    try std.testing.expectEqualStrings("{\"n\":1}", calls[0].arguments);
}
