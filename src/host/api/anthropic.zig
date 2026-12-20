//! sendAnthropicError; sendAnthropicEvent; stop reasons, tools json, handleAnthropicMessages, non-streaming

const std = @import("std");
const ablation = @import("ablation.zig");
const schema_check = @import("schema_check.zig");
const mlx = @import("../../mlx/ffi.zig");
const kv_quant = @import("../../sdk/blocks/attention/kv_quant.zig");
const tokenizer_mod = @import("../../sdk/tokenizer/tokenizer.zig");
const request_mod = @import("../../sdk/request/request.zig");
const mistral5 = @import("../chat/mistral5.zig");
const chat_mod = @import("../chat/chat.zig");
const rp_mod = @import("../../sdk/grammar/protocol.zig");
const log = @import("../../sdk/util/log.zig");
const responses_mod = @import("responses/model.zig");
const pld_index = @import("../../sdk/spec/pld_index.zig");
const MediaSpan = @import("../../sdk/kv/media_span.zig").MediaSpan;
const model_registry_mod = @import("../registry/registry.zig");
const Tokenizer = tokenizer_mod.Tokenizer;
const LoadedModel = model_registry_mod.LoadedModel;
const io_util = @import("../../sdk/util/io_util.zig");
const nowMs = io_util.nowMs;
const Stopwatch = io_util.Stopwatch;
const http_server = @import("../http/server.zig");

const Conn = @import("../http/conn.zig").Conn;
const spec_gate_threshold = @import("request_options.zig").spec_gate_threshold;
const recallGateExempts = @import("request_options.zig").recallGateExempts;
const parseKvAttnExplicit = @import("request_options.zig").parseKvAttnExplicit;
const resolveSampling = @import("sampling.zig").resolveSampling;
const parseSuppressCjk = @import("sampling.zig").parseSuppressCjk;
const generationMaxTokens = @import("sampling.zig").generationMaxTokens;
const requestProfile = @import("sampling.zig").requestProfile;
const defaultEnableMtp = @import("request_options.zig").defaultEnableMtp;
const dsv4DraftStages = @import("request_options.zig").dsv4DraftStages;
const mtpCapable = @import("request_options.zig").mtpCapable;
const admitMtpForCtx = @import("request_options.zig").admitMtpForCtx;
const getTimeoutNs = @import("../http/server.zig").getTimeoutNs;
const promptOpensThink = @import("../chat/reasoning/request.zig").promptOpensThink;
const armThinkBound = @import("../chat/reasoning/request.zig").armThinkBound;
const armToolForce = @import("../chat/reasoning/request.zig").armToolForce;
const resolveReasoningProtocol = @import("../chat/reasoning/request.zig").resolveReasoningProtocol;
const launchMaxTokensDefault = @import("sampling.zig").launchMaxTokensDefault;
const parseRequestSeed = @import("sampling.zig").parseRequestSeed;
const clampJsonI32 = @import("sampling.zig").clampJsonI32;
const maxTokensOrigin = @import("sampling.zig").maxTokensOrigin;
const MAX_TOKENS_DESC_LEN = @import("sampling.zig").MAX_TOKENS_DESC_LEN;
const describeMaxTokens = @import("sampling.zig").describeMaxTokens;
const toolCallFinishReason = @import("../chat/tools/pipeline.zig").toolCallFinishReason;
const shouldParseToolCalls = @import("../chat/tools/pipeline.zig").shouldParseToolCalls;
const parseToolCallsForRequest = @import("../chat/tools/pipeline.zig").parseToolCallsForRequest;
const getEffectiveContextLength = @import("admission.zig").getEffectiveContextLength;
const logStreamError = @import("../http/errors.zig").logStreamError;
const sendGenerationError = @import("../http/errors.zig").sendGenerationError;
const checkAttentionMemory = @import("admission.zig").checkAttentionMemory;
const clampMaxTokens = @import("sampling.zig").clampMaxTokens;
const mediaRejectReason = @import("media_gate.zig").mediaRejectReason;
const dropMedia = @import("media_gate.zig").dropMedia;
const defaultReasoningBudget = @import("../chat/reasoning/request.zig").defaultReasoningBudget;
const forcedReasoningBudget = @import("../chat/reasoning/request.zig").forcedReasoningBudget;
const reasoningEffortFromWord = @import("../chat/reasoning/request.zig").reasoningEffortFromWord;
const parseAnthropicOutputConfig = @import("../chat/reasoning/request.zig").parseAnthropicOutputConfig;
const resolveThinking = @import("../chat/reasoning/request.zig").resolveThinking;
const schemaMasksThinking = @import("../chat/reasoning/request.zig").schemaMasksThinking;
const continuationRejectReason = @import("request_text.zig").continuationRejectReason;
const joinedTextParts = @import("request_text.zig").joinedTextParts;
const requestCacheKey = @import("request_text.zig").requestCacheKey;
const echoModelName = @import("request_text.zig").echoModelName;
const requestPld = @import("request_options.zig").requestPld;
const answerStopCut = @import("../chat/stops.zig").answerStopCut;
const visibleToolPreamble = @import("../chat/stops.zig").visibleToolPreamble;
const nonStreamingViaScheduler = @import("submit.zig").nonStreamingViaScheduler;
const splitConstrainedResponse = @import("chat_completions.zig").splitConstrainedResponse;
const requestEnableDrafter = @import("request_options.zig").requestEnableDrafter;
const requestHasCompany = @import("request_options.zig").requestHasCompany;
const requestSpecModes = @import("request_options.zig").requestSpecModes;
const sendResponse = @import("../http/respond.zig").sendResponse;
const logHttpSseEvent = @import("../http/respond.zig").logHttpSseEvent;
const countRejected = @import("../http/errors.zig").countRejected;
const contextOverflowMessage = @import("../http/errors.zig").contextOverflowMessage;
const optionalReasonField = @import("../http/errors.zig").optionalReasonField;
const cachedFormatChat = @import("format.zig").cachedFormatChat;
const formatAnthropicUsage = @import("format.zig").formatAnthropicUsage;
const formatTimingsObject = @import("format.zig").formatTimingsObject;
const formatPerfBracket = @import("format.zig").formatPerfBracket;
const jsonEscape = @import("format.zig").jsonEscape;
const parseKvQuantOverride = @import("sampling.zig").parseKvQuantOverride;
const MropeData = @import("../media/encode.zig").MropeData;
const MultimodalPrompt = @import("../media/encode.zig").MultimodalPrompt;
const prepareMultimodalPrompt = @import("../media/encode.zig").prepareMultimodalPrompt;
const multimodalFailure = @import("../media/encode.zig").multimodalFailure;
const visionPreprocFromConfig = @import("../media/prepare.zig").visionPreprocFromConfig;
const RequestMedia = @import("../media/request_media.zig").RequestMedia;
const appendAnthropicImageBlock = @import("../media/request_media.zig").appendAnthropicImageBlock;
const IMAGE_DECODE_REJECT = @import("../media/request_media.zig").IMAGE_DECODE_REJECT;
const handleAnthropicStreaming = @import("anthropic_stream.zig").handleAnthropicStreaming;
const countTextTokens = @import("tokenize.zig").countTextTokens;

pub fn sendAnthropicError(allocator: std.mem.Allocator, stream: *Conn, err_type: []const u8, message: []const u8, status_code: u32) !void {
    return sendAnthropicErrorWithReason(allocator, stream, err_type, message, status_code, null);
}

pub fn sendAnthropicErrorWithReason(allocator: std.mem.Allocator, stream: *Conn, err_type: []const u8, message: []const u8, status_code: u32, reason: ?[]const u8) !void {
    const body = try buildAnthropicErrorBody(allocator, err_type, message, reason);
    defer allocator.free(body);
    var status_buf: [32]u8 = undefined;
    const status = std.fmt.bufPrint(&status_buf, "{d} Error", .{status_code}) catch "500 Error";
    try sendResponse(stream, status, "application/json", body);
}

pub fn buildAnthropicErrorBody(allocator: std.mem.Allocator, err_type: []const u8, message: []const u8, reason: ?[]const u8) ![]u8 {
    const escaped_msg = try jsonEscape(allocator, message);
    defer allocator.free(escaped_msg);
    const reason_field = try optionalReasonField(allocator, reason);
    defer allocator.free(reason_field);
    return std.fmt.allocPrint(allocator,
        \\{{"type":"error","error":{{"type":"{s}","message":{s}{s}}}}}
    , .{ err_type, escaped_msg, reason_field });
}

pub fn sendAnthropicEvent(stream: *Conn, event_name: []const u8, data: []const u8) !void {
    if (stream.ws_mode) |bridge| {
        // WS transport: emit only the JSON payload as a text frame; the
        // event name lives inside the JSON as `"type": "..."`. (Anthropic
        // events are not currently WS-bridged — only Responses.)
        try bridge.sendText(data);
        return;
    }
    logHttpSseEvent(event_name, data);
    try stream.writeAllNoFlush("event: ");
    try stream.writeAllNoFlush(event_name);
    try stream.writeAllNoFlush("\ndata: ");
    try stream.writeAllNoFlush(data);
    try stream.writeAllNoFlush("\n\n");
    try stream.flush();
}

fn mapFinishToStopReason(finish_reason: []const u8) []const u8 {
    if (std.mem.eql(u8, finish_reason, "stop")) return "end_turn";
    if (std.mem.eql(u8, finish_reason, "length")) return "max_tokens";
    if (std.mem.eql(u8, finish_reason, "tool_calls")) return "tool_use";
    return "end_turn";
}

/// Anthropic stop_reason with the client-stop-sequence case: a matched stop
/// sequence reports "stop_sequence" (callers learn WHICH stop fired via the
/// echoed `stop_sequence` field) — but only over a plain "stop"; it never
/// masks a max_tokens truncation or a parsed tool call.
pub fn anthropicStopReason(finish_reason: []const u8, matched_stop_seq: ?[]const u8) []const u8 {
    if (matched_stop_seq != null and std.mem.eql(u8, finish_reason, "stop")) return "stop_sequence";
    return mapFinishToStopReason(finish_reason);
}

pub fn anthropicRunFinish(client_gone: bool, stopped: bool, engine_finish: []const u8) error{Shutdown}![]const u8 {
    if (client_gone) return "client_disconnect";
    if (stopped) return "stop";
    // Only shutdown's cancelAllInFlight aborts a slot whose client is still connected.
    if (std.mem.eql(u8, engine_finish, "abort")) return error.Shutdown;
    return engine_finish;
}

/// Serialize a std.json.Value to JSON text, appending to buf.
fn serializeJsonValue(allocator: std.mem.Allocator, buf: *std.ArrayList(u8), value: std.json.Value) !void {
    switch (value) {
        .null => try buf.appendSlice(allocator, "null"),
        .bool => |b| try buf.appendSlice(allocator, if (b) "true" else "false"),
        .integer => |i| {
            var num_buf: [24]u8 = undefined;
            const s = std.fmt.bufPrint(&num_buf, "{d}", .{i}) catch "0";
            try buf.appendSlice(allocator, s);
        },
        .float => |f| {
            var num_buf: [32]u8 = undefined;
            const s = std.fmt.bufPrint(&num_buf, "{d}", .{f}) catch "0";
            try buf.appendSlice(allocator, s);
        },
        .string => |s| {
            const escaped = try jsonEscape(allocator, s);
            defer allocator.free(escaped);
            try buf.appendSlice(allocator, escaped);
        },
        .array => |arr| {
            try buf.append(allocator, '[');
            for (arr.items, 0..) |item, idx| {
                if (idx > 0) try buf.append(allocator, ',');
                try serializeJsonValue(allocator, buf, item);
            }
            try buf.append(allocator, ']');
        },
        .object => |obj| {
            try buf.append(allocator, '{');
            var iter = obj.iterator();
            var first = true;
            while (iter.next()) |entry| {
                if (!first) try buf.append(allocator, ',');
                first = false;
                const ek = try jsonEscape(allocator, entry.key_ptr.*);
                defer allocator.free(ek);
                try buf.appendSlice(allocator, ek);
                try buf.append(allocator, ':');
                try serializeJsonValue(allocator, buf, entry.value_ptr.*);
            }
            try buf.append(allocator, '}');
        },
        .number_string => |s| try buf.appendSlice(allocator, s),
    }
}

/// Convert Anthropic tools format to OpenAI tools format for chat template compatibility.
fn buildOpenAIToolsJson(allocator: std.mem.Allocator, tools_array: std.json.Array) ![]const u8 {
    var buf = std.ArrayList(u8).empty;
    errdefer buf.deinit(allocator);
    try buf.append(allocator, '[');
    for (tools_array.items, 0..) |tool_val, i| {
        if (i > 0) try buf.append(allocator, ',');
        if (tool_val != .object) continue;
        const tool = tool_val.object;
        const name = if (tool.get("name")) |v| (if (v == .string) v.string else "") else "";
        const desc = if (tool.get("description")) |v| (if (v == .string) v.string else "") else "";
        const esc_n = try jsonEscape(allocator, name);
        defer allocator.free(esc_n);
        const esc_d = try jsonEscape(allocator, desc);
        defer allocator.free(esc_d);
        try buf.appendSlice(allocator, "{\"type\":\"function\",\"function\":{\"name\":");
        try buf.appendSlice(allocator, esc_n);
        try buf.appendSlice(allocator, ",\"description\":");
        try buf.appendSlice(allocator, esc_d);
        try buf.appendSlice(allocator, ",\"parameters\":");
        if (tool.get("input_schema")) |schema_val| {
            try serializeJsonValue(allocator, &buf, schema_val);
        } else {
            try buf.appendSlice(allocator, "{}");
        }
        try buf.appendSlice(allocator, "}}");
    }
    try buf.append(allocator, ']');
    return try buf.toOwnedSlice(allocator);
}

/// What this surface refuses in a body before it reads the model; the router answers it with no model loaded.
pub fn messagesRejectReason(root: std.json.ObjectMap) ?[]const u8 {
    const v = root.get("messages") orelse return "'messages' is required";
    return if (v != .array) "'messages' must be an array" else null;
}

pub fn countTokensRejectReason(root: std.json.ObjectMap) ?[]const u8 {
    if (messagesRejectReason(root)) |reason| return reason;
    if (root.get("messages").?.array.items.len == 0) return "'messages' must not be empty";
    const model = root.get("model") orelse return "'model' is required";
    return if (model != .string or model.string.len == 0) "'model' must be a non-empty string" else null;
}

const MessagesAction = enum { generate, count_tokens };

pub fn handleAnthropicMessages(
    allocator: std.mem.Allocator,
    stream: *Conn,
    body: []const u8,
    lm: *LoadedModel,
    comptime action: MessagesAction,
) !void {
    // No `lm.transformer.?` — engine-backed (GGUF) models have a null
    // transformer; the only gate below uses `config.has_hybrid_layers`.
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch {
        log.warn("POST /v1/messages -> 400 (invalid JSON)\n", .{});
        try sendAnthropicError(allocator, stream, "invalid_request_error", "Invalid JSON in request body", 400);
        return;
    };
    defer parsed.deinit();
    if (parsed.value != .object) {
        log.warn("POST /v1/messages -> 400 (body is not a JSON object)\n", .{});
        try sendAnthropicError(allocator, stream, "invalid_request_error", "Request body must be a JSON object", 400);
        return;
    }
    const root = parsed.value.object;
    if (ablation.refuseOnSurface(root)) |r| {
        try sendAnthropicError(allocator, stream, "invalid_request_error", r.msg, r.code);
        return;
    }
    return serveMessages(allocator, stream, lm, root, action);
}

fn parseParts(arena: std.mem.Allocator, msg: *chat_mod.Message, blocks: []const std.json.Value, media: *RequestMedia, vp: chat_mod.VisionPreproc, ordered: bool) !void {
    msg.content = (try joinedTextParts(arena, blocks)).text;
    const slot = try media.openImages();
    var parts: std.ArrayList(chat_mod.ContentPart) = .empty;
    for (blocks) |block| {
        const imgs = media.images(slot);
        const before = imgs.items.len;
        if (!try appendAnthropicImageBlock(media.allocator, imgs, block, vp)) return error.InvalidImage;
        if (!ordered or block != .object) continue;
        if (imgs.items.len > before) {
            try parts.append(arena, .image);
        } else {
            const kind = block.object.get("type") orelse continue;
            if (kind != .string or !std.mem.eql(u8, kind.string, "text")) continue;
            const text = block.object.get("text") orelse continue;
            if (text != .string or text.string.len == 0) continue;
            if (parts.getLastOrNull()) |prev| {
                if (prev == .text) try parts.append(arena, .{ .text = "\n" });
            }
            try parts.append(arena, .{ .text = text.string });
        }
    }
    msg.images = media.imagesSlice(slot);
    if (ordered and msg.images != null) msg.parts = parts.items;
}

// The request arena owns joined text, ordered parts and calls. Only RequestMedia owns pixels.
fn parseMessages(allocator: std.mem.Allocator, root: std.json.ObjectMap, media: *RequestMedia, vp: chat_mod.VisionPreproc, ordered: bool) !std.ArrayList(chat_mod.Message) {
    const messages_val = root.get("messages").?;
    var messages = std.ArrayList(chat_mod.Message).empty;

    // System prompt (Anthropic puts it at top level). Array form JOINS every
    // text block — Claude Code sends 2+ (identity + the instructions block),
    // and first-wins dropped everything after the first.
    if (root.get("system")) |sys_val| {
        const sys_text: []const u8 = switch (sys_val) {
            .string => |s| s,
            .array => |arr| blk: {
                const joined = try joinedTextParts(allocator, arr.items);
                break :blk joined.text;
            },
            else => "",
        };
        if (sys_text.len > 0) {
            try messages.append(allocator, .{ .role = "system", .content = sys_text, .tool_calls = null, .tool_call_id = null });
        }
    }

    // Convert Anthropic messages to internal format
    for (messages_val.array.items) |msg_val| {
        if (msg_val != .object) continue;
        const msg_obj = msg_val.object;
        const role_val = msg_obj.get("role") orelse continue;
        if (role_val != .string) continue;
        const role = role_val.string;
        const content_val = msg_obj.get("content");

        if (std.mem.eql(u8, role, "user")) {
            if (content_val) |cv| switch (cv) {
                .string => |s| {
                    try messages.append(allocator, .{ .role = "user", .content = s, .tool_calls = null, .tool_call_id = null });
                },
                .array => |arr| {
                    // Process tool_result blocks first, then text+image blocks.
                    for (arr.items) |block| {
                        if (block != .object) continue;
                        const btype = if (block.object.get("type")) |t| (if (t == .string) t.string else "") else "";
                        if (!std.mem.eql(u8, btype, "tool_result")) continue;

                        const tool_use_id = if (block.object.get("tool_use_id")) |v| (if (v == .string) v.string else "") else "";
                        var result = chat_mod.Message{ .role = "tool", .content = "", .tool_call_id = tool_use_id };
                        if (block.object.get("content")) |rc| switch (rc) {
                            .string => |text| result.content = text,
                            .array => |parts| try parseParts(allocator, &result, parts.items, media, vp, ordered),
                            else => {},
                        };
                        try messages.append(allocator, result);
                    }
                    var user = chat_mod.Message{ .role = "user", .content = "" };
                    try parseParts(allocator, &user, arr.items, media, vp, ordered);
                    if (user.content.len > 0 or user.images != null) try messages.append(allocator, user);
                },
                else => {},
            };
        } else if (std.mem.eql(u8, role, "assistant")) {
            if (content_val) |cv| switch (cv) {
                .string => |s| {
                    try messages.append(allocator, .{ .role = "assistant", .content = s, .tool_calls = null, .tool_call_id = null });
                },
                .array => |arr| {
                    // Extract text, tool_use and thinking blocks
                    var text_content = std.ArrayList(u8).empty;
                    defer text_content.deinit(allocator);
                    var think_content = std.ArrayList(u8).empty;
                    defer think_content.deinit(allocator);
                    var tcs = std.ArrayList(chat_mod.ToolCall).empty;

                    for (arr.items) |block| {
                        if (block != .object) continue;
                        const btype = if (block.object.get("type")) |t| (if (t == .string) t.string else "") else "";

                        if (std.mem.eql(u8, btype, "text")) {
                            const text = if (block.object.get("text")) |t| (if (t == .string) t.string else "") else "";
                            try text_content.appendSlice(allocator, text);
                        } else if (std.mem.eql(u8, btype, "tool_use")) {
                            const tc_id = if (block.object.get("id")) |v| (if (v == .string) v.string else "") else "";
                            const tc_name = if (block.object.get("name")) |v| (if (v == .string) v.string else "") else "";
                            // Serialize input object to JSON string
                            var args_buf = std.ArrayList(u8).empty;
                            if (block.object.get("input")) |input_val| {
                                try serializeJsonValue(allocator, &args_buf, input_val);
                            } else {
                                try args_buf.appendSlice(allocator, "{}");
                            }
                            const args_str = try args_buf.toOwnedSlice(allocator);
                            try tcs.append(allocator, .{ .id = tc_id, .name = tc_name, .arguments = args_str });
                        } else if (std.mem.eql(u8, btype, "thinking")) {
                            // History reasoning → Message.reasoning_content, same
                            // round-trip as chat completions' reasoning_content:
                            // templates that persist reasoning across turns
                            // (laguna) starve into nothink without it.
                            // "redacted_thinking" stays skipped (opaque payload).
                            const t = if (block.object.get("thinking")) |v| (if (v == .string) v.string else "") else "";
                            if (t.len > 0) {
                                if (think_content.items.len > 0) try think_content.append(allocator, '\n');
                                try think_content.appendSlice(allocator, t);
                            }
                        }
                    }

                    try messages.append(allocator, .{
                        .role = "assistant",
                        .content = try text_content.toOwnedSlice(allocator),
                        .tool_calls = if (tcs.items.len == 0) null else try tcs.toOwnedSlice(allocator),
                        .reasoning_content = if (think_content.items.len == 0) null else try think_content.toOwnedSlice(allocator),
                    });
                },
                else => {},
            };
        } else if (std.mem.eql(u8, role, "system")) {
            // Claude Code puts SessionStart hook output here; dropping it is silent context loss.
            const sys_text: []const u8 = if (content_val) |cv| switch (cv) {
                .string => |s| s,
                .array => |arr| blk: {
                    const joined = try joinedTextParts(allocator, arr.items);
                    break :blk joined.text;
                },
                else => "",
            } else "";
            if (sys_text.len > 0) {
                try messages.append(allocator, .{ .role = "system", .content = sys_text, .tool_calls = null, .tool_call_id = null });
            }
        }
    }

    _ = try chat_mod.foldSystemMessages(allocator, &messages, true);
    return messages;
}

const ResolvedThinking = struct {
    enable: bool,
    effort: ?[]const u8 = null,
    disabled: bool = false,

    fn suppressTokens(self: ResolvedThinking, v15: bool, has_tools: bool) []const u32 {
        if (!v15 or !self.disabled) return &.{};
        // Keep tool openers reachable only when the request offers tools.
        return if (has_tools) &.{34} else &.{ 34, 9, 32, 33 };
    }
};

const ThinkingOptions = struct {
    enabled: ?bool,
    budget: ?i32,
    disabled: bool = false,

    fn resolve(self: ThinkingOptions, gen: @import("generation_settings.zig").Profile, output_effort: ?[]const u8, arch_default: bool, default_budget: i32) ResolvedThinking {
        const word: ?[]const u8 = if (self.disabled) "none" else output_effort;
        const request = if (word) |w| reasoningEffortFromWord(w, default_budget) else null;
        const resolved = resolveThinking(gen, self.enabled, request, arch_default, default_budget);
        // Both omitted and disabled use v15's minimum effort. Only an explicit opt-out
        // rules out sampling [THINK], whose ID is checked by mistral5.active.
        const off = !resolved.enable and request != null and !request.?.enable;
        return .{
            .enable = resolved.enable,
            .effort = if (off) "none" else if (resolved.effort) |cfg| cfg.effort else null,
            .disabled = off,
        };
    }
};

fn thinkingOptions(root: std.json.ObjectMap, v15: bool) ThinkingOptions {
    // Short Messages requests use v15's minimum effort unless the client opts in.
    var thinking_on: ?bool = if (v15) false else null;
    var budget_tokens: ?i32 = null;
    if (root.get("thinking")) |think_val| {
        thinking_on = false;
        if (think_val == .object) {
            const think_type = if (think_val.object.get("type")) |t| (if (t == .string) t.string else "") else "";
            if (std.mem.eql(u8, think_type, "disabled")) return .{ .enabled = false, .budget = null, .disabled = true };
            thinking_on = std.mem.eql(u8, think_type, "enabled") or std.mem.eql(u8, think_type, "adaptive");
            if (think_val.object.get("budget_tokens")) |bt| {
                if (bt == .integer) budget_tokens = clampJsonI32(bt.integer);
            }
        }
    }
    return .{ .enabled = thinking_on, .budget = budget_tokens };
}

fn renderTekken(allocator: std.mem.Allocator, tok: *const Tokenizer, messages: []const chat_mod.Message, tools_json: ?[]const u8, thinking: ResolvedThinking, schema: ?std.json.Value, continuing: bool) ![]u32 {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = if (tools_json) |json| try std.json.parseFromSliceLeaky(std.json.Value, a, json, .{}) else null;
    var format: std.json.ObjectMap = .empty;
    if (schema) |sv| {
        var nested: std.json.ObjectMap = .empty;
        try nested.put(a, "schema", sv);
        try format.put(a, "type", .{ .string = "json_schema" });
        try format.put(a, "json_schema", .{ .object = nested });
    }
    const ids = try mistral5.render(allocator, tok, messages, tools, mistral5.effort(thinking.effort, !thinking.enable), if (schema != null) .{ .object = format } else null, continuing);
    if (!thinking.disabled or continuing) return ids;
    // Start the answer after a closed, empty thought. Both Messages routes use this prefix.
    errdefer allocator.free(ids);
    const prompt = try allocator.realloc(ids, ids.len + 2);
    @memcpy(prompt[ids.len..], &[_]u32{ 34, 35 });
    return prompt;
}

// v15 opens reasoning in the generation. A tool call may close it implicitly.
fn tekkenThinkBound(a: std.mem.Allocator, budget: i32) !request_mod.ThinkBound {
    return .{
        .budget = @intCast(budget),
        .opener_id = 34,
        .closer_id = 35,
        .implicit_closer_id = 9,
        .in_think = false,
        .forced = try a.dupe(u32, &.{35}),
    };
}

fn tekkenToolForce(a: std.mem.Allocator, tok: *const Tokenizer, choice: chat_mod.ForcedTool) !request_mod.ToolForce {
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(a);
    try ids.append(a, 9);
    if (choice == .name) {
        const name = try tok.encodeTekkenText(a, choice.name);
        defer a.free(name);
        try ids.appendSlice(a, name);
        try ids.append(a, 32);
    }
    return .{ .forced = try ids.toOwnedSlice(a), .opener_at = 0, .in_think = false, .closer_id = null };
}

fn serveMessages(allocator: std.mem.Allocator, stream: *Conn, lm: *LoadedModel, root: std.json.ObjectMap, comptime action: MessagesAction) !void {
    const tok = lm.tokenizer.?;
    const chat_config = lm.chat_config.?;
    const config = lm.config.?;
    var suppress_cjk = false;
    if (parseSuppressCjk(root, lm, &suppress_cjk)) |msg| {
        log.warn("POST /v1/messages -> 400 ({s})\n", .{msg});
        try sendAnthropicError(allocator, stream, "invalid_request_error", msg, 400);
        return;
    }

    // max_tokens is required in the Anthropic API, but through the one parse helper so a negative
    // value is an omission and the `--max-tokens` launch default reaches this surface too.
    const gen = requestProfile(stream.io, lm);
    const max_tokens: u32 = generationMaxTokens(gen, root.get("max_tokens"), launchMaxTokensDefault());
    // Only generation logs an output budget. Token counting needs none.
    const max_tokens_origin = maxTokensOrigin(root.get("max_tokens"), launchMaxTokensDefault());
    if (action == .generate and max_tokens == 0) {
        try sendAnthropicError(allocator, stream, "invalid_request_error", "'max_tokens' is required and must be > 0", 400);
        return;
    }

    // Parse messages array (required)
    const reject = if (action == .count_tokens) countTokensRejectReason else messagesRejectReason;
    if (reject(root)) |reason| {
        try sendAnthropicError(allocator, stream, "invalid_request_error", reason, 400);
        return;
    }
    const v15 = mistral5.active(tok);
    var media = RequestMedia.init(allocator);
    defer media.deinit();
    var request_arena = std.heap.ArenaAllocator.init(allocator);
    defer request_arena.deinit();
    const arena = request_arena.allocator();
    var messages = parseMessages(arena, root, &media, visionPreprocFromConfig(config), v15) catch |err| {
        if (err != error.InvalidImage) return err;
        try sendAnthropicError(allocator, stream, "invalid_request_error", IMAGE_DECODE_REJECT, 400);
        return;
    };
    if (messages.items.len == 0) {
        try sendAnthropicError(allocator, stream, "invalid_request_error", "No valid messages found in request", 400);
        return;
    }

    // Sampling parameters. Omitted fields resolve through CLI flags and the
    // model's generation_config.json — Claude Code omits ALL of them, and the
    // bare temp=1.0/top_p=1.0/no-top_k fallback sampled far outside Qwen's
    // intended envelope (model card wants top_k=20, top_p=0.95).
    const sampled = resolveSampling(gen, root, config);
    const temperature = sampled.temperature;
    const top_p = sampled.top_p;
    const top_k = sampled.top_k;
    const min_p = sampled.min_p;
    const seed: ?u64 = parseRequestSeed(root.get("seed"));

    // Tools
    var tools_json: ?[]const u8 = null;
    var tools_json_allocated = false;
    defer if (tools_json_allocated) allocator.free(tools_json.?);
    var has_tools = false;
    var allow_parallel_tools = true;
    var forced_tool: ?chat_mod.ForcedTool = null;

    if (root.get("tools")) |tools_val| {
        if (tools_val == .array and tools_val.array.items.len > 0) {
            has_tools = true;
            // Convert Anthropic tools to OpenAI format for chat template
            tools_json = try buildOpenAIToolsJson(allocator, tools_val.array);
            tools_json_allocated = true;

            // Parse tool_choice
            if (root.get("tool_choice")) |tc| {
                if (tc == .object) {
                    // Anthropic spelling of the parallel clamp.
                    if (tc.object.get("disable_parallel_tool_use")) |d| {
                        if (d == .bool and d.bool) allow_parallel_tools = false;
                    }
                    const tc_type = if (tc.object.get("type")) |t| (if (t == .string) t.string else "auto") else "auto";
                    if (std.mem.eql(u8, tc_type, "none")) {
                        has_tools = false;
                    } else if (std.mem.eql(u8, tc_type, "any")) {
                        forced_tool = .any;
                    } else if (std.mem.eql(u8, tc_type, "tool")) {
                        if (tc.object.get("name")) |name_val| {
                            if (name_val == .string) forced_tool = .{ .name = name_val.string };
                        }
                    }
                }
            }
        }
    }
    if (forced_tool) |ft| forced_tool = chat_mod.narrowForced(ft, root.get("tools"));
    if (forced_tool) |ft| if (ft == .name and !chat_mod.toolsDeclare(root.get("tools"), ft.name)) {
        const msg = try std.fmt.allocPrint(allocator, "tool_choice names tool \"{s}\", which is not in tools", .{ft.name});
        defer allocator.free(msg);
        try sendAnthropicError(allocator, stream, "invalid_request_error", msg, 400);
        return;
    };
    const tool_choice_instruction: ?[]const u8 = if (forced_tool) |ft| try chat_mod.toolChoiceInstruction(allocator, ft) else null;
    defer if (tool_choice_instruction) |tci| allocator.free(tci);

    // Stop sequences
    var stop_sequences = std.ArrayList([]const u8).empty;
    defer stop_sequences.deinit(allocator);
    if (root.get("stop_sequences")) |stop_val| {
        if (stop_val == .array) {
            for (stop_val.array.items) |item| {
                if (item == .string and item.string.len > 0) try stop_sequences.append(allocator, item.string);
            }
        }
    }

    // Outside v15 an absent `thinking` object consults the arch default
    // (muse+tools delivers its always-on reasoning as thinking blocks rather
    // than paying for it and discarding it); a PRESENT object decides
    // explicitly, exactly as before.
    const default_budget = defaultReasoningBudget(gen);
    const opts = thinkingOptions(root, v15);
    // `output_config` (Claude Code's spelling; see parseAnthropicOutputConfig).
    // The effort word is an explicit thinking signal, so it displaces the arch
    // default and OR's with a present `thinking` object — the OpenAI surface's
    // resolveThinking rule, unless explicitly disabled. An explicit `budget_tokens` outranks the
    // budget derived from the word; the word itself rides through to templates
    // that read it (qwen3.8's preamble, dsv4's).
    const output_cfg = parseAnthropicOutputConfig(root);
    if (output_cfg.schema_invalid) {
        try sendAnthropicError(allocator, stream, "invalid_request_error", "output_config.format.schema must be a JSON object when format.type is json_schema", 400);
        return;
    }
    if (output_cfg.schema) |sv| if (schema_check.grammarSchemaError(allocator, sv)) |msg| {
        try sendAnthropicError(allocator, stream, "invalid_request_error", msg, 400);
        return;
    };
    const thinking = opts.resolve(gen, output_cfg.effort, config.defaultEnableThinking(chat_mod.declaresTools(root.get("tools"))), default_budget);
    var enable_thinking = thinking.enable;
    const effort_word = thinking.effort;
    const reasoning_budget = forcedReasoningBudget(gen, opts.budget orelse default_budget);
    const is_stream = if (root.get("stream")) |v| v == .bool and v.bool else false;
    const model_name = echoModelName(root, config.model_type);

    // `output_config.format` json_schema — the same two-layer enforcement as
    // chat-completions' `response_format`: a schema instruction in the system
    // prompt (so the model aims at the shape) plus the grammar mask below (so
    // the shape is guaranteed). Before the render, or the instruction never
    // reaches the prompt.
    if (!v15 and output_cfg.schema != null) {
        var schema_instruction = std.ArrayList(u8).empty;
        defer schema_instruction.deinit(allocator);
        try schema_instruction.appendSlice(allocator, "Respond with valid JSON only. No other text, no markdown, no explanation. ");
        {
            var out: std.Io.Writer.Allocating = .init(allocator);
            defer out.deinit();
            var jws: std.json.Stringify = .{ .writer = &out.writer, .options = .{} };
            output_cfg.schema.?.jsonStringify(&jws) catch {};
            try schema_instruction.appendSlice(allocator, "Your response MUST conform to this JSON schema:\n");
            try schema_instruction.appendSlice(allocator, out.written());
        }
        if (messages.items.len > 0 and std.mem.eql(u8, messages.items[0].role, "system")) {
            messages.items[0].content = try std.fmt.allocPrint(arena, "{s}\n\n{s}", .{ messages.items[0].content, schema_instruction.items });
        } else {
            const instruction = try arena.dupe(u8, schema_instruction.items);
            try messages.insert(arena, 0, .{ .role = "system", .content = instruction, .tool_calls = null, .tool_call_id = null });
        }
    }

    if (v15) if (tool_choice_instruction) |instruction| {
        if (std.mem.eql(u8, messages.items[0].role, "system")) {
            messages.items[0].content = try std.mem.concat(arena, u8, &.{ messages.items[0].content, instruction });
        } else {
            try messages.insert(arena, 0, .{ .role = "system", .content = instruction });
        }
    };

    // Log request
    const last_msg = messages.items[messages.items.len - 1];
    const preview_len = @min(last_msg.content.len, 80);
    var tool_msg_count: usize = 0;
    for (messages.items) |msg| {
        if (std.mem.eql(u8, msg.role, "tool")) tool_msg_count += 1;
    }
    const tools_len = if (tools_json) |tj| tj.len else 0;
    // Format chat template. Iteration 1 timing + Iteration 2 cache. The
    // `effective_tools_json` swap (`null` when has_tools is false) keeps
    // the cache key consistent with what the encoder actually sees.
    const effective_tools_json: ?[]const u8 = if (has_tools) tools_json else null;
    // Anthropic's own contract: a conversation ending in an assistant message
    // means "continue this", with no flag. Implicit here and explicit on the
    // OpenAI surface is not an inconsistency — it is each surface's documented
    // behaviour, so an Anthropic SDK client gets prefill for free.
    //
    // And because it is INFERRED, a model that cannot serve one gets an
    // ordinary turn rather than a 400: the client never asked for a
    // continuation, so refusing its request would take away an answer this
    // endpoint has always given.
    const continue_final = chat_mod.continuationRequested(messages.items) and
        continuationRejectReason(lm.engineOwnsTemplate()) == null;
    if (lm.vision_encoder == null) {
        if (mediaRejectReason(messages.items, continue_final)) |reason| {
            log.warn("POST /v1/messages -> 400 ({s})\n", .{reason});
            try sendAnthropicError(allocator, stream, "invalid_request_error", reason, 400);
            return;
        }
        var dropped: std.ArrayList([]const u8) = .empty;
        try dropMedia(arena, messages.items, &dropped);
    }
    var tokenize_sw = Stopwatch.init(stream.io);
    // The `thinking` budget object carries no effort string, but
    // `output_config.effort` does — templates that read the word (dsv4,
    // qwen3.8) get it; requests without one still render their default.
    var prompt_ids_raw = if (v15)
        renderTekken(allocator, tok, messages.items, effective_tools_json, thinking, output_cfg.schema, continue_final) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            try sendAnthropicError(allocator, stream, "invalid_request_error", "Mistral 5 needs a user message and valid tool definitions", 400);
            return;
        }
    else
        try cachedFormatChat(allocator, stream.io, lm, tok, chat_config, messages.items, effective_tools_json, tool_choice_instruction, enable_thinking, effort_word, continue_final);
    var schema_proto: rp_mod.Protocol = undefined;
    var schema_proto_active = false;
    if (output_cfg.schema != null and !has_tools and enable_thinking and reasoning_budget < 0) {
        schema_proto_active = resolveReasoningProtocol(allocator, stream.io, lm, tok, chat_config, prompt_ids_raw, &schema_proto, true);
    }
    switch (schemaMasksThinking(
        output_cfg.schema != null,
        has_tools,
        enable_thinking,
        reasoning_budget >= 0,
        schema_proto_active,
    )) {
        .deferred => {},
        .fallback_thinking_off => {
            schema_proto_active = false;
            enable_thinking = false;
            allocator.free(prompt_ids_raw);
            prompt_ids_raw = if (v15)
                try renderTekken(allocator, tok, messages.items, effective_tools_json, .{ .enable = false }, output_cfg.schema, continue_final)
            else
                try cachedFormatChat(allocator, stream.io, lm, tok, chat_config, messages.items, effective_tools_json, tool_choice_instruction, false, effort_word, continue_final);
            log.info("[grammar] {s}; rerendered with thinking off\n", .{if (reasoning_budget >= 0) "finite reasoning budget" else "reasoning protocol unsupported for this model/prompt"});
        },
        .no_mask, .token_zero => schema_proto_active = false,
    }
    if (output_cfg.schema != null and !has_tools and !enable_thinking and lm.transformer != null) {
        if (!resolveReasoningProtocol(allocator, stream.io, lm, tok, chat_config, prompt_ids_raw, &schema_proto, false)) {
            schema_proto = rp_mod.Protocol.jsonOnly();
        }
        schema_proto_active = true;
    }
    if (action == .count_tokens) {
        defer allocator.free(prompt_ids_raw);
        const n = if (lm.vision_encoder != null)
            @import("../media/encode.zig").countImagePromptTokens(allocator, lm, messages.items, prompt_ids_raw) catch |err| {
                const f = multimodalFailure(err);
                return sendAnthropicError(allocator, stream, f.kind, f.message, f.code);
            }
        else
            prompt_ids_raw.len;
        var buf: [48]u8 = undefined;
        const json = try std.fmt.bufPrint(&buf, "{{\"input_tokens\":{d}}}", .{n});
        return sendResponse(stream, "200 OK", "application/json", json);
    }
    const tokenize_ns = tokenize_sw.read();

    var max_tokens_desc_buf: [MAX_TOKENS_DESC_LEN]u8 = undefined;
    var system_chars: usize = 0;
    for (messages.items) |msg| {
        if (std.mem.eql(u8, msg.role, "system")) system_chars += msg.content.len;
    }
    log.info("POST /v1/messages ({d} msgs, max_tokens={s}, temp={d:.2}, top_p={d:.2}, top_k={d}, stream={}, thinking={}, sys={d}b, tools={d}b, tool_msgs={d})\n", .{
        messages.items.len, describeMaxTokens(&max_tokens_desc_buf, max_tokens, max_tokens_origin), temperature, top_p, top_k, is_stream, enable_thinking, system_chars, tools_len, tool_msg_count,
    });
    log.info("  > \"{s}{s}\"\n", .{ last_msg.content[0..preview_len], if (last_msg.content.len > 80) "..." else "" });

    const cache_key = requestCacheKey(root);
    var mm: MultimodalPrompt = .{};
    defer mm.deinit(allocator);
    if (lm.vision_encoder != null) {
        mm = prepareMultimodalPrompt(allocator, lm, config, messages.items, &prompt_ids_raw) catch |err| {
            allocator.free(prompt_ids_raw);
            const f = multimodalFailure(err);
            log.warn("POST /v1/messages -> {d} ({s})\n", .{ f.code, @errorName(err) });
            try sendAnthropicError(allocator, stream, f.kind, f.message, f.code);
            return;
        };
    }
    const prompt_ids = prompt_ids_raw;
    defer allocator.free(prompt_ids);
    // Wave 1.A: per-request KV-quant override (Anthropic mirror).
    const kv_quant_override = parseKvQuantOverride(root);
    const kv_attn_explicit = parseKvAttnExplicit(root);

    // Per-request PLD override (mirror chat-completions behavior: tools and
    // hybrid SSM do not disable PLD; the adaptive ngram gate below and the
    // runtime acceptance gate handle the rest).
    const pld_explicit_in_json: bool = root.get("enable_pld") != null;
    var enable_pld: bool = requestPld(root, lm);

    // Drafter: same disable rules as chat-completions parse site.
    const drafter_explicit_in_json: bool = root.get("enable_drafter") != null;
    var enable_drafter = requestEnableDrafter(root.get("enable_drafter"), lm.drafter != null, lm.dflash != null, config.isMoe(), config.has_hybrid_layers);
    const allow_batch_mtp = if (root.get("enable_batch_mtp")) |v| v != .bool or v.bool else true;
    var enable_mtp: bool = if (root.get("enable_mtp")) |v|
        (v == .bool and v.bool)
    else
        defaultEnableMtp(lm.mtp != null, dsv4DraftStages(lm));
    if (enable_mtp and lm.mtp == null and !dsv4DraftStages(lm)) enable_mtp = false;

    enable_mtp = admitMtpForCtx(enable_mtp, prompt_ids.len);

    // Adaptive spec-decode gate (Anthropic path; mirrors chat-completions).
    if ((enable_pld and !pld_explicit_in_json) or (enable_drafter and !drafter_explicit_in_json)) {
        const score = pld_index.ngramRepeatScore(allocator, prompt_ids, 3) catch 1.0;
        if (score < spec_gate_threshold) {
            // Recall exemption — same rule as the other surfaces: the record
            // can draft what earlier requests wrote, invisible to the prompt's
            // score; realized acceptance (yield gate + landing rates) governs, and only
            // requests whose prompt tail the record actually holds are exempted
            // (promptMayDraft): arming PLD otherwise pays its mode overhead for nothing.
            const recall_armed = recallGateExempts(stream, lm.tokenizer, prompt_ids);
            if (enable_pld and !pld_explicit_in_json and !recall_armed) {
                log.info("  pld=disabled (ngram-score={d:.3} < gate threshold {d:.3})\n", .{ score, spec_gate_threshold });
                enable_pld = false;
            }
            // A DFlash drafter is exempt: its runtime yield gate disables on
            // REALIZED acceptance after `DFLASH_GATE_WARMUP` rounds (8 wasted
            // verifies at worst), strictly better evidence than a prompt-time heuristic
            // that cannot see output echo — and llmprobe/bench bodies cannot
            // carry enable_drafter:true. The gemma cross-attention drafter
            // (0.55x measured on novel) keeps the gate.
            if (enable_drafter and !drafter_explicit_in_json and lm.dflash == null) {
                log.info("  drafter=disabled (ngram-score={d:.3} < gate threshold {d:.3})\n", .{ score, spec_gate_threshold });
                enable_drafter = false;
            }
        }
        // Heavy-echo MTP->PLD routing retired (see the NOTE at the
        // chat-completions site): MTP wins whenever loaded.
    }

    // Context size enforcement
    const effective_ctx = getEffectiveContextLength(config);
    if (prompt_ids.len > effective_ctx) {
        log.warn("POST /v1/messages -> 400 (prompt {d} tokens exceeds ctx_size {d})\n", .{ prompt_ids.len, effective_ctx });
        countRejected();
        var ovf_buf: @import("../http/errors.zig").OverflowBuf = undefined;
        try sendAnthropicError(allocator, stream, "invalid_request_error", contextOverflowMessage(&ovf_buf, prompt_ids.len, effective_ctx), 400);
        return;
    }

    // Clamp max_tokens first: the memory guard bills the reserved generation headroom, and an
    // omitted max_tokens is the maxInt(u32)/4 sentinel.
    const effective_max_tokens = clampMaxTokens(max_tokens, prompt_ids.len, effective_ctx);

    // Check if attention computation would exceed GPU memory.
    if (!try checkAttentionMemory(allocator, stream, prompt_ids, effective_max_tokens, config, true, kv_quant_override, lm, enable_mtp, mm.bytes(config))) return;

    log.info("  prompt={d} tokens, max_gen={d}, ctx={d}\n", .{ prompt_ids.len, effective_max_tokens, effective_ctx });

    const eos_slice = config.eosTokenSlice();
    var sampling = request_mod.SamplingParams{
        .temperature = temperature,
        .thinking_temperature = sampled.thinking_temperature,
        .top_p = top_p,
        .top_k = top_k,
        .min_p = min_p,
        .repeat_penalty = sampled.repeat_penalty,
        .presence_penalty = sampled.presence_penalty,
        .frequency_penalty = sampled.frequency_penalty,
        .seed = seed,
        .suppress_cjk = suppress_cjk,
        .suppress_tokens = thinking.suppressTokens(v15, has_tools),
    };

    // Grammar-constrained sampling for `output_config.format` json_schema —
    // the chat-completions block, same lifetime rule: the SchemaConstraint
    // must NOT be moved (the embedded Constraint holds pointers into it).
    var sc: request_mod.SchemaConstraint = undefined;
    var sc_init = false;
    defer if (sc_init) sc.deinit();
    if (output_cfg.schema) |sv| {
        if (has_tools) {
            log.info("[grammar] skipped JSON schema mask while tools are available (tool calls must remain reachable)\n", .{});
        } else {
            const tb = try lm.grammarTokenBytes(allocator, stream.io);
            if (sc.initFromValue(allocator, sv, tb)) {
                sc_init = true;
                var deferred = false;
                if (schema_proto_active) {
                    sc.deferWithProtocol(&schema_proto);
                    deferred = schema_proto.startState().phase != .json_body;
                }
                sampling.constraint = &sc.constraint;
                if (deferred) {
                    log.info("[grammar] deferring JSON schema until the reasoning boundary (vocab={d}, mask={d}b)\n", .{ tb.bytes.len, sc.mask_buf.len });
                } else {
                    log.info("[grammar] enforcing JSON schema from token 0 (vocab={d}, mask={d}b)\n", .{ tb.bytes.len, sc.mask_buf.len });
                }
            } else |err| {
                log.warn("[grammar] schema parse failed ({s}); falling back to prompt-only enforcement\n", .{@errorName(err)});
            }
        }
    }

    var think_bound: ?request_mod.ThinkBound = if (v15)
        if (enable_thinking and reasoning_budget >= 0 and sampling.constraint == null) try tekkenThinkBound(allocator, reasoning_budget) else null
    else
        armThinkBound(allocator, lm, tok, prompt_ids, enable_thinking, reasoning_budget);
    defer if (think_bound) |tb| allocator.free(tb.forced);
    const surface_budget: i32 = if (thinking.disabled) 0 else if (!v15 and think_bound != null) -1 else reasoning_budget;
    if (think_bound) |*tb| sampling.think_bound = tb;
    if (sampled.thinking_temperature) |tt| if (think_bound != null) log.info("  thinking_temp={d:.2} (answer={d:.2})\n", .{ tt, temperature });

    var tool_force = if (v15 and forced_tool != null)
        try tekkenToolForce(allocator, tok, forced_tool.?)
    else
        armToolForce(allocator, lm, tok, prompt_ids, forced_tool);
    defer if (tool_force) |tf| allocator.free(tf.forced);
    if (tool_force) |*tf| sampling.tool_force = tf;
    // One token per tick: no draft round can carry the turn past the forced opener.
    if (tool_force != null) {
        enable_pld = false;
        enable_drafter = false;
        enable_mtp = false;
    }

    // Hand vision ownership to the sub-handler (slot takes it on submit).
    const sub_ve = mm.embeddings;
    mm.embeddings = null;
    const sub_mrope = mm.mrope;
    mm.mrope = .{}; // ownership transferred to the sub-handler → slot
    if (is_stream) {
        handleAnthropicStreaming(allocator, stream, lm, tok, prompt_ids, effective_max_tokens, sampling, eos_slice, stop_sequences.items, model_name, has_tools, tools_json, allow_parallel_tools, enable_thinking, surface_budget, @intCast(prompt_ids.len), enable_pld, enable_drafter, enable_mtp, allow_batch_mtp, sub_ve, mm.media, sub_mrope, cache_key, kv_quant_override, kv_attn_explicit, tokenize_ns) catch |err| {
            logStreamError(err);
            sendGenerationError(allocator, stream, err, .anthropic) catch {};
        };
    } else {
        handleAnthropicNonStreaming(allocator, stream, lm, tok, prompt_ids, effective_max_tokens, sampling, eos_slice, stop_sequences.items, model_name, has_tools, tools_json, allow_parallel_tools, enable_thinking, surface_budget, @intCast(prompt_ids.len), enable_pld, enable_drafter, enable_mtp, allow_batch_mtp, sub_ve, mm.media, sub_mrope, cache_key, kv_quant_override, kv_attn_explicit, tokenize_ns) catch |err| {
            log.err("  -> {s}\n", .{@errorName(err)});
            sendGenerationError(allocator, stream, err, .anthropic) catch {};
        };
    }
}

fn handleAnthropicNonStreaming(
    allocator: std.mem.Allocator,
    stream: *Conn,
    lm: *LoadedModel,
    tok: *const Tokenizer,
    prompt_ids: []const u32,
    max_tokens: u32,
    sampling: request_mod.SamplingParams,
    eos_token_ids: []const u32,
    stop_sequences: []const []const u8,
    model_name: []const u8,
    has_tools: bool,
    /// OpenAI-shape tools JSON (for bare-args tool-call inference); null when
    /// the request defined no tools.
    tools_json: ?[]const u8,
    /// false = client set parallel_tool_calls:false (Anthropic:
    /// tool_choice.disable_parallel_tool_use) — at most one call per response.
    allow_parallel_tools: bool,
    enable_thinking: bool,
    reasoning_budget: i32,
    prompt_token_count: u32,
    enable_pld: bool,
    enable_drafter: bool,
    enable_mtp: bool,
    allow_batch_mtp: bool,
    vision_embeddings: ?mlx.mlx_array,
    media: []const MediaSpan,
    mrope: MropeData,
    cache_key: u64,
    /// Wave 1.A: per-request KV-quant override.
    kv_quant_override: ?kv_quant.KVQuantConfig,
    kv_attn_explicit: ?bool,
    /// Iteration 1 instrumentation: nanoseconds of render+tokenize measured
    /// by the parent handleAnthropicMessages. Threaded through so the
    /// non-streaming response carries `timings.tokenize_ms`.
    tokenize_ns: u64,
) !void {
    // Vision-array ownership: nulled below before scheduler.submit so the
    // early-return defer doesn't double-free.
    var ve_local = vision_embeddings;
    defer {
        if (ve_local) |arr| _ = mlx.mlx_array_free(arr);
    }

    var timer = Stopwatch.init(stream.io);

    // Speculative decoding dispatch — same `requestSpecModes` as
    // chat-completions (DFlash > MTP > drafter > PLD).
    const spec = requestSpecModes(enable_pld, enable_drafter, enable_mtp, lm.drafter != null, lm.dflash != null, mtpCapable(lm), sampling.shapesLogits(), 0, requestHasCompany());
    const use_mtp = spec.use_mtp or spec.use_mtp_standby;
    const use_drafter = spec.use_drafter;
    const use_pld = spec.use_pld;

    // Anthropic responses never carry logprobs (the API doesn't expose
    // them). Vision-bearing requests transfer ownership of `ve_local` into
    // the slot.
    const slot_ve: ?mlx.mlx_array = blk: {
        const v = ve_local;
        ve_local = null;
        break :blk v;
    };
    // M-RoPE: Anthropic path uses scalar-RoPE fallback for now (faithful M-RoPE
    // wired for /v1/chat/completions; see computeQwenMrope). Qwen image requests
    // still decode correctly — M-RoPE refines spatial grounding only.
    // Propagates to `handleAnthropicMessages`' one error arm, shared with the streaming twin.
    const result = try nonStreamingViaScheduler(allocator, http_server.launch().global_scheduler.?, lm, tok, prompt_ids, prompt_ids, max_tokens, sampling, eos_token_ids, 0, has_tools, enable_thinking, use_pld, use_drafter, use_mtp, allow_batch_mtp, getTimeoutNs(), slot_ve, media, cache_key, mrope, 0, false, kv_quant_override, kv_attn_explicit, null, stream);
    defer allocator.free(result.text);
    defer allocator.free(result.token_ids);

    const response = try formatAnthropicResult(allocator, stream.io, lm, tok, result, sampling, promptOpensThink(allocator, lm, tok, prompt_ids), stop_sequences, model_name, has_tools, tools_json, allow_parallel_tools, reasoning_budget, prompt_token_count, tokenize_ns, timer.read() / std.time.ns_per_ms);
    defer allocator.free(response);
    try sendResponse(stream, "200 OK", "application/json", response);
}

// Both deliveries consume the same token IDs. Only the visible channel can match a
// client stop, and neither a partial UTF-8 scalar nor a possible stop prefix goes out.
pub const TekkenReply = struct {
    arena: std.mem.Allocator,
    has_tools: bool,
    stops: []const []const u8,
    budget: i32,
    reply: mistral5.Reply = .{ .strict_controls = true },
    text_sent: usize = 0,
    thought_sent: usize = 0,
    thinking_tokens: u32 = 0,
    matched: ?[]const u8 = null,

    const Delta = union(enum) { text: []const u8, thinking: []const u8, none };

    pub fn feed(self: *TekkenReply, id: u32, piece: []const u8) !Delta {
        const stops_mod = @import("../chat/stops.zig");
        const incomplete = @import("format.zig").utf8TrailingIncomplete;
        switch (try self.reply.feed(self.arena, id, piece, self.has_tools)) {
            .reasoning => {
                self.thinking_tokens += 1;
                if (self.budget >= 0 and self.thinking_tokens > self.budget) return .none;
                const thought = self.reply.reasoning.items;
                const end = thought.len - incomplete(thought);
                const bytes = thought[self.thought_sent..end];
                self.thought_sent = end;
                return if (bytes.len == 0) .none else .{ .thinking = bytes };
            },
            .content => {
                const text = self.reply.content.items;
                var end = text.len;
                if (stops_mod.stopSequenceCut(text[self.text_sent..], piece.len, self.stops)) |cut| {
                    end = self.text_sent + cut.index;
                    self.matched = cut.matched;
                } else {
                    end -= stops_mod.stopPrefixTail(text, end - self.text_sent, self.stops);
                    end -= incomplete(text[0..end]);
                }
                const bytes = text[self.text_sent..end];
                self.text_sent = end;
                return if (bytes.len == 0) .none else .{ .text = bytes };
            },
            .marker => {
                // A stop cannot span separate text blocks. Flush complete scalars first.
                if (id != 34) return .none;
                const held = self.tail();
                self.text_sent += held.len;
                return if (held.len == 0) .none else .{ .text = held };
            },
            else => return .none,
        }
    }

    pub fn tail(self: *const TekkenReply) []const u8 {
        if (self.matched != null) return "";
        const text = self.reply.content.items;
        return text[self.text_sent .. text.len - @import("format.zig").utf8TrailingIncomplete(text)];
    }

    pub fn calls(self: *const TekkenReply, allocator: std.mem.Allocator, finish: []const u8, details: ?[]const u8, tools_json: ?[]const u8, parallel: bool) !?[]chat_mod.ParsedToolCall {
        if (!self.has_tools or self.matched != null or !shouldParseToolCalls(details) or !std.mem.eql(u8, finish, "stop")) return null;
        const parsed = try self.reply.calls(self.arena, allocator);
        return @import("../chat/tools/pipeline.zig").finishParsed(allocator, parsed, tools_json, parallel);
    }

    fn decode(self: *TekkenReply, tok: *const Tokenizer, result: request_mod.GenerationResult) !void {
        var piece: std.ArrayList(u8) = .empty;
        var remaining = result.text.len;
        for (result.token_ids) |id| {
            piece.clearRetainingCapacity();
            try tok.decodeAppend(self.arena, id, &piece);
            // Loop trimming shortens the emitted bytes but can retain the original IDs.
            if (piece.items.len > remaining) break;
            remaining -= piece.items.len;
            _ = try self.feed(id, piece.items);
            if (self.matched != null or remaining == 0) break;
        }
        self.reply.content.shrinkRetainingCapacity(self.text_sent + self.tail().len);
        self.reply.reasoning.shrinkRetainingCapacity(self.thought_sent);
    }
};

fn formatAnthropicResult(
    allocator: std.mem.Allocator,
    io: std.Io,
    lm: *LoadedModel,
    tok: *const Tokenizer,
    result: request_mod.GenerationResult,
    sampling: request_mod.SamplingParams,
    opens_think: bool,
    stop_sequences: []const []const u8,
    model_name: []const u8,
    has_tools: bool,
    tools_json: ?[]const u8,
    allow_parallel_tools: bool,
    reasoning_budget: i32,
    prompt_token_count: u32,
    tokenize_ns: u64,
    elapsed_ms: u64,
) ![]u8 {
    const constrained_proto = sampling.constraint != null and sampling.constraint.?.proto != null;
    const native = mistral5.active(tok) and !constrained_proto;
    var pool = std.heap.ArenaAllocator.init(allocator);
    defer pool.deinit();
    var typed = TekkenReply{ .arena = pool.allocator(), .has_tools = has_tools, .stops = stop_sequences, .budget = reasoning_budget };
    var final_text: []const u8 = result.text;
    var matched_stop_seq: ?[]const u8 = null;
    if (native) {
        try typed.decode(tok, result);
        matched_stop_seq = typed.matched;
    } else if (answerStopCut(result.text, result.text.len, stop_sequences, opens_think and !constrained_proto)) |cut| {
        final_text = result.text[0..cut.index];
        matched_stop_seq = cut.matched;
    }
    var finish_reason = try anthropicRunFinish(false, matched_stop_seq != null, result.finish_reason);

    // Merge re-opened mid-text thought channels into the leading block so the
    // split/parse below never leaks raw tags (Gemma 12B re-opens channels
    // mid-turn). A span-routed constrained response skips this: its payload
    // is authoritative and marker text inside it is DATA.
    var normalized_text: ?[]u8 = null;
    defer if (normalized_text) |n| allocator.free(n);
    if (!native and !constrained_proto) {
        normalized_text = try chat_mod.normalizeEmbeddedThinkBlocks(allocator, final_text);
        if (normalized_text) |n| final_text = n;
    }

    // Build content blocks array
    var content = std.ArrayList(u8).empty;
    defer content.deinit(allocator);
    try content.append(allocator, '[');

    var block_count: u32 = 0;

    // Thinking block.
    //
    // The split/strip here KEEP unparsed tool markup: unlike every other
    // surface, this path reassigns `final_text` from the result and hands it
    // to parseToolCallsForRequest below. Cutting the markup first would make a
    // real call unparseable. The visible text block is cut at emission instead
    // (`chat_mod.trimLeakedToolMarkup`), which is where the leak matters.
    // Reasoning the model generated is always delivered as a thinking block —
    // except when the request opted out or the delivery budget is zero.
    var routed: ?rp_mod.Delivery = null;
    defer if (routed) |*d| d.deinit(allocator);
    var thinking_tokens: u32 = typed.thinking_tokens;
    {
        const think_split = if (native) typed.reply.split() else try splitConstrainedResponse(allocator, &routed, sampling, final_text, result.constraint_payload_byte, true, opens_think);
        // Reasoning is never fed back to the parser, so it is cut here.
        const split_reasoning: ?[]const u8 = if (think_split.reasoning_content) |r| blk: {
            const t = if (has_tools and !native) chat_mod.trimLeakedToolMarkup(r) else r;
            if (t.len == 0) break :blk null;
            // Usage includes generated reasoning even when delivery is capped.
            if (!native) thinking_tokens = countTextTokens(allocator, lm, tok, t);
            break :blk if (reasoning_budget == 0) null else t;
        } else null;
        if (split_reasoning) |reasoning| {
            // Apply budget truncation
            var truncated_reasoning = reasoning;
            var trunc_allocated = false;
            defer if (trunc_allocated) allocator.free(truncated_reasoning);
            if (!native and reasoning_budget >= 0) {
                const r_ids = try tok.encode(allocator, reasoning);
                defer allocator.free(r_ids);
                const budget_usize: usize = @intCast(reasoning_budget);
                if (r_ids.len > budget_usize) {
                    truncated_reasoning = try tok.decode(allocator, r_ids[0..budget_usize], false);
                    trunc_allocated = true;
                }
            }
            const esc_r = try jsonEscape(allocator, truncated_reasoning);
            defer allocator.free(esc_r);
            const thinking_block = try std.fmt.allocPrint(allocator,
                \\{{"type":"thinking","thinking":{s},"signature":"mlx-serve-local"}}
            , .{esc_r});
            defer allocator.free(thinking_block);
            try content.appendSlice(allocator, thinking_block);
            block_count += 1;
        }
        final_text = think_split.content;
    }

    // Check for tool calls
    if (has_tools and shouldParseToolCalls(result.finish_details)) {
        const found_calls = if (native)
            try typed.calls(allocator, finish_reason, result.finish_details, tools_json, allow_parallel_tools)
        else
            try parseToolCallsForRequest(allocator, final_text, tools_json, allow_parallel_tools);
        if (found_calls) |tool_calls| {
            defer {
                for (tool_calls) |tc| {
                    allocator.free(tc.name);
                    allocator.free(tc.arguments);
                }
                allocator.free(tool_calls);
            }

            var tu_perf_buf: [160]u8 = undefined;
            const tu_perf = formatPerfBracket(&tu_perf_buf, result.prompt_tokens, result.cached_tokens, result.completion_tokens, result.prefill_ns, result.decode_ns);
            log.info("  <- {d}+{d} tokens ({d}ms) [{s}] [tool_use: {d}]\n", .{
                result.prompt_tokens, result.completion_tokens, elapsed_ms, tu_perf, tool_calls.len,
            });

            // The same pre-markup text the stream flushes as a text delta.
            const tu_preamble = if (native) final_text else visibleToolPreamble(chat_mod.trimLeakedToolMarkup(final_text));
            if (tu_preamble.len > 0) {
                if (block_count > 0) try content.append(allocator, ',');
                const esc_pre = try jsonEscape(allocator, tu_preamble);
                defer allocator.free(esc_pre);
                const pre_block = try std.fmt.allocPrint(allocator,
                    \\{{"type":"text","text":{s}}}
                , .{esc_pre});
                defer allocator.free(pre_block);
                try content.appendSlice(allocator, pre_block);
                block_count += 1;
            }

            // Emit tool_use content blocks
            for (tool_calls) |tc| {
                if (block_count > 0) try content.append(allocator, ',');
                const tc_id = try responses_mod.makeId(io, allocator, "toolu");
                defer allocator.free(tc_id);
                const esc_name = try jsonEscape(allocator, tc.name);
                defer allocator.free(esc_name);
                const tc_block = try std.fmt.allocPrint(allocator,
                    \\{{"type":"tool_use","id":"{s}","name":{s},"input":{s}}}
                , .{ tc_id, esc_name, tc.arguments });
                defer allocator.free(tc_block);
                try content.appendSlice(allocator, tc_block);
                block_count += 1;
            }
            finish_reason = toolCallFinishReason(finish_reason);
        } else {
            // No tool calls — emit text block. Nothing parsed, so any tool
            // markup still in here is unparsed wreckage: cut it at emission.
            if (block_count > 0) try content.append(allocator, ',');
            const esc_text = try jsonEscape(allocator, if (native or routed != null) final_text else chat_mod.trimLeakedToolMarkup(final_text));
            defer allocator.free(esc_text);
            const text_block = try std.fmt.allocPrint(allocator,
                \\{{"type":"text","text":{s}}}
            , .{esc_text});
            defer allocator.free(text_block);
            try content.appendSlice(allocator, text_block);
        }
    } else {
        // No tools — emit text block
        if (block_count > 0) try content.append(allocator, ',');
        const esc_text = try jsonEscape(allocator, if (native or routed != null or !has_tools) final_text else chat_mod.trimLeakedToolMarkup(final_text));
        defer allocator.free(esc_text);
        const text_block = try std.fmt.allocPrint(allocator,
            \\{{"type":"text","text":{s}}}
        , .{esc_text});
        defer allocator.free(text_block);
        try content.appendSlice(allocator, text_block);
    }

    try content.append(allocator, ']');

    const stop_reason = anthropicStopReason(finish_reason, matched_stop_seq);
    // Echo the matched sequence exactly when the reason is "stop_sequence".
    const echo_stop_seq = std.mem.eql(u8, stop_reason, "stop_sequence");
    const stop_seq_json: []const u8 = if (echo_stop_seq) try jsonEscape(allocator, matched_stop_seq.?) else "null";
    defer if (echo_stop_seq) allocator.free(stop_seq_json);
    var perf_buf: [160]u8 = undefined;
    const perf = formatPerfBracket(&perf_buf, result.prompt_tokens, result.cached_tokens, result.completion_tokens, result.prefill_ns, result.decode_ns);
    log.info("  <- {d}+{d} tokens ({d}ms) [{s}] [{s}]\n", .{
        result.prompt_tokens, result.completion_tokens, elapsed_ms, perf, stop_reason,
    });

    // Anthropic spec doesn't standardize a `timings` field; we attach one as
    // an extension (mirrors what /v1/chat/completions already does) so bench
    // tooling can read tokenize_ms / prompt_ms / predicted_ms from either
    // surface without re-implementing the SSE accumulator.
    const timings_obj = try formatTimingsObject(allocator, result.prompt_tokens, result.cached_tokens, result.completion_tokens, result.prefill_ns, result.decode_ns, tokenize_ns);
    defer allocator.free(timings_obj);
    const timings_field = if (timings_obj.len > 0)
        try std.fmt.allocPrint(allocator, ",\"timings\":{s}", .{timings_obj})
    else
        try allocator.alloc(u8, 0);
    defer allocator.free(timings_field);

    const usage = try formatAnthropicUsage(allocator, prompt_token_count, result.completion_tokens, result.cached_tokens, thinking_tokens);
    defer allocator.free(usage);
    return std.fmt.allocPrint(allocator,
        \\{{"id":"msg_{d}","type":"message","role":"assistant","content":{s},"model":"{s}","stop_reason":"{s}","stop_sequence":{s},"usage":{s}{s}}}
    , .{
        nowMs(io),
        content.items,
        model_name,
        stop_reason,
        stop_seq_json,
        usage,
        timings_field,
    });
}

// ── tests ──

test "anthropicStopReason: a matched client stop sequence reports stop_sequence, truncation stays honest" {
    // Anthropic spec: when a CLIENT stop sequence cut the text, stop_reason is
    // "stop_sequence" (with the matched string echoed) — that's how callers
    // learn WHICH stop fired. But it never masks the other reasons: a
    // max_tokens cut stays "max_tokens" (clients key truncation recovery on
    // it), a parsed tool call stays "tool_use".
    try std.testing.expectEqualStrings("stop_sequence", anthropicStopReason("stop", "beta"));
    try std.testing.expectEqualStrings("end_turn", anthropicStopReason("stop", null));
    try std.testing.expectEqualStrings("max_tokens", anthropicStopReason("length", "beta"));
    try std.testing.expectEqualStrings("tool_use", anthropicStopReason("tool_calls", "beta"));
}

test "memory refusal Anthropic body carries a reason" {
    const body = try buildAnthropicErrorBody(std.testing.allocator, "invalid_request_error", "prompt does not fit", "memory_refused");
    defer std.testing.allocator.free(body);
    try std.testing.expectEqualStrings(
        "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"prompt does not fit\",\"reason\":\"memory_refused\"}}",
        body,
    );
}

test "Anthropic errors without a reason preserve their existing body bytes" {
    const body = try buildAnthropicErrorBody(std.testing.allocator, "invalid_request_error", "the prompt encodes to no tokens", null);
    defer std.testing.allocator.free(body);
    try std.testing.expectEqualStrings(
        "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"the prompt encodes to no tokens\"}}",
        body,
    );
}

test "anthropicRunFinish: a slot aborted under a connected client is a shutdown, other endings keep their reason" {
    try std.testing.expectError(error.Shutdown, anthropicRunFinish(false, false, "abort"));
    try std.testing.expectEqualStrings("client_disconnect", try anthropicRunFinish(true, false, "abort"));
    try std.testing.expectEqualStrings("stop", try anthropicRunFinish(false, true, "abort"));
    try std.testing.expectEqualStrings("stop", try anthropicRunFinish(false, false, "stop"));
    try std.testing.expectEqualStrings("length", try anthropicRunFinish(false, false, "length"));
}

test "Mistral5 Anthropic effort defaults to low unless thinking or effort is requested" {
    var pool = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer pool.deinit();
    const a = pool.allocator();
    for ([_]struct { []const u8, []const u8, bool }{
        .{ "{}", "low", false },
        .{ "{\"thinking\":{\"type\":\"enabled\"}}", "high", false },
        .{ "{\"thinking\":{\"type\":\"adaptive\"}}", "high", false },
        .{ "{\"thinking\":{\"type\":\"disabled\"}}", "low", true },
        .{ "{\"thinking\":{\"type\":\"disabled\"},\"output_config\":{\"effort\":\"max\"}}", "low", true },
        .{ "{\"output_config\":{\"effort\":\"off\"}}", "low", true },
        .{ "{\"output_config\":{\"effort\":\"max\"}}", "max", false },
        .{ "{\"thinking\":{\"type\":\"enabled\"},\"output_config\":{\"effort\":\"low\"}}", "low", false },
    }) |case| {
        const root = (try std.json.parseFromSliceLeaky(std.json.Value, a, case[0], .{})).object;
        const word = parseAnthropicOutputConfig(root).effort;
        const v15 = thinkingOptions(root, true).resolve(.{}, word, true, -1);
        try std.testing.expectEqualStrings(case[1], mistral5.effort(v15.effort, !v15.enable));
        try std.testing.expectEqualSlices(u32, if (case[2]) &.{ 34, 9, 32, 33 } else &.{}, v15.suppressTokens(true, false));
        try std.testing.expectEqualSlices(u32, if (case[2]) &.{34} else &.{}, v15.suppressTokens(true, true));
        const generic = thinkingOptions(root, false).resolve(.{}, word, true, -1);
        try std.testing.expectEqual(!case[2], generic.enable);
        try std.testing.expectEqual(case[2], generic.disabled);
        try std.testing.expectEqual(0, generic.suppressTokens(false, false).len);
        if (case[2]) try std.testing.expectEqualStrings("none", generic.effort.?);
    }
}

test "Mistral5 Anthropic turns keep system, history, function schema, thinking and effort" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try mistral5.makeTestTekkenTokenizer(t.allocator);
    defer tok.deinit();
    const body =
        \\{"system":[{"type":"text","text":"one"},{"type":"text","text":"two"}],
        \\"thinking":{"type":"enabled","budget_tokens":1024},"output_config":{"effort":"max"},
        \\"tools":[{"name":"read","description":"file","input_schema":{"type":"object","required":["p"]}}],
        \\"messages":[{"role":"user","content":"start"},
        \\{"role":"assistant","content":[{"type":"thinking","thinking":"plan"},{"type":"text","text":"ok"},{"type":"tool_use","id":"a","name":"read","input":{"p":"x"}}]},
        \\{"role":"user","content":[{"type":"tool_result","tool_use_id":"a","content":[{"type":"text","text":"done"}]},{"type":"text","text":"next"}]}]}
    ;
    const root = (try std.json.parseFromSliceLeaky(std.json.Value, a, body, .{})).object;
    var media = RequestMedia.init(t.allocator);
    defer media.deinit();
    const msgs = try parseMessages(a, root, &media, .{}, true);
    const tools = try buildOpenAIToolsJson(a, root.get("tools").?.array);
    const cfg = parseAnthropicOutputConfig(root);
    const opts = thinkingOptions(root, true);
    try t.expectEqual(true, opts.enabled.?);
    try t.expectEqual(1024, opts.budget.?);
    const ids = try renderTekken(a, &tok, msgs.items, tools, opts.resolve(.{}, cfg.effort, false, -1), cfg.schema, false);
    const decoded = try tok.decode(a, ids, false);
    try t.expectEqualStrings(
        \\<s>[SYSTEM_PROMPT]one
        \\two[/SYSTEM_PROMPT][AVAILABLE_TOOLS][{"type": "function", "function": {"name": "read", "description": "file", "parameters": {"type": "object", "required": ["p"]}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS][INST]start[/INST][THINK]plan[/THINK]ok[TOOL_CALLS]read[ARGS]{"p": "x"}</s>[TOOL_RESULTS]done[/TOOL_RESULTS][INST]next[/INST]
    , decoded);
    const disabled = (try std.json.parseFromSliceLeaky(std.json.Value, a,
        \\{"thinking":{"type":"disabled"},"output_config":{"format":{"type":"json_schema","schema":{"type":"object"}}}}
    , .{})).object;
    const schema = parseAnthropicOutputConfig(disabled).schema;
    const off = thinkingOptions(disabled, true).resolve(.{}, null, false, -1);
    const low = try renderTekken(a, &tok, msgs.items[0..2], null, off, schema, false);
    const omitted = try renderTekken(a, &tok, msgs.items[0..2], null, .{ .enable = false }, schema, false);
    try t.expectEqualSlices(u32, omitted, low[0 .. low.len - 2]);
    const partial = try renderTekken(a, &tok, msgs.items[0..3], null, off, null, true);
    const original = try mistral5.render(a, &tok, msgs.items[0..3], null, "low", null, true);
    try t.expectEqualSlices(u32, original, partial);
    try t.expectEqualSlices(u32, &.{ 34, 35 }, low[low.len - 2 ..]);
    try t.expect(std.mem.indexOf(u8, try tok.decode(a, low, false), "{\"json_schema\": {\"type\": \"object\"}, \"reasoning_effort\": \"low\"}") != null);
    try t.expectError(error.MissingUser, renderTekken(a, &tok, msgs.items[0..1], null, .{ .enable = true }, null, false));
}

test "Mistral5 Anthropic base64 images in user and tool blocks keep ordered Pixtral spans" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try mistral5.makeTestTekkenTokenizer(t.allocator);
    defer tok.deinit();
    const url = try @import("../media/request_media.zig").solidPngUrl(a, 2, 1, .{ 10, 20, 30, 255 });
    const img = try std.json.Stringify.valueAlloc(a, .{ .type = "image", .source = .{ .type = "base64", .media_type = "image/png", .data = url["data:image/png;base64,".len..] } }, .{});
    const body = try std.fmt.allocPrint(a,
        \\{{"messages":[{{"role":"user","content":[{{"type":"text","text":"z"}},{{"type":"text","text":"a"}},{s},{{"type":"text","text":"b[IMG]"}}]}},
        \\{{"role":"assistant","content":[{{"type":"tool_use","id":"a","name":"snap"}}]}},
        \\{{"role":"user","content":[{{"type":"tool_result","tool_use_id":"a","content":[{{"type":"text","text":"c"}},{s},{{"type":"text","text":"d"}},{{"type":"text","text":"e"}}]}}]}}]}}
    , .{ img, img });
    const root = (try std.json.parseFromSliceLeaky(std.json.Value, a, body, .{})).object;
    var media = RequestMedia.init(t.allocator);
    defer media.deinit();
    const msgs = try parseMessages(a, root, &media, .{ .mode = .plugin_rgb }, true);
    const ids = try renderTekken(a, &tok, msgs.items, null, .{ .enable = true }, null, false);
    const ph = @import("../media/placeholders.zig");
    const items = try ph.collectMediaItems(a, msgs.items);
    try t.expectEqual(2, items.len);
    try t.expectEqual(2, items[0].image[0].width);
    const cfg = @import("../../sdk/config/model.zig").ModelConfig{ .image_token_id = 10 };
    const out = try ph.expandRuns(a, ids, items, &.{ &.{ 10, 12, 10, 13 }, &.{ 10, 13 } }, &.{ 101, 103 }, .{ .config = &cfg });
    try t.expectEqual(2, out.media.len);
    try t.expectEqual(101, out.media[0].key);
    try t.expectEqual(103, out.media[1].key);
    const i = out.media[0].start;
    const j = out.media[1].start;
    try t.expectEqualSlices(u32, &.{ 1122, 1010, 1097, 10, 12, 10, 13, 1098 }, out.ids[i - 3 .. i + 5]);
    try t.expectEqualSlices(u32, &.{ 1099, 10, 13, 1100, 1010, 1101 }, out.ids[j - 1 .. j + 5]);
    const generic = try parseMessages(a, root, &media, .{ .mode = .plugin_rgb }, false);
    try t.expect(generic.items[0].parts == null and generic.items[2].parts == null);
    try t.expectEqualStrings("z\na\nb[IMG]", generic.items[0].content);
}

test "Mistral5 Anthropic nonstream delivers typed content, stop reasons and distinct tool IDs" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try mistral5.makeTestTekkenTokenizer(t.allocator);
    defer tok.deinit();
    var lm: LoadedModel = undefined;
    lm.engine = null;
    const Case = struct {
        raw: []const u8,
        finish: []const u8 = "stop",
        reason: []const u8,
        text: []const u8,
        calls: usize = 0,
        parallel: bool = true,
        detail: ?[]const u8 = null,
    };
    const calls = "[TOOL_CALLS]read[CALL_ID]foreign[ARGS]{\"n\":1}[TOOL_CALLS]next[ARGS]{}";
    for ([_]Case{
        .{ .raw = "yes" ++ calls, .text = "yes", .reason = "tool_use", .calls = 2 },
        .{ .raw = "yes" ++ calls, .text = "yes", .reason = "tool_use", .calls = 1, .parallel = false },
        .{ .raw = "ok", .text = "ok", .reason = "end_turn" },
        .{ .raw = "a[TOOL_CALLS]read[ARGS]{", .text = "a", .reason = "max_tokens", .finish = "length" },
        .{ .raw = "goSTOP" ++ calls, .text = "go", .reason = "stop_sequence" },
        .{ .raw = "go" ++ calls, .text = "go", .reason = "end_turn", .detail = "repetition_loop" },
    }) |c| {
        const raw = try std.mem.concat(a, u8, &.{ "[THINK]planSTOP[/THINK][ARGS][MODEL_SETTINGS]", c.raw });
        const ids = try tok.encode(a, raw);
        const result = request_mod.GenerationResult{
            .token_ids = ids,
            .text = raw,
            .finish_reason = c.finish,
            .finish_details = c.detail,
            .prompt_tokens = 10,
            .completion_tokens = @intCast(ids.len),
            .prefill_tps = 0,
            .decode_tps = 0,
        };
        const json = try formatAnthropicResult(t.allocator, t.io, &lm, &tok, result, .{}, false, &.{"STOP"}, "m", true, null, c.parallel, 4, 10, 0, 0);
        defer t.allocator.free(json);
        const obj = (try std.json.parseFromSliceLeaky(std.json.Value, a, json, .{})).object;
        try t.expectEqualStrings(c.reason, obj.get("stop_reason").?.string);
        if (std.mem.eql(u8, c.reason, "stop_sequence")) try t.expectEqualStrings("STOP", obj.get("stop_sequence").?.string);
        const blocks = obj.get("content").?.array.items;
        try t.expectEqual(2 + c.calls, blocks.len);
        try t.expectEqualStrings("plan", blocks[0].object.get("thinking").?.string);
        try t.expectEqualStrings(c.text, blocks[1].object.get("text").?.string);
        const off = try formatAnthropicResult(a, t.io, &lm, &tok, result, .{}, false, &.{"STOP"}, "m", true, null, c.parallel, 0, 10, 0, 0);
        const visible = (try std.json.parseFromSliceLeaky(std.json.Value, a, off, .{})).object.get("content").?.array.items;
        try t.expectEqual(1 + c.calls, visible.len);
        try t.expectEqualStrings(c.text, visible[0].object.get("text").?.string);
        if (c.calls > 0) {
            try t.expectEqualStrings("tool_use", blocks[2].object.get("type").?.string);
            try t.expectEqualStrings("read", blocks[2].object.get("name").?.string);
            try t.expectEqual(1, blocks[2].object.get("input").?.object.get("n").?.integer);
            const first = blocks[2].object.get("id").?.string;
            try t.expect(std.mem.startsWith(u8, first, "toolu_"));
            if (c.calls == 2) try t.expect(!std.mem.eql(u8, first, blocks[3].object.get("id").?.string));
        }
        try t.expect(std.mem.indexOf(u8, json, "foreign") == null);
    }
}

test "Mistral5 Anthropic visible stops can straddle UTF-8 tokens and incomplete tails" {
    const t = std.testing;
    var pool = std.heap.ArenaAllocator.init(t.allocator);
    defer pool.deinit();
    var r = TekkenReply{ .arena = pool.allocator(), .has_tools = false, .stops = &.{"x\xc3\xa9!"}, .budget = -1 };
    try t.expectEqualStrings("ok", (try r.feed(1001, "okx\xc3")).text);
    try t.expect((try r.feed(1002, "\xa9")) == .none);
    try t.expect((try r.feed(1003, "!more")) == .none);
    try t.expectEqualStrings("x\xc3\xa9!", r.matched.?);
    try t.expectEqualStrings("", r.tail());
    r = .{ .arena = pool.allocator(), .has_tools = false, .stops = &.{"x\xc3\xa9!"}, .budget = -1 };
    try t.expectEqualStrings("ok", (try r.feed(1001, "okx\xc3")).text);
    try t.expectEqualStrings("x", r.tail());
}

test "Mistral5 Anthropic flushes held text before a new thinking block" {
    const t = std.testing;
    var pool = std.heap.ArenaAllocator.init(t.allocator);
    defer pool.deinit();
    var r = TekkenReply{ .arena = pool.allocator(), .has_tools = false, .stops = &.{"STOP"}, .budget = -1 };
    try t.expectEqualStrings("ok", (try r.feed(1001, "okST")).text);
    const held = try r.feed(34, "[THINK]");
    try t.expect(held == .text);
    try t.expectEqualStrings("ST", held.text);
    try t.expectEqualStrings("plan", (try r.feed(1002, "plan")).thinking);
    _ = try r.feed(35, "[/THINK]");
    try t.expectEqualStrings("OP", (try r.feed(1003, "OP")).text);
    try t.expect(r.matched == null);
    try t.expectEqualStrings("", r.tail());
}

test "Mistral5 Anthropic forced names use literal tokens and a call ends a budgeted thought" {
    const t = std.testing;
    var tok = try mistral5.makeTestTekkenTokenizer(t.allocator);
    defer tok.deinit();
    var force = try tekkenToolForce(t.allocator, &tok, .{ .name = "read" });
    defer t.allocator.free(force.forced);
    try t.expectEqualSlices(u32, &.{ 9, 1114, 1101, 1097, 1100, 32 }, force.due(&.{}, 0, 32).?.tokens);
    const any = try tekkenToolForce(t.allocator, &tok, .any);
    defer t.allocator.free(any.forced);
    try t.expectEqualSlices(u32, &.{9}, any.forced);
    var bound = try tekkenThinkBound(t.allocator, 2);
    defer t.allocator.free(bound.forced);
    bound.observe(&.{ 34, 1010 });
    try t.expect(!bound.due());
    bound.observe(&.{ 34, 1010, 1011 });
    try t.expect(bound.due());
    try t.expectEqualSlices(u32, &.{35}, bound.forced);
    bound.observe(&.{ 34, 1010, 1011, 9, 1012, 32 });
    try t.expect(!bound.in_think and !bound.due());
}

test "Anthropic constrained JSON and generic templates keep their own delivery" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try mistral5.makeTestTekkenTokenizer(t.allocator);
    defer tok.deinit();
    var lm: LoadedModel = undefined;
    lm.engine = null;
    const payload = "{\"data\":\"[THINK]<think>literal</think>[TOOL_CALLS]\"}";
    var result = request_mod.GenerationResult{
        .token_ids = &.{},
        .text = try a.dupe(u8, payload),
        .constraint_payload_byte = 0,
        .finish_reason = "stop",
        .prompt_tokens = 1,
        .completion_tokens = 10,
        .prefill_tps = 0,
        .decode_tps = 0,
    };
    const proto = rp_mod.Protocol.jsonOnly();
    var constraint: request_mod.Constraint = undefined;
    constraint.proto = &proto;
    const json = try formatAnthropicResult(a, t.io, &lm, &tok, result, .{ .constraint = &constraint }, false, &.{}, "m", false, null, true, -1, 1, 0, 0);
    const blocks = (try std.json.parseFromSliceLeaky(std.json.Value, a, json, .{})).object.get("content").?.array.items;
    try t.expectEqual(1, blocks.len);
    try t.expectEqualStrings(payload, blocks[0].object.get("text").?.string);
    tok.pretok_style = .gpt2;
    result.text = try a.dupe(u8, "<think>plan</think>answer");
    const generic = try formatAnthropicResult(a, t.io, &lm, &tok, result, .{}, false, &.{}, "m", false, null, true, -1, 1, 0, 0);
    const parts = (try std.json.parseFromSliceLeaky(std.json.Value, a, generic, .{})).object.get("content").?.array.items;
    try t.expectEqual(2, parts.len);
    try t.expectEqualStrings("plan", parts[0].object.get("thinking").?.string);
    try t.expectEqualStrings("answer", parts[1].object.get("text").?.string);

    const off = try formatAnthropicResult(a, t.io, &lm, &tok, result, .{}, false, &.{}, "m", false, null, true, 0, 1, 0, 0);
    const visible = (try std.json.parseFromSliceLeaky(std.json.Value, a, off, .{})).object.get("content").?.array.items;
    try t.expectEqual(1, visible.len);
    try t.expectEqualStrings("answer", visible[0].object.get("text").?.string);
}

test "Anthropic count_tokens uses the Messages prompt without a generation slot" {
    const t = std.testing;
    const a = t.allocator;
    var tok = try mistral5.makeTestTekkenTokenizer(a);
    defer tok.deinit();
    var cfg: @import("../../sdk/config/model.zig").ModelConfig = .{};
    var chat: chat_mod.ChatConfig = .{
        .allocator = a,
        .chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}{% if tools %}{{ tools[0].function.name }}{% endif %}{% if enable_thinking %}on{% else %}off{% endif %}",
        .bos_token = null,
        .eos_token = null,
        .add_bos_token = false,
    };
    var lm: LoadedModel = undefined;
    lm.tokenizer = &tok;
    lm.chat_config = &chat;
    lm.config = &cfg;
    lm.path = "";
    lm.real_path = "";
    lm.engine = null;
    lm.transformer = null;
    lm.vision_encoder = null;
    lm.tokenize_cache = null;
    const prompt =
        \\{"model":"m","system":[{"type":"text","text":"sys"}],"messages":[{"role":"user","content":"hi"}],
        \\"tools":[{"name":"read","input_schema":{"type":"object"}}],"thinking":{"type":"disabled"}}
    ;
    const expected = try tok.encode(a,
        \\<s>[SYSTEM_PROMPT]sys[/SYSTEM_PROMPT][AVAILABLE_TOOLS][{"type": "function", "function": {"name": "read", "description": "", "parameters": {"type": "object"}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]hi[/INST][THINK][/THINK]
    );
    defer a.free(expected);
    for ([_]struct { body: []const u8, tokens: ?usize }{
        .{ .body = prompt, .tokens = expected.len },
        .{ .body = prompt, .tokens = "syshireadoff".len },
        .{ .body = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"thinking\":{\"type\":\"adaptive\"}}", .tokens = "hion".len },
        .{ .body = "{", .tokens = null },
        .{ .body = "{\"model\":\"m\"}", .tokens = null },
        .{ .body = "{\"model\":\"m\",\"messages\":[]}", .tokens = null },
        .{ .body = "{\"messages\":[{}]}", .tokens = null },
    }, 0..) |case, i| {
        if (i == 1) tok.pretok_style = .gpt2;
        var sv: [2]std.posix.fd_t = undefined;
        try t.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[0]);
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
        try handleAnthropicMessages(a, &conn, case.body, &lm, .count_tokens);
        var buf: [2048]u8 = undefined;
        const n = std.c.recv(sv[1], &buf, buf.len, 0);
        try t.expect(n > 0);
        const reply = buf[0..@intCast(n)];
        if (case.tokens) |count| {
            try t.expect(std.mem.startsWith(u8, reply, "HTTP/1.1 200"));
            var want: [48]u8 = undefined;
            const start = (std.mem.indexOf(u8, reply, "\r\n\r\n") orelse return error.BadResponse) + 4;
            try t.expectEqualStrings(try std.fmt.bufPrint(&want, "{{\"input_tokens\":{d}}}", .{count}), reply[start..]);
        } else {
            try t.expect(std.mem.startsWith(u8, reply, "HTTP/1.1 400"));
            try t.expect(std.mem.indexOf(u8, reply, "\"type\":\"invalid_request_error\"") != null);
        }
    }
}
