/**
 * session-title extension
 *
 * - Generates a short session title once per new session (first non-slash user prompt)
 * - Persists it via pi.setSessionName(title) so it appears in the session picker + header
 * - Keeps the terminal title in sync: "pi — <title>"
 *
 * Title generation happens in an isolated in-process SDK session using a small model.
 *
 * Settings:
 * - Global:  ~/.pi/agent/extensions/session-title/settings.json
 * - Project: <cwd>/.pi/extensions/session-title/settings.json
 *
 * Example settings.json:
 *   { "smallModel": "openai/gpt-4o-mini" }
 */

import type { Api, Model } from "@earendil-works/pi-ai";
import {
	createAgentSession,
	DefaultResourceLoader,
	getAgentDir,
	ModelRuntime,
	SessionManager,
	SettingsManager,
	type AgentSession,
	type AgentSessionEvent,
	type ExtensionAPI,
	type ExtensionCommandContext,
	type ExtensionContext,
} from "@earendil-works/pi-coding-agent";
import * as fs from "node:fs";
import * as path from "node:path";

type SmallModelConfig = {
	smallModel?: string;
};

type SelectedModel = {
	model: string;
	resolvedModel: Model<Api>;
	source: "configured" | "fallback" | "auto";
};

type TextContentPart = {
	type: "text";
	text?: unknown;
};

type SessionEntryLike = {
	type?: string;
	message?: {
		role?: string;
	};
};

const STATUS_KEY = "session-title";
const MAX_GENERATION_ATTEMPTS = 3;
const MAX_STATUS_LENGTH = 120;

function sanitizeTitle(raw: string): string {
	let t = raw.trim();
	// Strip wrapping quotes
	if ((t.startsWith('"') && t.endsWith('"')) || (t.startsWith("'") && t.endsWith("'"))) {
		t = t.slice(1, -1).trim();
	}
	// Collapse whitespace/newlines
	t = t.replace(/\s+/g, " ").trim();
	// Enforce <= 60 chars
	if (t.length > 60) t = t.slice(0, 60).trimEnd();
	return t;
}

function compactSingleLine(raw: string, maxLength = MAX_STATUS_LENGTH): string {
	const text = raw.replace(/\s+/g, " ").trim();
	if (text.length <= maxLength) return text;
	return `${text.slice(0, maxLength - 1).trimEnd()}…`;
}

function extractTextContent(content: unknown): string | undefined {
	if (typeof content === "string") {
		const text = content.trim();
		return text || undefined;
	}
	if (!Array.isArray(content)) return undefined;

	const textParts: string[] = [];
	for (const part of content) {
		const textPart = part as TextContentPart | null;
		if (textPart?.type === "text" && typeof textPart.text === "string" && textPart.text.trim()) {
			textParts.push(textPart.text);
		}
	}

	const joined = textParts.join("").trim();
	return joined || undefined;
}

function getSessionEntries(ctx: ExtensionContext): SessionEntryLike[] {
	return ctx.sessionManager.getEntries() as SessionEntryLike[];
}

function getSessionFile(ctx: ExtensionContext): string | null {
	return ctx.sessionManager.getSessionFile() ?? null;
}

function isSessionNew(ctx: ExtensionContext): boolean {
	const entries = getSessionEntries(ctx);
	// Treat session as "new" if it has no *user* messages yet.
	return !entries.some((entry) => entry.type === "message" && entry.message?.role === "user");
}

function setSessionUi(ctx: ExtensionContext, title: string) {
	// Keep only the terminal title in sync (header already shows session name).
	const t = title.trim() ? title.trim() : "untitled";
	ctx.ui.setStatus(STATUS_KEY, undefined);
	ctx.ui.setTitle(`pi — ${t}`);
}

function setFailureUi(ctx: ExtensionContext, currentName: string | undefined, reason: string) {
	ctx.ui.setTitle(`pi — ${currentName || "untitled"}`);
	ctx.ui.setStatus(STATUS_KEY, `title generation failed: ${compactSingleLine(reason)}`);
}

function readJsonFile<T>(filePath: string): T | undefined {
	try {
		if (!fs.existsSync(filePath)) return undefined;
		const raw = fs.readFileSync(filePath, "utf-8");
		return JSON.parse(raw) as T;
	} catch {
		return undefined;
	}
}

function getSmallModelFromSettings(ctx: ExtensionContext): string | undefined {
	// Extension-specific settings.
	// 1) Global: ~/.pi/agent/extensions/session-title/settings.json
	const globalPath = path.join(getAgentDir(), "extensions", "session-title", "settings.json");
	const globalCfg = readJsonFile<SmallModelConfig>(globalPath);

	// 2) Project: <cwd>/.pi/extensions/session-title/settings.json
	const projectPath = path.join(ctx.cwd, ".pi", "extensions", "session-title", "settings.json");
	const projectCfg = readJsonFile<SmallModelConfig>(projectPath);

	return projectCfg?.smallModel ?? globalCfg?.smallModel;
}

function parseProviderAndId(model: string): { provider: string; id: string } | undefined {
	const idx = model.indexOf("/");
	if (idx <= 0 || idx === model.length - 1) return undefined;
	return { provider: model.slice(0, idx), id: model.slice(idx + 1) };
}

function resolveModelString(ctx: ExtensionContext, modelStr: string): Model<Api> | undefined {
	const parsed = parseProviderAndId(modelStr);
	if (!parsed) return undefined;
	return ctx.modelRegistry.find(parsed.provider, parsed.id);
}

async function canUseModelString(ctx: ExtensionContext, modelStr: string): Promise<boolean> {
	const model = resolveModelString(ctx, modelStr);
	if (!model) return false;

	try {
		const auth = await ctx.modelRegistry.getApiKeyAndHeaders(model);
		return auth.ok && Boolean(auth.apiKey);
	} catch {
		return false;
	}
}

function pickFallbackSmallModelFromAvailable(ctx: ExtensionContext): Model<Api> | undefined {
	const available = ctx.modelRegistry.getAvailable();
	if (!available || available.length === 0) return undefined;

	// Heuristics: prefer tokenized "mini" models, then "flash", then "haiku"
	// (usually cheaper/faster). Match tokens, not raw substrings, so names like
	// "gemini" do not accidentally count as "mini".
	const hasToken = (id: string, token: string) => new RegExp(`(^|[-_/])${token}($|[-_/])`, "i").test(id);
	const score = (id: string) => {
		if (hasToken(id, "mini")) return 0;
		if (hasToken(id, "flash")) return 1;
		if (hasToken(id, "haiku")) return 2;
		return 3;
	};

	const sorted = [...available].sort((a, b) => {
		const sa = score(a.id);
		const sb = score(b.id);
		if (sa !== sb) return sa - sb;
		return `${a.provider}/${a.id}`.localeCompare(`${b.provider}/${b.id}`);
	});

	return sorted[0];
}

async function selectModelForGeneration(ctx: ExtensionContext): Promise<SelectedModel | undefined> {
	const configured = getSmallModelFromSettings(ctx)?.trim();

	if (configured && (await canUseModelString(ctx, configured))) {
		const resolvedModel = resolveModelString(ctx, configured);
		if (resolvedModel) {
			return { model: configured, resolvedModel, source: "configured" };
		}
	}

	const fallback = pickFallbackSmallModelFromAvailable(ctx);
	if (!fallback) return undefined;

	return {
		model: `${fallback.provider}/${fallback.id}`,
		resolvedModel: fallback,
		source: configured ? "fallback" : "auto",
	};
}

function buildTitlePrompt(rawPrompt: string): string {
	return [
		"Generate a short session title (<= 60 chars) for the user prompt below.",
		"Return ONLY the title, no quotes, no markdown.",
		"If the prompt is vague, still produce a concise descriptive title.",
		"",
		"USER PROMPT:",
		rawPrompt,
	].join("\n");
}

function createTitleResourceLoader(cwd: string, settingsManager: SettingsManager) {
	return new DefaultResourceLoader({
		cwd,
		agentDir: getAgentDir(),
		settingsManager,
		noExtensions: true,
		noSkills: true,
		noPromptTemplates: true,
		noThemes: true,
		systemPrompt: "You generate concise session titles. Return only the title text with no quotes or markdown.",
		appendSystemPromptOverride: () => [],
		agentsFilesOverride: () => ({ agentsFiles: [] }),
	});
}

function captureAssistantMessage(event: AgentSessionEvent): { text?: string; error?: string } | undefined {
	if (event.type !== "message_end" || event.message.role !== "assistant") return undefined;

	return {
		text: extractTextContent(event.message.content),
		error:
			typeof event.message.errorMessage === "string" && event.message.errorMessage.trim()
				? event.message.errorMessage.trim()
				: undefined,
	};
}

export default function (pi: ExtensionAPI) {
	let activeSessionKey: string | null = null;
	let generationInFlight = false;
	let generationAttempts = 0;
	let generationRunId = 0;
	let lastGenerationFailure: string | undefined;
	let generationSession: AgentSession | undefined;
	let isNew = true;

	const stopGenerationSession = async () => {
		generationRunId += 1;
		const session = generationSession;
		generationSession = undefined;
		if (!session) return;

		try {
			if (session.isStreaming) await session.abort();
		} catch {
			// ignore
		}

		try {
			session.dispose();
		} catch {
			// ignore
		}
	};

	const renameSession = async (args: unknown, ctx: ExtensionCommandContext) => {
		// In pi, command args are passed as a single string. Be defensive in case older versions passed arrays.
		const argStr =
			typeof args === "string" ? args : Array.isArray(args) ? args.join(" ") : args == null ? "" : String(args);

		await ctx.waitForIdle?.();

		let raw = argStr.trim();
		if (!raw) {
			// Prompt if no args were provided
			if (ctx.hasUI) {
				const entered = await ctx.ui.input("New session title:", "e.g. Refactor auth module");
				if (!entered) return;
				raw = entered.trim();
			}
		}

		if (!raw) {
			const currentName = pi.getSessionName() || "untitled";
			ctx.ui.notify(`Current session name: ${currentName}\nUsage: /rename-session <new-title>`, "info");
			return;
		}

		const sanitized = sanitizeTitle(raw);
		if (!sanitized) {
			ctx.ui.notify("Session title cannot be empty.", "error");
			return;
		}

		await stopGenerationSession();
		generationInFlight = false;
		lastGenerationFailure = undefined;
		pi.setSessionName(sanitized);
		setSessionUi(ctx, sanitized);
		ctx.ui.notify(`Session renamed to: ${sanitized}`, "info");
	};

	pi.registerCommand("rename-session", {
		description: "Rename the current session (updates /resume search)",
		handler: renameSession,
	});

	pi.registerCommand("session-title-debug", {
		description: "Debug session-title extension state",
		handler: async (_args, ctx) => {
			const entries = getSessionEntries(ctx);
			const userMsgCount = entries.filter((entry) => entry.type === "message" && entry.message?.role === "user").length;
			const msgRoles = entries
				.filter((entry) => entry.type === "message" && entry.message?.role)
				.slice(0, 20)
				.map((entry) => entry.message?.role)
				.filter((role): role is string => Boolean(role))
				.join(", ");

			const configured = getSmallModelFromSettings(ctx);
			const configuredUsable = configured ? await canUseModelString(ctx, configured.trim()) : false;
			const selected = await selectModelForGeneration(ctx);

			ctx.ui.notify(
				[
					`sessionFile: ${getSessionFile(ctx) ?? "(memory)"}`,
					`sessionName: ${pi.getSessionName() || "(empty)"}`,
					`generationInFlight: ${generationInFlight}`,
					`generationAttempts: ${generationAttempts}/${MAX_GENERATION_ATTEMPTS}`,
					`lastGenerationFailure: ${lastGenerationFailure ?? "(none)"}`,
					`isNew: ${isSessionNew(ctx)} (userMsgs=${userMsgCount}, totalEntries=${entries.length})`,
					`roles(first20): ${msgRoles || "(none)"}`,
					`session-title.settings.smallModel: ${configured ?? "(unset)"}`,
					`smallModelUsable: ${configuredUsable}`,
					`selectedForGen: ${selected ? `${selected.model} (${selected.source})` : "(none)"}`,
					`availableModels: ${ctx.modelRegistry.getAvailable().map((m) => `${m.provider}/${m.id}`).join(", ") || "(none)"}`,
				].join("\n"),
				"info",
			);
		},
	});

	const syncUiFromName = (ctx: ExtensionContext) => {
		const name = pi.getSessionName();
		setSessionUi(ctx, name ? name : "untitled");
	};

	const resetStateForCurrentSession = async (ctx: ExtensionContext) => {
		await stopGenerationSession();
		generationInFlight = false;
		generationAttempts = 0;
		lastGenerationFailure = undefined;
		activeSessionKey = getSessionFile(ctx);
		isNew = isSessionNew(ctx);
	};

	const finishGenerationFailure = (ctx: ExtensionContext, reason: string) => {
		generationInFlight = false;
		lastGenerationFailure = compactSingleLine(reason);
		setFailureUi(ctx, pi.getSessionName(), lastGenerationFailure);
	};

	const startTitleGeneration = async (rawPrompt: string, ctx: ExtensionContext) => {
		if (generationInFlight) return;
		if (pi.getSessionName()) {
			syncUiFromName(ctx);
			return;
		}
		if (generationAttempts >= MAX_GENERATION_ATTEMPTS) return;

		const selected = await selectModelForGeneration(ctx);
		if (!selected) {
			finishGenerationFailure(ctx, "no usable model available for session title generation");
			return;
		}

		const prompt = buildTitlePrompt(rawPrompt);
		const sessionKeyAtStart = activeSessionKey;
		const runId = generationRunId + 1;
		generationRunId = runId;
		generationAttempts += 1;
		generationInFlight = true;
		lastGenerationFailure = undefined;
		ctx.ui.setStatus(STATUS_KEY, `generating title (${selected.source}, attempt ${generationAttempts}/${MAX_GENERATION_ATTEMPTS})…`);
		ctx.ui.setTitle("pi — generating…");

		let title: string | undefined;
		let failureReason: string | undefined;
		let session: AgentSession | undefined;
		let unsubscribe: (() => void) | undefined;

		try {
			const settingsManager = SettingsManager.inMemory({
				compaction: { enabled: false },
				retry: { enabled: false },
			});
			const resourceLoader = createTitleResourceLoader(ctx.cwd, settingsManager);
			await resourceLoader.reload();

			if (runId !== generationRunId || sessionKeyAtStart !== activeSessionKey) return;

			const modelRuntime = await ModelRuntime.create();
			const created = await createAgentSession({
				cwd: ctx.cwd,
				agentDir: getAgentDir(),
				modelRuntime,
				model: selected.resolvedModel,
				thinkingLevel: "off",
				resourceLoader,
				sessionManager: SessionManager.inMemory(ctx.cwd),
				settingsManager,
				tools: [],
			});
			session = created.session;
			generationSession = session;

			let lastAssistantText: string | undefined;
			let lastError: string | undefined;
			unsubscribe = session.subscribe((event: AgentSessionEvent) => {
				const captured = captureAssistantMessage(event);
				if (!captured) return;
				if (captured.text) lastAssistantText = captured.text;
				if (captured.error) lastError = captured.error;
			});

			await session.prompt(prompt, {
				expandPromptTemplates: false,
				source: "extension",
			});

			title = lastAssistantText ? sanitizeTitle(lastAssistantText) : undefined;
			if (!title) failureReason = lastError ?? "no assistant title found in SDK session output";
		} catch (error) {
			failureReason = error instanceof Error ? error.message : "title generation failed";
		} finally {
			if (unsubscribe) unsubscribe();
			if (generationSession === session) generationSession = undefined;

			try {
				if (session?.isStreaming) await session.abort();
			} catch {
				// ignore
			}

			try {
				session?.dispose();
			} catch {
				// ignore
			}
		}

		if (runId !== generationRunId || sessionKeyAtStart !== activeSessionKey) return;

		generationInFlight = false;

		if (pi.getSessionName()) {
			syncUiFromName(ctx);
			return;
		}

		if (title) {
			lastGenerationFailure = undefined;
			pi.setSessionName(title);
			setSessionUi(ctx, title);
			return;
		}

		finishGenerationFailure(ctx, failureReason ?? "no assistant title found in SDK session output");
	};

	pi.on("session_start", async (_event, ctx) => {
		await resetStateForCurrentSession(ctx);
		ctx.ui.setStatus(STATUS_KEY, undefined);
		syncUiFromName(ctx);
	});

	pi.on("session_shutdown", async () => {
		await stopGenerationSession();
		generationInFlight = false;
	});

	pi.on("input", async (event, ctx) => {
		if (event.source === "extension") return { action: "continue" };

		isNew = isSessionNew(ctx);

		if (!isNew) return { action: "continue" };
		if (generationInFlight) return { action: "continue" };
		if (generationAttempts >= MAX_GENERATION_ATTEMPTS) return { action: "continue" };
		if (pi.getSessionName()) return { action: "continue" };

		const text = event.text ?? "";
		const trimmed = text.trimStart();
		if (!trimmed) return { action: "continue" };
		if (trimmed.startsWith("/")) return { action: "continue" };

		void startTitleGeneration(text, ctx);
		return { action: "continue" };
	});
}
