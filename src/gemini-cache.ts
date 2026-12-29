import { isPlainJsonObject } from './body';

/**
 * Fleet-wide explicit Gemini context caching for high-frequency static system
 * instructions (live meeting notes on gemini-3.1-flash-lite).
 *
 * Privacy: inspects only the static `systemInstruction` in RAM to compute its
 * SHA-256 hash and substitute a Gemini `cachedContents/...` resource name.
 * User transcript `contents` are never logged, stored, or written to KV.
 *
 * Abuse & reliability:
 * - Only caches after seeing the exact `(model, systemInstruction)` hash twice
 *   on an authorized, successful (`geminiResponse.ok`) request from a trusted
 *   caller (licensed payer or established token-verified device).
 * - Hourly creation cap (`MAX_CREATES_PER_HOUR`, enforced in both isolate RAM
 *   and KV) bounds storage rent even across concurrent bursts.
 * - Cache creation runs asynchronously in `ctx.waitUntil()` with a 10s timeout
 *   so cache misses add zero latency to the user's SSE stream and fail open.
 * - Stale/evicted cache 400/403/404 responses transparently evict and retry
 *   once with the original inline `systemInstruction`.
 */

export const EXPLICIT_CACHE_MODELS = new Set(['gemini-3.1-flash-lite']);
export const EXPLICIT_CACHE_FEATURES = new Set([
	'assistant',
	'assistantSubtask',
]);
export const EXPLICIT_CACHE_MAX_BODY_BYTES = 256 * 1024;
/** Live notes SI is 6,236 bytes (~1,566 tok); refs/QA SIs are <2,400 bytes (<1,024 floor). */
export const EXPLICIT_CACHE_MIN_SYSTEM_CHARS = 4_000;
export const EXPLICIT_CACHE_MAX_SYSTEM_CHARS = 32_000;

export const CACHE_TTL_SECONDS = 3600; // 60 minutes (naturally expires to $0 when fleet is idle)
export const CACHE_REFRESH_MARGIN_MS = 10 * 60 * 1000; // base 10 min before expiry
export const CACHE_REFRESH_JITTER_MS = 2 * 60 * 1000; // ±2 min jitter to spread multi-colo refreshes
export const CACHE_USABLE_MARGIN_MS = 30 * 1000; // stop using 30s before expiry (skew buffer)
export const NEGATIVE_CACHE_MS = 10 * 60 * 1000; // back off 10 min if Google rejects a prompt
export const MISS_MEMO_MS = 30 * 1000; // memoize unwarmed prompt misses for 30s per isolate
export const DEAD_CACHE_NAME_MS = 120 * 1000; // reject evicted cache names for 120s against stale KV edge cache
export const MAX_CREATES_PER_HOUR = 12; // normal fleet uses ~1–3/hr across prompt versions
export const CACHE_CREATE_TIMEOUT_MS = 10_000;
const MAX_ISOLATE_ENTRIES = 64;
const MAX_SEEN_ENTRIES = 128;
const MAX_IN_FLIGHT_CREATES = 4;

export interface CachedContentEntry {
	name: string;
	expiresAt: number; // epoch ms
}

export interface ExplicitCacheEnv {
	GEMINI_API_KEY: string;
	TRIAL_USAGE: KVNamespace;
	GEMINI_EXPLICIT_CACHE?: string;
}

export interface PreparedExplicitCache {
	/** Original untouched JSON request text (used on miss or stale-cache retry). */
	rawBody: string;
	/** Rewritten JSON with `cachedContent` replacing `systemInstruction`, or null on miss. */
	rewrittenBody: string | null;
	/** Cache resource name used in `rewrittenBody`, or null on miss. */
	usedCacheName: string | null;
	/** SHA-256 hex key of `(model, systemInstruction)`, or null if body is not cacheable. */
	hash: string | null;
	/** Static system instruction text (RAM-only, used only if background warming runs). */
	systemText: string | null;
	/** Model id (e.g. `gemini-3.1-flash-lite`). */
	model: string;
	/** Whether to warm/refresh the cache in `ctx.waitUntil` once auth + upstream succeed. */
	shouldWarm: boolean;
}

const isolateEntries = new Map<string, CachedContentEntry>();
const isolateFailures = new Map<string, number>(); // hash -> retryAfter epoch ms
const isolateMisses = new Map<string, number>(); // hash -> miss memo expiresAt epoch ms
const deadCacheNames = new Map<string, number>(); // cacheName -> tombstone expiresAt epoch ms
const isolateSeen = new Map<string, number>(); // hash -> count
const inFlightCreates = new Map<string, Promise<void>>();
let isolateCreateHour = '';
let isolateCreateCount = 0;

/** Test helper: reset module-level isolate caches between test cases. */
export function _resetExplicitCacheStateForTest(): void {
	isolateEntries.clear();
	isolateFailures.clear();
	isolateMisses.clear();
	deadCacheNames.clear();
	isolateSeen.clear();
	inFlightCreates.clear();
	isolateCreateHour = '';
	isolateCreateCount = 0;
}

export function isExplicitCacheCandidate(params: {
	method: string;
	model: string;
	feature: string | null;
	contentEncoding: string | null;
	declaredBytes: number;
	envFlag?: string;
}): boolean {
	if (params.envFlag === '0') return false;
	if (params.method !== 'POST') return false;
	if (!EXPLICIT_CACHE_MODELS.has(params.model)) return false;
	if (!params.feature || !EXPLICIT_CACHE_FEATURES.has(params.feature)) {
		return false;
	}
	if (params.contentEncoding) return false;
	if (
		!Number.isFinite(params.declaredBytes) ||
		params.declaredBytes <= 0 ||
		params.declaredBytes > EXPLICIT_CACHE_MAX_BODY_BYTES
	) {
		return false;
	}
	return true;
}

/**
 * Parse a Gemini generateContent JSON body and extract a single-text-part
 * `systemInstruction` eligible for explicit caching. Returns null if the body
 * cannot or should not be rewritten (malformed JSON, already cached, uses
 * tools/toolConfig, snake_case system_instruction, non-text parts, unknown
 * systemInstruction fields, or outside the length window).
 */
export function extractCacheablePayload(
	rawBody: string,
): { parsed: Record<string, unknown>; systemText: string } | null {
	let parsed: unknown;
	try {
		parsed = JSON.parse(rawBody);
	} catch {
		return null;
	}
	if (!isPlainJsonObject(parsed)) return null;
	// Gemini forbids combining cachedContent with tools/toolConfig, another
	// cachedContent, or a duplicate snake_case system_instruction field.
	if (
		parsed.cachedContent !== undefined ||
		parsed.cached_content !== undefined ||
		parsed.system_instruction !== undefined ||
		parsed.tools !== undefined ||
		parsed.toolConfig !== undefined ||
		parsed.tool_config !== undefined
	) {
		return null;
	}

	const si = parsed.systemInstruction;
	if (!isPlainJsonObject(si)) return null;
	// Do not silently drop unknown future fields on systemInstruction.
	if (!Object.keys(si).every((k) => k === 'parts' || k === 'role')) return null;
	const parts = si.parts;
	if (!Array.isArray(parts) || parts.length !== 1) return null;
	const firstPart = parts[0];
	if (!isPlainJsonObject(firstPart)) return null;
	const partKeys = Object.keys(firstPart);
	if (partKeys.length !== 1 || partKeys[0] !== 'text') return null;
	const text = firstPart.text;
	if (typeof text !== 'string') return null;
	if (
		text.length < EXPLICIT_CACHE_MIN_SYSTEM_CHARS ||
		text.length > EXPLICIT_CACHE_MAX_SYSTEM_CHARS
	) {
		return null;
	}
	return { parsed, systemText: text };
}

export async function explicitCacheHash(
	model: string,
	systemText: string,
): Promise<string> {
	const digest = await crypto.subtle.digest(
		'SHA-256',
		new TextEncoder().encode(`${model}\0${systemText}`),
	);
	return [...new Uint8Array(digest)]
		.map((b) => b.toString(16).padStart(2, '0'))
		.join('');
}

function kvCacheKey(hash: string): string {
	return `gemini-cache:v1:${hash}`;
}

function currentUtcHour(now: number): string {
	return new Date(now).toISOString().slice(0, 13); // YYYY-MM-DDTHH
}

function kvCreateBudgetKey(hour: string): string {
	return `gemini-cache-creates:${hour}`;
}

function putIsolateEntry(hash: string, entry: CachedContentEntry): void {
	// Delete-then-set keeps insertion order as LRU rather than FIFO.
	isolateMisses.delete(hash);
	isolateEntries.delete(hash);
	if (isolateEntries.size >= MAX_ISOLATE_ENTRIES) {
		const oldest = isolateEntries.keys().next().value;
		if (oldest !== undefined) isolateEntries.delete(oldest);
	}
	isolateEntries.set(hash, entry);
}

function putIsolateFailure(hash: string, retryAfter: number): void {
	isolateFailures.delete(hash);
	if (isolateFailures.size >= MAX_SEEN_ENTRIES) {
		const oldest = isolateFailures.keys().next().value;
		if (oldest !== undefined) isolateFailures.delete(oldest);
	}
	isolateFailures.set(hash, retryAfter);
}

function putIsolateMiss(hash: string, expiresAt: number): void {
	isolateMisses.delete(hash);
	if (isolateMisses.size >= MAX_SEEN_ENTRIES) {
		const oldest = isolateMisses.keys().next().value;
		if (oldest !== undefined) isolateMisses.delete(oldest);
	}
	isolateMisses.set(hash, expiresAt);
}

function markDeadCacheName(name: string, expiresAt: number): void {
	deadCacheNames.delete(name);
	if (deadCacheNames.size >= MAX_SEEN_ENTRIES) {
		const oldest = deadCacheNames.keys().next().value;
		if (oldest !== undefined) deadCacheNames.delete(oldest);
	}
	deadCacheNames.set(name, expiresAt);
}

function isDeadCacheName(name: string, now: number): boolean {
	const until = deadCacheNames.get(name);
	if (until === undefined) return false;
	if (now < until) return true;
	deadCacheNames.delete(name);
	return false;
}

export function deterministicRefreshJitterMs(hash: string): number {
	const n = Number.parseInt(hash.slice(0, 8), 16);
	if (!Number.isFinite(n)) return 0;
	return ((n / 0xffffffff) * 2 - 1) * CACHE_REFRESH_JITTER_MS;
}

function bumpSeenCount(hash: string): number {
	const next = (isolateSeen.get(hash) ?? 0) + 1;
	isolateSeen.delete(hash);
	if (isolateSeen.size >= MAX_SEEN_ENTRIES) {
		const oldest = isolateSeen.keys().next().value;
		if (oldest !== undefined) isolateSeen.delete(oldest);
	}
	isolateSeen.set(hash, next);
	return next;
}

function isUsableEntry(
	entry: CachedContentEntry | null | undefined,
	now: number,
): entry is CachedContentEntry {
	return (
		entry !== null &&
		entry !== undefined &&
		typeof entry.name === 'string' &&
		entry.name.startsWith('cachedContents/') &&
		Number.isFinite(entry.expiresAt) &&
		entry.expiresAt - now > CACHE_USABLE_MARGIN_MS
	);
}

function parseKvEntry(raw: string | null): CachedContentEntry | null {
	if (!raw) return null;
	try {
		const parsed: unknown = JSON.parse(raw);
		if (!isPlainJsonObject(parsed)) return null;
		if (
			typeof parsed.name === 'string' &&
			typeof parsed.expiresAt === 'number' &&
			Number.isFinite(parsed.expiresAt)
		) {
			return { name: parsed.name, expiresAt: parsed.expiresAt };
		}
	} catch {
		return null;
	}
	return null;
}

async function lookupCacheEntry(
	hash: string,
	kv: KVNamespace,
	now: number,
): Promise<CachedContentEntry | null> {
	const mem = isolateEntries.get(hash);
	if (isUsableEntry(mem, now) && !isDeadCacheName(mem.name, now)) return mem;
	if (mem) isolateEntries.delete(hash);

	const missUntil = isolateMisses.get(hash);
	if (missUntil !== undefined) {
		if (now < missUntil) return null;
		isolateMisses.delete(hash);
	}

	try {
		const kvEntry = parseKvEntry(await kv.get(kvCacheKey(hash)));
		if (isUsableEntry(kvEntry, now) && !isDeadCacheName(kvEntry.name, now)) {
			putIsolateEntry(hash, kvEntry);
			return kvEntry;
		}
		putIsolateMiss(hash, now + MISS_MEMO_MS);
	} catch (err) {
		console.error('[gemini] explicit cache KV read failed:', err);
	}
	return null;
}

export function failOpenPreparedCache(
	rawBody: string,
	model: string,
): PreparedExplicitCache {
	return {
		rawBody,
		rewrittenBody: null,
		usedCacheName: null,
		hash: null,
		systemText: null,
		model,
		shouldWarm: false,
	};
}

/**
 * Inspect an eligible request body in RAM and rewrite `systemInstruction` to
 * `cachedContent` if a fresh fleet cache already exists. Never creates a cache
 * on the request path (warming runs post-auth + post-200 in `ctx.waitUntil`).
 * Always fails open on unexpected errors.
 */
export async function prepareExplicitCacheRewrite(
	rawBody: string,
	model: string,
	env: ExplicitCacheEnv,
	now = Date.now(),
	refreshJitterMs?: number,
): Promise<PreparedExplicitCache> {
	try {
		const extracted = extractCacheablePayload(rawBody);
		if (!extracted) {
			return failOpenPreparedCache(rawBody, model);
		}

		const hash = await explicitCacheHash(model, extracted.systemText);
		const entry = await lookupCacheEntry(hash, env.TRIAL_USAGE, now);
		if (!entry) {
			return {
				rawBody,
				rewrittenBody: null,
				usedCacheName: null,
				hash,
				systemText: extracted.systemText,
				model,
				shouldWarm: true,
			};
		}

		const rewritten: Record<string, unknown> = { ...extracted.parsed };
		delete rewritten.systemInstruction;
		rewritten.cachedContent = entry.name;
		const effectiveRefreshMargin =
			CACHE_REFRESH_MARGIN_MS +
			(refreshJitterMs ?? deterministicRefreshJitterMs(hash));
		const needsRefresh = entry.expiresAt - now < effectiveRefreshMargin;

		return {
			rawBody,
			rewrittenBody: JSON.stringify(rewritten),
			usedCacheName: entry.name,
			hash,
			systemText: needsRefresh ? extracted.systemText : null,
			model,
			shouldWarm: needsRefresh,
		};
	} catch (err) {
		console.error('[gemini] explicit cache prepare failed, failing open:', err);
		return failOpenPreparedCache(rawBody, model);
	}
}

/**
 * Returns true if a 400/403/404 response body from Google indicates an expired,
 * evicted, or incompatible `cachedContent` reference. Google's v1beta API
 * deliberately returns HTTP 403 PERMISSION_DENIED ("CachedContent not found
 * (or permission denied)") on expired or evicted caches.
 */
export function isCachedContentError(
	status: number,
	errorBody: string,
): boolean {
	if (status !== 400 && status !== 403 && status !== 404) return false;
	return /cached[\s_]?content/i.test(errorBody);
}

/**
 * Evict a stale/invalid cache entry from isolate memory and KV without
 * clobbering a newer cache minted concurrently for the same hash.
 * For structural 400 incompatibilities (not expired/not-found), also records a
 * negative-cache backoff to prevent an hourly create/evict thrash loop.
 */
export async function evictExplicitCache(
	hash: string,
	expectedCacheName: string,
	kv: KVNamespace,
	opts?: { status?: number; errorBody?: string; now?: number },
): Promise<void> {
	const now = opts?.now ?? Date.now();
	markDeadCacheName(expectedCacheName, now + DEAD_CACHE_NAME_MS);
	const currentMem = isolateEntries.get(hash);
	if (currentMem?.name === expectedCacheName) {
		isolateEntries.delete(hash);
	}
	if (
		opts?.status === 400 &&
		opts.errorBody &&
		!/not\s*found|expir|permission/i.test(opts.errorBody)
	) {
		putIsolateFailure(hash, now + NEGATIVE_CACHE_MS);
	}
	try {
		const raw = await kv.get(kvCacheKey(hash));
		const currentKv = parseKvEntry(raw);
		if (!currentKv || currentKv.name === expectedCacheName) {
			await kv.delete(kvCacheKey(hash));
		}
	} catch (err) {
		console.error('[gemini] explicit cache KV delete failed:', err);
	}
}

async function takeHourlyCreateSlot(
	kv: KVNamespace,
	now: number,
): Promise<boolean> {
	const hour = currentUtcHour(now);
	if (isolateCreateHour !== hour) {
		isolateCreateHour = hour;
		isolateCreateCount = 0;
	}
	// Isolate-local guard closes the 60s KV edge-cache propagation race within one isolate.
	if (isolateCreateCount >= MAX_CREATES_PER_HOUR) return false;

	const key = kvCreateBudgetKey(hour);
	try {
		const raw = await kv.get(key);
		const used = raw ? parseInt(raw, 10) || 0 : 0;
		if (used >= MAX_CREATES_PER_HOUR) {
			isolateCreateCount = Math.max(isolateCreateCount, used);
			return false;
		}
		isolateCreateCount = Math.max(isolateCreateCount + 1, used + 1);
		await kv.put(key, String(isolateCreateCount), { expirationTtl: 7200 });
		return true;
	} catch (err) {
		console.error('[gemini] explicit cache create-budget KV error:', err);
		return false;
	}
}

/**
 * Background warming (called in `ctx.waitUntil` ONLY after auth AND upstream
 * `geminiResponse.ok` succeed, from a trusted caller).
 * Coalesces concurrent creates in the isolate, requires 2 sightings for a new
 * prompt hash (proactive refreshes of an existing cache bypass the 2-sighting
 * gate), bounds concurrent in-flight creates, and enforces the hourly cap.
 */
export function scheduleExplicitCacheWarm(
	prepared: PreparedExplicitCache,
	env: ExplicitCacheEnv,
	ctx: ExecutionContext,
	fetchImpl: typeof fetch = fetch,
	now = Date.now(),
): void {
	if (!prepared.shouldWarm || !prepared.hash || !prepared.systemText) return;
	const { hash, systemText, model } = prepared;
	const isProactiveRefresh = prepared.usedCacheName !== null;

	if (!isProactiveRefresh) {
		const seen = bumpSeenCount(hash);
		if (seen < 2) return;
	}

	const retryAfter = isolateFailures.get(hash);
	if (retryAfter !== undefined && now < retryAfter) return;
	if (inFlightCreates.has(hash)) return;
	if (inFlightCreates.size >= MAX_IN_FLIGHT_CREATES) return;

	const work = (async () => {
		try {
			// Re-check KV before creating in case another colo just warmed/refreshed it.
			const current = parseKvEntry(await env.TRIAL_USAGE.get(kvCacheKey(hash)));
			if (
				isUsableEntry(current, now) &&
				!isDeadCacheName(current.name, now) &&
				current.expiresAt - now >=
					CACHE_REFRESH_MARGIN_MS + CACHE_REFRESH_JITTER_MS
			) {
				putIsolateEntry(hash, current);
				return;
			}

			const allowed = await takeHourlyCreateSlot(env.TRIAL_USAGE, now);
			if (!allowed) {
				console.warn(
					`[gemini] EXPLICIT_CACHE_BUDGET_FULL model=${model} hash=${hash.slice(0, 12)}`,
				);
				return;
			}

			const resp = await fetchImpl(
				'https://generativelanguage.googleapis.com/v1beta/cachedContents',
				{
					method: 'POST',
					headers: {
						'Content-Type': 'application/json',
						'x-goog-api-key': env.GEMINI_API_KEY,
					},
					body: JSON.stringify({
						model: `models/${model}`,
						systemInstruction: { parts: [{ text: systemText }] },
						ttl: `${CACHE_TTL_SECONDS}s`,
					}),
					redirect: 'manual',
					signal: AbortSignal.timeout(CACHE_CREATE_TIMEOUT_MS),
				},
			);

			if (!resp.ok) {
				const detail = (await resp.text().catch(() => '')).slice(0, 200);
				console.warn(
					`[gemini] EXPLICIT_CACHE_CREATE_FAILED model=${model} hash=${hash.slice(0, 12)} status=${resp.status} detail=${detail}`,
				);
				if (resp.status >= 400 && resp.status < 500) {
					putIsolateFailure(hash, now + NEGATIVE_CACHE_MS);
				}
				return;
			}

			const payload: unknown = await resp.json().catch(() => null);
			if (
				!isPlainJsonObject(payload) ||
				typeof payload.name !== 'string' ||
				!payload.name.startsWith('cachedContents/')
			) {
				return;
			}
			const parsedExpire =
				typeof payload.expireTime === 'string'
					? Date.parse(payload.expireTime)
					: NaN;
			const maxLocalExpire = now + CACHE_TTL_SECONDS * 1000;
			// Clamp against Google's clock running ahead of the Worker's clock.
			const expiresAt = Number.isFinite(parsedExpire)
				? Math.min(parsedExpire, maxLocalExpire)
				: maxLocalExpire;
			const entry: CachedContentEntry = { name: payload.name, expiresAt };
			if (!isUsableEntry(entry, now)) return;

			putIsolateEntry(hash, entry);
			isolateFailures.delete(hash);

			const kvTtl = Math.max(60, Math.floor((expiresAt - now) / 1000));
			await env.TRIAL_USAGE.put(kvCacheKey(hash), JSON.stringify(entry), {
				expirationTtl: kvTtl,
			});
			const tokenCount = isPlainJsonObject(payload.usageMetadata)
				? payload.usageMetadata.totalTokenCount
				: undefined;
			console.log(
				`[gemini] EXPLICIT_CACHE_CREATED model=${model} hash=${hash.slice(0, 12)} tokens=${String(tokenCount ?? '?')} ttl=${kvTtl}s`,
			);
		} catch (err) {
			console.error(
				`[gemini] EXPLICIT_CACHE_CREATE_ERROR model=${model} hash=${hash.slice(0, 12)}:`,
				err,
			);
		} finally {
			inFlightCreates.delete(hash);
		}
	})();

	inFlightCreates.set(hash, work);
	ctx.waitUntil(work);
}
