/**
 * MimicScribe Gemini API Proxy
 *
 * This Cloudflare Worker sits between the MimicScribe desktop app and Google's
 * Gemini API. Its job is to:
 *
 *   1. Authenticate requests (trial device IDs or license keys)
 *   2. Forward only content-type, accept and content-length to Google
 *   3. Forward the request body to Gemini
 *   4. Return the response to the client
 *
 * What this proxy does NOT do:
 *   - Log or store request or response bodies (transcript text)
 *   - Send request content to any service other than Google's Gemini API
 *   - Associate transcript content with device identifiers or license keys
 *
 * Most request bodies stream straight through. Two kinds are held in memory
 * first:
 *   - Live meeting requests on gemini-3.1-flash-lite (`assistant` and
 *     `assistantSubtask`, up to 256 KB). The proxy parses the JSON to replace
 *     MimicScribe's fixed `systemInstruction` with a cached copy at Google.
 *     Only that instruction text is cached. See gemini-cache.ts.
 *   - Free-tier dictation requests, to enforce a 256 KB size limit.
 *
 * The response stream is piped through a TransformStream that scans each
 * chunk inline for token counts. Chunks pass straight to the client.
 *
 * The only data logged is structured metadata: model name, feature tag, auth
 * type, a truncated identity prefix (first 8 chars), request size, cache
 * result, and timing in milliseconds.
 */

import { readBodyCapped } from './body';
import {
	EXPLICIT_CACHE_MAX_BODY_BYTES,
	evictExplicitCache,
	isCachedContentError,
	isExplicitCacheCandidate,
	prepareExplicitCacheRewrite,
	scheduleExplicitCacheWarm,
	type PreparedExplicitCache,
} from './gemini-cache';
import { billedTokens, tokenCountingTransform } from './gemini-usage';

export interface Env {
	GEMINI_API_KEY: string;
	TRIAL_USAGE: KVNamespace;
	TRIAL_COUNTER: DurableObjectNamespace;
	/** "0" turns instruction caching off. */
	GEMINI_EXPLICIT_CACHE?: string;
}

// ---------------------------------------------------------------------------
// Auth
// ---------------------------------------------------------------------------

export interface AuthContext {
	deviceId: string | null;
	licenseKey: string | null;
	identity: string;
	type: 'trial' | 'license';
	shortId: string;
}

export function parseAuth(request: Request): AuthContext | null {
	const deviceId = request.headers.get('X-Device-Id');
	const licenseKey = request.headers.get('X-License-Key');
	if (!deviceId && !licenseKey) return null;
	const identity = deviceId ?? licenseKey!;
	return {
		deviceId,
		licenseKey,
		identity,
		type: deviceId ? 'trial' : 'license',
		shortId: identity.slice(0, 8),
	};
}

// ---------------------------------------------------------------------------
// Rate limiting (KV-backed, survives isolate restarts)
// ---------------------------------------------------------------------------

const MINUTE_TTL = 120; // 2× window for KV propagation safety

function currentMinuteKey(): string {
	return new Date().toISOString().slice(0, 16); // YYYY-MM-DDTHH:MM
}

export async function checkMinuteRateLimit(
	kv: KVNamespace,
	key: string,
	maxPerMinute: number,
): Promise<boolean> {
	const kvKey = `ratelimit:minute:${key}:${currentMinuteKey()}`;
	const current = await kv.get(kvKey);
	const count = current ? parseInt(current, 10) : 0;

	if (count >= maxPerMinute) return false;

	await kv.put(kvKey, String(count + 1), { expirationTtl: MINUTE_TTL });
	return true;
}

// ---------------------------------------------------------------------------
// Header handling
// ---------------------------------------------------------------------------

/**
 * Build the headers sent to Google. Only these three are copied, so Google
 * never receives the device identifier, license key, feature tag, meeting ID,
 * or IP address.
 */
export function strippedHeaders(
	headers: Headers,
	includeContentLength = true,
): Headers {
	const out = new Headers();
	for (const name of ['content-type', 'accept']) {
		const value = headers.get(name);
		if (value) out.set(name, value);
	}
	if (includeContentLength) {
		const len = headers.get('content-length');
		if (len && /^\d+$/.test(len.trim())) {
			out.set('content-length', len.trim());
		}
	}
	return out;
}

/**
 * Only pass through content-type and content-length from Gemini's response.
 * All other Google headers are dropped.
 */
export function filteredResponseHeaders(headers: Headers): Headers {
	const out = new Headers();
	const allowed = ['content-type', 'content-length'];
	for (const name of allowed) {
		const value = headers.get(name);
		if (value) out.set(name, value);
	}
	// Prevent Cloudflare edge compression/buffering from holding small SSE
	// frames before flushing them to the client, and forbid intermediary storage.
	if (out.get('content-type')?.toLowerCase().includes('text/event-stream')) {
		out.set('Cache-Control', 'no-cache, no-store, no-transform');
	}
	return out;
}

// ---------------------------------------------------------------------------
// Model allowlist — only the models the app actually uses are proxied.
// Prevents proxying to expensive/future models. Keep in sync with the
// `GeminiModel` cases in the app (GeminiClient.swift).
// ---------------------------------------------------------------------------

const ALLOWED_MODELS = new Set(['gemini-3.1-flash-lite', 'gemini-3.5-flash-lite']);

// ---------------------------------------------------------------------------
// Path allowlist — only these Gemini API paths are proxied
// ---------------------------------------------------------------------------

const GEMINI_ALLOWLIST: Array<{ methods: Set<string>; re: RegExp }> = [
	{
		methods: new Set(['POST']),
		re: /^\/v1beta\/models\/[a-zA-Z0-9._-]+:(?:stream)?[Gg]enerateContent$/,
	},
];

function validateGeminiPath(method: string, pathname: string): boolean {
	const googlePath = pathname.replace(/^\/api\/gemini/, '');
	return GEMINI_ALLOWLIST.some(
		(rule) => rule.methods.has(method) && rule.re.test(googlePath),
	);
}

// ---------------------------------------------------------------------------
// URL rewriting
// ---------------------------------------------------------------------------

/**
 * Rewrite `/api/gemini/v1beta/models/...` to the real Google endpoint. The
 * server-side API key goes in a header; the client never sees or sends it.
 */
export function buildGeminiUrl(request: Request): string {
	const url = new URL(request.url);
	const googlePath = url.pathname.replace(/^\/api\/gemini/, '');
	const googleUrl = new URL(
		`https://generativelanguage.googleapis.com${googlePath}`,
	);
	if (url.searchParams.get('alt') === 'sse') {
		googleUrl.searchParams.set('alt', 'sse');
	}
	return googleUrl.toString();
}

// ---------------------------------------------------------------------------
// Token budget and request sizes
// ---------------------------------------------------------------------------

/** Free-tier dictation requests are held in memory up to this size. */
const FREE_VOICE_MAX_REQUEST_BYTES = 256 * 1024;
const VOICE_TYPING_FEATURES = new Set([
	'insert',
	'instruction',
	'instructionWebSearch',
]);

async function recordFreeUserTokens(
	tokens: number,
	deviceId: string,
	env: Env,
): Promise<void> {
	if (tokens === 0) return;
	const stub = env.TRIAL_COUNTER.get(
		env.TRIAL_COUNTER.idFromName(`trial:${deviceId}`),
	);
	await stub.fetch('https://do/', {
		method: 'POST',
		headers: { 'Content-Type': 'application/json' },
		body: JSON.stringify({ type: 'recordTokens', tokens }),
	});
}

// ---------------------------------------------------------------------------
// Main proxy handler
// ---------------------------------------------------------------------------

/**
 * Handle an incoming Gemini API request.
 *
 * Privacy-relevant behavior:
 *   - Request bodies are never logged or stored. Most stream straight to
 *     Google; the two kinds held in memory are listed at the top of this file.
 *   - `console.log` only records metadata (model, feature, auth type,
 *     truncated ID prefix, size, cache result, timing). No content.
 *   - The response stream is piped through a TransformStream that scans
 *     each chunk inline for token counts. Chunks pass through to the client
 *     unchanged.
 *   - The upstream fetch runs in parallel with auth/rate-limit checks for
 *     latency. Deny paths call `controller.abort()` to cancel the in-flight
 *     request, so a refused request may already have reached Google.
 */
export async function handleGeminiProxy(
	request: Request,
	env: Env,
	ctx: ExecutionContext,
): Promise<Response> {
	const reqStart = Date.now();
	const url = new URL(request.url);
	const model = url.pathname.split('/models/')[1]?.split(':')[0] ?? 'unknown';
	const auth = parseAuth(request);
	if (!auth) {
		return new Response('Unauthorized', { status: 401 });
	}
	if (!validateGeminiPath(request.method, url.pathname)) {
		return new Response('Forbidden', { status: 403 });
	}

	// Enforce the model allowlist — only the models the app actually uses.
	if (!ALLOWED_MODELS.has(model)) {
		console.log(
			`[gemini] MODEL_BLOCKED model=${model} auth=${auth.type} id=${auth.shortId}`,
		);
		return new Response('Model not allowed', { status: 403 });
	}

	const feature = request.headers.get('X-Feature');
	const meetingId = request.headers.get('X-Meeting-Id');
	// One random id per user action (a retry after a transient failure, or a
	// primary + hedge pair, shares it) so the counter charges an action once.
	const actionId = request.headers.get('X-Action-Id');
	const localDate = request.headers.get('X-Local-Date');

	// Trial users must provide X-Feature
	if (auth.deviceId && !feature) {
		return new Response('Missing X-Feature header', { status: 400 });
	}

	const declaredBytes = Number(request.headers.get('Content-Length') ?? NaN);

	// Free-tier dictation: hold the body to enforce the size limit.
	let voiceBody: ArrayBuffer | null = null;
	if (auth.deviceId && feature && VOICE_TYPING_FEATURES.has(feature)) {
		voiceBody = await readBodyCapped(request, FREE_VOICE_MAX_REQUEST_BYTES);
		if (!voiceBody) return tooLargeResponse();
	}

	// Live meeting requests: hold the body to swap the fixed instructions for a
	// cached copy. The transcript is in `contents`, which is passed on unchanged.
	let prepared: PreparedExplicitCache | null = null;
	if (
		isExplicitCacheCandidate({
			method: request.method,
			model,
			feature,
			contentEncoding: request.headers.get('Content-Encoding'),
			declaredBytes,
			envFlag: env.GEMINI_EXPLICIT_CACHE,
		})
	) {
		const raw = await readBodyCapped(request, EXPLICIT_CACHE_MAX_BODY_BYTES);
		if (!raw) return tooLargeResponse();
		let text: string;
		try {
			text = new TextDecoder('utf-8', {
				fatal: true,
				ignoreBOM: false,
			}).decode(raw);
		} catch {
			return new Response('Bad request', { status: 400 });
		}
		prepared = await prepareExplicitCacheRewrite(text, model, env);
	}

	// Fire upstream fetch immediately, in parallel with auth-side checks. Deny
	// paths abort the in-flight request via AbortController.
	const controller = new AbortController();
	const geminiStart = Date.now();
	const startUpstream = (useOriginalBody = false): Promise<Response> => {
		const body = prepared
			? useOriginalBody
				? prepared.rawBody
				: (prepared.rewrittenBody ?? prepared.rawBody)
			: (voiceBody ?? request.body);
		const headers = strippedHeaders(
			request.headers,
			prepared === null && voiceBody === null,
		);
		headers.set('x-goog-api-key', env.GEMINI_API_KEY);
		return fetch(buildGeminiUrl(request), {
			method: request.method,
			headers,
			body,
			redirect: 'manual',
			signal: controller.signal,
		});
	};
	const geminiPromise = startUpstream();
	// A deny path aborts this request without awaiting it.
	geminiPromise.catch(() => {});

	const ip = request.headers.get('CF-Connecting-IP') ?? 'unknown';
	const authStart = Date.now();
	const [identityAllowed, ipAllowed, authResult] = await Promise.all([
		checkMinuteRateLimit(env.TRIAL_USAGE, `gemini:${auth.identity}`, 30),
		checkMinuteRateLimit(env.TRIAL_USAGE, `gemini-ip:${ip}`, 60),
		checkAuth(auth, feature, meetingId, actionId, localDate, env),
	]);
	const authMs = Date.now() - authStart;

	if (!identityAllowed || !ipAllowed) {
		controller.abort();
		console.log(
			`[gemini] RATE_LIMITED model=${model} auth=${auth.type} id=${auth.shortId} identity=${!identityAllowed} ip=${!ipAllowed}`,
		);
		return rateLimitedResponse();
	}

	if (!authResult.allowed) {
		controller.abort();
		console.log(
			`[gemini] AUTH_DENIED model=${model} feature=${feature} auth=${auth.type} id=${auth.shortId} authMs=${authMs} reason=${authResult.reason}`,
		);
		const code = authResult.denialCode ?? denialCodeFor(authResult.reason);
		const headers: HeadersInit = {};
		if (code) headers['X-Denial-Reason'] = code;
		if (authResult.lifetimeWarning)
			headers['X-Lifetime-Warning'] = authResult.lifetimeWarning;
		return new Response(authResult.reason ?? 'Forbidden', {
			status: 403,
			headers,
		});
	}

	let geminiResponse: Response;
	try {
		geminiResponse = await geminiPromise;
		if (
			prepared?.usedCacheName &&
			prepared.hash &&
			[400, 403, 404].includes(geminiResponse.status)
		) {
			// Google may have dropped the cached instructions: send the original
			// request once. Google's error text is checked, never logged.
			const errorBody = await geminiResponse.text();
			if (isCachedContentError(geminiResponse.status, errorBody)) {
				ctx.waitUntil(
					evictExplicitCache(
						prepared.hash,
						prepared.usedCacheName,
						env.TRIAL_USAGE,
						{ status: geminiResponse.status, errorBody },
					),
				);
				prepared.shouldWarm = false;
				geminiResponse = await startUpstream(true);
			} else {
				const headers = new Headers(geminiResponse.headers);
				headers.delete('content-length');
				headers.delete('content-encoding');
				geminiResponse = new Response(errorBody, {
					status: geminiResponse.status,
					headers,
				});
			}
		}
	} catch (err) {
		const geminiMs = Date.now() - geminiStart;
		const totalMs = Date.now() - reqStart;
		console.error(
			`[gemini] FETCH_ERROR model=${model} feature=${feature} auth=${auth.type} id=${auth.shortId} authMs=${authMs} geminiMs=${geminiMs} totalMs=${totalMs} error=${err instanceof Error ? err.message : 'unknown'}`,
		);
		return new Response('Upstream error', { status: 502 });
	}

	if (geminiResponse.status >= 300 && geminiResponse.status < 400) {
		return new Response('Upstream error', { status: 502 });
	}

	// Cache the fixed instructions for later requests, only after Google
	// accepted this one. Production also skips new and unverified devices.
	if (geminiResponse.ok && prepared?.shouldWarm) {
		scheduleExplicitCacheWarm(prepared, env, ctx);
	}

	const geminiMs = Date.now() - geminiStart;
	const totalMs = Date.now() - reqStart;
	const responseHeaders = filteredResponseHeaders(geminiResponse.headers);
	responseHeaders.set('X-CF-Gemini-Ms', geminiMs.toString());
	if (authResult.lifetimeWarning) {
		responseHeaders.set('X-Lifetime-Warning', authResult.lifetimeWarning);
	}

	// Metadata-only log line — no request or response content
	console.log(
		`[gemini] OK model=${model} feature=${feature} auth=${auth.type} id=${auth.shortId} bytes=${request.headers.get('Content-Length') ?? '-'} authMs=${authMs} geminiMs=${geminiMs} totalMs=${totalMs} status=${geminiResponse.status}${prepared?.hash ? ` cache=${prepared.usedCacheName ? 'hit' : 'miss'}` : ''}`,
	);

	// Light licensed users: tally the meeting against the per-cycle cap, but only
	// on a successful upstream response — a failed call didn't produce a meeting.
	if (
		auth.licenseKey &&
		geminiResponse.ok &&
		authResult.licensePlan === 'light' &&
		authResult.meetingCycleId &&
		feature &&
		LIGHT_MEETING_FEATURES.has(feature)
	) {
		ctx.waitUntil(
			recordLicenseMeeting(env, auth.licenseKey, authResult.meetingCycleId),
		);
	}

	// For trial users: pipe the response through a TransformStream that scans
	// for the token count inline. Chunks pass straight to the client; only
	// the integer count is retained for lifetime budget tracking.
	if (auth.deviceId && geminiResponse.body) {
		// ~4 bytes per token, counted if the client disconnects before Google
		// reports usage.
		const minPromptTokens =
			geminiResponse.ok && declaredBytes > 0
				? Math.max(1, Math.floor(declaredBytes / 4))
				: 0;
		responseHeaders.delete('content-length');
		const { transform, tokens } = tokenCountingTransform(minPromptTokens);
		const readable = geminiResponse.body.pipeThrough(transform);
		ctx.waitUntil(
			tokens.then((t) =>
				recordFreeUserTokens(billedTokens(t), auth.deviceId!, env),
			),
		);
		return new Response(readable, {
			status: geminiResponse.status,
			headers: responseHeaders,
		});
	}

	return new Response(geminiResponse.body, {
		status: geminiResponse.status,
		headers: responseHeaders,
	});
}

// ---------------------------------------------------------------------------
// Auth helpers (simplified — production uses Durable Objects + KV)
// ---------------------------------------------------------------------------

interface AuthResult {
	allowed: boolean;
	reason?: string;
	denialCode?: string;
	lifetimeWarning?: string;
	// Light-plan meeting-cycle context, returned by checkAuth so the proxy can
	// increment the counter on a successful meeting call (only set for Light).
	licensePlan?: 'light' | 'unlimited';
	meetingCycleId?: string;
}

// ---------------------------------------------------------------------------
// Light plan: meeting count per billing cycle
// ---------------------------------------------------------------------------
//
// The Light tier is volume-capped, not feature-gated. Its product-facing limit
// is meetings per billing cycle; file imports share the pool (an imported file
// IS an AI meeting), so both features draw down the same counter. The license
// record in KV (written by the website's Stripe webhook, not this proxy) carries
// the resolved `plan` and the subscription period bounds — this proxy only reads
// them. Unlimited licenses skip all of this.

/** Must match the client's `BillingConstants.lightMeetingMonthlyCap`. */
const LIGHT_MEETING_CYCLE_CAP = 200;

/** Features that draw down the shared Light meeting allowance. */
const LIGHT_MEETING_FEATURES = new Set(['meeting', 'fileImport']);

/** Shape of the `license:<key>` KV record this proxy reads (subset). */
interface LicenseValue {
	valid: boolean;
	plan?: 'light' | 'unlimited';
	currentPeriodStart?: number;
	currentPeriodEnd?: number;
}

function currentMonthKey(): string {
	return new Date().toISOString().slice(0, 7); // YYYY-MM
}

/**
 * Cycle id for the meeting counter. Prefer the subscription anniversary
 * (`currentPeriodStart`) so the count resets with the billing cycle; fall back
 * to the calendar month when the period isn't stored (older KV records).
 */
function meetingCycleId(value: LicenseValue): string {
	if (value.currentPeriodStart && Number.isFinite(value.currentPeriodStart)) {
		return `ps${value.currentPeriodStart}`;
	}
	return currentMonthKey();
}

async function getLicenseMeetingCount(
	kv: KVNamespace,
	licenseKey: string,
	cycleId: string,
): Promise<number> {
	const raw = await kv.get(`license-meetings:${licenseKey}:${cycleId}`);
	return raw ? parseInt(raw, 10) : 0;
}

async function recordLicenseMeeting(
	env: Env,
	licenseKey: string,
	cycleId: string,
): Promise<void> {
	const k = `license-meetings:${licenseKey}:${cycleId}`;
	const current = await env.TRIAL_USAGE.get(k);
	const used = current ? parseInt(current, 10) : 0;
	await env.TRIAL_USAGE.put(k, String(used + 1), {
		// ~2 cycles of headroom so a mid-cycle gap can't expire the live count.
		expirationTtl: 70 * 24 * 3600,
	});
}

/** Map DO denial reasons to machine-readable codes for X-Denial-Reason header.
 *  License denial codes are set directly on AuthResult by checkAuth(). */
const DENIAL_CODES: Record<string, string> = {
	'Lifetime free tier budget exhausted': 'lifetime_exhausted',
	'Daily cap reached': 'daily_cap',
	'Feature requires Unlimited plan': 'pro_required',
};

function denialCodeFor(reason: string | undefined): string | undefined {
	if (!reason) return undefined;
	return (
		DENIAL_CODES[reason] ??
		(reason.startsWith('Unknown feature') ? 'unknown_feature' : undefined)
	);
}

function tooLargeResponse(): Response {
	return new Response('Request too large', {
		status: 413,
		headers: { 'X-Denial-Reason': 'request_too_large' },
	});
}

function rateLimitedResponse(): Response {
	return new Response('Rate limited', {
		status: 429,
		headers: { 'X-Denial-Reason': 'rate_limited' },
	});
}

async function checkAuth(
	auth: AuthContext,
	feature: string | null,
	meetingId: string | null,
	actionId: string | null,
	localDate: string | null,
	env: Env,
): Promise<AuthResult> {
	if (auth.deviceId) {
		// Trial users: check against Durable Object for per-feature caps
		// and lifetime token budgets.
		//
		// The DO call includes deviceId, meetingId and actionId so the DO can
		// enforce per-meeting caps (e.g., one summary per meeting) and count a
		// retried action once. The DO stores them for cap tracking only — they
		// are not sent to any external service.
		const stub = env.TRIAL_COUNTER.get(
			env.TRIAL_COUNTER.idFromName(`trial:${auth.deviceId}`),
		);
		const body = {
			type: 'checkAndIncrement',
			feature,
			meetingId: meetingId ?? undefined,
			actionId: actionId ?? undefined,
			deviceId: auth.deviceId,
			localDate: localDate ?? undefined,
		};
		const resp = await stub.fetch('https://do/', {
			method: 'POST',
			headers: { 'Content-Type': 'application/json' },
			body: JSON.stringify(body),
		});
		return resp.json();
	} else {
		// Licensed users: validate against the KV cache. The cache is populated
		// by a separate `/api/validate-license` endpoint in the production
		// website which calls the billing provider directly — that path is not
		// part of this proxy, so no third-party traffic ever originates from a
		// request that proxies transcript content.
		const value = await env.TRIAL_USAGE.get<LicenseValue>(
			`license:${auth.licenseKey}`,
			'json',
		);
		if (!value) {
			return {
				allowed: false,
				reason: 'License not validated',
				denialCode: 'license_not_validated',
			};
		}
		if (!value.valid) {
			return {
				allowed: false,
				reason: 'License invalid',
				denialCode: 'license_invalid',
			};
		}

		// Light plan: enforce the per-cycle meeting cap over the shared
		// {meeting, fileImport} pool. Unlimited skips this entirely.
		const plan = value.plan ?? 'unlimited';
		if (plan !== 'light') return { allowed: true };

		const cycleId = meetingCycleId(value);
		if (feature && LIGHT_MEETING_FEATURES.has(feature)) {
			const used = await getLicenseMeetingCount(
				env.TRIAL_USAGE,
				auth.licenseKey!,
				cycleId,
			);
			if (used >= LIGHT_MEETING_CYCLE_CAP) {
				return {
					allowed: false,
					reason: 'Monthly meeting limit reached',
					denialCode: 'monthly_cap_reached',
					licensePlan: 'light',
					meetingCycleId: cycleId,
				};
			}
		}
		// Allowed — hand back the cycle context so the proxy can increment on success.
		return { allowed: true, licensePlan: 'light', meetingCycleId: cycleId };
	}
}
