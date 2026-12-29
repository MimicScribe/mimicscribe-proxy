// Billed-token counting for proxied Gemini responses.

/** Per-request token counts scanned from a Gemini response body. */
export interface GeminiTokenCounts {
	promptTokens: number;
	cachedTokens: number;
	candidatesTokens: number;
	/** Thinking tokens: billed as output, and the request body (which the
	 *  proxy never reads) sets the thinking level, so a caller can raise them. */
	thoughtsTokens: number;
	/** Prompt tokens added by tool use (e.g. search grounding results). */
	toolUseTokens: number;
}

/** Everything a call is billed for, for the budgets. */
export function billedTokens(t: GeminiTokenCounts): number {
	return (
		t.promptTokens + t.candidatesTokens + t.thoughtsTokens + t.toolUseTokens
	);
}

const USAGE_FIELDS = [
	['promptTokens', /"promptTokenCount"\s*:\s*(\d+)/g],
	['candidatesTokens', /"candidatesTokenCount"\s*:\s*(\d+)/g],
	['cachedTokens', /"cachedContentTokenCount"\s*:\s*(\d+)/g],
	['thoughtsTokens', /"thoughtsTokenCount"\s*:\s*(\d+)/g],
	['toolUseTokens', /"toolUsePromptTokenCount"\s*:\s*(\d+)/g],
] as const;

/**
 * Create a TransformStream that passes chunks through to the client unchanged
 * while scanning the usage counts in the JSON.
 *
 * No tee, no memory doubling — each chunk is read once, scanned, and forwarded.
 * Every count keeps the LARGEST value seen: a streamed response repeats
 * `usageMetadata` in its envelopes and the counts grow, so the first one seen
 * undercounts. The promise resolves at flush (or cancel) with what was seen.
 *
 * `minPromptTokens` is charged when a stream ends before any usage arrived
 * (the client disconnected early): Google still bills the prompt, so a caller
 * cannot make a big request free by closing the connection after the headers.
 */
export function tokenCountingTransform(minPromptTokens: number): {
	transform: TransformStream;
	tokens: Promise<GeminiTokenCounts>;
} {
	const counts: GeminiTokenCounts = {
		promptTokens: 0,
		cachedTokens: 0,
		candidatesTokens: 0,
		thoughtsTokens: 0,
		toolUseTokens: 0,
	};
	const decoder = new TextDecoder();
	let prev = '';
	let settled = false;

	let resolveTokens: (counts: GeminiTokenCounts) => void;
	const tokens = new Promise<GeminiTokenCounts>((resolve) => {
		resolveTokens = resolve;
	});
	const settle = () => {
		if (settled) return;
		settled = true;
		if (counts.promptTokens === 0) counts.promptTokens = minPromptTokens;
		resolveTokens({ ...counts });
	};

	const transform = new TransformStream({
		transform(chunk, controller) {
			controller.enqueue(chunk);
			const text = decoder.decode(chunk, { stream: true });
			const window = prev + text;
			if (window.includes('TokenCount')) {
				for (const [field, re] of USAGE_FIELDS) {
					for (const m of window.matchAll(re)) {
						const n = parseInt(m[1], 10);
						if (n > counts[field]) counts[field] = n;
					}
				}
			}
			prev = window.length > 64 ? window.slice(-64) : window;
		},
		flush() {
			settle();
		},
		// Client disconnected mid-stream: flush() never runs, so resolve with
		// whatever was scanned — otherwise the waitUntil recording promises
		// hang and the (Google-billed) request is never counted.
		cancel() {
			settle();
		},
	});

	return { transform, tokens };
}
