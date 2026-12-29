export function isPlainJsonObject(
	value: unknown,
): value is Record<string, unknown> {
	return value !== null && typeof value === 'object' && !Array.isArray(value);
}

/** Read a request body into memory, or return null once it passes `max` bytes. */
export async function readBodyCapped(
	request: Request,
	max: number,
): Promise<ArrayBuffer | null> {
	const declared = Number(request.headers.get('Content-Length') ?? '');
	if (Number.isFinite(declared) && declared > max) return null;
	if (!request.body) return new ArrayBuffer(0);
	const reader = request.body.getReader();
	const chunks: Uint8Array[] = [];
	let total = 0;
	for (;;) {
		const { done, value } = await reader.read();
		if (done) break;
		total += value.byteLength;
		if (total > max) {
			await reader.cancel();
			return null;
		}
		chunks.push(value);
	}
	const out = new Uint8Array(total);
	let offset = 0;
	for (const c of chunks) {
		out.set(c, offset);
		offset += c.byteLength;
	}
	return out.buffer;
}
