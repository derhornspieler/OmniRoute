import { getEncoding, type Tiktoken } from "js-tiktoken";

let encoder: Tiktoken | null = null;

function getEncoder(): Tiktoken {
  if (!encoder) encoder = getEncoding("cl100k_base");
  return encoder;
}

/**
 * Exact token count for a string using cl100k_base (offline, no upstream call).
 * Defensive: never throws in a counting path — falls back to a char heuristic.
 */
export function countTextTokens(text: string): number {
  if (!text || typeof text !== "string") return 0;
  try {
    return getEncoder().encode(text).length;
  } catch {
    return Math.ceil(text.length / 4);
  }
}

/**
 * Split a string into chunks of at most `maxTokens` cl100k_base tokens each.
 * Defensive: if the tokenizer is unavailable, falls back to a conservative
 * ~4 chars/token slicing so chunks stay under the cap for typical text.
 */
export function chunkTextByTokens(text: string, maxTokens: number): string[] {
  if (!text || typeof text !== "string") return [];
  if (!Number.isFinite(maxTokens) || maxTokens <= 0) return [text];
  try {
    const encoder = getEncoder();
    const ids = encoder.encode(text);
    if (ids.length <= maxTokens) return [text];
    const chunks: string[] = [];
    for (let i = 0; i < ids.length; i += maxTokens) {
      chunks.push(encoder.decode(ids.slice(i, i + maxTokens)));
    }
    return chunks;
  } catch {
    const approxChars = maxTokens * 4;
    if (text.length <= approxChars) return [text];
    const chunks: string[] = [];
    for (let i = 0; i < text.length; i += approxChars) {
      chunks.push(text.slice(i, i + approxChars));
    }
    return chunks;
  }
}
