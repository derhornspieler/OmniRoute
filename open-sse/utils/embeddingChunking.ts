/**
 * Embedding context-window shaping.
 *
 * Small-context embedding models (e.g. google/embeddinggemma-300m served by
 * LM Studio/Vorpal — 2048-token context) reject oversized inputs with an
 * upstream 400. Instead of surfacing that as a hard failure, the embedding
 * handler splits oversized string inputs into token-bounded chunks before
 * dispatch and mean-pools the chunk vectors back into one embedding per
 * original input, so the client-visible response cardinality is unchanged.
 */
import { countTextTokens, chunkTextByTokens } from "@/shared/utils/tiktokenCounter";

export interface EmbeddingInputLimits {
  maxInputTokens: number;
  safeChunkTokens: number;
}

export interface ShapedEmbeddingInput {
  /** Expanded input array sent upstream (chunked strings). */
  input: string[];
  /** groups[originalIndex] = indices into the expanded input array. */
  groups: number[][];
  /** weights[originalIndex] = token count per chunk (for weighted pooling). */
  weights: number[][];
}

/**
 * Chunk oversized string inputs to fit the model's context window.
 * Returns null when no chunking is needed (input fits) or when the input is
 * not plain strings (token arrays pass through untouched — we cannot safely
 * re-chunk another tokenizer's ids with cl100k_base).
 */
export function shapeEmbeddingInputForContext(
  input: unknown,
  limits: EmbeddingInputLimits
): ShapedEmbeddingInput | null {
  const texts = Array.isArray(input) ? input : [input];
  if (texts.length === 0 || !texts.every((t) => typeof t === "string")) return null;

  const expanded: string[] = [];
  const groups: number[][] = [];
  const weights: number[][] = [];
  let chunked = false;

  for (const text of texts as string[]) {
    const tokens = countTextTokens(text);
    if (tokens > limits.safeChunkTokens) {
      const chunks = chunkTextByTokens(text, limits.safeChunkTokens);
      chunked = true;
      groups.push(chunks.map((chunk) => expanded.push(chunk) - 1));
      weights.push(chunks.map((chunk) => Math.max(1, countTextTokens(chunk))));
    } else {
      groups.push([expanded.push(text) - 1]);
      weights.push([Math.max(1, tokens)]);
    }
  }

  if (!chunked) return null;
  return { input: expanded, groups, weights };
}

/**
 * Merge chunk-level embeddings back to one embedding per original input via
 * token-weighted mean pooling, then re-normalize to unit length (upstream
 * vectors are typically unit-length; a mean of unit vectors is not).
 * Returns null when the upstream payload is not numeric float vectors — the
 * caller must then fail loudly rather than return mismatched cardinality.
 */
export function poolChunkedEmbeddings(
  items: unknown,
  groups: number[][],
  weights: number[][]
): Array<{ object: string; index: number; embedding: number[] }> | null {
  if (!Array.isArray(items)) return null;

  const byIndex = new Map<number, number[]>();
  for (let pos = 0; pos < items.length; pos++) {
    const item = items[pos] as { embedding?: unknown; index?: unknown } | null;
    const embedding = item?.embedding;
    if (!Array.isArray(embedding) || embedding.some((v) => typeof v !== "number")) return null;
    const idx = typeof item?.index === "number" ? item.index : pos;
    byIndex.set(idx, embedding as number[]);
  }

  const pooled: Array<{ object: string; index: number; embedding: number[] }> = [];
  for (let g = 0; g < groups.length; g++) {
    const vectors: number[][] = [];
    for (const i of groups[g]) {
      const vector = byIndex.get(i);
      if (!vector) return null;
      vectors.push(vector);
    }
    if (vectors.length === 1) {
      pooled.push({ object: "embedding", index: g, embedding: vectors[0] });
      continue;
    }

    const dim = vectors[0].length;
    if (vectors.some((v) => v.length !== dim)) return null;

    const groupWeights = weights[g] || [];
    let totalWeight = 0;
    const mean = new Array<number>(dim).fill(0);
    for (let v = 0; v < vectors.length; v++) {
      const weight = groupWeights[v] > 0 ? groupWeights[v] : 1;
      totalWeight += weight;
      for (let d = 0; d < dim; d++) mean[d] += vectors[v][d] * weight;
    }
    for (let d = 0; d < dim; d++) mean[d] /= totalWeight;

    const norm = Math.sqrt(mean.reduce((sum, v) => sum + v * v, 0));
    pooled.push({
      object: "embedding",
      index: g,
      embedding: norm > 0 ? mean.map((v) => v / norm) : mean,
    });
  }
  return pooled;
}
