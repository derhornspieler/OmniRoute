import { describe, it } from "node:test";
import assert from "node:assert/strict";

import { countTextTokens, chunkTextByTokens } from "../../src/shared/utils/tiktokenCounter";
import {
  shapeEmbeddingInputForContext,
  poolChunkedEmbeddings,
} from "@omniroute/open-sse/utils/embeddingChunking.ts";
import {
  getEmbeddingModelInputLimits,
  buildDynamicEmbeddingProvider,
} from "@omniroute/open-sse/config/embeddingRegistry.ts";

const GEMMA_LIMITS = { maxInputTokens: 2048, safeChunkTokens: 1800 };

describe("chunkTextByTokens", () => {
  it("returns the original text when it fits the cap", () => {
    const chunks = chunkTextByTokens("hello world", 100);
    assert.deepStrictEqual(chunks, ["hello world"]);
  });

  it("splits oversized text into chunks each under the cap", () => {
    const text = "lorem ipsum dolor sit amet ".repeat(2000);
    const chunks = chunkTextByTokens(text, 1800);
    assert.ok(chunks.length > 1, "oversized text must produce multiple chunks");
    for (const chunk of chunks) {
      assert.ok(
        countTextTokens(chunk) <= 1800,
        `chunk exceeds cap: ${countTextTokens(chunk)} tokens`
      );
    }
    assert.strictEqual(chunks.join(""), text, "chunks must reassemble to the original text");
  });
});

describe("shapeEmbeddingInputForContext", () => {
  it("returns null when input fits (no chunking needed)", () => {
    assert.strictEqual(shapeEmbeddingInputForContext("short text", GEMMA_LIMITS), null);
    assert.strictEqual(shapeEmbeddingInputForContext(["a", "b"], GEMMA_LIMITS), null);
  });

  it("returns null for token-array inputs (cannot re-chunk foreign token ids)", () => {
    assert.strictEqual(shapeEmbeddingInputForContext([[1, 2, 3]], GEMMA_LIMITS), null);
  });

  // Regression: the Vorpal/LM Studio dashboard error — a 775k-character document
  // sent to embeddinggemma-300m (2048-token context) came back as upstream 400
  // "maximum context length is 2048 tokens ... value=775144".
  it("chunks a 775k-character document so every chunk fits a 2048-token window", () => {
    const bigDoc = "The quick brown fox jumps over the lazy dog. ".repeat(17226); // ~775k chars
    assert.ok(bigDoc.length >= 775_000);

    const shaped = shapeEmbeddingInputForContext(bigDoc, GEMMA_LIMITS);
    assert.ok(shaped, "oversized input must be shaped");
    assert.strictEqual(shaped!.groups.length, 1, "one original input -> one group");
    assert.ok(shaped!.input.length > 1, "must expand into multiple chunks");
    for (const chunk of shaped!.input) {
      assert.ok(
        countTextTokens(chunk) <= GEMMA_LIMITS.maxInputTokens,
        `chunk exceeds the model context window: ${countTextTokens(chunk)} tokens`
      );
    }
    // Group must reference every expanded chunk exactly once, in order.
    assert.deepStrictEqual(
      shaped!.groups[0],
      shaped!.input.map((_, i) => i)
    );
  });

  it("keeps small items intact while chunking only oversized items", () => {
    const big = "word ".repeat(4000);
    const shaped = shapeEmbeddingInputForContext(["tiny", big, "small"], GEMMA_LIMITS);
    assert.ok(shaped);
    assert.strictEqual(shaped!.groups.length, 3);
    assert.strictEqual(shaped!.groups[0].length, 1);
    assert.ok(shaped!.groups[1].length > 1, "middle oversized item must be chunked");
    assert.strictEqual(shaped!.groups[2].length, 1);
    assert.strictEqual(shaped!.input[shaped!.groups[0][0]], "tiny");
    assert.strictEqual(shaped!.input[shaped!.groups[2][0]], "small");
  });
});

describe("poolChunkedEmbeddings", () => {
  it("passes through single-chunk groups untouched", () => {
    const pooled = poolChunkedEmbeddings(
      [{ object: "embedding", index: 0, embedding: [0.6, 0.8] }],
      [[0]],
      [[10]]
    );
    assert.ok(pooled);
    assert.deepStrictEqual(pooled![0].embedding, [0.6, 0.8]);
    assert.strictEqual(pooled![0].index, 0);
  });

  it("pools multi-chunk groups to one unit-length vector per original input", () => {
    const pooled = poolChunkedEmbeddings(
      [
        { object: "embedding", index: 0, embedding: [1, 0] },
        { object: "embedding", index: 1, embedding: [0, 1] },
        { object: "embedding", index: 2, embedding: [0, 1] },
      ],
      [[0, 1], [2]],
      [[1, 1], [5]]
    );
    assert.ok(pooled);
    assert.strictEqual(pooled!.length, 2, "response cardinality must match original inputs");
    const [first, second] = pooled!;
    // Equal-weight mean of [1,0] and [0,1] normalized -> [√2/2, √2/2]
    assert.ok(Math.abs(first.embedding[0] - Math.SQRT1_2) < 1e-9);
    assert.ok(Math.abs(first.embedding[1] - Math.SQRT1_2) < 1e-9);
    assert.strictEqual(first.index, 0);
    assert.deepStrictEqual(second.embedding, [0, 1]);
    assert.strictEqual(second.index, 1);
  });

  it("applies token weights when pooling", () => {
    const pooled = poolChunkedEmbeddings(
      [
        { object: "embedding", index: 0, embedding: [1, 0] },
        { object: "embedding", index: 1, embedding: [0, 1] },
      ],
      [[0, 1]],
      [[3, 1]]
    );
    assert.ok(pooled);
    const [vec] = pooled!;
    // Weighted mean [0.75, 0.25] normalized keeps dim0 dominant.
    assert.ok(vec.embedding[0] > vec.embedding[1]);
    const norm = Math.sqrt(vec.embedding[0] ** 2 + vec.embedding[1] ** 2);
    assert.ok(Math.abs(norm - 1) < 1e-9, "pooled vector must be unit length");
  });

  it("returns null on malformed upstream payloads instead of corrupting cardinality", () => {
    assert.strictEqual(poolChunkedEmbeddings("nope", [[0]], [[1]]), null);
    assert.strictEqual(
      poolChunkedEmbeddings([{ object: "embedding", index: 0, embedding: "bad" }], [[0]], [[1]]),
      null
    );
    // Missing chunk index
    assert.strictEqual(
      poolChunkedEmbeddings(
        [{ object: "embedding", index: 0, embedding: [1, 0] }],
        [[0, 1]],
        [[1, 1]]
      ),
      null
    );
    // Mismatched dimensions across chunks of one group
    assert.strictEqual(
      poolChunkedEmbeddings(
        [
          { object: "embedding", index: 0, embedding: [1, 0] },
          { object: "embedding", index: 1, embedding: [1, 0, 0] },
        ],
        [[0, 1]],
        [[1, 1]]
      ),
      null
    );
  });
});

describe("getEmbeddingModelInputLimits", () => {
  it("resolves embeddinggemma limits for dynamic local providers (Vorpal/LM Studio)", () => {
    const provider = buildDynamicEmbeddingProvider({
      prefix: "vorpalembed",
      name: "Vorpal Embeddings",
      baseUrl: "http://localhost:1234/v1",
    });
    const limits = getEmbeddingModelInputLimits(provider, "google/embeddinggemma-300m");
    assert.ok(limits, "embeddinggemma must resolve known limits");
    assert.strictEqual(limits!.maxInputTokens, 2048);
    assert.ok(limits!.safeChunkTokens < limits!.maxInputTokens);
  });

  it("returns null for models without a known cap", () => {
    const provider = buildDynamicEmbeddingProvider({
      prefix: "lmstudio",
      name: "LM Studio",
      baseUrl: "http://localhost:1234/v1",
    });
    assert.strictEqual(getEmbeddingModelInputLimits(provider, "some/unknown-embedder"), null);
    assert.strictEqual(getEmbeddingModelInputLimits(provider, null), null);
  });

  it("resolves known-model caps even without a provider config (table is provider-agnostic)", () => {
    const limits = getEmbeddingModelInputLimits(null, "google/embeddinggemma-300m");
    assert.ok(limits);
    assert.strictEqual(limits!.maxInputTokens, 2048);
  });

  it("prefers registry model-entry caps over the known-model fallback table", () => {
    const provider = {
      id: "custom",
      baseUrl: "http://localhost:9999/v1/embeddings",
      authType: "none",
      authHeader: "none",
      models: [
        {
          id: "embeddinggemma-tuned",
          name: "Tuned Gemma",
          maxInputTokens: 4096,
          safeChunkTokens: 3600,
        },
      ],
    };
    const limits = getEmbeddingModelInputLimits(provider, "embeddinggemma-tuned");
    assert.ok(limits);
    assert.strictEqual(limits!.maxInputTokens, 4096);
    assert.strictEqual(limits!.safeChunkTokens, 3600);
  });
});
