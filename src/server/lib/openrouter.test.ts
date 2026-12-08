import { generateText } from "ai";
import { afterEach, expect, it, vi } from "vitest";
import { z } from "zod";
import {
  buildSamChatModel,
  buildResearchModel,
  getSamMaxOutputTokens,
  getResearchMaxOutputTokens,
} from "./openrouter";

afterEach(() => vi.unstubAllEnvs());

const completion = () =>
  Response.json({
    choices: [
      {
        message: { role: "assistant", content: "ok" },
        finish_reason: "stop",
      },
    ],
  });

it("sends requests to a custom base URL", async () => {
  const fetchMock = captureCompletion();
  await generateText({
    model: buildSamChatModel(stubAccess, "max"),
    prompt: "hi",
  });
  expect(fetchMock).toHaveBeenCalledWith(
    "https://llm.example.com/v1/chat/completions",
    expect.anything(),
  );
  const body = requestBody(fetchMock);
  expect(body).toMatchObject({
    model: "openai/gpt-5.6-luna",
    reasoning: { effort: "max" },
  });
  expect(body).not.toHaveProperty("cache_control");
});

const stubAccess = {
  OPENROUTER_API_KEY: "test",
  OPENROUTER_BASE_URL: "https://llm.example.com/v1",
};

function captureCompletion() {
  return vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(completion());
}

function requestBody(mock: ReturnType<typeof captureCompletion>, index = 0) {
  return z
    .record(z.string(), z.unknown())
    .parse(JSON.parse(z.string().parse(mock.mock.calls[index]?.[1]?.body)));
}

it("sends the configured SAM effort and one-hour cache directive", async () => {
  const mock = captureCompletion();
  await generateText({
    model: buildSamChatModel(
      {
        ...stubAccess,
        OPENROUTER_SAM_REASONING_EFFORT: "provider-specific",
        OPENROUTER_CACHE_CONTROL: "ephemeral-1h",
      },
      "max",
    ),
    prompt: "hi",
  });
  expect(requestBody(mock)).toMatchObject({
    reasoning: { effort: "provider-specific" },
    cache_control: { type: "ephemeral", ttl: "1h" },
  });
});

it("caches SAM compaction while keeping its low effort", async () => {
  const mock = captureCompletion();
  await generateText({
    model: buildSamChatModel(
      {
        ...stubAccess,
        OPENROUTER_SAM_REASONING_EFFORT: "high",
        OPENROUTER_CACHE_CONTROL: "ephemeral",
      },
      "low",
    ),
    prompt: "hi",
  });
  const body = requestBody(mock);
  expect(body.reasoning).toEqual({ effort: "low" });
  expect(body.cache_control).toEqual({ type: "ephemeral" });
});

it.each([
  ["", 16_000],
  ["32768", 32768],
  ["none", undefined],
])(
  "applies the SAM token setting %j to the request",
  async (setting, expected) => {
    const mock = captureCompletion();
    await generateText({
      model: buildSamChatModel(stubAccess, "max"),
      maxOutputTokens: getSamMaxOutputTokens({
        OPENROUTER_SAM_MAX_TOKENS: setting,
      }),
      prompt: "hi",
    });
    const body = requestBody(mock);
    if (expected === undefined) expect(body).not.toHaveProperty("max_tokens");
    else expect(body.max_tokens).toBe(expected);
  },
);

it.each(["0", "-1", "1.5", "500oops", "9007199254740992"])(
  "rejects invalid SAM token limit %s",
  (value) => {
    expect(() =>
      getSamMaxOutputTokens({ OPENROUTER_SAM_MAX_TOKENS: value }),
    ).toThrow("OPENROUTER_SAM_MAX_TOKENS");
  },
);

it.each([
  ["", "low", "low"],
  ["", "high", "high"],
  ["provider-specific", "high", "provider-specific"],
] as const)(
  "uses research effort %j (call default %s) independently of SAM",
  async (setting, defaultEffort, expected) => {
    vi.stubEnv("OPENROUTER_RESEARCH_REASONING_EFFORT", setting);
    vi.stubEnv("OPENROUTER_SAM_REASONING_EFFORT", "high");
    vi.stubEnv("OPENROUTER_CACHE_CONTROL", "ephemeral");
    const mock = captureCompletion();
    await generateText({
      model: await buildResearchModel(
        { apiKey: "test", baseURL: stubAccess.OPENROUTER_BASE_URL },
        defaultEffort,
      ),
      prompt: "hi",
    });
    expect(requestBody(mock)).toMatchObject({
      reasoning: { effort: expected },
      cache_control: { type: "ephemeral" },
    });
  },
);

it.each([
  ["", 4000],
  ["512", 512],
  ["none", undefined],
])(
  "applies research token setting %j to the request",
  async (setting, expected) => {
    vi.stubEnv("OPENROUTER_RESEARCH_MAX_TOKENS", setting);
    const mock = captureCompletion();
    await generateText({
      model: await buildResearchModel({
        apiKey: "test",
        baseURL: stubAccess.OPENROUTER_BASE_URL,
      }),
      maxOutputTokens: await getResearchMaxOutputTokens(4000),
      prompt: "hi",
    });
    expect(requestBody(mock).max_tokens).toBe(expected);
  },
);

it("names the research setting when its cap is invalid", async () => {
  vi.stubEnv("OPENROUTER_RESEARCH_MAX_TOKENS", "0");
  await expect(getResearchMaxOutputTokens(4000)).rejects.toThrow(
    "OPENROUTER_RESEARCH_MAX_TOKENS",
  );
});
