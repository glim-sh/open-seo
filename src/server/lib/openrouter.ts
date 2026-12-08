import { ConfigurationError, createGatewayFetch } from "@every-app/sdk/server";
import {
  createOpenRouter,
  type LanguageModelV3,
} from "@openrouter/ai-sdk-provider";
import { isEveryAppAuthMode } from "@/lib/auth-mode";
import { gatewayCallFor } from "@/server/lib/gateway-attribution";
import {
  getEnvValueSync,
  getOptionalEnvValue,
  getWorkersEnv,
} from "@/server/lib/runtime-env";

/**
 * How a deployment reaches OpenRouter: with its own key, or behind an Every
 * App gateway (AUTH_MODE=everyapp) through the gateway's AI proxy, which
 * holds the key. The proxy's host is a placeholder the binding never
 * resolves.
 */
export type OpenRouterAccess =
  | { apiKey: string; baseURL?: string }
  | { gatewayFetch: typeof fetch };

const GATEWAY_BASE_URL =
  "https://every-app-gateway.invalid/api/ai/openrouter/api/v1";

function isBehindEveryAppGateway(env: object): boolean {
  return isEveryAppAuthMode(getEnvValueSync(env, "AUTH_MODE"));
}

/** The gateway's AI proxy fetch (whose call it is: gateway-attribution.ts). */
function gatewayOpenRouterFetch(env: object): typeof fetch {
  return createGatewayFetch({
    env,
    for: gatewayCallFor(),
  });
}

/**
 * This deployment's OpenRouter access, or null without one. Sync for
 * samAccess.
 */
export function getOpenRouterAccess(env: object): OpenRouterAccess | null {
  if (isBehindEveryAppGateway(env)) {
    try {
      return { gatewayFetch: gatewayOpenRouterFetch(env) };
    } catch (error) {
      // No gateway binding (and no local key in dev). A call that says
      // nobody's (AttributionError) is a bug, so it is thrown.
      if (error instanceof ConfigurationError) return null;
      throw error;
    }
  }
  const apiKey = getEnvValueSync(env, "OPENROUTER_API_KEY");
  // Any OpenAI-compatible endpoint that speaks OpenRouter's chat API; unset
  // means OpenRouter itself.
  const baseURL = getEnvValueSync(env, "OPENROUTER_BASE_URL");
  return apiKey ? { apiKey, baseURL } : null;
}

/** SAM's model, from its Durable Object env. Sync: Think's getModel() is. */
export function buildSamChatModel(
  env: object,
  reasoningEffort: "max" | "low",
): LanguageModelV3 {
  const access = getOpenRouterAccess(env);
  if (!access) {
    throw new Error("OPENROUTER_API_KEY is required for the SAM agent");
  }
  return buildChatAgentModel(
    access,
    getEnvValueSync(env, "OPENROUTER_MODEL"),
    reasoningEffort === "max"
      ? (getEnvValueSync(env, "OPENROUTER_SAM_REASONING_EFFORT") ?? "max")
      : reasoningEffort,
    getEnvValueSync(env, "OPENROUTER_CACHE_CONTROL"),
  );
}

export function getSamMaxOutputTokens(env: object): number | undefined {
  const name = "OPENROUTER_SAM_MAX_TOKENS";
  return parseMaxOutputTokens(name, getEnvValueSync(env, name), 16_000);
}

export async function getResearchMaxOutputTokens(defaultTokens: number) {
  const name = "OPENROUTER_RESEARCH_MAX_TOKENS";
  return parseMaxOutputTokens(
    name,
    await getOptionalEnvValue(name),
    defaultTokens,
  );
}

function parseMaxOutputTokens(
  name: string,
  value: string | undefined,
  defaultTokens: number,
) {
  if (value === undefined) return defaultTokens;
  if (value === "none") return undefined;
  const tokens = Number(value);
  if (!/^\d+$/.test(value) || !Number.isSafeInteger(tokens) || tokens < 1) {
    throw new Error(`${name} must be a positive integer or none`);
  }
  return tokens;
}

/** OPENROUTER_RESEARCH_REASONING_EFFORT, when set, overrides every call's default. */
export async function buildResearchModel(
  access: OpenRouterAccess,
  defaultEffort: "high" | "low" = "low",
) {
  return buildChatAgentModel(
    access,
    await getOptionalEnvValue("OPENROUTER_MODEL"),
    (await getOptionalEnvValue("OPENROUTER_RESEARCH_REASONING_EFFORT")) ??
      defaultEffort,
    await getOptionalEnvValue("OPENROUTER_CACHE_CONTROL"),
  );
}

/** For server code: the access, or the error a missing key always threw. */
export async function requireOpenRouterAccess(): Promise<OpenRouterAccess> {
  const access = getOpenRouterAccess((await getWorkersEnv()) ?? {});
  if (!access) {
    throw new Error(
      "Missing required environment variable: OPENROUTER_API_KEY",
    );
  }
  return access;
}

// OpenRouter model slug used for the SAM in-app chat agent. Override with
// OPENROUTER_MODEL to swap models without a code change.
const DEFAULT_CHAT_AGENT_MODEL = "openai/gpt-5.6-luna";

/**
 * Returns the AI SDK LanguageModel for the chat agent. `usage: { include: true }`
 * turns on OpenRouter usage accounting so each response carries its real USD
 * cost (providerMetadata.openrouter.usage.cost) — which we meter against the
 * shared usage-credit pool.
 *
 * Default model: GPT-5.6 Luna at `reasoning.effort: "max"` — "max" is valid at
 * the OpenRouter API for GPT-5.x but missing from the SDK's effort union, so
 * the reasoning config rides in `extraBody`. Reasoning tokens stream on the
 * separate reasoning channel and are billed as output tokens, which the usage
 * accounting above captures.
 *
 * Sync on purpose: Think's `getModel()` hook is sync and runs on every turn,
 * so the SAM agent reads its access/model from its DO env and builds here.
 */
function buildChatAgentModel(
  access: OpenRouterAccess,
  modelId: string | undefined,
  reasoningEffort: string,
  cacheControl: string | undefined,
): LanguageModelV3 {
  const model = modelId ?? DEFAULT_CHAT_AGENT_MODEL;
  const openrouter =
    "apiKey" in access
      ? createOpenRouter({ apiKey: access.apiKey, baseURL: access.baseURL })
      : createOpenRouter({
          apiKey: "gateway-managed",
          baseURL: GATEWAY_BASE_URL,
          fetch: access.gatewayFetch,
        });
  return openrouter(model, {
    usage: { include: true },
    cache_control: cacheDirective(cacheControl),
    extraBody: { reasoning: { effort: reasoningEffort } },
  });
}

function cacheDirective(value: string | undefined) {
  if (value === undefined) return undefined;
  if (value === "ephemeral") return { type: "ephemeral" } as const;
  if (value === "ephemeral-1h")
    return { type: "ephemeral", ttl: "1h" } as const;
  throw new Error("OPENROUTER_CACHE_CONTROL must be ephemeral or ephemeral-1h");
}
