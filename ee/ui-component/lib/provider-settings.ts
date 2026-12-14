export interface ProviderSettings {
  apiKey?: string;
  configured?: boolean;
  baseUrl?: string;
  [key: string]: unknown;
}

export function clearLegacyCredentials() {
  for (const key of ["morphik_api_keys", "morphik-connection-uri", "morphik_custom_models"]) {
    try {
      window.localStorage.removeItem(key);
    } catch {
      // Storage can be disabled. Never read or restore a legacy value.
    }
  }
}

function publicUrl(value: string) {
  try {
    const url = new URL(value);
    return ["http:", "https:"].includes(url.protocol) && !url.username && !url.password && !url.search && !url.hash;
  } catch {
    return false;
  }
}

// Keep the UI safe when connecting to older servers which return entire model configurations.
export function publicModelConfig(value: unknown): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value)) return {};
  const safe = (item: unknown): unknown => {
    if (Array.isArray(item)) return item.map(safe);
    if (item && typeof item === "object") return publicModelConfig(item);
    if (typeof item === "string" && item.includes("://") && !publicUrl(item)) return null;
    return item;
  };
  const fields = Object.entries(value).filter(([name, item]) => {
    if (
      name.replace(/[_. -]/g, "").toLowerCase() !== "modelkey" &&
      /(key|token|password|passwd|secret|authorization|headers|credentials|cookie)$/i.test(name.replace(/[_. -]/g, ""))
    )
      return false;
    return typeof item !== "string" || !item.includes("://") || publicUrl(item);
  });
  return Object.fromEntries(fields.map(([name, item]) => [name, safe(item)]));
}

export function providerMetadata(value: unknown): Record<string, ProviderSettings> {
  if (!value || typeof value !== "object") return {};
  return Object.fromEntries(
    Object.entries(value).map(([provider, data]) => {
      const { configured, baseUrl } = (data ?? {}) as ProviderSettings;
      return [
        provider,
        {
          configured: configured === true,
          ...(typeof baseUrl === "string" && baseUrl && publicUrl(baseUrl) ? { baseUrl } : {}),
        },
      ];
    })
  );
}

export async function saveProvider(
  apiBaseUrl: string,
  token: string | null | undefined,
  provider: string,
  settings: ProviderSettings
): Promise<ProviderSettings> {
  const endpoint = new URL(apiBaseUrl);
  const local = ["localhost", "127.0.0.1", "[::1]"].includes(endpoint.hostname);
  if (!publicUrl(apiBaseUrl) || (!local && (endpoint.protocol !== "https:" || !token))) {
    throw new Error("Use an authenticated HTTPS connection or a local server");
  }
  const { apiKey, baseUrl } = settings;
  if (!apiKey?.trim() || apiKey.trim() === "***" || (baseUrl && !publicUrl(baseUrl))) {
    throw new Error("Enter a key and a valid provider URL");
  }
  const response = await fetch(`${apiBaseUrl}/api-keys`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...(token ? { Authorization: `Bearer ${token}` } : {}) },
    body: JSON.stringify({ provider, api_key: apiKey, base_url: baseUrl }),
    redirect: "error",
    cache: "no-store",
  });
  if (!response.ok) throw new Error("Could not save provider");
  return { configured: true, baseUrl };
}

// Only the local port and connection mode are preferences.
export function lemonadePreferences() {
  try {
    const value = window.localStorage.getItem("morphik_lemonade");
    if (!value) return undefined;
    const { port, hostMode } = JSON.parse(value);
    if (typeof port !== "string" || !/^\d{1,5}$/.test(port)) return undefined;
    return { port, hostMode: hostMode === "docker" ? "docker" : "direct" };
  } catch {
    return undefined;
  }
}
