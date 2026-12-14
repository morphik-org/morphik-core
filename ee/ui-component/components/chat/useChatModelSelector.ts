import { lemonadePreferences, publicModelConfig } from "@/lib/provider-settings";
import { useState, useEffect, useCallback } from "react";
import type { QueryOptions } from "@/components/types";
import {
  AvailableModel,
  LEMONADE_DEFAULT_HOSTS,
  LemonadeHostOption,
  asPortString,
  asRecord,
  asString,
  fromRecord,
  inferLemonadeConnectionInfo,
} from "./chatModelUtils";

type ServerModelLike = {
  id: string;
  name: string;
  provider: string;
  description?: string;
  config?: Record<string, unknown>;
};

type SafeUpdateOption = <K extends keyof QueryOptions>(key: K, value: QueryOptions[K]) => void;

interface UseChatModelSelectorParams {
  apiBaseUrl: string;
  authToken: string | null;
  serverModels: ServerModelLike[];
  refreshServerModels: () => Promise<unknown>;
  safeUpdateOption: SafeUpdateOption;
}

interface UseChatModelSelectorResult {
  selectedModel: string;
  showModelSelector: boolean;
  setShowModelSelector: React.Dispatch<React.SetStateAction<boolean>>;
  availableModels: AvailableModel[];
  handleModelChange: (modelId: string) => void;
}

export const useChatModelSelector = ({
  apiBaseUrl,
  authToken,
  serverModels,
  refreshServerModels,
  safeUpdateOption,
}: UseChatModelSelectorParams): UseChatModelSelectorResult => {
  const [showModelSelector, setShowModelSelector] = useState(false);
  const [availableModels, setAvailableModels] = useState<AvailableModel[]>([]);
  const [selectedModel, setSelectedModel] = useState<string>("");

  useEffect(() => {
    if (!showModelSelector) {
      return;
    }

    let cancelled = false;
    (async () => {
      try {
        await refreshServerModels();
      } catch (err) {
        if (!cancelled) {
          console.error("Failed to refresh models before opening selector:", err);
        }
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [showModelSelector, refreshServerModels]);

  useEffect(() => {
    let cancelled = false;

    const loadModelsAndConfig = async () => {
      const allModels: AvailableModel[] = serverModels.map(model => ({
        id: model.id,
        name: model.name,
        provider: model.provider,
        description: model.description,
        config: model.config,
      }));

      const headers: HeadersInit = authToken ? { Authorization: `Bearer ${authToken}` } : {};
      try {
        const resp = await fetch(`${apiBaseUrl}/models/custom`, { headers, cache: "no-store" });
        if (resp.ok) {
          const models: { id: string; name: string; provider: string; config?: Record<string, unknown> }[] =
            await resp.json();
          allModels.push(
            ...models.map(m => ({
              id: `custom_${m.id}`,
              name: m.name,
              provider: m.provider,
              description: `Custom ${m.provider} model`,
              config: publicModelConfig(m.config),
            }))
          );
        }
      } catch {
        console.warn("Could not load custom models");
      }

      const configured: Record<string, boolean> = {};
      try {
        const resp = await fetch(`${apiBaseUrl}/api-keys`, { headers, cache: "no-store" });
        if (resp.ok) {
          const providers: Record<string, { configured?: boolean }> = await resp.json();
          for (const [provider, data] of Object.entries(providers)) configured[provider] = data.configured === true;
        }
      } catch {
        console.warn("Could not load provider settings");
      }
      const lemonadeInfo = inferLemonadeConnectionInfo(allModels);
      if (lemonadeInfo) {
        const normalizeKey = (value: string | undefined) => {
          if (!value) return undefined;
          return value.replace(/^openai\//i, "").toLowerCase();
        };

        const knownLemonadeKeys = new Set<string>();
        const usedIds = new Set(allModels.map(model => model.id));

        for (const model of allModels) {
          if (model.provider !== "lemonade") continue;
          const configRecord = asRecord(model.config);
          const configModel = configRecord ? asString(fromRecord(configRecord, "model")) : undefined;
          const keySource = configModel || model.id || model.name;
          const normalized = normalizeKey(keySource);
          if (normalized) {
            knownLemonadeKeys.add(normalized);
          }
        }

        for (const base of lemonadeInfo.candidateApiBases) {
          if (cancelled) {
            break;
          }

          try {
            const timeoutSignal =
              typeof AbortSignal !== "undefined" && "timeout" in AbortSignal ? AbortSignal.timeout(4000) : undefined;
            const response = await fetch(`${base}/models`, {
              signal: timeoutSignal,
            });

            if (!response.ok) {
              continue;
            }

            const payload = await response.json();
            const candidatesRaw =
              Array.isArray(payload?.data) && payload.data.length > 0
                ? payload.data
                : Array.isArray(payload?.models) && payload.models.length > 0
                  ? payload.models
                  : Array.isArray(payload)
                    ? payload
                    : [];

            if (!Array.isArray(candidatesRaw) || candidatesRaw.length === 0) {
              continue;
            }

            for (const candidate of candidatesRaw) {
              const record = asRecord(candidate);
              if (!record) continue;
              const rawName = asString(fromRecord(record, "id")) || asString(fromRecord(record, "name"));
              if (!rawName) continue;

              const normalized = normalizeKey(rawName);
              if (!normalized || knownLemonadeKeys.has(normalized)) {
                continue;
              }

              const displayLabel = `Lemonade: ${rawName}`;
              const modelIdentifier = rawName.startsWith("openai/") ? rawName : `openai/${rawName}`;
              const newModelId = `lemonade_${normalized}`;
              const resolvedId = usedIds.has(newModelId)
                ? `lemonade_${normalized}_${Math.random().toString(36).slice(2, 8)}`
                : newModelId;

              knownLemonadeKeys.add(normalized);
              usedIds.add(resolvedId);

              allModels.push({
                id: resolvedId,
                name: displayLabel,
                provider: "lemonade",
                description: `Local Lemonade model (${modelIdentifier})`,
                config: {
                  model: modelIdentifier,
                  api_base: lemonadeInfo.selectedApiBase,
                  vision: normalized.includes("vision") || normalized.includes("vl"),
                  lemonade_metadata: {
                    host_mode: lemonadeInfo.hostMode,
                    port: lemonadeInfo.port,
                    backend_host: lemonadeInfo.backendHost,
                    ui_api_base: lemonadeInfo.uiApiBase,
                    api_bases: {
                      direct: lemonadeInfo.directApiBase,
                      docker: lemonadeInfo.dockerApiBase,
                      selected: lemonadeInfo.selectedApiBase,
                    },
                  },
                },
              });
            }

            break;
          } catch {
            console.warn("Could not load Lemonade models");
          }
        }
      }

      const withEnabled = allModels.map(m => ({
        ...m,
        enabled:
          typeof m.config?.registered_model === "string" || !requiresKey(m.provider) || configured[m.provider] === true,
      }));

      if (!cancelled) {
        setAvailableModels(withEnabled);
      }
    };

    if (showModelSelector) {
      loadModelsAndConfig();
    }
    return () => {
      cancelled = true;
    };
  }, [showModelSelector, serverModels, authToken, apiBaseUrl]);

  const handleModelChange = useCallback(
    (modelId: string) => {
      setSelectedModel(modelId);

      if (modelId === "default") {
        safeUpdateOption("llm_config", undefined);
        return;
      }

      const lemonadeSettings = lemonadePreferences() ?? null;
      const applyLemonadeOverrides = (configRecord: Record<string, unknown>) => {
        const metadata = asRecord(fromRecord(configRecord, "lemonade_metadata"));
        const apiBases = asRecord(metadata ? fromRecord(metadata, "api_bases") : undefined);

        const hostModeValue =
          asString(fromRecord(lemonadeSettings, "hostMode")) ||
          asString(fromRecord(lemonadeSettings, "host_mode")) ||
          asString(fromRecord(metadata, "host_mode"));

        const hostMode: LemonadeHostOption = hostModeValue === "docker" ? "docker" : "direct";

        const resolvedPort =
          asPortString(fromRecord(lemonadeSettings, "port")) ||
          asPortString(fromRecord(lemonadeSettings, "lemonade_port")) ||
          asPortString(fromRecord(metadata, "port")) ||
          asPortString(fromRecord(metadata, "lemonade_port"));

        let resolvedHost =
          asString(fromRecord(lemonadeSettings, "host")) || asString(fromRecord(metadata, "backend_host"));

        if (!resolvedHost) {
          resolvedHost = LEMONADE_DEFAULT_HOSTS[hostMode];
        }

        let resolvedApiBase =
          (hostMode === "docker"
            ? asString(fromRecord(apiBases, "docker"))
            : asString(fromRecord(apiBases, "direct"))) || asString(fromRecord(apiBases, "selected"));

        if (resolvedHost && resolvedPort) {
          resolvedApiBase = `http://${resolvedHost}:${resolvedPort}/api/v1`;
        }

        if (resolvedApiBase) {
          configRecord["api_base"] = resolvedApiBase;
        }

        delete configRecord["lemonade_metadata"];
      };

      const selected = availableModels.find(model => model.id === modelId);
      if (typeof selected?.config?.registered_model === "string" && !modelId.startsWith("custom_")) {
        safeUpdateOption("llm_config", { registered_model: selected.config.registered_model });
      } else if (selected?.provider === "lemonade" && selected.config) {
        const config = { ...selected.config };
        applyLemonadeOverrides(config);
        safeUpdateOption("llm_config", config);
      } else if (modelId.startsWith("custom_")) {
        safeUpdateOption("llm_config", { saved_model_id: modelId.slice("custom_".length) });
      } else if (selected?.config) {
        safeUpdateOption("llm_config", selected.config);
      } else if (selected) {
        safeUpdateOption(
          "llm_config",
          requiresKey(selected.provider) ? { model: modelId, saved_provider: selected.provider } : { model: modelId }
        );
      }
    },
    [availableModels, safeUpdateOption]
  );

  return {
    selectedModel,
    showModelSelector,
    setShowModelSelector,
    availableModels,
    handleModelChange,
  };
};

function requiresKey(provider: string) {
  return ["openai", "anthropic", "google", "groq", "deepseek", "together", "azure"].includes(provider);
}
