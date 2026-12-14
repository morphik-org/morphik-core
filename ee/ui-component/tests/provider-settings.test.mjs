import assert from "node:assert/strict";
import { test } from "node:test";
import { clearLegacyCredentials, providerMetadata, publicModelConfig, saveProvider } from "../lib/provider-settings.ts";

test("upgrade removes only old credential caches without reading or uploading them", () => {
  const removed = [];
  globalThis.window = {
    localStorage: {
      removeItem(key) {
        removed.push(key);
      },
    },
  };
  try {
    clearLegacyCredentials();
    assert.deepEqual(removed.sort(), ["morphik-connection-uri", "morphik_api_keys", "morphik_custom_models"]);
    globalThis.window = {
      get localStorage() {
        throw Error("blocked");
      },
    };
    assert.doesNotThrow(clearLegacyCredentials);
  } finally {
    delete globalThis.window;
  }
});

test("metadata never restores masked keys or embedded provider credentials", () => {
  assert.deepEqual(
    providerMetadata({
      example: { configured: true, apiKey: "private-marker", baseUrl: "https://example.org/?key=private-marker" },
    }),
    { example: { configured: true } }
  );
  const model = {
    model: "x",
    max_tokens: 123,
    api_key: "private-marker",
    nested: [{ apiKey: "private-marker", extra_headers: { authorization: "private-marker" }, temperature: 0.5 }],
  };
  assert.deepEqual(publicModelConfig(model), { model: "x", max_tokens: 123, nested: [{ temperature: 0.5 }] });
});

test("a provider save needs a new key and a successful server response", async t => {
  const requests = [];
  t.mock.method(globalThis, "fetch", async (url, options) => {
    requests.push({ url, options });
    return new Response("private-marker", { status: requests.length === 1 ? 403 : 200 });
  });
  const submit = settings => saveProvider("https://example.org", "test-token", "example", settings);
  await assert.rejects(submit({ apiKey: "***" }));
  await assert.rejects(submit({ configured: true }));
  await assert.rejects(submit({ apiKey: "private-marker", baseUrl: "https://user:example@example.org" }));
  await assert.rejects(saveProvider("http://example.org", "token", "example", { apiKey: "private-marker" }));
  await assert.rejects(saveProvider("https://example.org", null, "example", { apiKey: "private-marker" }));
  assert.equal(requests.length, 0);
  await assert.rejects(submit({ apiKey: "private-marker" }), e => !e.message.includes("private-marker"));
  const saved = await submit({ apiKey: "private-marker", baseUrl: "https://example.org/v1" });
  assert.deepEqual(saved, { configured: true, baseUrl: "https://example.org/v1" });
  const { url, options } = requests[1];
  assert.equal(url, "https://example.org/api-keys");
  assert.equal(options.redirect, "error");
  assert.equal(options.cache, "no-store");
  assert.equal(options.headers.Authorization, "Bearer test-token");
  assert.equal(JSON.parse(options.body).api_key, "private-marker");
});
