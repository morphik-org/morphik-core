"use client";

import React, { createContext, useContext, useState, useEffect } from "react";
import { parseConnectionUri, ConnectionInfo } from "@/lib/connection-utils";

import { clearLegacyCredentials } from "@/lib/provider-settings";

const DEFAULT_API_BASE_URL = "http://localhost:8000";

interface MorphikContextType {
  connectionUri: string | null;
  connectionInfo: ConnectionInfo | null;
  authToken: string | null;
  apiBaseUrl: string;
  isLocal: boolean;
  isReadOnlyUri: boolean;
  updateConnectionUri: (uri: string) => void;
  userProfile?: {
    name?: string;
    email?: string;
    avatar?: string;
    tier?: string;
  };
  onLogout?: () => void;
  onProfileNavigate?: (section: "account" | "billing" | "notifications") => void;
  onUpgradeClick?: () => void;
  onBackClick?: () => void;
}

const MorphikContext = createContext<MorphikContextType | undefined>(undefined);

export function MorphikProvider({
  children,
  initialConnectionUri = null,
  isReadOnlyUri = false,
  connectionUri: externalConnectionUri,
  onBackClick,
  userProfile,
  onLogout,
  onProfileNavigate,
  onUpgradeClick,
}: {
  children: React.ReactNode;
  initialConnectionUri?: string | null;
  isReadOnlyUri?: boolean;
  connectionUri?: string | null;
  onBackClick?: () => void;
  userProfile?: {
    name?: string;
    email?: string;
    avatar?: string;
    tier?: string;
  };
  onLogout?: () => void;
  onProfileNavigate?: (section: "account" | "billing" | "notifications") => void;
  onUpgradeClick?: () => void;
}) {
  const [manualUri, setConnectionUri] = useState<string | null>(null);
  const connectionUri = isReadOnlyUri
    ? (externalConnectionUri ?? initialConnectionUri)
    : (manualUri ?? externalConnectionUri ?? initialConnectionUri);
  useEffect(clearLegacyCredentials, []);

  const connectionInfo = React.useMemo(() => {
    if (!connectionUri) return null;
    return parseConnectionUri(connectionUri);
  }, [connectionUri]);

  const authToken = connectionInfo?.authToken || null;

  // Ensure apiBaseUrl is always a valid HTTP(S) URL
  const apiBaseUrl = React.useMemo(() => {
    if (!connectionInfo?.apiBaseUrl) {
      return DEFAULT_API_BASE_URL;
    }

    let url = connectionInfo.apiBaseUrl.trim();

    // Safety check: ensure it's a proper HTTP(S) URL
    if (!url.startsWith("http://") && !url.startsWith("https://")) {
      return DEFAULT_API_BASE_URL;
    }

    // Force HTTPS for morphik.ai domains to avoid CORS preflight redirect failures
    try {
      const parsed = new URL(url);
      if (parsed.protocol === "http:" && parsed.hostname.endsWith("morphik.ai")) {
        parsed.protocol = "https:";
        url = parsed.toString().replace(/\/$/, "");
      }
    } catch {
      // ignore URL parse errors; fallback to original url
    }

    return url;
  }, [connectionInfo]);

  const isLocal = connectionInfo?.type === "local" || !connectionInfo;

  const updateConnectionUri = (uri: string) => {
    if (!isReadOnlyUri) setConnectionUri(uri);
  };

  return (
    <MorphikContext.Provider
      value={{
        connectionUri,
        connectionInfo,
        authToken,
        apiBaseUrl,
        isLocal,
        isReadOnlyUri,
        updateConnectionUri,
        userProfile,
        onLogout,
        onProfileNavigate,
        onUpgradeClick,
        onBackClick,
      }}
    >
      {children}
    </MorphikContext.Provider>
  );
}

export function useMorphik() {
  const context = useContext(MorphikContext);
  if (context === undefined) {
    throw new Error("useMorphik must be used within a MorphikProvider");
  }
  return context;
}
